"""End-to-end expiry detector: still image CLI or live webcam overlay.

Wires capture -> (optional preprocess) -> OCR (+ rotation sweep) -> date_parser.
On a live feed the camera keeps updating while OCR runs in a background thread;
the last detected date is painted onto every frame.

Optional product identification (YOLO) runs in a SEPARATE venv (it must not
share the noavx paddle interpreter). Set YOLO_PYTHON to that venv's python to
enable it; otherwise product ID silently stays off and OCR runs unchanged.
Use --no-identify to force it off.

IMPORTANT - which Python to use:
    OCR needs the noavx PaddlePaddle build. Run with:

        ../py38-noavx/bin/python main.py
        ../py38-noavx/bin/python main.py test_images/goodImage1.jpg
        ../py38-noavx/bin/python main.py --index 0 --variant clahe

Controls (live window focused):
    q or ESC  - quit
    space     - force a rescan of the current frame
    s         - save the current frame to ./captures/
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from capture import open_camera, probe_indices
from date_parser import ParsedDate, get_expiry_status, parse_expiry
from ocr import extract_lines, ocr_rotations
from orient import parse_rotations
from preprocess import VARIANTS, preprocess, resolve_variant

from utils import HikRobotCamera
from config import YOLO_MODEL, YOLO_PYTHON
from yolo_bridge import ProductDetection, ProductDetector

HERE = Path(__file__).parent

# Overlay colours (BGR).
_GREEN = (80, 220, 80)
_YELLOW = (40, 200, 255)
_RED = (60, 60, 220)
_WHITE = (240, 240, 240)
_BLACK = (0, 0, 0)
_CYAN = (255, 255, 0)


@dataclass
class Detection:
    """One OCR + parse pass result."""

    expiry: Optional[date]
    parsed: Optional[ParsedDate]
    lines: List[Tuple[str, float, Optional[list]]]
    rotation: int
    elapsed_s: float
    error: Optional[str] = None
    expiry_box: Optional[list] = None
    products: List[ProductDetection] = field(default_factory=list)
    product: Optional[ProductDetection] = None

    @property
    def status_info(self) -> Tuple[Optional[str], Optional[str]]:
        """Return (status_display_text, status_code)."""
        if self.expiry is None:
            return None, None
        return get_expiry_status(self.expiry)

    @property
    def label(self) -> str:
        if self.error:
            return f"error: {self.error}"
        if self.expiry is None:
            return "no date found"
        status_text, _ = self.status_info
        return f"{self.expiry.isoformat()} ({status_text})"


def build_ocr(
    lang: str,
    angle_cls: bool,
    det_limit: int,
    cpu_threads: int,
):
    import os
    os.environ["FLAGS_use_mkldnn"] = "0"
    from paddleocr import PaddleOCR

    print(
        f"Loading PaddleOCR (lang={lang}, angle_cls={angle_cls}, "
        f"det_limit={det_limit}, threads={cpu_threads})..."
    )
    try:
        return PaddleOCR(
            use_angle_cls=angle_cls,
            lang=lang,
            det_limit_side_len=det_limit,
            det_limit_type="max",
            cpu_threads=cpu_threads,
        )
    except Exception:
        return PaddleOCR(
            use_textline_orientation=angle_cls,
            lang=lang,
            text_det_limit_side_len=det_limit,
            text_det_limit_type="max",
        )


def read_expiry(
    ocr,
    image: np.ndarray,
    *,
    variant: str,
    rotations: Sequence[int],
    angle_cls: bool,
) -> Detection:
    """Run the full pipeline on one BGR frame and return a Detection."""
    t0 = time.time()
    try:
        processed = preprocess(image, resolve_variant(variant))

        best_deg, best_lines, best_score = 0, [], -1.0
        for degrees, lines, score in ocr_rotations(
            ocr, processed, rotations, angle_cls
        ):
            if score > best_score:
                best_deg, best_lines, best_score = degrees, lines, score

        texts = [item[0] for item in best_lines]
        parsed = parse_expiry(texts)

        expiry_box = None
        if parsed is not None:
            if 0 <= parsed.line_index < len(best_lines):
                item = best_lines[parsed.line_index]
                if len(item) >= 3:
                    expiry_box = item[2]

        return Detection(
            expiry=parsed.date if parsed else None,
            parsed=parsed,
            lines=list(best_lines),
            rotation=best_deg,
            elapsed_s=time.time() - t0,
            expiry_box=expiry_box,
        )
    except Exception as exc:  # noqa: BLE001 - surface to overlay, keep feed alive
        return Detection(
            expiry=None,
            parsed=None,
            lines=[],
            rotation=0,
            elapsed_s=time.time() - t0,
            error=str(exc),
        )


def _draw_bar(frame: np.ndarray, y0: int, y1: int, alpha: float = 0.55) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y0), (frame.shape[1], y1), _BLACK, -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def draw_overlay(
    frame: np.ndarray,
    *,
    detection: Optional[Detection],
    status: str,
    cam_index: int,
    products: Optional[List[ProductDetection]] = None,
) -> np.ndarray:
    """Paint status + detected expiry onto a copy of the frame."""
    out = frame.copy()
    h, w = out.shape[:2]

    # Draw thin bounding boxes for all readable text lines
    if detection and detection.lines:
        for item in detection.lines:
            box = item[2] if len(item) >= 3 else None
            if box:
                pts = np.array(box, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(out, [pts], isClosed=True, color=(160, 220, 160), thickness=1, lineType=cv2.LINE_AA)

    # Draw identified product boxes + SKU labels (coords match this frame)
    if products:
        for p in products:
            if not p.bbox or len(p.bbox) < 4:
                continue
            x1, y1, x2, y2 = (int(v) for v in p.bbox[:4])
            cv2.rectangle(out, (x1, y1), (x2, y2), _CYAN, 2, lineType=cv2.LINE_AA)
            label = f"{p.name} [{p.sku}] {p.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            yl = y1 + th + 6
            cv2.rectangle(out, (x1, yl - th - 4), (x1 + tw + 6, yl + 2), _BLACK, -1)
            cv2.putText(out, label, (x1 + 3, yl), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _CYAN, 1, cv2.LINE_AA)

    # Draw thick highlighted box and status tag for expiry date line
    if detection and detection.expiry_box:
        status_text, status_code = detection.status_info
        if status_code == "expired":
            colour = _RED
        elif status_code == "near_expiration":
            colour = _YELLOW
        else:
            colour = _GREEN

        pts = np.array(detection.expiry_box, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], isClosed=True, color=colour, thickness=3, lineType=cv2.LINE_AA)

        # Draw status badge tag above the box
        x_tag = int(pts[0][0][0])
        y_tag = max(20, int(pts[0][0][1]) - 6)
        tag_str = f"EXP: {detection.expiry.isoformat()} [{status_text.upper()}]"
        (tw, th), _ = cv2.getTextSize(tag_str, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (x_tag, y_tag - th - 4), (x_tag + tw + 6, y_tag + 4), _BLACK, -1)
        cv2.putText(out, tag_str, (x_tag + 3, y_tag), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)

    _draw_bar(out, 0, 78)

    if detection and detection.expiry is not None:
        status_text, status_code = detection.status_info
        if status_code == "expired":
            colour = _RED
        elif status_code == "near_expiration":
            colour = _YELLOW
        else:
            colour = _GREEN
        headline = f"EXPIRY  {detection.expiry.isoformat()}  [{status_text.upper()}]"
    elif status == "scanning":
        colour = _YELLOW
        headline = "EXPIRY  scanning..."
    elif detection is None:
        colour = _WHITE
        headline = "EXPIRY  waiting..."
    else:
        colour = _RED
        headline = f"EXPIRY  {detection.label}"

    cv2.putText(
        out, headline, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, colour, 2, cv2.LINE_AA
    )

    detail_bits = [f"cam {cam_index}", status]
    if products:
        detail_bits.append(f"SKU:{products[0].sku}")
    if detection is not None and detection.error is None:
        detail_bits.append(f"rot {detection.rotation}deg")
        detail_bits.append(f"{detection.elapsed_s:.1f}s")
        if detection.parsed is not None:
            detail_bits.append(f"raw={detection.parsed.raw!r}")
        elif detection.lines:
            detail_bits.append(f"{len(detection.lines)} lines")
    detail = "  |  ".join(detail_bits)
    cv2.putText(
        out, detail[: max(10, w // 8)], (12, 66),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, _WHITE, 1, cv2.LINE_AA,
    )

    hint = "space=scan  s=save  q=quit"
    (tw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(
        out, hint, (w - tw - 12, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, _WHITE, 1, cv2.LINE_AA,
    )
    return out



def run_still(
    image_path: Path,
    ocr,
    *,
    variant: str,
    rotations: Sequence[int],
    angle_cls: bool,
    show: bool,
    detector: Optional[ProductDetector] = None,
) -> int:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        print(f"Could not decode image: {image_path}", file=sys.stderr)
        return 1

    print(f"Reading {image_path} (variant={variant}, rotations={list(rotations)})...")
    det = read_expiry(
        ocr, image, variant=variant, rotations=rotations, angle_cls=angle_cls
    )

    products: List[ProductDetection] = []
    if detector is not None and detector.available():
        products = detector.identify(image)
        for p in products:
            print(f"product: {p.name} [{p.sku}] conf={p.confidence:.2f}")

    if det.error:
        print(f"OCR failed: {det.error}", file=sys.stderr)
        return 1

    print(f"Best orientation: {det.rotation}°  ({det.elapsed_s:.1f}s)")
    if det.lines:
        print(f"OCR ({len(det.lines)} lines): {' '.join(item[0] for item in det.lines)}")
    else:
        print("OCR: (no text detected)")

    if det.expiry is None:
        print("no date found")
        code = 1
    else:
        status_text, _ = det.status_info
        print(f"expiry: {det.expiry.isoformat()}  [{status_text}]")
        if det.parsed is not None:
            print(f"  raw={det.parsed.raw!r}  hint={det.parsed.has_hint}")
        code = 0

    if show:
        window = f"main.py - {image_path.name}"
        cv2.imshow(window, draw_overlay(image, detection=det, status="done", cam_index=-1, products=products))
        print("Press any key in the window to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return code


class _LiveState:
    """Thread-safe snapshot shared between the camera loop and OCR worker."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.latest: Optional[np.ndarray] = None
        self.products: List[ProductDetection] = []
        self.pending = True  # scan as soon as the first frame arrives
        self.busy = False
        self.status = "starting"
        self.detection: Optional[Detection] = None
        self.stop = threading.Event()


def _ocr_worker(
    state: _LiveState,
    ocr,
    variant: str,
    rotations: Sequence[int],
    angle_cls: bool,
) -> None:
    while not state.stop.is_set():
        with state.lock:
            should_run = state.pending and not state.busy and state.latest is not None
            frame = state.latest.copy() if should_run else None
            if should_run:
                state.pending = False
                state.busy = True
                state.status = "scanning"

        if frame is None:
            time.sleep(0.05)
            continue

        print("Scanning frame...")
        det = read_expiry(
            ocr, frame, variant=variant, rotations=rotations, angle_cls=angle_cls
        )

        if det.error:
            print(f"  OCR failed ({det.elapsed_s:.1f}s): {det.error}", file=sys.stderr)
        elif det.expiry is None:
            print(f"  no date found ({det.elapsed_s:.1f}s, rot={det.rotation})")
        else:
            raw = det.parsed.raw if det.parsed else "?"
            status_text, _ = det.status_info
            print(
                f"  expiry={det.expiry.isoformat()} [{status_text}]  raw={raw!r}  "
                f"({det.elapsed_s:.1f}s, rot={det.rotation})"
            )


        with state.lock:
            state.detection = det
            state.busy = False
            state.status = "live"
            # Keep rescanning whenever a pass finishes so the overlay stays fresh.
            state.pending = True


def _product_worker(
    state: _LiveState,
    detector: ProductDetector,
    interval: float = 0.5,
) -> None:
    """Lightweight loop: identify the product a few times a second.

    Runs in its own thread so the camera display never blocks on inference.
    Any failure degrades to an empty list and never disturbs the OCR worker.
    """
    while not state.stop.is_set():
        with state.lock:
            frame = state.latest
        if frame is not None:
            products = detector.identify(frame)
            with state.lock:
                state.products = products
            if products:
                print(
                    f"  product={products[0].name} [{products[0].sku}] "
                    f"conf={products[0].confidence:.2f}"
                )
        time.sleep(interval)


def run_live(
    cam_index: int,
    ocr,
    *,
    variant: str,
    rotations: Sequence[int],
    angle_cls: bool,
    detector: Optional[ProductDetector] = None,
) -> int:
    #cap = open_camera(cam_index)
    cap = HikRobotCamera(threaded=False)
    cap.open()
    cap.start()

    #width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    #height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(
        f"Camera {cam_index} opened at {1280}x{720}. "
        "Overlay updates after each OCR pass (~tens of seconds on this CPU). "
        "Press space to force a rescan, 'q'/ESC to quit, 's' to save."
    )

    state = _LiveState()
    worker = threading.Thread(
        target=_ocr_worker,
        args=(state, ocr, variant, rotations, angle_cls),
        name="ocr-worker",
        daemon=True,
    )
    worker.start()

    product_worker = None
    if detector is not None and detector.available():
        product_worker = threading.Thread(
            target=_product_worker,
            args=(state, detector),
            name="product-worker",
            daemon=True,
        )
        product_worker.start()

    window = f"main.py - camera {cam_index}"
    save_dir = HERE / "captures"

    try:
        while True:
            base_frame = cap.get_frame()
            if base_frame is None:
                print("Failed to read a frame from the camera; stopping.", file=sys.stderr)
                return 1
            frame = cv2.resize(base_frame, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA)

            with state.lock:
                state.latest = frame
                detection = state.detection
                status = state.status
                products = state.products

            cv2.imshow(
                window,
                draw_overlay(
                    frame,
                    detection=detection,
                    status=status,
                    cam_index=cam_index,
                    products=products,
                ),
            )

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                with state.lock:
                    state.pending = True
                    if not state.busy:
                        state.status = "queued"
                print("Rescan queued.")
            if key == ord("s"):
                save_dir.mkdir(exist_ok=True)
                path = save_dir / f"frame_{int(time.time())}.png"
                cv2.imwrite(str(path), frame)
                print(f"Saved {path}")
    finally:
        state.stop.set()
        if product_worker is not None:
            product_worker.join(timeout=1.0)
        if detector is not None:
            detector.close()
        cap.stop()
        cv2.destroyAllWindows()
        worker.join(timeout=1.0)

    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=None,
        help="Still image to read. Omit this to open the live webcam overlay.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=None,
        help="Camera index for live mode (default: auto-detect).",
    )
    parser.add_argument(
        "--variant",
        default="raw",
        choices=sorted(VARIANTS),
        help="Preprocess variant (default: raw — fastest for live). Try clahe or clahe_2x.",
    )
    parser.add_argument(
        "--rotations",
        default="sparse",
        help="Whole-image rotations: sparse | full | 0 | comma list (default: sparse).",
    )
    parser.add_argument(
        "--no-angle-cls",
        action="store_true",
        help="Disable PaddleOCR's text-angle classifier.",
    )
    parser.add_argument(
        "--det-limit",
        type=int,
        default=None,
        help="PaddleOCR det_limit_side_len (default: 1920 if variant upscales, else 960).",
    )
    parser.add_argument("--lang", default="en")
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=2,
        help="PaddleOCR CPU threads (default: 2 — leaves the laptop usable).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="In still-image mode, show the frame with the date overlay.",
    )
    parser.add_argument(
        "--no-identify",
        action="store_true",
        help="Disable YOLO product identification (OCR-only pipeline).",
    )
    args = parser.parse_args(argv)

    try:
        rotations = parse_rotations(args.rotations)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    cfg = VARIANTS[args.variant]
    det_limit = args.det_limit
    if det_limit is None:
        # Upscaled variants need a raised detector limit or the resize is wasted.
        det_limit = 1920 if cfg.scale > 1.0 else 960

    angle_cls = not args.no_angle_cls
    ocr = build_ocr(args.lang, angle_cls, det_limit, args.cpu_threads)

    detector = None
    if not args.no_identify:
        detector = ProductDetector()
        if detector.available():
            print(
                f"Product ID enabled (YOLO_PYTHON={YOLO_PYTHON!r}, "
                f"model={YOLO_MODEL!r})."
            )
        else:
            detector = None
            print(
                "Product ID disabled (set YOLO_PYTHON to the YOLO venv python "
                "to enable). The OCR pipeline runs unchanged."
            )

    if args.image is not None:
        image_path = Path(args.image)
        if not image_path.is_file():
            print(f"Image not found: {image_path}", file=sys.stderr)
            return 1
        code = run_still(
            image_path,
            ocr,
            variant=args.variant,
            rotations=rotations,
            angle_cls=angle_cls,
            show=args.show,
            detector=detector,
        )
        if detector is not None:
            detector.close()
        return code

    index = args.index
    if index is None:
        found = probe_indices()
        if not found:
            print(
                "No working camera found. Check that a webcam is connected and not "
                "in use by another app, then retry with `python main.py --index N`.",
                file=sys.stderr,
            )
            return 1
        index = found[0]
        print(f"Auto-detected camera index {index} (candidates: {found}).")

    return run_live(
        index,
        ocr,
        variant=args.variant,
        rotations=rotations,
        angle_cls=angle_cls,
        detector=detector,
    )


if __name__ == "__main__":
    raise SystemExit(main())
