"""Feed a still image into PaddleOCR and print the text.

Most expiry dates in this project's photos are printed sideways along a pack
seam. Two orientation fixes matter, and they are not the same thing:

  * angle_cls (default on) - PaddleOCR flips individual text boxes 0 <-> 180.
    Experiments showed this roughly triples hit rate versus detection alone.
  * --rotations (default sparse: 0,90,270) - rotate the *whole image* before
    OCR. Angle_cls cannot turn vertical text horizontal; only a 90/270 frame
    rotation can. Same snack pack hits upright and misses sideways with
    angle_cls alone. Early-exits once a date-like string appears, so upright
    photos usually cost one OCR pass, not three.

No image preprocessing happens here - that lives in preprocess.py.

IMPORTANT - which Python to use:
    This machine's CPU (Intel Pentium N4200) has no AVX, and PaddlePaddle 3.x
    wheels are AVX-only, so they crash with "Illegal instruction". We therefore
    run PaddleOCR 2.7 on a noavx PaddlePaddle 2.4.2 build under Python 3.8,
    installed in a separate venv. Run this script with THAT interpreter:

        /home/kdotlee-dev/expiry-env/py38-noavx/bin/python ocr.py

Usage:
    <py38> ocr.py path/to/image.jpg
    <py38> ocr.py path/to/image.jpg --rotations sparse   # 0,90,270 (default)
    <py38> ocr.py path/to/image.jpg --rotations 0        # single orientation
    <py38> ocr.py path/to/image.jpg --rotations full     # 0,90,180,270
    <py38> ocr.py --no-angle-cls --rotations 0           # old baseline

Note:
    The first run downloads the detection/recognition/angle models (needs
    network), cached under ~/.paddleocr.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from orient import (
    date_likeness,
    parse_rotations,
    rotate_image,
    score_lines,
)

HERE = Path(__file__).parent
TEST_IMAGES = HERE / "test_images"
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Stop trying further rotations once we see a strong compact date (+ optional hint).
_EARLY_EXIT_SCORE = 0.7


def pick_default_image() -> Path | None:
    if not TEST_IMAGES.is_dir():
        return None
    candidates = sorted(p for p in TEST_IMAGES.iterdir() if p.suffix.lower() in _IMAGE_EXTS)
    return candidates[0] if candidates else None


def unrotate_box(box, degrees: int, orig_w: int, orig_h: int) -> list:
    """Transform 4-point polygon box from rotated frame back to original image coordinates."""
    if not box:
        return []
    unrotated = []
    for pt in box:
        xr, yr = float(pt[0]), float(pt[1])
        if degrees == 90:
            # ROTATE_90_CLOCKWISE: rotated image has width=orig_h, height=orig_w
            x = yr
            y = orig_h - 1 - xr
        elif degrees == 180:
            # ROTATE_180: rotated image has width=orig_w, height=orig_h
            x = orig_w - 1 - xr
            y = orig_h - 1 - yr
        elif degrees == 270:
            # ROTATE_270_CLOCKWISE: rotated image has width=orig_h, height=orig_w
            x = orig_w - 1 - yr
            y = xr
        else:
            x, y = xr, yr
        unrotated.append([int(round(x)), int(round(y))])
    return unrotated


def extract_lines(result) -> list:
    """Flatten PaddleOCR output into (text, confidence, box) tuples."""
    lines = []
    if not result:
        return lines

    for page in result:
        if page is None:
            continue

        # 3.x: OCRResult behaves like a dict with rec_texts / rec_scores / rec_boxes.
        if isinstance(page, dict):
            texts = page.get("rec_texts")
            if texts is not None:
                scores = page.get("rec_scores") or [float("nan")] * len(texts)
                boxes = page.get("rec_boxes") or [None] * len(texts)
                for t, s, b in zip(texts, scores, boxes):
                    lines.append((t, float(s), b))
            continue

        # 2.x: page is a list of [box, (text, score)].
        try:
            for box, (text, score) in page:
                lines.append((text, float(score), box))
        except (TypeError, ValueError):
            continue

    return lines


def ocr_rotations(ocr, image, rotations, angle_cls: bool):
    """Run OCR at each whole-image rotation; yield (degrees, lines, score)."""
    orig_h, orig_w = image.shape[:2]
    for degrees in rotations:
        frame = rotate_image(image, degrees)
        result = ocr.ocr(frame, cls=angle_cls)
        raw_lines = extract_lines(result)

        lines = []
        for item in raw_lines:
            text = item[0]
            score = float(item[1])
            box = item[2] if len(item) >= 3 else None
            ubox = unrotate_box(box, degrees, orig_w, orig_h) if box else None
            lines.append((text, score, ubox))

        score = score_lines([(t, s) for t, s, _ in lines])
        yield degrees, lines, score
        if score >= _EARLY_EXIT_SCORE:
            return


def _print_lines(lines) -> None:
    if not lines:
        print("(no text detected)")
        return
    print(f"--- {len(lines)} line(s) detected ---")
    for i, (text, score) in enumerate(lines, start=1):
        conf = "  nan" if score != score else f"{score:5.2f}"
        marker = "  <-- date?" if date_likeness(text) >= 0.3 else ""
        print(f"[{i:2d}] {conf}  {text}{marker}")
    print("\n--- concatenated ---")
    print(" ".join(text for text, _ in lines))


def run(
    image_path: Path,
    lang: str,
    angle_cls: bool = True,
    rotations=None,
) -> int:
    # Imported here so --help stays fast and doesn't need paddle installed.
    from paddleocr import PaddleOCR

    if rotations is None:
        rotations = parse_rotations("sparse")

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        print(f"Could not decode image: {image_path}", file=sys.stderr)
        return 1

    print(
        f"Loading PaddleOCR (lang={lang}, angle_cls={angle_cls}, "
        f"rotations={list(rotations)})... first run downloads models."
    )
    ocr = PaddleOCR(use_angle_cls=angle_cls, lang=lang, show_log=False)

    print(f"Running OCR on: {image_path}\n")

    best_deg, best_lines, best_score = 0, [], -1.0
    tried = []
    for degrees, lines, score in ocr_rotations(ocr, image, rotations, angle_cls):
        tried.append(degrees)
        date_hits = sum(1 for t, _ in lines if date_likeness(t) >= 0.3)
        print(
            f"  rot={degrees:>3d}°  {len(lines):2d} lines  "
            f"date_score={score:.2f}  date-like={date_hits}"
        )
        if score > best_score:
            best_deg, best_lines, best_score = degrees, lines, score

    skipped = [d for d in rotations if d not in tried]
    if skipped:
        print(f"  early-exit (date found); skipped rotations {skipped}")

    print(f"\nBest orientation: {best_deg}° (date_score={best_score:.2f})\n")
    _print_lines(best_lines)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=None,
        help="Path to an image (default: first file in ./test_images).",
    )
    parser.add_argument("--lang", default="en", help="Recognition language (default: en).")
    parser.add_argument(
        "--no-angle-cls",
        action="store_true",
        help="Disable the text-angle classifier (old zero-orientation baseline).",
    )
    parser.add_argument(
        "--rotations",
        default="sparse",
        help=(
            "Whole-image rotations to try before OCR. "
            "'sparse' = 0,90,270 (default); 'full' = 0,90,180,270; "
            "'0' = single pass; or a comma list like '0,90'."
        ),
    )
    args = parser.parse_args()

    if args.image is not None:
        image_path = Path(args.image)
    else:
        image_path = pick_default_image()
        if image_path is None:
            print(
                "No image given and no images found in ./test_images. "
                "Pass a path: `python ocr.py path/to/image.jpg`.",
                file=sys.stderr,
            )
            return 1
        print(f"No image given; using first test image: {image_path.name}")

    if not image_path.is_file():
        print(f"Image not found: {image_path}", file=sys.stderr)
        return 1

    try:
        rotations = parse_rotations(args.rotations)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    return run(
        image_path,
        args.lang,
        angle_cls=not args.no_angle_cls,
        rotations=rotations,
    )


if __name__ == "__main__":
    raise SystemExit(main())
