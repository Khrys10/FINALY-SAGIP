"""Offline YOLO annotation tool -- no extra installs (uses the yolo-env's cv2).

Run with the YOLO venv python:

    .\\yolo-env\\Scripts\\python.exe label.py test_images
    .\\yolo-env\\Scripts\\python.exe label.py captures

Per image:
    drag left mouse      draw a box around one product
    1..9                 assign that class to the drawn box (see legend)
    u                    undo last box
    n                    save labels + go to next image
    x                    skip (save no label) + next
    q                    quit

Class names come from classes.txt (one per line). Images + labels land in
datasets/products/{images,labels}/all/. Then run prepare_dataset.py to split
into train/val. Supports up to 9 classes; for more, use labelImg / Roboflow.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
IMG_OUT = HERE / "datasets" / "products" / "images" / "all"
LBL_OUT = HERE / "datasets" / "products" / "labels" / "all"
CLASSES_FILE = HERE / "classes.txt"
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_MAX_W, _MAX_H = 1280, 900
_COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
    (0, 255, 255), (255, 0, 255), (128, 255, 0), (255, 128, 0), (0, 128, 255),
]


def load_classes() -> list:
    if not CLASSES_FILE.is_file():
        CLASSES_FILE.write_text(
            "# One product class name per line (lines starting with # ignored).\n",
            encoding="utf-8",
        )
    names = []
    for line in CLASSES_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            names.append(line)
    return names


def list_images(src: Path) -> list:
    return sorted(p for p in src.rglob("*") if p.suffix.lower() in _IMG_EXTS)


def fit(image: np.ndarray):
    h, w = image.shape[:2]
    scale = min(_MAX_W / w, _MAX_H / h, 1.0)
    if scale >= 1.0:
        return image, 1.0
    return cv2.resize(image, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_AREA), scale


class Annotator:
    def __init__(self, classes, files):
        self.classes = classes
        self.files = files
        self.idx = 0
        self.orig = None
        self.disp = None
        self.scale = 1.0
        self.boxes = []          # [cls, x1, y1, x2, y2] in ORIGINAL px
        self.drawing = False
        self.start = None
        self.cur = None          # (x1, y1, x2, y2) in DISPLAY px
        self.win = "label: drag=box  1-9=class  u=undo  n=next  x=skip  q=quit"

    def run(self) -> int:
        cv2.namedWindow(self.win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.win, self._mouse)
        while self.idx < len(self.files):
            path = self.files[self.idx]
            self.orig = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if self.orig is None:
                print(f"skip (unreadable): {path}")
                self.idx += 1
                continue
            self.disp, self.scale = fit(self.orig)
            self.boxes, self.drawing, self.start, self.cur = [], False, None, None
            self._redraw(path)
            if not self._event_loop(path):
                break
        cv2.destroyAllWindows()
        print(f"Done. Reviewed {self.idx} of {len(self.files)} images.")
        return 0

    def _event_loop(self, path) -> bool:
        """Return False to quit, True to advance to the next image."""
        while True:
            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                if self.drawing:
                    self._redraw(path)
                continue
            if key == ord("q"):
                return False
            if key == ord("n"):
                self._save(path)
                self.idx += 1
                return True
            if key == ord("x"):
                self.idx += 1
                return True
            if key == ord("u"):
                if self.boxes:
                    self.boxes.pop()
                self._redraw(path)
            elif ord("1") <= key <= ord("9"):
                ci = key - ord("1")
                if self.cur is not None and ci < len(self.classes):
                    self.boxes.append([ci, *_to_orig(self.cur, self.scale)])
                    self.cur = None
                    self._redraw(path)
                elif ci >= len(self.classes):
                    print(f"only {len(self.classes)} classes; key '{chr(key)}' ignored")

    def _mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start = (x, y)
            self.cur = (x, y, x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.cur = (self.start[0], self.start[1], x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            self.cur = (self.start[0], self.start[1], x, y)

    def _redraw(self, path):
        canvas = self.disp.copy()
        for i, name in enumerate(self.classes[:9]):
            cv2.putText(canvas, f"{i+1}: {name}", (8, 22 * (i + 1)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        _COLORS[i % len(_COLORS)], 2, cv2.LINE_AA)
        cv2.putText(canvas, f"[{self.idx+1}/{len(self.files)}] {Path(path).name}",
                    (8, canvas.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (240, 240, 240), 1, cv2.LINE_AA)
        for ci, x1, y1, x2, y2 in self.boxes:
            p1 = (int(x1 * self.scale), int(y1 * self.scale))
            p2 = (int(x2 * self.scale), int(y2 * self.scale))
            c = _COLORS[ci % len(_COLORS)]
            cv2.rectangle(canvas, p1, p2, c, 2, cv2.LINE_AA)
            cv2.putText(canvas, self.classes[ci], (p1[0], max(0, p1[1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
        if self.cur:
            x1, y1, x2, y2 = self.cur
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 255), 2, cv2.LINE_AA)
        cv2.imshow(self.win, canvas)

    def _save(self, path):
        IMG_OUT.mkdir(parents=True, exist_ok=True)
        LBL_OUT.mkdir(parents=True, exist_ok=True)
        h, w = self.orig.shape[:2]
        lines = []
        for ci, x1, y1, x2, y2 in self.boxes:
            xa, xb = min(x1, x2), max(x1, x2)
            ya, yb = min(y1, y2), max(y1, y2)
            if xb - xa < 2 or yb - ya < 2:
                continue
            cx = ((xa + xb) / 2.0) / w
            cy = ((ya + yb) / 2.0) / h
            bw = (xb - xa) / w
            bh = (yb - ya) / h
            lines.append(f"{ci} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        stem = Path(path).stem
        dst = IMG_OUT / f"{stem}{Path(path).suffix.lower()}"
        shutil.copyfile(path, dst)
        (LBL_OUT / f"{stem}.txt").write_text(
            ("\n".join(lines) + "\n") if lines else "", encoding="utf-8"
        )
        print(f"saved {len(lines)} box(es): {dst.name}")


def _to_orig(rect, scale: float):
    x1, y1, x2, y2 = rect
    return (x1 / scale, y1 / scale, x2 / scale, y2 / scale)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("src", help="Folder of images to label.")
    args = parser.parse_args()

    src = Path(args.src)
    if not src.is_dir():
        print(f"Not a directory: {src}", file=sys.stderr)
        return 1

    classes = load_classes()
    if not classes:
        print(
            f"No classes defined. Edit {CLASSES_FILE} (one product name per line) "
            "first, then re-run.",
            file=sys.stderr,
        )
        return 1

    files = list_images(src)
    if not files:
        print(f"No images found under {src}", file=sys.stderr)
        return 1

    print(f"{len(classes)} classes: {classes}")
    print(f"{len(files)} images to label from {src}\n")
    return Annotator(classes, files).run()


if __name__ == "__main__":
    raise SystemExit(main())
