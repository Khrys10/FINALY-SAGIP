"""Build a YOLO classification dataset from class folders under test_images.

Folder == class. Names are normalized (lowercase, underscores). Images are
copied into datasets/products-cls/{train,val}/{class}/ with an 80/20 split.
Loose images directly under test_images (no class folder) are ignored.

Run with the YOLO venv python:
    .\\yolo-env\\Scripts\\python.exe prepare_cls.py
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_VAL_FRAC = 0.2


def norm(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", name.strip()).strip("_").lower()
    return s or "class"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--src", default="test_images")
    parser.add_argument("--out", default=str(HERE / "datasets" / "products-cls"))
    parser.add_argument("--val-frac", type=float, default=_VAL_FRAC)
    args = parser.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    if not src.is_dir():
        print(f"Not a directory: {src}", file=__import__("sys").stderr)
        return 1

    classes: dict = {}
    for d in sorted(p for p in src.iterdir() if p.is_dir()):
        imgs = sorted(
            p for p in d.iterdir() if p.is_file() and p.suffix.lower() in _IMG_EXTS
        )
        if imgs:
            classes[norm(d.name)] = imgs

    if not classes:
        print(f"No class folders with images under {src}", file=__import__("sys").stderr)
        return 1

    random.seed(42)
    counts: dict = {}
    for cls, imgs in classes.items():
        random.shuffle(imgs)
        n_val = max(1, int(round(len(imgs) * args.val_frac)))
        splits = {"val": imgs[:n_val], "train": imgs[n_val:]}
        for split, files in splits.items():
            dstdir = out / split / cls
            dstdir.mkdir(parents=True, exist_ok=True)
            for i, p in enumerate(files):
                shutil.copyfile(p, dstdir / f"{cls}_{i:04d}{p.suffix.lower()}")
            counts.setdefault(split, {})[cls] = len(files)

    cf = HERE / "classes.txt"
    cf.write_text(
        "# Auto-generated from class folders by prepare_cls.py\n"
        + "\n".join(sorted(classes)) + "\n",
        encoding="utf-8",
    )

    print(f"Classes: {sorted(classes)}")
    for split in ("train", "val"):
        parts = ", ".join(f"{c}={counts[split][c]}" for c in sorted(counts[split]))
        print(f"  {split}: {parts}")
    print(f"Dataset -> {out}")
    print(f"classes.txt -> {cf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
