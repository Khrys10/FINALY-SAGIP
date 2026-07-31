"""Clean up an image before it reaches OCR: grayscale -> CLAHE -> threshold -> resize.

Why this file exists
--------------------
The raw baseline (ocr.py) reads the big printed *branding* on a package and
misses the thing we actually want. On test_images/goodImage1.jpg it happily
returns "NISSINO / BINGO" and never sees "EXP:26OCT24 LA1200". The date is the
hardest text on the package:

  * tiny - often 1-2% of the image height,
  * low contrast - inkjet/laser coded onto foil or coloured plastic rather
    than printed with the artwork,
  * unevenly lit - glare and shadow across a curved wrapper,
  * often rotated, because you photograph the side of a pack.

So the pipeline here targets exactly those problems, in this order:

  1. grayscale  - colour carries no signal for coded text and thirds the work.
  2. CLAHE      - *local* contrast, so a glare hotspot can't flatten the date
                  the way a global stretch would.
  3. threshold  - optional; separates ink from substrate. See the warning below.
  4. resize     - upscale, because the recogniser needs a usable x-height.

A warning about thresholding
----------------------------
PaddleOCR's detector is trained on natural photographs, not on bitonal scans.
Binarising can therefore *lose* recall even though the result looks cleaner to
a human - the opposite of the classic Tesseract advice. That is a claim worth
measuring rather than believing, which is why `threshold="none"` is a
first-class option and every variant below is benchmarked head-to-head.

A warning about resize
----------------------
Upscaling only helps if the OCR detector doesn't immediately undo it.
PaddleOCR defaults to det_limit_type="max", det_limit_side_len=960, i.e. it
shrinks any image whose long side exceeds 960px. Upscale 2x without raising
that limit and you have done nothing but blur. Callers must raise the limit to
match; run_experiment.py does this via --det-limit.

Usage:
    # write every variant next to each other for eyeballing
    python preprocess.py test_images/goodImage1.jpg --all --out debug/

    # one named variant
    python preprocess.py test_images/goodImage1.jpg --variant clahe_otsu_2x

    python preprocess.py --list
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

THRESHOLD_MODES = ("none", "otsu", "adaptive_mean", "adaptive_gaussian", "sauvola")


@dataclass(frozen=True)
class Config:
    """One preprocessing recipe. Frozen so variants can't mutate each other."""

    grayscale: bool = True

    # CLAHE. clip_limit is the contrast ceiling per tile; higher digs the date
    # out of glare but also amplifies sensor noise. tile_grid is how local
    # "local" is - 8x8 over a 1000px image means ~125px neighbourhoods.
    clahe: bool = True
    clip_limit: float = 3.0
    tile_grid: int = 8

    # Smoothing before threshold. Bilateral keeps edges sharp while killing
    # speckle, which matters because dot-matrix dates are *made* of speckle.
    denoise: str = "none"  # none | median | bilateral
    denoise_strength: int = 3

    threshold: str = "none"
    block_size: int = 35  # adaptive/sauvola window; forced odd
    C: int = 10  # adaptive bias
    sauvola_k: float = 0.2

    # Upscale so small glyphs survive recognition. scale multiplies; min_side
    # additionally guarantees a floor. 0 disables either one.
    scale: float = 1.0
    min_side: int = 0
    max_side: int = 2600  # safety net; this CPU has no AVX and is slow
    interpolation: int = cv2.INTER_CUBIC

    # After binarising, force "dark text on light background" so downstream
    # behaviour doesn't flip with the packaging colour.
    normalize_polarity: bool = True


# The ladder we benchmark. Each row adds exactly one idea to the row above so
# the comparison attributes any gain to a single change.
VARIANTS: dict[str, Config] = {
    "raw": Config(grayscale=False, clahe=False),
    "gray": Config(clahe=False),
    "clahe": Config(),
    "clahe_2x": Config(scale=2.0),
    "clahe_otsu_2x": Config(scale=2.0, threshold="otsu"),
    "clahe_adaptive_2x": Config(scale=2.0, threshold="adaptive_gaussian"),
    "clahe_sauvola_2x": Config(scale=2.0, threshold="sauvola"),
    "clahe_denoise_2x": Config(scale=2.0, denoise="bilateral"),
}


def _odd(n: int) -> int:
    n = max(3, int(n))
    return n if n % 2 == 1 else n + 1


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_clahe(gray: np.ndarray, clip_limit: float, tile_grid: int) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation.

    Equalises within tiles instead of globally, so a blown-out highlight on one
    corner of the wrapper can't crush the date printed on the other.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    return clahe.apply(gray)


def apply_denoise(gray: np.ndarray, mode: str, strength: int) -> np.ndarray:
    if mode == "none":
        return gray
    if mode == "median":
        return cv2.medianBlur(gray, _odd(strength))
    if mode == "bilateral":
        return cv2.bilateralFilter(gray, d=max(3, strength * 2 + 1), sigmaColor=50, sigmaSpace=50)
    raise ValueError(f"unknown denoise mode: {mode!r}")


def _sauvola(gray: np.ndarray, block_size: int, k: float) -> np.ndarray:
    """Sauvola local thresholding: t(x,y) = m * (1 + k * (s / 128 - 1)).

    Better than a plain local mean when contrast varies across the frame,
    because the threshold follows the local *standard deviation* too: flat
    background regions stay background instead of dissolving into noise.
    """
    win = _odd(block_size)
    gray32 = gray.astype(np.float32)
    mean = cv2.boxFilter(gray32, ddepth=-1, ksize=(win, win), normalize=True)
    mean_sq = cv2.boxFilter(gray32 * gray32, ddepth=-1, ksize=(win, win), normalize=True)
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    threshold = mean * (1.0 + k * (std / 128.0 - 1.0))
    return np.where(gray32 > threshold, 255, 0).astype(np.uint8)


def apply_threshold(gray: np.ndarray, cfg: Config) -> np.ndarray:
    mode = cfg.threshold
    if mode == "none":
        return gray
    if mode == "otsu":
        _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return out
    if mode in ("adaptive_mean", "adaptive_gaussian"):
        method = (
            cv2.ADAPTIVE_THRESH_MEAN_C
            if mode == "adaptive_mean"
            else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        )
        return cv2.adaptiveThreshold(
            gray, 255, method, cv2.THRESH_BINARY, _odd(cfg.block_size), cfg.C
        )
    if mode == "sauvola":
        return _sauvola(gray, cfg.block_size, cfg.sauvola_k)
    raise ValueError(f"unknown threshold mode: {mode!r}")


def normalize_polarity(binary: np.ndarray) -> np.ndarray:
    """Ensure background is light and text dark by majority vote."""
    if binary.mean() < 127:
        return cv2.bitwise_not(binary)
    return binary


def apply_resize(image: np.ndarray, cfg: Config) -> np.ndarray:
    h, w = image.shape[:2]
    factor = cfg.scale if cfg.scale > 0 else 1.0

    if cfg.min_side:
        factor = max(factor, cfg.min_side / min(h, w))
    if cfg.max_side:
        factor = min(factor, cfg.max_side / max(h, w))

    if abs(factor - 1.0) < 1e-3:
        return image

    interp = cfg.interpolation if factor > 1 else cv2.INTER_AREA
    return cv2.resize(image, (int(round(w * factor)), int(round(h * factor))), interpolation=interp)


def preprocess(image: np.ndarray, cfg: Config) -> np.ndarray:
    """Run one recipe. Returns a 3-channel BGR image, ready for PaddleOCR.

    Order matters: contrast and thresholding happen at native resolution (so
    tile sizes and windows mean the same thing regardless of the final scale),
    and the upscale happens last so interpolation doesn't smear the decisions
    the threshold just made.
    """
    out = image
    if cfg.grayscale or cfg.clahe or cfg.threshold != "none":
        out = to_grayscale(out)

    if cfg.clahe:
        out = apply_clahe(out, cfg.clip_limit, cfg.tile_grid)

    out = apply_denoise(out, cfg.denoise, cfg.denoise_strength)

    if cfg.threshold != "none":
        out = apply_threshold(out, cfg)
        if cfg.normalize_polarity:
            out = normalize_polarity(out)

    out = apply_resize(out, cfg)

    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    return out


def preprocess_file(path: Path, cfg: Config) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return preprocess(image, cfg)


def resolve_variant(name: str, **overrides) -> Config:
    if name not in VARIANTS:
        raise KeyError(f"unknown variant {name!r}; known: {', '.join(VARIANTS)}")
    cfg = VARIANTS[name]
    clean = {k: v for k, v in overrides.items() if v is not None}
    return replace(cfg, **clean) if clean else cfg


def _describe(name: str, cfg: Config) -> str:
    bits = ["gray" if cfg.grayscale else "colour"]
    if cfg.clahe:
        bits.append(f"clahe(clip={cfg.clip_limit},tile={cfg.tile_grid})")
    if cfg.denoise != "none":
        bits.append(f"denoise({cfg.denoise})")
    if cfg.threshold != "none":
        bits.append(f"threshold({cfg.threshold})")
    if cfg.scale != 1.0:
        bits.append(f"scale({cfg.scale}x)")
    return f"{name:20s} {' -> '.join(bits)}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("image", nargs="?", help="Image to preprocess.")
    parser.add_argument("--variant", default="clahe_2x", help="Named variant (see --list).")
    parser.add_argument("--all", action="store_true", help="Write every variant.")
    parser.add_argument("--list", action="store_true", help="List variants and exit.")
    parser.add_argument("--out", default="debug", help="Output directory (default: ./debug).")
    parser.add_argument("--scale", type=float, default=None, help="Override upscale factor.")
    parser.add_argument("--clip-limit", type=float, default=None, help="Override CLAHE clip.")
    parser.add_argument("--block-size", type=int, default=None, help="Override threshold window.")
    args = parser.parse_args()

    if args.list:
        print("Available variants:\n")
        for name, cfg in VARIANTS.items():
            print("  " + _describe(name, cfg))
        return 0

    if not args.image:
        parser.error("an image path is required (or use --list)")

    path = Path(args.image)
    if not path.is_file():
        print(f"Image not found: {path}", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    overrides = dict(
        scale=args.scale, clip_limit=args.clip_limit, block_size=args.block_size
    )
    names = list(VARIANTS) if args.all else [args.variant]

    original = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if original is None:
        print(f"Could not decode image: {path}", file=sys.stderr)
        return 1
    print(f"{path.name}: {original.shape[1]}x{original.shape[0]}")

    for name in names:
        try:
            cfg = resolve_variant(name, **overrides)
        except KeyError as exc:
            print(exc, file=sys.stderr)
            return 1
        result = preprocess(original, cfg)
        dest = out_dir / f"{path.stem}__{name}.png"
        cv2.imwrite(str(dest), result)
        print(f"  -> {dest}  ({result.shape[1]}x{result.shape[0]})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
