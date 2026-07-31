"""Run OCR over every (image, preprocessing variant) pair and record what it read.

This deliberately does no judging - it only collects evidence. Scoring lives in
score_experiment.py so the expensive OCR pass never has to be repeated when the
metric changes.

Results are appended to a JSONL file, one line per (image, variant), and
--resume skips pairs already recorded. That matters here: this machine's CPU has
no AVX and a single large frame can take the better part of a minute, so a full
sweep is a job you want to be able to interrupt and continue.

A note on det_limit
-------------------
PaddleOCR shrinks any image whose long side exceeds det_limit_side_len (default
960). Upscaling in preprocessing is therefore pointless unless this is raised to
match, so it is an explicit flag and is recorded in every result row.

Usage:
    <py38> run_experiment.py --variants all --det-limit 1920 --out results.jsonl
    <py38> run_experiment.py --variants raw,clahe_2x --images goodImage1.jpg
    <py38> run_experiment.py --variants raw --angle-cls --rotations sparse --images goodImage1.jpg
    <py38> run_experiment.py --resume --out results.jsonl

Prefer --images over --limit when sampling. --limit takes whatever sorts first,
which in test_images/ is eight photographs of the same foil sachet - all of them
sideways, none of them representative.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

from ocr import extract_lines, ocr_rotations
from orient import parse_rotations
from preprocess import VARIANTS, preprocess

HERE = Path(__file__).parent
TEST_IMAGES = HERE / "test_images"
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_images(directory: Path, limit: int | None) -> list[Path]:
    images = sorted(p for p in directory.iterdir() if p.suffix.lower() in _IMAGE_EXTS)
    return images[:limit] if limit else images


def load_done(path: Path) -> set[tuple[str, str]]:
    """Which (image, variant) pairs are already recorded, so we can skip them."""
    done: set[tuple[str, str]] = set()
    if not path.is_file():
        return done
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((row.get("image", ""), row.get("variant", "")))
    return done


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--images-dir", default=str(TEST_IMAGES))
    parser.add_argument(
        "--variants",
        default="all",
        help="Comma-separated variant names, or 'all' (default).",
    )
    parser.add_argument("--out", default="results.jsonl", help="JSONL output path.")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N images.")
    parser.add_argument(
        "--images",
        nargs="+",
        default=None,
        help=(
            "Specific filenames to run, instead of the first --limit of the directory. "
            "Use this to pick a stratified sample: --limit takes whatever sorts first, "
            "which here is eight photos of the same foil sachet."
        ),
    )
    parser.add_argument(
        "--det-limit",
        type=int,
        default=1920,
        help="PaddleOCR det_limit_side_len; must exceed upscaled size (default 1920).",
    )
    parser.add_argument("--lang", default="en")
    parser.add_argument(
        "--angle-cls",
        action="store_true",
        help=(
            "Enable PaddleOCR's text-angle classifier. Recorded as a separate "
            "'<variant>+cls' arm."
        ),
    )
    parser.add_argument(
        "--rotations",
        default="0",
        help=(
            "Whole-image rotations to try (see orient.parse_rotations). Default '0' "
            "keeps sweeps cheap. Pass 'sparse' (0,90,270) to test the orientation "
            "fix that angle_cls cannot provide. Recorded as '<variant>+rot'."
        ),
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=2,
        help=(
            "Threads PaddleOCR may use (default 2). PaddleOCR's own default of ~10 "
            "saturates every core and makes the desktop unusable while a sweep runs."
        ),
    )
    parser.add_argument(
        "--resume", action="store_true", help="Skip pairs already present in --out."
    )
    args = parser.parse_args()

    try:
        rotations = parse_rotations(args.rotations)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    use_rotations = rotations != (0,)

    images_dir = Path(args.images_dir)
    if not images_dir.is_dir():
        print(f"No such directory: {images_dir}", file=sys.stderr)
        return 1

    if args.images:
        images = []
        for name in args.images:
            candidate = Path(name)
            if not candidate.is_file():
                candidate = images_dir / name
            if not candidate.is_file():
                print(f"No such image: {name}", file=sys.stderr)
                return 1
            images.append(candidate)
    else:
        images = find_images(images_dir, args.limit)
    if not images:
        print(f"No images found in {images_dir}", file=sys.stderr)
        return 1

    if args.variants == "all":
        variant_names = list(VARIANTS)
    else:
        variant_names = [v.strip() for v in args.variants.split(",") if v.strip()]
        unknown = [v for v in variant_names if v not in VARIANTS]
        if unknown:
            print(f"Unknown variant(s): {', '.join(unknown)}", file=sys.stderr)
            return 1

    out_path = Path(args.out)
    done = load_done(out_path) if args.resume else set()

    # Each orientation flag becomes its own arm so raw / raw+cls / raw+cls+rot
    # can sit in one results file and one score table.
    suffix = ""
    if args.angle_cls:
        suffix += "+cls"
    if use_rotations:
        suffix += "+rot"

    todo = [
        (img, name, name + suffix)
        for img in images
        for name in variant_names
        if (img.name, name + suffix) not in done
    ]
    if not todo:
        print("Nothing to do; all pairs already recorded.")
        return 0

    print(
        f"{len(images)} image(s) x {len(variant_names)} variant(s) = {len(todo)} OCR run(s) "
        f"pending (det_limit={args.det_limit}, angle_cls={args.angle_cls}, "
        f"rotations={list(rotations)})."
    )

    from paddleocr import PaddleOCR

    print("Loading PaddleOCR...")
    ocr = PaddleOCR(
        use_angle_cls=args.angle_cls,
        lang=args.lang,
        show_log=False,
        det_limit_side_len=args.det_limit,
        det_limit_type="max",
        cpu_threads=args.cpu_threads,
    )

    started = time.time()
    with out_path.open("a") as handle:
        for index, (image_path, variant, label) in enumerate(todo, start=1):
            original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if original is None:
                print(f"  !! unreadable: {image_path}", file=sys.stderr)
                continue

            processed = preprocess(original, VARIANTS[variant])
            t0 = time.time()

            rotation_log = []
            if use_rotations:
                best_deg, best_lines, best_score = 0, [], -1.0
                for degrees, lines, score in ocr_rotations(
                    ocr, processed, rotations, args.angle_cls
                ):
                    rotation_log.append(
                        {"degrees": degrees, "n_lines": len(lines), "date_score": round(score, 3)}
                    )
                    if score > best_score:
                        best_deg, best_lines, best_score = degrees, lines, score
                lines = list(best_lines)
                chosen_rot = best_deg
            else:
                result = ocr.ocr(processed, cls=args.angle_cls)
                lines = extract_lines(result)
                chosen_rot = 0

            elapsed = time.time() - t0
            row = {
                "image": image_path.name,
                "variant": label,
                "base_variant": variant,
                "angle_cls": args.angle_cls,
                "rotations": list(rotations),
                "chosen_rotation": chosen_rot,
                "rotation_log": rotation_log,
                "det_limit": args.det_limit,
                "width": processed.shape[1],
                "height": processed.shape[0],
                "elapsed_s": round(elapsed, 2),
                "n_lines": len(lines),
                "lines": [
                    {"text": text, "score": (None if score != score else round(score, 4))}
                    for text, score in lines
                ],
            }
            handle.write(json.dumps(row) + "\n")
            handle.flush()

            rate = (time.time() - started) / index
            remaining = rate * (len(todo) - index)
            rot_note = f"@{chosen_rot}°" if use_rotations else ""
            print(
                f"[{index:3d}/{len(todo)}] {image_path.name:44s} {label + rot_note:26s} "
                f"{len(lines):2d} lines  {elapsed:5.1f}s  eta {remaining/60:5.1f}m"
            )

    print(f"\nDone in {(time.time()-started)/60:.1f}m -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
