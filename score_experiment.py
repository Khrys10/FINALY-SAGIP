"""Score run_experiment.py output: how often did each variant actually read the date?

Line count and mean confidence are seductive but wrong as metrics. A variant can
find *more* text and still miss the only text we care about - that is exactly
what the pilot sweep did on IMG_20230914_203411.jpg, where CLAHE nearly doubled
the line count and still lost the expiry date. So the headline number here is a
single thing: on images where a human can read the date, how often does the OCR
output contain it?

How matching works
------------------
Both the OCR text and the expected date are reduced to uppercase alphanumerics
and the OCR lines are concatenated, so a date split across two detections
("EXP" + "26OCT24") still counts. The strings to search for are *generated* from
the structured date in ground_truth.json - 26 October 2024 becomes 26OCT24,
26OCT2024, 261024, 20241026 and so on - so a hit does not depend on me having
guessed the packaging's date format when I wrote the ground truth down.

Three levels are reported, because "did it work" is not binary:
    exact   - a full day+month+year form appears verbatim.
    fuzzy   - it appears with <=20% character error (O/0, S/5, I/1 confusions).
              This is the number to trust: downstream parsing can repair these.
    partial - only day+month, or month+year, survived.

Images whose date no human can read are excluded, not counted as failures; see
the "legible" note in ground_truth.json.

Usage:
    python score_experiment.py                       # summary table
    python score_experiment.py --per-image           # per-image breakdown
    python score_experiment.py --by orientation      # split upright vs rotated
    python score_experiment.py --by substrate
    python score_experiment.py --show-misses         # what OCR saw instead
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).parent
MONTHS = [
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
]
_KEEP = re.compile(r"[^A-Z0-9]")


def normalize(text: str) -> str:
    return _KEEP.sub("", text.upper())


def full_forms(day: int, month: int, year: int) -> list[str]:
    """Every plausible way a package might print this exact date."""
    mon = MONTHS[month - 1]
    yy = year % 100
    forms = [
        f"{day:02d}{mon}{yy:02d}",
        f"{day:02d}{mon}{year}",
        f"{day}{mon}{yy:02d}",
        f"{day}{mon}{year}",
        f"{mon}{day:02d}{yy:02d}",
        f"{mon}{day:02d}{year}",
        f"{day:02d}{month:02d}{yy:02d}",
        f"{day:02d}{month:02d}{year}",
        f"{year}{month:02d}{day:02d}",
        f"{yy:02d}{month:02d}{day:02d}",
    ]
    return list(dict.fromkeys(forms))


def partial_forms(day: int, month: int, year: int) -> list[str]:
    mon = MONTHS[month - 1]
    yy = year % 100
    forms = [
        f"{day:02d}{mon}",
        f"{day}{mon}",
        f"{mon}{yy:02d}",
        f"{mon}{year}",
        f"{day:02d}{month:02d}",
    ]
    return list(dict.fromkeys(forms))


def best_window_ratio(needle: str, haystack: str) -> tuple[float, str]:
    """Closest substring of haystack to needle, by character similarity.

    Sliding a window rather than comparing whole strings keeps a short date from
    being drowned out by the hundreds of unrelated characters OCR returns from
    the rest of the packaging.
    """
    if not needle or not haystack:
        return 0.0, ""
    matcher = SequenceMatcher(autojunk=False)
    matcher.set_seq2(needle)
    best_ratio, best_text = 0.0, ""
    n = len(needle)
    for width in (n - 1, n, n + 1):
        if width < 2 or width > len(haystack):
            continue
        for start in range(0, len(haystack) - width + 1):
            window = haystack[start : start + width]
            matcher.set_seq1(window)
            # Cheap upper bound first; ratio() is the expensive call.
            if matcher.real_quick_ratio() <= best_ratio:
                continue
            ratio = matcher.ratio()
            if ratio > best_ratio:
                best_ratio, best_text = ratio, window
    return best_ratio, best_text


class Verdict:
    __slots__ = ("level", "ratio", "matched", "expected")

    def __init__(self, level: str, ratio: float, matched: str, expected: str):
        self.level = level  # exact | fuzzy | partial | miss
        self.ratio = ratio
        self.matched = matched
        self.expected = expected

    @property
    def is_hit(self) -> bool:
        return self.level in ("exact", "fuzzy")


def judge(blob: str, day: int, month: int, year: int, threshold: float) -> Verdict:
    fulls = full_forms(day, month, year)

    for form in fulls:
        if form in blob:
            return Verdict("exact", 1.0, form, form)

    best_ratio, best_text, best_form = 0.0, "", fulls[0]
    for form in fulls:
        ratio, window = best_window_ratio(form, blob)
        if ratio > best_ratio:
            best_ratio, best_text, best_form = ratio, window, form
    if best_ratio >= threshold:
        return Verdict("fuzzy", best_ratio, best_text, best_form)

    for form in partial_forms(day, month, year):
        if form in blob:
            return Verdict("partial", best_ratio, form, best_form)

    return Verdict("miss", best_ratio, best_text, best_form)


def load_results(path: Path) -> list[dict]:
    if not path.is_file():
        print(f"No results file at {path}. Run run_experiment.py first.", file=sys.stderr)
        return []
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", default=str(HERE / "results.jsonl"))
    parser.add_argument("--ground-truth", default=str(HERE / "ground_truth.json"))
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.8,
        help="Similarity at or above which a near-miss counts as a fuzzy hit (default 0.8).",
    )
    parser.add_argument("--per-image", action="store_true", help="Per-image breakdown.")
    parser.add_argument(
        "--by",
        choices=["orientation", "substrate"],
        default=None,
        help="Also break the hit rate down by a ground-truth attribute.",
    )
    parser.add_argument(
        "--show-misses", action="store_true", help="For misses, print the closest text OCR read."
    )
    parser.add_argument(
        "--all-images",
        action="store_true",
        help=(
            "Score each variant over every image it happens to have, instead of only "
            "the images all variants share. Faster to fill in, but the hit rates stop "
            "being comparable."
        ),
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    args = parser.parse_args()

    truth = json.loads(Path(args.ground_truth).read_text())["images"]
    rows = load_results(Path(args.results))
    if not rows:
        return 1

    scorable = {name for name, meta in truth.items() if meta.get("legible")}

    # variant -> image -> verdict
    verdicts: dict[str, dict[str, Verdict]] = defaultdict(dict)
    stats: dict[str, dict] = defaultdict(
        lambda: {"lines": [], "seconds": [], "det_limits": set(), "skipped": 0}
    )

    for row in rows:
        variant, image = row.get("variant", "?"), row.get("image", "?")
        st = stats[variant]
        st["lines"].append(row.get("n_lines", 0))
        st["seconds"].append(row.get("elapsed_s", 0.0))
        st["det_limits"].add(row.get("det_limit"))

        if image not in scorable:
            st["skipped"] += 1
            continue

        blob = normalize(" ".join(line.get("text", "") for line in row.get("lines", [])))
        date = truth[image]["date"]
        verdicts[variant][image] = judge(
            blob, date["day"], date["month"], date["year"], args.threshold
        )

    if not verdicts:
        print(
            "No results overlap the legible ground-truth images, so there is nothing "
            "to score yet.",
            file=sys.stderr,
        )
        return 1

    # Variants are only comparable over images they all covered. A partially
    # finished sweep otherwise flatters whichever variant happens to have run on
    # the easy images.
    covered = {variant: set(images) for variant, images in verdicts.items()}
    union = set().union(*covered.values())
    common = set.intersection(*covered.values())
    scope = union if args.all_images else common

    if not scope:
        print(
            "No single image has been run through every variant yet, so nothing is "
            "comparable. Either finish the sweep or pass --all-images to see partial "
            "numbers.",
            file=sys.stderr,
        )
        return 1

    def summarize(variant: str, images: list[str]) -> dict:
        vs = [verdicts[variant][i] for i in images if i in verdicts[variant]]
        n = len(vs)
        exact = sum(1 for v in vs if v.level == "exact")
        fuzzy = sum(1 for v in vs if v.level == "fuzzy")
        partial = sum(1 for v in vs if v.level == "partial")
        hits = exact + fuzzy
        return {
            "n": n,
            "exact": exact,
            "fuzzy": fuzzy,
            "partial": partial,
            "hits": hits,
            "hit_rate": (hits / n) if n else 0.0,
            "mean_ratio": (sum(v.ratio for v in vs) / n) if n else 0.0,
        }

    all_scored = sorted(scope)
    order = sorted(verdicts, key=lambda v: summarize(v, all_scored)["hit_rate"], reverse=True)

    if args.json:
        payload = {
            "threshold": args.threshold,
            "scored_images": all_scored,
            "variants": {
                v: {
                    **summarize(v, all_scored),
                    "mean_lines": sum(stats[v]["lines"]) / max(len(stats[v]["lines"]), 1),
                    "mean_seconds": sum(stats[v]["seconds"]) / max(len(stats[v]["seconds"]), 1),
                    "per_image": {i: verdicts[v][i].level for i in verdicts[v]},
                }
                for v in order
            },
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"Scored {len(all_scored)} legible image(s) common to all "
        f"{len(verdicts)} variant(s); "
        f"{len(truth) - len(scorable)} of {len(truth)} ground-truth images are "
        f"illegible and excluded."
    )
    if not args.all_images and len(union) > len(common):
        missing = sorted(union - common)
        print(
            f"Ignoring {len(missing)} image(s) that only some variants have run "
            f"(e.g. {missing[0]}); pass --all-images to include them."
        )
    print()

    header = (
        f"{'variant':20s} {'hit rate':>9s} {'exact':>6s} {'fuzzy':>6s} "
        f"{'partial':>8s} {'miss':>5s} {'~sim':>6s} {'lines':>6s} {'sec':>6s}"
    )
    print(header)
    print("-" * len(header))
    for variant in order:
        s = summarize(variant, all_scored)
        st = stats[variant]
        misses = s["n"] - s["hits"] - s["partial"]
        mean_lines = sum(st["lines"]) / max(len(st["lines"]), 1)
        mean_sec = sum(st["seconds"]) / max(len(st["seconds"]), 1)
        print(
            f"{variant:20s} {s['hits']:3d}/{s['n']:<3d} {s['hit_rate']:>4.0%} "
            f"{s['exact']:6d} {s['fuzzy']:6d} {s['partial']:8d} {misses:5d} "
            f"{s['mean_ratio']:6.2f} {mean_lines:6.1f} {mean_sec:6.1f}"
        )

    limits = {lim for st in stats.values() for lim in st["det_limits"]}
    if len(limits) > 1:
        print(
            f"\nWarning: results mix det_limit values {sorted(l for l in limits if l)}, "
            "so variants are not directly comparable."
        )

    if args.by:
        print(f"\nHit rate by {args.by}:")
        groups: dict[str, list[str]] = defaultdict(list)
        for image in all_scored:
            groups[str(truth[image].get(args.by, "unknown"))].append(image)
        labels = sorted(groups)
        width = max(len(l) for l in labels) + 2
        print(f"{'variant':20s} " + " ".join(f"{l:>{width}s}" for l in labels))
        for variant in order:
            cells = []
            for label in labels:
                s = summarize(variant, groups[label])
                cells.append(f"{s['hits']}/{s['n']}".rjust(width) if s["n"] else "-".rjust(width))
            print(f"{variant:20s} " + " ".join(cells))

    if args.per_image:
        print("\nPer-image verdicts:")
        width = max(len(i) for i in all_scored) + 1
        print(f"{'image':{width}s} {'expected':>12s} " + " ".join(f"{v:>18s}" for v in order))
        for image in all_scored:
            date = truth[image]["date"]
            expected = full_forms(date["day"], date["month"], date["year"])[0]
            cells = []
            for variant in order:
                v = verdicts[variant].get(image)
                cells.append("-".rjust(18) if v is None else f"{v.level}({v.ratio:.2f})".rjust(18))
            print(f"{image:{width}s} {expected:>12s} " + " ".join(cells))

    if args.show_misses:
        print("\nClosest text OCR produced where it missed:")
        for variant in order:
            for image in all_scored:
                v = verdicts[variant].get(image)
                if v is not None and not v.is_hit:
                    print(
                        f"  {variant:20s} {image:44s} wanted {v.expected:>11s} "
                        f"got {v.matched or '(nothing)':>12s}  sim {v.ratio:.2f}"
                    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
