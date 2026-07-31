"""Orientation helpers: rotate the frame and rank OCR text by date-likeness.

PaddleOCR's angle classifier only flips individual text boxes 0 <-> 180.
Expiry codes here are often printed *vertically* along a pack seam, so the
whole photograph needs a 90/270 degree turn before the detector sees left-to-
right text. Experiments: same snack pack hits upright and misses sideways even
with angle_cls on.

This module does not run OCR. It only:
  * rotates a BGR image by a multiple of 90 degrees, and
  * scores OCR strings for how much they look like an expiry date, so a
    multi-rotation sweep can pick a winner (and early-exit) without ground truth.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import cv2
import numpy as np

# Whole-image turns worth trying. 180 is usually redundant when angle_cls is on
# (that already uprights inverted boxes), so the default spare-CPU set skips it.
ROTATIONS_FULL = (0, 90, 180, 270)
ROTATIONS_SPARSE = (0, 90, 270)

_MONTH = (
    r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)"
)
# Compact forms seen on packs: 26OCT24, 31AUG2024, 01Feb25, 24APR24, EXP:26OCT24
_DATE_COMPACT = re.compile(
    rf"(?:"
    rf"\d{{1,2}}{_MONTH}\d{{2,4}}"
    rf"|{_MONTH}\d{{1,2}}\d{{2,4}}"
    rf"|\d{{1,2}}[./\-]\d{{1,2}}[./\-]\d{{2,4}}"
    rf"|\d{{4}}[./\-]?\d{{2}}[./\-]?\d{{2}}"
    rf")",
    re.IGNORECASE,
)
_DATE_HINT = re.compile(
    r"(?:EXP(?:IRY)?|EXP\.?|BBE|BB|BEST\s*BEFORE|USE\s*BY|CONSUME\s*BEFORE|"
    r"BEST\s*BY|ED:|MFG|PROD)",
    re.IGNORECASE,
)
_KEEP = re.compile(r"[^A-Z0-9]")


def rotate_image(image: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate a BGR/gray image by 0/90/180/270 degrees clockwise."""
    degrees = int(degrees) % 360
    if degrees == 0:
        return image
    if degrees == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"degrees must be a multiple of 90, got {degrees}")


def parse_rotations(spec: str) -> tuple[int, ...]:
    """Parse '0,90,270' or aliases 'sparse' / 'full' into a tuple of degrees."""
    key = spec.strip().lower()
    if key in ("sparse", "default"):
        return ROTATIONS_SPARSE
    if key == "full":
        return ROTATIONS_FULL
    if key in ("none", "0", "off"):
        return (0,)
    angles = []
    for part in key.split(","):
        part = part.strip()
        if not part:
            continue
        deg = int(part) % 360
        if deg % 90 != 0:
            raise ValueError(f"rotation {part!r} is not a multiple of 90")
        if deg not in angles:
            angles.append(deg)
    if not angles:
        raise ValueError(f"no rotations in {spec!r}")
    return tuple(angles)


def date_likeness(text: str) -> float:
    """Heuristic 0..1: does this OCR string look like it contains an expiry date?

    Used only to rank rotations / early-exit. Real parsing belongs in
    date_parser.py once that exists; this just needs to prefer
    'EXP:26OCT24' over 'NISSINO' / '40.00'.
    """
    if not text or not text.strip():
        return 0.0

    score = 0.0
    if _DATE_HINT.search(text):
        score += 0.35
    matches = _DATE_COMPACT.findall(text)
    if matches:
        # One solid compact date is enough to call this orientation a win.
        score += 0.55 + min(0.1, 0.05 * (len(matches) - 1))
    else:
        # Near-miss: digits glued to a month fragment (OCR often turns OCT->0CT).
        compact = _KEEP.sub("", text.upper())
        if re.search(rf"\d{{1,2}}(?:0CT|{_MONTH})\d{{2,4}}", compact):
            score += 0.45
        elif re.search(rf"\d{{1,2}}{_MONTH}", compact) or re.search(
            rf"{_MONTH}\d{{2,4}}", compact
        ):
            score += 0.3

    return min(score, 1.0)


def score_lines(lines: Sequence[tuple[str, float]]) -> float:
    """Best date-likeness across lines, with a small boost from mean confidence."""
    if not lines:
        return 0.0
    best = max(date_likeness(text) for text, _ in lines)
    confs = [s for _, s in lines if s == s]  # drop NaN
    mean_conf = sum(confs) / len(confs) if confs else 0.0
    # Confidence is a tie-breaker only; never let branding outrank a weak date.
    return best + 0.05 * mean_conf


def pick_best_rotation(
    results: Iterable[tuple[int, Sequence[tuple[str, float]]]],
) -> tuple[int, Sequence[tuple[str, float]], float]:
    """Return (degrees, lines, score) for the rotation that looks most date-like."""
    best_deg: int = 0
    best_lines: Sequence[tuple[str, float]] = ()
    best_score = -1.0
    for deg, lines in results:
        score = score_lines(lines)
        if score > best_score:
            best_deg, best_lines, best_score = deg, lines, score
    return best_deg, best_lines, best_score
