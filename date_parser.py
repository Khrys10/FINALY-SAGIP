"""Extract a structured expiry date from OCR text.

OCR returns noisy strings like ``EXP:26OCT24 LA1200`` or ``EXP260CT24``.
This module turns that into a ``datetime.date`` (or ``None``).

Strategy:
  1. Repair common OCR confusions (``0CT`` -> ``OCT``, glued keywords).
  2. Regex-scan for date-shaped spans, preferring text near expiry hints
     (EXP, BEST BEFORE, USE BY, ED, ...).
  3. Parse each candidate with a pack-code hand parser, then dateparser.
  4. Rank: keyword-adjacent and day+month+year beat bare month/year.

Handles formats such as:
  * ``EXP 12/25``, ``EXP:26OCT24``, ``31AUG2024``, ``ED:01Feb25``
  * ``BEST BEFORE DEC 2025``, ``CONSUME BEFORE DATE 17AUG2024``
  * ``2025-12-01``, ``12/01/2025``

Month-only hits (``DEC 2025``, ``12/25`` after EXP) resolve to the last day
of that month — the usual meaning of a pack "best before" month code.

Usage:
    from date_parser import extract_date
    d = extract_date("NISSINO EXP:26OCT24 LA1200")
    # datetime.date(2024, 10, 26)
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import dateparser
from dateutil.relativedelta import relativedelta

_MONTH = r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)"
_MONTH_NUM = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "SEPT": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

# Keywords that mark a nearby span as an expiry (not a manufacture date).
_HINT = (
    r"(?:EXP(?:IRY)?(?:\s*DATE)?|EXP\.?|BBE|BB|"
    r"BEST\s*BEFORE|USE\s*BY|CONSUME\s*BEFORE(?:\s*DATE)?|"
    r"BEST\s*BY|ED)"
)
_HINT_RE = re.compile(_HINT, re.IGNORECASE)

# Keywords that mark a nearby span as a manufacturing / production date.
_MFG_HINT = (
    r"(?:MFG(?:DATE)?|MFD|MANUFACTUR(?:ED|ING)?|PROD(?:UCTION)?|PKD|PACKED|DOM)"
)
_MFG_HINT_RE = re.compile(_MFG_HINT, re.IGNORECASE)

# Candidate shapes, longest / most specific first within each pass.
_CANDIDATE_PATTERNS = [
    # Compact pack codes: 26OCT24, 31AUG2024, 01Feb25, OCT2025
    re.compile(
        rf"(?P<span>"
        rf"(?P<day>\d{{1,2}})(?P<mon>{_MONTH})(?P<year>\d{{2,4}})"
        rf"|(?P<mon2>{_MONTH})(?P<day2>\d{{1,2}})(?P<year2>\d{{2,4}})"
        rf"|(?P<mon3>{_MONTH})[.\-/\s]*(?P<year3>\d{{4}})"
        rf")",
        re.IGNORECASE,
    ),
    # ISO: 2025-12-01 / 2025/12/01 / 20251201
    re.compile(
        r"(?P<span>(?P<year>\d{4})[./\-]?(?P<month>\d{2})[./\-]?(?P<day>\d{2}))",
    ),
    # Numeric with separators: 12/01/2025, 1-12-25, 12/25 (MM/YY or DD/MM)
    re.compile(
        r"(?P<span>"
        r"(?P<a>\d{1,2})[./\-](?P<b>\d{1,2})(?:[./\-](?P<c>\d{2,4}))?"
        r")",
    ),
    # Month name + year with spaces: DEC 2025, Dec. 2025
    re.compile(
        rf"(?P<span>(?P<mon>{_MONTH})[.\s]+(?P<year>\d{{2,4}}))",
        re.IGNORECASE,
    ),
]

_DATEPARSER_SETTINGS = {
    "PREFER_DATES_FROM": "future",
    "RETURN_AS_TIMEZONE_AWARE": False,
    "STRICT_PARSING": False,
    "DATE_ORDER": "DMY",
}


def get_expiry_status(
    expiry_date: date,
    ref_date: Optional[date] = None,
    threshold_months: int = 3,
) -> Tuple[str, str]:
    """Calculate expiry status relative to a reference date (default: today).

    Threshold logic:
      - 'Expired': expiry_date < ref_date
      - 'Near Expiration': ref_date <= expiry_date <= ref_date + 3 months
      - 'Not Expired': expiry_date > ref_date + 3 months

    Returns:
        (status_display_text, status_code)
    """
    if ref_date is None:
        ref_date = date.today()

    threshold_date = ref_date + relativedelta(months=threshold_months)

    if expiry_date < ref_date:
        return "Expired", "expired"
    elif expiry_date <= threshold_date:
        return "Near Expiration", "near_expiration"
    else:
        return "Not Expired", "not_expired"


@dataclass(frozen=True)
class ParsedDate:
    """One expiry date pulled out of OCR text."""

    date: date
    raw: str
    has_hint: bool
    has_day: bool
    has_mfg_hint: bool = False
    line_index: int = 0

    @property
    def status_info(self) -> Tuple[str, str]:
        return get_expiry_status(self.date)

    @property
    def score(self) -> float:
        # Expiry hint (+3.0) beats mfg hint (-3.0).
        # Position bonus (+0.5 * line_index) prefers lower/below row in 2-row layouts.
        score = 0.0
        if self.has_hint:
            score += 3.0
        if self.has_mfg_hint:
            score -= 3.0
        if self.has_day:
            score += 1.0
        if self.date.year >= 1000:
            score += 0.25
        score += self.line_index * 0.5
        return score


def repair_ocr(text: str) -> str:
    """Fix the OCR confusions we have actually seen on packs."""
    if not text:
        return ""
    out = text
    # OCT is the one that matters in this dataset (26OCT24 -> 260CT24).
    out = re.sub(r"(?<=\d)0CT(?=\d)", "OCT", out, flags=re.IGNORECASE)
    out = re.sub(r"(?<![A-Z])0CT(?=\d)", "OCT", out, flags=re.IGNORECASE)
    # "EXP:26OCT24" / "EXP26OCT24" -> keep a space after the hint.
    out = re.sub(
        rf"(?P<h>{_HINT})[:\s]*(?=\d|{_MONTH})",
        r"\g<h> ",
        out,
        flags=re.IGNORECASE,
    )
    return out


def _normalize_year(year: int) -> int:
    if year < 100:
        # Pack codes in this project are 20xx; treat 00-79 as 2000-2079.
        return 2000 + year if year < 80 else 1900 + year
    if 1900 <= year <= 2099:
        return year
    # Repair OCR artifacts like repeated year digits (e.g., 2444 -> 2024)
    s = str(year)
    if len(s) == 4:
        first_two = int(s[:2])
        if 20 <= first_two <= 79:
            return 2000 + first_two
        last_two = int(s[2:])
        if 20 <= last_two <= 79:
            return 2000 + last_two
    return year


def _last_day(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def _from_parts(
    year: int,
    month: int,
    day: Optional[int],
) -> Optional[date]:
    year = _normalize_year(year)
    if not (1 <= month <= 12):
        return None
    if day is None:
        return _last_day(year, month)
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _parse_compact(span: str) -> Optional[ParsedDate]:
    """Hand-parse DDMMMYY / MMMDDYY / MMMYYYY pack codes."""
    m = re.fullmatch(
        rf"(?P<day>\d{{1,2}})(?P<mon>{_MONTH})(?P<year>\d{{2,4}})",
        span,
        re.IGNORECASE,
    )
    if m:
        d = _from_parts(
            int(m.group("year")),
            _MONTH_NUM[m.group("mon").upper()],
            int(m.group("day")),
        )
        if d:
            return ParsedDate(d, span, has_hint=False, has_day=True)

    m = re.fullmatch(
        rf"(?P<mon>{_MONTH})(?P<day>\d{{1,2}})(?P<year>\d{{2,4}})",
        span,
        re.IGNORECASE,
    )
    if m:
        d = _from_parts(
            int(m.group("year")),
            _MONTH_NUM[m.group("mon").upper()],
            int(m.group("day")),
        )
        if d:
            return ParsedDate(d, span, has_hint=False, has_day=True)

    m = re.fullmatch(
        rf"(?P<mon>{_MONTH})[.\-/\s]*(?P<year>\d{{2,4}})",
        span,
        re.IGNORECASE,
    )
    if m:
        d = _from_parts(
            int(m.group("year")),
            _MONTH_NUM[m.group("mon").upper()],
            None,
        )
        if d:
            return ParsedDate(d, span, has_hint=False, has_day=False)

    return None


def _parse_iso_or_numeric(span: str, prefer_month_year: bool) -> Optional[ParsedDate]:
    """Parse ISO / slash / dash numeric dates."""
    m = re.fullmatch(
        r"(?P<year>\d{4})[./\-]?(?P<month>\d{2})[./\-]?(?P<day>\d{2})",
        span,
    )
    if m:
        d = _from_parts(int(m.group("year")), int(m.group("month")), int(m.group("day")))
        if d:
            return ParsedDate(d, span, has_hint=False, has_day=True)

    m = re.fullmatch(
        r"(?P<a>\d{1,2})[./\-](?P<b>\d{1,2})(?:[./\-](?P<c>\d{2,4}))?",
        span,
    )
    if not m:
        return None

    a, b, c = int(m.group("a")), int(m.group("b")), m.group("c")
    if c is None:
        # Two-part: after an EXP hint this is almost always MM/YY (EXP 12/25).
        # Otherwise treat as DD/MM with the current/future year via dateparser.
        if prefer_month_year and 1 <= a <= 12:
            d = _from_parts(b, a, None)
            if d:
                return ParsedDate(d, span, has_hint=False, has_day=False)
        return None

    year = _normalize_year(int(c))
    # Prefer DMY (packs here); fall back to MDY if day would be invalid.
    if 1 <= b <= 12 and 1 <= a <= 31:
        d = _from_parts(year, b, a)
        if d:
            return ParsedDate(d, span, has_hint=False, has_day=True)
    if 1 <= a <= 12 and 1 <= b <= 31:
        d = _from_parts(year, a, b)
        if d:
            return ParsedDate(d, span, has_hint=False, has_day=True)
    return None


def _parse_with_dateparser(span: str) -> Optional[ParsedDate]:
    dt = dateparser.parse(span, settings=_DATEPARSER_SETTINGS)
    if dt is None:
        return None
    # dateparser fills in today's day for "Dec 2025"; use month-end instead
    # when the source clearly has no day component.
    month_year_only = bool(
        re.fullmatch(rf"{_MONTH}[.\s]+\d{{2,4}}", span, re.IGNORECASE)
        or re.fullmatch(r"\d{1,2}[./\-]\d{2,4}", span)
    )
    if month_year_only:
        return ParsedDate(
            _last_day(dt.year, dt.month), span, has_hint=False, has_day=False
        )
    return ParsedDate(dt.date(), span, has_hint=False, has_day=True)


def _near_hint(text: str, start: int, end: int, window: int = 24) -> bool:
    left = max(0, start - window)
    return _HINT_RE.search(text[left:end]) is not None


def _near_mfg_hint(text: str, start: int, end: int, window: int = 24) -> bool:
    left = max(0, start - window)
    return _MFG_HINT_RE.search(text[left:end]) is not None


def _parse_span(span: str, prefer_month_year: bool) -> Optional[ParsedDate]:
    span = span.strip(" .:;-")
    if not span:
        return None
    for parser in (
        _parse_compact,
        lambda s: _parse_iso_or_numeric(s, prefer_month_year),
        _parse_with_dateparser,
    ):
        parsed = parser(span)
        if parsed is not None:
            return parsed
    return None


def _iter_spans(text: str) -> Iterable[tuple[str, int, int]]:
    seen = set()
    for pattern in _CANDIDATE_PATTERNS:
        for m in pattern.finditer(text):
            span = m.group("span")
            key = (m.start("span"), m.end("span"), span.upper())
            if key in seen:
                continue
            seen.add(key)
            yield span, m.start("span"), m.end("span")


def extract_dates(text: Union[str, Sequence[str]]) -> List[ParsedDate]:
    """Return every parseable expiry-like date in *text*, best first."""
    lines: List[str] = []
    if isinstance(text, str):
        lines = [l for l in text.splitlines() if l.strip()]
        if not lines:
            lines = [text]
    else:
        lines = [str(t) for t in text if t and str(t).strip()]

    found: List[ParsedDate] = []
    seen_dates = set()

    for line_idx, raw_line in enumerate(lines):
        cleaned = repair_ocr(raw_line)
        if not cleaned.strip():
            continue

        for span, start, end in _iter_spans(cleaned):
            hinted = _near_hint(cleaned, start, end)
            mfg_hinted = _near_mfg_hint(cleaned, start, end)
            parsed = _parse_span(span, prefer_month_year=hinted)
            if parsed is None:
                continue
            parsed = ParsedDate(
                date=parsed.date,
                raw=span,
                has_hint=hinted,
                has_day=parsed.has_day,
                has_mfg_hint=mfg_hinted,
                line_index=line_idx,
            )
            key = (parsed.date, parsed.raw.upper(), parsed.has_hint, line_idx)
            if key in seen_dates:
                continue
            seen_dates.add(key)
            found.append(parsed)

    # Fall back if line-by-line found nothing:
    if not found:
        full_text = " ".join(lines)
        cleaned = repair_ocr(full_text)
        for span, start, end in _iter_spans(cleaned):
            hinted = _near_hint(cleaned, start, end)
            mfg_hinted = _near_mfg_hint(cleaned, start, end)
            parsed = _parse_span(span, prefer_month_year=hinted)
            if parsed is None:
                continue
            parsed = ParsedDate(
                date=parsed.date,
                raw=span,
                has_hint=hinted,
                has_day=parsed.has_day,
                has_mfg_hint=mfg_hinted,
                line_index=0,
            )
            found.append(parsed)

    if not found:
        full_text = " ".join(lines)
        cleaned = repair_ocr(full_text)
        loose = re.sub(r"\b\d{8,}\b", " ", cleaned)
        dt = dateparser.parse(loose, settings=_DATEPARSER_SETTINGS)
        if dt is not None:
            found.append(
                ParsedDate(
                    date=dt.date(),
                    raw=loose.strip(),
                    has_hint=bool(_HINT_RE.search(cleaned)),
                    has_day=True,
                    has_mfg_hint=bool(_MFG_HINT_RE.search(cleaned)),
                    line_index=0,
                )
            )

    # Sort by score descending, then by date descending (preferring later expiry date when scores tie)
    found.sort(key=lambda p: (p.score, p.date), reverse=True)
    return found


def extract_date(text: Union[str, Sequence[str]]) -> Optional[date]:
    """Best expiry ``date`` in *text*, or ``None`` if nothing parses."""
    hits = extract_dates(text)
    return hits[0].date if hits else None


def parse_expiry(text: Union[str, Sequence[str]]) -> Optional[ParsedDate]:
    """Best ``ParsedDate`` (includes the matched raw span), or ``None``."""
    hits = extract_dates(text)
    return hits[0] if hits else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "text",
        nargs="*",
        help="OCR text to parse (or pass on stdin).",
    )
    args = parser.parse_args(argv)

    if args.text:
        blob = " ".join(args.text)
    else:
        blob = sys.stdin.read()

    hits = extract_dates(blob)
    if not hits:
        print("(no date found)")
        return 1
    for hit in hits:
        flags = []
        if hit.has_hint:
            flags.append("hint")
        if hit.has_day:
            flags.append("day")
        else:
            flags.append("month-end")
        flag_s = ",".join(flags)
        print(f"{hit.date.isoformat()}  [{flag_s}]  raw={hit.raw!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
