"""Deterministic experience calculator.

Never trust an LLM to sum years of experience: the LLM only extracts date ranges,
and this module merges overlapping intervals and sums the months.
"""

import re
from datetime import date

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_PRESENT = {"present", "current", "now", "till date", "to date", "ongoing", "today"}
_EXCLUDED_TYPES = {"internship", "intern", "part_time", "part-time", "parttime"}


def to_month_idx(value) -> int | None:
    """Parse 'YYYY-MM', 'YYYY/MM', 'MM/YYYY', 'Mon YYYY', 'Month YYYY' or 'YYYY' to year*12+month."""
    if value is None:
        return None
    s = str(value).strip().lower()
    if not s:
        return None

    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})(?:[-/.]\d{1,2})?", s)
    if m:
        year, month = int(m.group(1)), int(m.group(2))
    else:
        m = re.fullmatch(r"(\d{1,2})[-/.](\d{4})", s)
        if m:
            month, year = int(m.group(1)), int(m.group(2))
        else:
            m = re.fullmatch(r"([a-z]+)\.?,?\s*'?(\d{4})", s)
            if m and m.group(1)[:3] in _MONTHS:  # 'jan 2020', 'september 2019', 'sept. 2018'
                month, year = _MONTHS[m.group(1)[:3]], int(m.group(2))
            else:
                m = re.fullmatch(r"(\d{4})", s)
                if not m:
                    return None
                year, month = int(m.group(1)), 1

    if not (1 <= month <= 12) or not (1950 <= year <= 2100):
        return None
    return year * 12 + month


def _is_present(value) -> bool:
    return value is None or str(value).strip().lower() in _PRESENT or str(value).strip() == ""


def compute_experience_years(
    items: list[dict],
    exclude_internships: bool = False,
    today: date | None = None,
) -> float:
    """Sum non-overlapping months across work-experience items (inclusive month ranges)."""
    today = today or date.today()
    current_idx = today.year * 12 + today.month
    intervals: list[tuple[int, int]] = []

    for item in items:
        if exclude_internships:
            etype = str(item.get("employment_type") or "").strip().lower()
            role = str(item.get("role") or "").lower()
            if etype in _EXCLUDED_TYPES or re.search(r"\bintern(ship)?\b", role):
                continue

        start = to_month_idx(item.get("start_date"))
        end_raw = item.get("end_date")
        end = current_idx if _is_present(end_raw) else to_month_idx(end_raw)
        if start is None or end is None:
            continue
        end = min(end, current_idx)  # future end dates count up to today only
        if end >= start:
            intervals.append((start, end))

    if not intervals:
        return 0.0

    intervals.sort()
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    total_months = sum((e - s + 1) for s, e in merged)
    return round(total_months / 12.0, 2)
