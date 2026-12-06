from datetime import date

import pytest

from backend.services.experience_calc import compute_experience_years, to_month_idx

TODAY = date(2026, 12, 6)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2020-03", 2020 * 12 + 3),
        ("2020/3", 2020 * 12 + 3),
        ("03/2020", 2020 * 12 + 3),
        ("Mar 2020", 2020 * 12 + 3),
        ("March 2020", 2020 * 12 + 3),
        ("Sept. 2019", 2019 * 12 + 9),
        ("2020", 2020 * 12 + 1),
        ("2020-03-15", 2020 * 12 + 3),
        ("garbage", None),
        ("2020-13", None),
        (None, None),
    ],
)
def test_to_month_idx(raw, expected):
    assert to_month_idx(raw) == expected


def test_single_role_inclusive_months():
    # Jan..Dec inclusive = 12 months
    assert compute_experience_years([{"start_date": "2020-01", "end_date": "2020-12"}], today=TODAY) == 1.0


def test_overlapping_roles_are_not_double_counted():
    items = [
        {"start_date": "2018-01", "end_date": "2020-12"},  # 36 months
        {"start_date": "2019-06", "end_date": "2021-06"},  # overlaps; extends to 2021-06 -> +6
    ]
    assert compute_experience_years(items, today=TODAY) == 3.5


def test_gaps_are_excluded():
    items = [
        {"start_date": "2015-01", "end_date": "2015-12"},
        {"start_date": "2018-01", "end_date": "2018-06"},
    ]
    assert compute_experience_years(items, today=TODAY) == 1.5


def test_present_and_missing_end_date_count_to_today():
    a = compute_experience_years([{"start_date": "2025-12", "end_date": "PRESENT"}], today=TODAY)
    b = compute_experience_years([{"start_date": "2025-12", "end_date": None}], today=TODAY)
    assert a == b == round(13 / 12, 2)


def test_future_end_date_is_capped_at_today():
    assert compute_experience_years([{"start_date": "2026-01", "end_date": "2030-01"}], today=TODAY) == 1.0


def test_invalid_and_reversed_ranges_ignored():
    items = [
        {"start_date": None, "end_date": "2020-01"},
        {"start_date": "2021-05", "end_date": "2020-01"},
        {"start_date": "n/a", "end_date": "2020-01"},
    ]
    assert compute_experience_years(items, today=TODAY) == 0.0


def test_exclude_internships():
    items = [
        {"role": "Software Engineering Intern", "start_date": "2019-01", "end_date": "2019-12"},
        {"role": "Data Analyst", "employment_type": "part_time", "start_date": "2020-01", "end_date": "2020-12"},
        {"role": "Software Engineer", "start_date": "2021-01", "end_date": "2021-12"},
    ]
    assert compute_experience_years(items, today=TODAY) == 3.0
    assert compute_experience_years(items, exclude_internships=True, today=TODAY) == 1.0


def test_empty():
    assert compute_experience_years([], today=TODAY) == 0.0
