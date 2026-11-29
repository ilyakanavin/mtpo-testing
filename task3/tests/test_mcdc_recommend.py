"""Техника 4 (по структуре): MC/DC - модифицированное покрытие условий и решений.

Для каждого составного решения подобраны пары тестов, в которых меняется одно
атомарное условие и вместе с ним меняется исход решения. Обозначения условий
(A, B, C) и номера строк таблиц истинности приведены в отчёте.
"""
from __future__ import annotations

import pytest

from bikecast.recommend import advise_station, classify_priority
from bikecast.validation import is_int, is_number

CAP = 40


# Решение D1 (classify_priority): has_event and (soon or large)
#   A = has_event, B = hours_to_event <= 3, C = amount >= 0.5 * capacity
@pytest.mark.parametrize("case, has_event, hours, amount, expected", [
    ("M1: A=T B=T C=F -> T", True, 2, 1, "urgent"),
    ("M2: A=F B=T C=F -> F (пара с M1, меняется A)", False, 2, 1, None),
    ("M3: A=T B=F C=F -> F (пара с M1, меняется B)", True, 9, 1, "planned"),
    ("M4: A=T B=F C=T -> T (пара с M3, меняется C)", True, 9, 25, "urgent"),
])
def test_mcdc_priority_decision(case, has_event, hours, amount, expected):
    assert classify_priority(has_event, hours, amount, CAP) == expected, case


# Условие soon само составное: hours_to_event is not None and hours_to_event <= 3
#   A = hours is not None, B = hours <= 3
@pytest.mark.parametrize("case, hours, expected", [
    ("M5: A=T B=T -> T", 3, "urgent"),
    ("M6: A=F     -> F (второе условие не вычисляется)", None, "planned"),
    ("M7: A=T B=F -> F", 4, "planned"),
])
def test_mcdc_soon_condition(case, hours, expected):
    assert classify_priority(True, hours, 1, CAP) == expected, case


# Решение D2 (advise_station): first_short is not None and (first_over is None or first_short <= first_over)
#   A = есть час дефицита, B = переполнения нет, C = дефицит наступает не позже переполнения
@pytest.mark.parametrize("case, bikes, rentals, returns, action, hour", [
    ("M8:  A=T B=T     -> T", 2, [5, 0], [0, 0], "deliver", 1),
    ("M9:  A=F B=T     -> F (пара с M8, меняется A)", 10, [1, 1], [1, 1], "ok", None),
    ("M10: A=T B=F C=T -> T (дефицит раньше переполнения)", 2, [5, 0], [0, 30], "deliver", 1),
    ("M11: A=T B=F C=F -> F (пара с M10, меняется C; с M8 — B)", 18, [0, 30], [5, 0], "remove", 1),
])
def test_mcdc_shortage_decision(case, bikes, rentals, returns, action, hour):
    advice = advise_station("S1", capacity=20, bikes_available=bikes, rentals=rentals, returns=returns)
    assert (advice.action, advice.hours_to_event) == (action, hour), case


# Решение D3 (advise_station): low < 0.2 * capacity or high > 0.8 * capacity
#   A = запас падает в нижнюю зону, B = запас поднимается в верхнюю зону
@pytest.mark.parametrize("case, bikes, rentals, returns, action", [
    ("M12: A=T B=F -> T", 5, [0], [0], "watch"),
    ("M13: A=F B=F -> F (пара с M12, меняется A; с M14 — B)", 15, [0], [0], "ok"),
    ("M14: A=F B=T -> T", 26, [0], [0], "watch"),
])
def test_mcdc_watch_decision(case, bikes, rentals, returns, action):
    assert advise_station("S1", 30, bikes, rentals, returns).action == action, case


# Решение D4 (is_int): isinstance(value, int) and not isinstance(value, bool)
@pytest.mark.parametrize("case, value, expected", [
    ("M15: A=T B=T -> T", 7, True),
    ("M16: A=F     -> F", 7.0, False),
    ("M17: A=T B=F -> F (bool — подкласс int)", True, False),
])
def test_mcdc_is_int(case, value, expected):
    assert is_int(value) is expected, case


# Решение D5 (is_number): isinstance(value, bool) or not isinstance(value, (int, float))
@pytest.mark.parametrize("case, value, expected", [
    ("M18: A=T     -> отказ", False, False),
    ("M19: A=F B=T -> отказ", "3.5", False),
    ("M20: A=F B=F -> число", 3.5, True),
    ("M21: целое тоже число", 3, True),
    ("M22: бесконечность не число", float("-inf"), False),
])
def test_mcdc_is_number(case, value, expected):
    assert is_number(value) is expected, case
