"""Тесты написаны до кода (цикл TDD): разбор целого числа, введённого с клавиатуры.

Спецификация: parse_int(raw) возвращает int, если строка - десятичная запись целого
(допустимы пробелы по краям и один знак '-' или '+'), иначе None. Исключений не бросает.
"""
from __future__ import annotations

import pytest

from bikecast.validation import parse_int


@pytest.mark.parametrize("raw, expected", [
    ("0", 0), ("7", 7), ("24", 24), ("-3", -3), ("+5", 5), ("  12  ", 12), ("007", 7),
])
def test_parse_int_accepts_integers(raw, expected):
    result = parse_int(raw)
    assert result == expected
    assert type(result) is int


@pytest.mark.parametrize("raw", [
    "", "   ", "abc", "1.5", "1,5", "1e3", "--5", "-", "+", "5-", "1 2", "²", "٣", "0x10", "1_000",
])
def test_parse_int_rejects_everything_else(raw):
    assert parse_int(raw) is None


@pytest.mark.parametrize("raw", [None, 5, 2.0, ["1"]])
def test_parse_int_rejects_non_strings(raw):
    assert parse_int(raw) is None
