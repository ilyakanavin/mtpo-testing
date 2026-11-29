"""Метрики качества и расхождение прогнозов."""
from __future__ import annotations

import math

import numpy as np
import pytest
from hamcrest import assert_that, close_to, has_entries

from bikecast.metrics import discrepancy, improvement, mae, rmse


def test_mae_and_rmse_on_known_values():
    y, p = [1.0, 2.0, 3.0, 4.0], [1.0, 4.0, 3.0, 0.0]
    assert mae(y, p) == pytest.approx(1.5)                 # (0 + 2 + 0 + 4) / 4
    assert rmse(y, p) == pytest.approx(math.sqrt(5.0))     # sqrt((0 + 4 + 0 + 16) / 4)


def test_metrics_skip_missing_pairs():
    """Пары с пропуском в любом из рядов не участвуют в расчёте."""
    y = [1.0, np.nan, 3.0, 5.0]
    p = [2.0, 2.0, np.nan, 5.0]
    assert mae(y, p) == pytest.approx(0.5)
    assert rmse(y, p) == pytest.approx(math.sqrt(0.5))


def test_metrics_are_nan_when_nothing_to_compare():
    assert math.isnan(mae([np.nan], [1.0]))
    assert math.isnan(rmse([], []))


def test_metrics_reject_different_lengths():
    with pytest.raises(ValueError, match="одной длины"):
        mae([1, 2, 3], [1, 2])


@pytest.mark.parametrize("base, new, expected", [
    (2.0, 1.5, 25.0),        # ошибка снизилась на четверть
    (2.0, 2.0, 0.0),         # без изменений
    (2.0, 3.0, -50.0),       # ошибка выросла
])
def test_improvement(base, new, expected):
    assert_that(improvement(base, new), close_to(expected, 1e-9))


@pytest.mark.parametrize("base", [0.0, float("nan"), None])
def test_improvement_undefined_base(base):
    """При нулевой или неизвестной базовой ошибке улучшение не определено."""
    assert math.isnan(improvement(base, 1.0))


def test_discrepancy_between_two_forecasts():
    d = discrepancy([2.0, 4.0, 6.0], [3.0, 4.0, 2.0])
    # |разности| = 1, 0, 4; средний уровень = (2.5 + 4 + 4) / 3 = 3.5
    assert_that(d, has_entries(mean_abs=close_to(5 / 3, 1e-9), max_abs=close_to(4.0, 1e-9),
                               relative=close_to((5 / 3) / 3.5, 1e-9)))


def test_discrepancy_of_identical_forecasts_is_zero():
    d = discrepancy([1.0, 2.0], [1.0, 2.0])
    assert d == {"mean_abs": 0.0, "max_abs": 0.0, "relative": 0.0}


def test_discrepancy_edge_cases():
    """Пустые ряды и нулевой уровень спроса: относительное расхождение не определено."""
    empty = discrepancy([], [])
    assert all(math.isnan(v) for v in empty.values())
    zero = discrepancy([0.0, 0.0], [0.0, 0.0])
    assert zero == {"mean_abs": 0.0, "max_abs": 0.0, "relative": 0.0}     # нулевой спрос: прогнозы совпали
