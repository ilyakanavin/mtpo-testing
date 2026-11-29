"""Общие фикстуры и тестовые дублёры."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from generate_dataset import generate  # noqa: E402


class FakeRegressor:
    """Fake: упрощённая, но работающая замена бустинга.

    'Обучение' запоминает средний уровень цели, прогноз - среднее между этим
    уровнем и признаком 'тот же час вчера'. Работает мгновенно и детерминированно,
    поэтому сценарий расчёта тестируется без LightGBM и CatBoost.
    """

    def __init__(self, column: str = "r_same_hour_yday"):
        self.column = column
        self.level = 0.0
        self.fit_calls = 0

    def fit(self, X, y):
        self.level = float(np.mean(y))
        self.fit_calls += 1
        return self

    def predict(self, X):
        yday = X[self.column].to_numpy(dtype="float64")
        yday = np.where(yday < 0, self.level, yday)      # -1 - маркер пропуска
        return (yday + self.level) / 2.0


def fake_factory(algorithm: str) -> FakeRegressor:
    return FakeRegressor()


@pytest.fixture(scope="session")
def _dataset_template() -> dict:
    return generate(stations=2, days=6, seed=7, horizon=6)


@pytest.fixture
def dataset(_dataset_template) -> dict:
    """Корректный набор: 2 станции, 6 суток, горизонт 6 часов (копия на каждый тест)."""
    return copy.deepcopy(_dataset_template)


@pytest.fixture
def station() -> dict:
    return {"station_id": "S001", "name": "Центральная", "capacity": 30, "bikes_available": 12}


@pytest.fixture
def observation() -> dict:
    return {"station_id": "S001", "ts": "2026-06-01T08:00", "rentals": 5, "returns": 3,
            "temperature": 17.5, "precipitation": 0.0}
