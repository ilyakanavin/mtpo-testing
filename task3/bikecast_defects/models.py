"""Два конкурирующих алгоритма градиентного бустинга с общим интерфейсом fit/predict.

LightGBM растит деревья по листьям (leaf-wise) на гистограммах признаков, CatBoost
строит симметричные деревья (oblivious trees) с упорядоченным бустингом. Параметры
взяты из прототипа ВКР и уменьшены под небольшие учебные наборы.
"""
from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from bikecast_defects.dataset import TARGETS
from bikecast_defects.errors import AlgorithmUnavailable
from bikecast_defects.features import FEATURES

ALGORITHMS = ("lightgbm", "catboost")
SEED = 42


def _lightgbm() -> Any:
    try:
        import lightgbm as lgb
    except ImportError:
        raise AlgorithmUnavailable("Библиотека lightgbm не установлена") from None
    return lgb.LGBMRegressor(objective="poisson", n_estimators=300, learning_rate=0.05,
                             num_leaves=31, min_child_samples=20, random_state=SEED, verbose=-1)


def _catboost() -> Any:
    try:
        from catboost import CatBoostRegressor
    except ImportError:
        raise AlgorithmUnavailable("Библиотека catboost не установлена") from None
    return CatBoostRegressor(loss_function="Poisson", iterations=300, learning_rate=0.05,
                             depth=6, random_seed=SEED, verbose=False, allow_writing_files=False)


_BUILDERS = {"lightgbm": _lightgbm, "catboost": _catboost}


def make_regressor(algorithm: str) -> Any:
    """Создаёт необученный регрессор; библиотека импортируется только при вызове.

    Любой отказ библиотеки при создании модели (например, LightGBM без scikit-learn)
    превращается в AlgorithmUnavailable, чтобы меню сообщило об ошибке и продолжило работу.
    """
    builder = _BUILDERS.get(algorithm)
    if builder is None:
        raise AlgorithmUnavailable(f"Неизвестный алгоритм: {algorithm}")
    try:
        return builder()
    except AlgorithmUnavailable:
        raise
    except Exception as e:
        raise AlgorithmUnavailable(f"Алгоритм {algorithm} недоступен: {e}") from None


class DemandForecaster:
    """Пара моделей (аренды и возвраты) одного алгоритма."""

    def __init__(self, algorithm: str, regressor_factory: Callable[[str], Any] = make_regressor):
        if algorithm not in ALGORITHMS:
            raise AlgorithmUnavailable(f"Неизвестный алгоритм: {algorithm}")
        self.algorithm = algorithm
        self._factory = regressor_factory
        self.models: dict[str, Any] = {}
        self.train_seconds = 0.0

    @staticmethod
    def _matrix(frame: pd.DataFrame) -> pd.DataFrame:
        # пропуски в лагах (начало ряда) заменяются маркером, одинаково для обоих алгоритмов
        return frame[FEATURES].astype("float64").fillna(-1.0)

    def fit(self, frame: pd.DataFrame) -> "DemandForecaster":
        if frame.empty:
            raise ValueError("Нет строк для обучения")
        started = time.perf_counter()
        X = self._matrix(frame)
        for target in TARGETS:
            model = self._factory(self.algorithm)
            model.fit(X, frame[f"y_{target}"].to_numpy(dtype="float64"))
            self.models[target] = model
        self.train_seconds = time.perf_counter() - started
        return self

    def predict(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        """Прогноз по обеим целям; спрос не может быть отрицательным."""
        if not self.models:
            raise RuntimeError("Модель не обучена")
        X = self._matrix(frame)
        return {target: np.clip(np.asarray(self.models[target].predict(X), dtype="float64"), 0.0, None)
                for target in TARGETS}
