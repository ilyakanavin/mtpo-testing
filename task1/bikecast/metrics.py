"""Метрики качества прогноза и расхождение двух алгоритмов (из модуля evaluate прототипа ВКР)."""
from __future__ import annotations

import numpy as np


def _clean(y, p) -> tuple[np.ndarray, np.ndarray]:
    """Приводит входы к массивам и отбрасывает пары с пропусками."""
    y = np.asarray(y, dtype="float64")
    p = np.asarray(p, dtype="float64")
    if y.shape != p.shape:
        raise ValueError("Массивы должны быть одной длины")
    mask = ~(np.isnan(y) | np.isnan(p))
    return y[mask], p[mask]


def mae(y, p) -> float:
    """Средняя абсолютная ошибка; nan, если сравнивать нечего."""
    y, p = _clean(y, p)
    return float(np.mean(np.abs(y - p))) if y.size else float("nan")


def rmse(y, p) -> float:
    """Корень из средней квадратичной ошибки; nan, если сравнивать нечего."""
    y, p = _clean(y, p)
    return float(np.sqrt(np.mean((y - p) ** 2))) if y.size else float("nan")


def improvement(base: float, new: float) -> float:
    """Относительное снижение ошибки, %: положительное значение - новая ошибка меньше."""
    if base is None or np.isnan(base) or base == 0:
        return float("nan")
    return float((base - new) / base * 100.0)


def discrepancy(a, b) -> dict:
    """Расхождение прогнозов двух алгоритмов: среднее, максимальное и относительное."""
    a, b = _clean(a, b)
    if not a.size:
        return {"mean_abs": float("nan"), "max_abs": float("nan"), "relative": float("nan")}
    diff = np.abs(a - b)
    mean_abs = float(diff.mean())
    level = float(np.mean((a + b) / 2.0))
    if mean_abs == 0:
        relative = 0.0                      # прогнозы совпали, в том числе при нулевом спросе
    elif level > 0:
        relative = mean_abs / level
    else:
        relative = float("nan")
    return {"mean_abs": mean_abs, "max_abs": float(diff.max()), "relative": relative}
