"""Признаки для прямого многошагового прогноза (упрощённый вариант модуля features прототипа ВКР).

Строка таблицы = (станция, момент отсчёта t0, горизонт h). Цель - спрос в час t0 + h.
Группы признаков: календарь целевого часа, история ряда на момент t0, погода целевого часа.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bikecast_defects.dataset import TARGETS, WEATHER

CALENDAR = ["hour", "dow", "is_weekend", "horizon"]
_PREFIX = {"rentals": "r", "returns": "t"}
_HISTORY_TEMPLATES = ["{p}_last1", "{p}_last2", "{p}_last3", "{p}_mean6", "{p}_mean24", "{p}_same_hour_yday"]
HISTORY = [t.format(p=p) for p in _PREFIX.values() for t in _HISTORY_TEMPLATES]
FEATURES = CALENDAR + HISTORY + WEATHER


def history_block(d: pd.DataFrame, col: str, prefix: str) -> pd.DataFrame:
    """Последние значения и скользящие средние ряда на момент t0 (d отсортирован по станции и времени)."""
    y = d[col].astype("float64")
    g = y.groupby(d["station_id"], sort=False)

    def roll(win: int) -> pd.Series:
        return g.rolling(win, min_periods=1).mean().reset_index(level=0, drop=True).sort_index()

    out = pd.DataFrame(index=d.index)
    out[f"{prefix}_last1"] = y
    out[f"{prefix}_last2"] = g.shift(1)
    out[f"{prefix}_last3"] = g.shift(2)
    out[f"{prefix}_mean6"] = roll(6)
    out[f"{prefix}_mean24"] = roll(24)
    return out


def _lookup(series: pd.Series, station: pd.Series, ts: pd.Series) -> np.ndarray:
    """Значения ряда по парам (станция, час); для отсутствующих пар - nan."""
    idx = pd.MultiIndex.from_arrays([station.values, ts.values])
    return series.reindex(idx).values


def build_frame(demand: pd.DataFrame, horizons, origins=None, require_target: bool = True,
                future_weather: pd.DataFrame | None = None) -> pd.DataFrame:
    """Строит обучающую или прогнозную таблицу.

    demand         - полная сетка: station_id, ts, rentals, returns, temperature, precipitation
    horizons       - горизонты в часах
    origins        - моменты отсчёта; None = все часы
    require_target - оставить только строки с известной целью (обучение и проверка)
    future_weather - прогноз погоды на будущие часы (ts, temperature, precipitation)
    """
    horizons = sorted(int(h) for h in horizons)
    if not horizons or horizons[0] < 1:
        raise ValueError("Горизонты должны быть положительными")
    d = demand.sort_values(["station_id", "ts"]).reset_index(drop=True)

    parts = [history_block(d, col, _PREFIX[col]) for col in TARGETS]
    base = pd.concat([d[["station_id", "ts"]], *parts], axis=1).rename(columns={"ts": "origin_ts"})
    if origins is not None:
        base = base[base["origin_ts"].isin(pd.to_datetime(list(origins)))]

    series = {col: d.set_index(["station_id", "ts"])[col].astype("float64") for col in TARGETS}
    frames = []
    for h in horizons:
        f = base.copy()
        f["horizon"] = h
        f["target_ts"] = f["origin_ts"] + pd.Timedelta(hours=h)
        for col in TARGETS:
            p = _PREFIX[col]
            f[f"{p}_same_hour_yday"] = _lookup(series[col], f["station_id"], f["target_ts"] - pd.Timedelta(hours=24))
            f[f"y_{col}"] = _lookup(series[col], f["station_id"], f["target_ts"])
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)

    tts = out["target_ts"]
    out["hour"] = tts.dt.hour
    out["dow"] = tts.dt.dayofweek
    out["is_weekend"] = (out["dow"] >= 5).astype(int)

    weather = d[["ts", *WEATHER]].drop_duplicates("ts")
    if future_weather is not None and len(future_weather):
        weather = pd.concat([weather, future_weather[["ts", *WEATHER]]]).drop_duplicates("ts", keep="first")
    weather = weather.set_index("ts")
    # для часов без погоды берём тот же час предыдущих суток (инерционный прогноз)
    for c in WEATHER:
        values = weather[c].reindex(tts).values
        yday = weather[c].reindex(tts - pd.Timedelta(hours=24)).values
        out[c] = np.where(np.isnan(values), yday, values)

    if require_target:
        out = out[out[[f"y_{c}" for c in TARGETS]].notna().all(axis=1)]
    return out.reset_index(drop=True)
