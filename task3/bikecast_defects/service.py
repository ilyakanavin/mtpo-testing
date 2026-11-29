"""Сценарий расчёта: проверка на отложенных часах, прогноз, сравнение алгоритмов, итоговый отчёт."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from bikecast_defects.dataset import TARGETS, WEATHER, demand_frame
from bikecast_defects.features import build_frame
from bikecast_defects.metrics import discrepancy, improvement, mae, rmse
from bikecast_defects.models import DemandForecaster, make_regressor
from bikecast_defects.recommend import advise_all
from bikecast_defects.validation import parse_hour

# ДЕФЕКТ 4: пароль к базе данных записан прямо в коде
DB_PASSWORD = "bikecast2026"


def storage_url(host: str = "localhost") -> str:
    """Адрес базы данных, куда прототип складывал прогнозы."""
    return f"postgresql://bikecast:{DB_PASSWORD}@{host}/bikes"


AGREEMENT_TOLERANCE = 0.30   # допустимое относительное расхождение двух алгоритмов
_NAIVE = {"rentals": "r_same_hour_yday", "returns": "t_same_hour_yday"}


@dataclass
class ForecastResult:
    algorithm: str
    horizon: int
    forecast: pd.DataFrame                      # station_id, ts, rentals, returns
    metrics: dict = field(default_factory=dict)
    train_seconds: float = 0.0

    def by_station(self) -> dict[str, dict[str, list[float]]]:
        """Прогноз в виде {станция: {"rentals": [...], "returns": [...]}} по возрастанию времени."""
        out: dict[str, dict[str, list[float]]] = {}
        for sid, part in self.forecast.sort_values("ts").groupby("station_id"):
            out[str(sid)] = {t: [float(v) for v in part[t]] for t in TARGETS}
        return out

    def to_dict(self) -> dict:
        rows = [{"station_id": r.station_id, "ts": r.ts.isoformat(timespec="minutes"),
                 "rentals": round(float(r.rentals), 2), "returns": round(float(r.returns), 2)}
                for r in self.forecast.sort_values(["station_id", "ts"]).itertuples()]
        return {"metrics": self.metrics, "train_seconds": round(self.train_seconds, 3), "forecast": rows}


def _num(value: float, digits: int = 4) -> float | None:
    """Округляет число для отчёта; nan заменяет на None, чтобы результат оставался корректным JSON."""
    return None if value != value else round(float(value), digits)


def weather_forecast_frame(data: dict) -> pd.DataFrame | None:
    """Необязательный прогноз погоды из входного файла."""
    items = data.get("weather_forecast")
    if not items:
        return None
    df = pd.DataFrame(items)[["ts", *WEATHER]].copy()
    df["ts"] = [parse_hour(v) for v in df["ts"]]
    return df


def evaluate(demand: pd.DataFrame, algorithm: str, horizon: int,
             factory: Callable[[str], Any] = make_regressor) -> tuple[dict, float]:
    """Проверка на отложенных часах: последние horizon часов скрыты от обучения.

    Возвращает метрики по целям и время обучения. Базой для сравнения служит
    сезонный наивный прогноз 'тот же час вчера'.
    """
    horizons = range(1, horizon + 1)
    cutoff = demand["ts"].max() - pd.Timedelta(hours=horizon)
    train = build_frame(demand[demand["ts"] <= cutoff], horizons)
    test = build_frame(demand, horizons, origins=[cutoff])
    model = DemandForecaster(algorithm, factory).fit(train)
    pred = model.predict(test)
    metrics: dict = {}
    for target in TARGETS:
        y = test[f"y_{target}"].to_numpy()
        naive = test[_NAIVE[target]].to_numpy()
        m, nm = mae(y, pred[target]), mae(y, naive)
        metrics[target] = {"mae": _num(m), "rmse": _num(rmse(y, pred[target])),
                           "naive_mae": _num(nm), "improvement_pct": _num(improvement(nm, m), 2)}
    return metrics, model.train_seconds


def run_forecast(data: dict, algorithm: str,
                 factory: Callable[[str], Any] = make_regressor) -> ForecastResult:
    """Полный расчёт одним алгоритмом: оценка точности и прогноз на horizon часов вперёд."""
    horizon = int(data["horizon_hours"])
    demand = demand_frame(data)
    metrics, eval_seconds = evaluate(demand, algorithm, horizon, factory)

    horizons = range(1, horizon + 1)
    last = demand["ts"].max()
    model = DemandForecaster(algorithm, factory).fit(build_frame(demand, horizons))
    future = build_frame(demand, horizons, origins=[last], require_target=False,
                         future_weather=weather_forecast_frame(data))
    pred = model.predict(future)
    forecast = pd.DataFrame({"station_id": future["station_id"], "ts": future["target_ts"],
                             "rentals": pred["rentals"], "returns": pred["returns"]})
    return ForecastResult(algorithm, horizon, forecast, metrics, eval_seconds + model.train_seconds)


def compare(a: ForecastResult, b: ForecastResult) -> dict:
    """Сверка прогнозов двух алгоритмов по одним и тем же станциям и часам."""
    merged = a.forecast.merge(b.forecast, on=["station_id", "ts"], suffixes=("_a", "_b"))
    out: dict = {"algorithms": [a.algorithm, b.algorithm], "points": int(len(merged))}
    agree = len(merged) > 0
    for target in TARGETS:
        d = discrepancy(merged[f"{target}_a"], merged[f"{target}_b"])
        out[target] = {k: _num(v) for k, v in d.items()}
        agree = agree and d["relative"] <= AGREEMENT_TOLERANCE
    out["agree"] = bool(agree)
    return out


def build_report(data: dict, results: dict[str, ForecastResult]) -> dict:
    """Итоговый документ для вывода в файл: прогнозы, сравнение и рекомендации."""
    if not results:
        raise ValueError("Нет результатов расчёта")
    names = list(results)
    primary = results[names[0]]
    last_ts = max(parse_hour(o["ts"]) for o in data["observations"])
    report = {
        "city": data.get("city", ""),
        "last_observation": last_ts.isoformat(timespec="minutes"),
        "horizon_hours": primary.horizon,
        "algorithms": {name: res.to_dict() for name, res in results.items()},
        "comparison": compare(results[names[0]], results[names[1]]) if len(names) > 1 else None,
        "recommendation_basis": primary.algorithm,
        "recommendations": [a.to_dict() for a in advise_all(data["stations"], primary.by_station())],
    }
    return report
