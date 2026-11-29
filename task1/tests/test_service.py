"""Сценарий расчёта целиком на fake-регрессоре: быстро и без библиотек бустинга."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from hamcrest import (assert_that, all_of, greater_than, has_entries, has_key, has_length, instance_of,
                      less_than_or_equal_to)

from bikecast.dataset import demand_frame
from bikecast.service import (AGREEMENT_TOLERANCE, ForecastResult, build_report, compare, evaluate,
                              run_forecast, weather_forecast_frame)
from conftest import fake_factory


def make_result(algorithm: str, rentals, returns) -> ForecastResult:
    ts = pd.date_range("2026-06-07", periods=len(rentals), freq="h")
    forecast = pd.DataFrame({"station_id": "S001", "ts": ts, "rentals": rentals, "returns": returns})
    return ForecastResult(algorithm, len(rentals), forecast)


def test_evaluate_hides_last_hours_and_compares_with_naive(dataset):
    metrics, seconds = evaluate(demand_frame(dataset), "lightgbm", horizon=6, factory=fake_factory)
    assert seconds >= 0
    for target in ("rentals", "returns"):
        assert_that(metrics[target], has_entries(mae=instance_of(float), rmse=instance_of(float),
                                                 naive_mae=instance_of(float), improvement_pct=instance_of(float)))
        assert metrics[target]["rmse"] >= metrics[target]["mae"] > 0


def test_run_forecast_shape_and_values(dataset):
    result = run_forecast(dataset, "lightgbm", fake_factory)
    assert result.algorithm == "lightgbm" and result.horizon == 6
    assert_that(result.forecast, has_length(2 * 6))                 # 2 станции на 6 часов вперёд
    assert result.forecast["ts"].min() == pd.Timestamp("2026-06-07T00:00")   # час после последнего наблюдения
    assert (result.forecast[["rentals", "returns"]] >= 0).all().all()
    by_station = result.by_station()
    assert set(by_station) == {"S001", "S002"}
    assert_that(by_station["S001"]["rentals"], has_length(6))


def test_run_forecast_respects_horizon(dataset):
    dataset["horizon_hours"] = 2
    result = run_forecast(dataset, "catboost", fake_factory)
    assert result.horizon == 2 and len(result.forecast) == 4


def test_result_to_dict_is_json_serializable(dataset):
    payload = run_forecast(dataset, "lightgbm", fake_factory).to_dict()
    text = json.dumps(payload, ensure_ascii=False)
    assert_that(payload, all_of(has_key("metrics"), has_key("train_seconds"), has_key("forecast")))
    first = payload["forecast"][0]
    assert first["station_id"] == "S001" and first["ts"] == "2026-06-07T00:00"
    assert "nan" not in text.lower()


def test_weather_forecast_frame(dataset):
    assert weather_forecast_frame(dataset) is None
    dataset["weather_forecast"] = [{"ts": "2026-06-07T00:00", "temperature": 4.0, "precipitation": 9.0}]
    frame = weather_forecast_frame(dataset)
    assert frame.loc[0, "ts"] == pd.Timestamp("2026-06-07T00:00")
    assert list(frame.columns) == ["ts", "temperature", "precipitation"]


def test_compare_identical_results_agree():
    a = make_result("lightgbm", [2.0, 4.0], [1.0, 1.0])
    b = make_result("catboost", [2.0, 4.0], [1.0, 1.0])
    c = compare(a, b)
    assert c["agree"] is True and c["points"] == 2
    assert c["algorithms"] == ["lightgbm", "catboost"]
    assert c["rentals"] == {"mean_abs": 0.0, "max_abs": 0.0, "relative": 0.0}


def test_compare_detects_disagreement():
    a = make_result("lightgbm", [2.0, 4.0], [1.0, 1.0])
    b = make_result("catboost", [6.0, 12.0], [1.0, 1.0])
    c = compare(a, b)
    assert c["agree"] is False
    assert_that(c["rentals"]["relative"], greater_than(AGREEMENT_TOLERANCE))
    assert_that(c["returns"]["relative"], less_than_or_equal_to(AGREEMENT_TOLERANCE))


def test_compare_at_tolerance_boundary():
    """Расхождение ровно на границе допуска ещё считается согласием."""
    # уровень 10, разность 3 -> относительное расхождение ровно 0.30
    a = make_result("lightgbm", [11.5], [11.5])
    b = make_result("catboost", [8.5], [8.5])
    assert compare(a, b)["agree"] is True
    b = make_result("catboost", [8.4], [8.5])
    assert compare(a, b)["agree"] is False


def test_compare_without_common_points_does_not_agree():
    a = make_result("lightgbm", [2.0], [1.0])
    b = make_result("catboost", [2.0], [1.0])
    b.forecast["station_id"] = "S999"
    c = compare(a, b)
    assert c["points"] == 0 and c["agree"] is False
    assert c["rentals"] == {"mean_abs": None, "max_abs": None, "relative": None}   # не nan: nan недопустим в JSON
    json.dumps(c, allow_nan=False)


def test_build_report_with_two_algorithms(dataset):
    results = {name: run_forecast(dataset, name, fake_factory) for name in ("lightgbm", "catboost")}
    report = build_report(dataset, results)
    assert report["last_observation"] == "2026-06-06T23:00"
    assert report["horizon_hours"] == 6
    assert report["recommendation_basis"] == "lightgbm"
    assert set(report["algorithms"]) == {"lightgbm", "catboost"}
    assert report["comparison"]["agree"] is True                    # один и тот же fake даёт одинаковый прогноз
    assert_that(report["recommendations"], has_length(2))
    assert_that(report["recommendations"][0], has_key("message"))
    json.dumps(report, ensure_ascii=False)                          # отчёт целиком пригоден для записи в JSON


def test_build_report_with_single_algorithm(dataset):
    report = build_report(dataset, {"catboost": run_forecast(dataset, "catboost", fake_factory)})
    assert report["comparison"] is None
    assert report["recommendation_basis"] == "catboost"
    assert report["city"] == "Демонстрационный город"


def test_build_report_requires_results(dataset):
    with pytest.raises(ValueError, match="Нет результатов"):
        build_report(dataset, {})
