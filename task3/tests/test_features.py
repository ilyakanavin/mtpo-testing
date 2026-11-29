"""Построение признаков: история, календарь, погода, цель."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hamcrest import assert_that, has_items

from bikecast.dataset import demand_frame
from bikecast.features import FEATURES, build_frame, history_block


def tiny_demand(hours: int = 30) -> pd.DataFrame:
    """Одна станция, аренды равны номеру часа: 0, 1, 2, ... - значения легко проверить вручную."""
    ts = pd.date_range("2026-06-01", periods=hours, freq="h")
    return pd.DataFrame({"station_id": "A", "ts": ts, "rentals": np.arange(hours, dtype="float64"),
                         "returns": np.zeros(hours), "temperature": 10.0 + np.arange(hours) * 0.5,
                         "precipitation": 0.0})


def test_history_block_values():
    block = history_block(tiny_demand(), "rentals", "r")
    row = block.iloc[10]                       # момент отсчёта - 10-й час, ряд равен номеру часа
    assert row["r_last1"] == 10
    assert row["r_last2"] == 9
    assert row["r_last3"] == 8
    assert row["r_mean6"] == pytest.approx(7.5)      # среднее 5..10
    assert row["r_mean24"] == pytest.approx(5.0)     # среднее 0..10 (история короче окна)
    assert np.isnan(block.iloc[0]["r_last2"])        # в начале ряда лагов нет


def test_history_block_does_not_mix_stations():
    a, b = tiny_demand(5), tiny_demand(5)
    b["station_id"], b["rentals"] = "B", 100.0
    block = history_block(pd.concat([a, b], ignore_index=True), "rentals", "r")
    assert np.isnan(block.iloc[5]["r_last2"])        # первая строка станции B не видит станцию A
    assert block.iloc[5]["r_mean6"] == 100.0


def test_build_frame_target_and_calendar():
    frame = build_frame(tiny_demand(), horizons=[1, 3], origins=[pd.Timestamp("2026-06-02T02:00")])
    assert_that(list(frame.columns), has_items(*FEATURES, "y_rentals", "y_returns", "target_ts"))
    assert list(frame["horizon"]) == [1, 3]
    h3 = frame[frame["horizon"] == 3].iloc[0]
    assert h3["target_ts"] == pd.Timestamp("2026-06-02T05:00")
    assert h3["y_rentals"] == 29                      # 26-й час + 3
    assert h3["r_same_hour_yday"] == 5                # тот же час сутками раньше
    assert (h3["hour"], h3["dow"], h3["is_weekend"]) == (5, 1, 0)   # 2 июня 2026 - вторник
    assert h3["temperature"] == pytest.approx(10.0 + 29 * 0.5)      # погода целевого часа


def test_build_frame_weekend_flag():
    demand = tiny_demand(24 * 7)
    frame = build_frame(demand, horizons=[1], origins=[pd.Timestamp("2026-06-06T11:00")])   # суббота
    assert frame.iloc[0]["is_weekend"] == 1 and frame.iloc[0]["dow"] == 5


def test_build_frame_drops_rows_without_target():
    demand = tiny_demand(30)
    train = build_frame(demand, horizons=[1, 2])
    assert len(train) == 29 + 28                      # для последних часов цель неизвестна
    assert train[["y_rentals", "y_returns"]].notna().all().all()


def test_build_frame_for_future_uses_weather_forecast_or_yesterday():
    demand = tiny_demand(30)
    last = demand["ts"].max()
    future = build_frame(demand, horizons=[1, 2], origins=[last], require_target=False)
    assert len(future) == 2 and future["y_rentals"].isna().all()
    # прогноза погоды нет: берётся тот же час предыдущих суток
    assert future.iloc[0]["temperature"] == pytest.approx(10.0 + 6 * 0.5)

    fw = pd.DataFrame({"ts": [last + pd.Timedelta(hours=1)], "temperature": [-3.0], "precipitation": [2.5]})
    future = build_frame(demand, horizons=[1, 2], origins=[last], require_target=False, future_weather=fw)
    assert future.iloc[0]["temperature"] == -3.0 and future.iloc[0]["precipitation"] == 2.5
    assert future.iloc[1]["temperature"] == pytest.approx(10.0 + 7 * 0.5)    # на второй час прогноза нет


@pytest.mark.parametrize("horizons", [[], [0, 1], [-2]])
def test_build_frame_rejects_bad_horizons(horizons):
    with pytest.raises(ValueError, match="положительными"):
        build_frame(tiny_demand(), horizons)


def test_build_frame_on_generated_dataset(dataset):
    frame = build_frame(demand_frame(dataset), horizons=range(1, 7))
    assert frame[FEATURES].shape[1] == len(FEATURES) == 18
    assert set(frame["horizon"]) == {1, 2, 3, 4, 5, 6}
