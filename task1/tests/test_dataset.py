"""Чтение и запись JSON, построение таблиц."""
from __future__ import annotations

import json
import os
import sys
from unittest.mock import mock_open, patch

import pandas as pd
import pytest
from hamcrest import assert_that, contains_string, has_length, instance_of, only_contains

from bikecast.dataset import demand_frame, load_dataset, load_json, save_json, stations_frame
from bikecast.errors import BikecastError, DataFileError, ValidationError


def test_json_roundtrip_keeps_cyrillic(tmp_path):
    payload = {"city": "Санкт-Петербург", "values": [1, 2.5, None]}
    path = save_json(tmp_path / "nested" / "out.json", payload)
    assert path.exists()                                    # каталог создан автоматически
    assert "Санкт-Петербург" in path.read_text(encoding="utf-8")   # кириллица не экранирована
    assert load_json(path) == payload


def test_load_missing_file(tmp_path):
    with pytest.raises(DataFileError) as info:
        load_json(tmp_path / "нет_такого.json")
    assert_that(str(info.value), contains_string("Файл не найден"))


def test_load_broken_json(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"stations": [1, 2,\n', encoding="utf-8")
    with pytest.raises(DataFileError, match="не является корректным JSON"):
        load_json(path)


def test_load_io_error_is_reported():
    """Стаб: open подменён и бросает OSError - диск недоступен."""
    with patch("builtins.open", side_effect=PermissionError("доступ запрещён")):
        with pytest.raises(DataFileError, match="Не удалось прочитать"):
            load_json("any.json")


def test_load_reads_from_stubbed_file():
    """Стаб: содержимое файла подставлено через mock_open, диск не используется."""
    with patch("builtins.open", mock_open(read_data='{"horizon_hours": 3}')) as opened:
        assert load_json("virtual.json") == {"horizon_hours": 3}
    opened.assert_called_once()
    assert opened.call_args.kwargs["encoding"] == "utf-8"


@pytest.mark.skipif(sys.platform == "win32", reason="права доступа POSIX недоступны в Windows")
def test_save_to_readonly_directory(tmp_path):
    """Предположение (assumption): тест имеет смысл только для обычного пользователя POSIX."""
    if os.geteuid() == 0:
        pytest.skip("суперпользователь игнорирует права доступа к каталогу")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        with pytest.raises(DataFileError, match="Не удалось записать"):
            save_json(locked / "out.json", {"a": 1})
    finally:
        locked.chmod(0o700)


def test_load_dataset_validates(tmp_path, dataset):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(dataset), encoding="utf-8")
    assert load_dataset(good)["horizon_hours"] == 6

    dataset["horizon_hours"] = 0
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(dataset), encoding="utf-8")
    with pytest.raises(ValidationError) as info:
        load_dataset(bad)
    assert isinstance(info.value, BikecastError)            # общий предок для обработки в меню


def test_stations_frame(dataset):
    frame = stations_frame(dataset)
    assert list(frame.columns) == ["station_id", "name", "capacity", "bikes_available"]
    assert_that(frame, has_length(2))
    del dataset["stations"][0]["name"]
    assert stations_frame(dataset).loc[0, "name"] == dataset["stations"][0]["station_id"]


def test_demand_frame_is_full_hourly_grid(dataset):
    frame = demand_frame(dataset)
    assert_that(frame, instance_of(pd.DataFrame))
    assert len(frame) == 2 * 6 * 24
    assert frame["ts"].is_monotonic_increasing is False     # упорядочено по станции, затем по времени
    assert frame.groupby("station_id")["ts"].apply(lambda s: s.is_monotonic_increasing).all()
    assert not frame.isna().any().any()


def test_demand_frame_fills_gaps(dataset):
    """Пропущенный час: спрос считается нулевым, погода берётся из соседних значений."""
    sid = dataset["stations"][0]["station_id"]
    removed = [o for o in dataset["observations"] if o["ts"] == "2026-06-03T10:00"]
    assert len(removed) == 2
    dataset["observations"] = [o for o in dataset["observations"] if o["ts"] != "2026-06-03T10:00"]
    frame = demand_frame(dataset)
    row = frame[(frame["station_id"] == sid) & (frame["ts"] == pd.Timestamp("2026-06-03T10:00"))].iloc[0]
    assert row["rentals"] == 0 and row["returns"] == 0
    prev = frame[(frame["station_id"] == sid) & (frame["ts"] == pd.Timestamp("2026-06-03T09:00"))].iloc[0]
    assert row["temperature"] == prev["temperature"]
    assert_that(list(frame["rentals"] >= 0), only_contains(True))
