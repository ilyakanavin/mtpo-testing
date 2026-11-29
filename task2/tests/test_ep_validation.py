"""Техника 1 (по спецификации): разбиение на классы эквивалентности.

Объект - проверка входных данных (bikecast.validation). Идентификаторы EP-xx
соответствуют элементам покрытия из таблицы отчёта.
"""
from __future__ import annotations

import pytest
from hamcrest import assert_that, contains_string, empty, has_item, has_items, is_

from bikecast.errors import ValidationError
from bikecast.validation import (validate_dataset, validate_horizon, validate_observation,
                                 validate_station, validate_weather_forecast)

IDS = {"S001"}


# ------------------------------------------------------------------ допустимые классы
def test_ep_valid_station_covers_all_valid_partitions(station):
    """EP-01, EP-06, EP-11: идентификатор, вместимость и остаток из допустимых классов (минимизированный пример)."""
    assert validate_station(station, 0) == []


def test_ep_valid_observation_covers_all_valid_partitions(observation):
    """EP-16, EP-19, EP-23, EP-28, EP-32: все поля наблюдения из допустимых классов."""
    assert_that(validate_observation(observation, 0, IDS), is_(empty()))


def test_ep_valid_dataset_is_returned_unchanged(dataset):
    """EP-40 (выход): корректный набор принимается и возвращается тем же объектом."""
    assert validate_dataset(dataset) is dataset


# ------------------------------------------------------------------ недопустимые классы станции
@pytest.mark.parametrize("field, value, code", [
    ("station_id", "", "empty_id"),                 # EP-02 пустая строка
    ("station_id", "   ", "empty_id"),              # EP-03 только пробелы
    ("station_id", 17, "empty_id"),                 # EP-04 не строка
    ("station_id", "S" * 40, "id_too_long"),        # EP-05 длиннее 32 символов
    ("capacity", 0, "out_of_range"),                # EP-07 ниже диапазона
    ("capacity", 500, "out_of_range"),              # EP-08 выше диапазона
    ("capacity", 12.5, "not_integer"),              # EP-09 вещественное
    ("capacity", "30", "not_integer"),              # EP-09 строка
    ("capacity", True, "not_integer"),              # EP-09 логическое
    ("capacity", None, "missing"),                  # EP-10 отсутствует
    ("bikes_available", -4, "out_of_range"),        # EP-12 отрицательное
    ("bikes_available", 45, "out_of_range"),        # EP-13 больше вместимости
    ("bikes_available", 3.0, "not_integer"),        # EP-14 не целое
    ("bikes_available", None, "missing"),           # EP-15 отсутствует
])
def test_ep_invalid_station_partitions(station, field, value, code):
    station[field] = value
    errors = validate_station(station, 0)
    assert_that(errors, has_item((f"stations[0].{field}", code)))
    assert len(errors) == 1          # один недопустимый класс - одно нарушение


def test_ep_station_not_object():
    """EP-15a: вместо объекта станции передан список."""
    assert validate_station(["S001", 30, 12], 3) == [("stations[3]", "not_object")]


# ------------------------------------------------------------------ недопустимые классы наблюдения
@pytest.mark.parametrize("field, value, code", [
    ("station_id", "S999", "unknown_station"),      # EP-17 неизвестная станция
    ("station_id", None, "unknown_station"),        # EP-18 отсутствует
    ("ts", "вчера", "bad_timestamp"),               # EP-20 не ISO 8601
    ("ts", "2026-06-01T08:30", "bad_timestamp"),    # EP-21 не целый час
    ("ts", 20260601, "bad_timestamp"),              # EP-22 не строка
    ("rentals", -1, "out_of_range"),                # EP-24
    ("rentals", 1000, "out_of_range"),              # EP-25
    ("rentals", 2.5, "not_integer"),                # EP-26
    ("rentals", None, "missing"),                   # EP-27
    ("returns", -3, "out_of_range"),                # EP-24
    ("returns", "4", "not_integer"),                # EP-26
    ("temperature", -80.0, "out_of_range"),         # EP-29
    ("temperature", 75, "out_of_range"),            # EP-30
    ("temperature", "тепло", "not_number"),         # EP-31
    ("temperature", float("nan"), "not_number"),    # EP-31 не число (nan)
    ("temperature", None, "missing"),               # EP-31a
    ("precipitation", -2.0, "out_of_range"),        # EP-33
    ("precipitation", 300.0, "out_of_range"),       # EP-34
    ("precipitation", float("inf"), "not_number"),  # EP-35
    ("precipitation", False, "not_number"),         # EP-35 логическое
])
def test_ep_invalid_observation_partitions(observation, field, value, code):
    observation[field] = value
    errors = validate_observation(observation, 5, IDS)
    assert errors == [(f"observations[5].{field}", code)]


def test_ep_observation_not_object():
    assert validate_observation("S001;8;5", 0, IDS) == [("observations[0]", "not_object")]


# ------------------------------------------------------------------ горизонт и прогноз погоды
@pytest.mark.parametrize("value, code", [
    (-5, "out_of_range"),      # EP-37
    (100, "out_of_range"),     # EP-38
    ("12", "not_integer"),     # EP-39
    (None, "missing"),         # EP-39a
])
def test_ep_invalid_horizon_partitions(value, code):
    assert validate_horizon(value) == [("horizon_hours", code)]


def test_ep_valid_horizon():
    """EP-36: горизонт из допустимого класса."""
    assert validate_horizon(12) == []


def test_ep_weather_forecast_partitions():
    """EP-45...EP-48: прогноз погоды отсутствует, корректен, не список, содержит недопустимые элементы."""
    assert validate_weather_forecast(None) == []
    assert validate_weather_forecast([{"ts": "2026-06-07T00:00", "temperature": 12, "precipitation": 0}]) == []
    assert validate_weather_forecast({"ts": "x"}) == [("weather_forecast", "not_list")]
    bad = validate_weather_forecast([7, {"ts": "нет", "temperature": 99, "precipitation": -1}])
    assert_that(bad, has_items(("weather_forecast[0]", "not_object"),
                               ("weather_forecast[1].ts", "bad_timestamp"),
                               ("weather_forecast[1].temperature", "out_of_range"),
                               ("weather_forecast[1].precipitation", "out_of_range")))


# ------------------------------------------------------------------ классы уровня набора (обработка и выход)
def test_ep_dataset_not_object():
    """EP-41: корень документа не объект."""
    with pytest.raises(ValidationError) as info:
        validate_dataset([1, 2, 3])
    assert info.value.codes == ["not_object"]


def test_ep_dataset_empty_lists():
    """EP-42: нет станций и наблюдений."""
    with pytest.raises(ValidationError) as info:
        validate_dataset({"horizon_hours": 6, "stations": [], "observations": "нет"})
    assert info.value.errors == [("stations", "empty_list"), ("observations", "empty_list")]


def test_ep_dataset_duplicate_station(dataset):
    """EP-43: две станции с одним идентификатором."""
    dataset["stations"].append(dict(dataset["stations"][0]))
    with pytest.raises(ValidationError) as info:
        validate_dataset(dataset)
    assert_that(info.value.codes, has_item("duplicate_station"))


def test_ep_dataset_duplicate_observation(dataset):
    """EP-44: повтор наблюдения за тот же час той же станции."""
    dataset["observations"].append(dict(dataset["observations"][0]))
    with pytest.raises(ValidationError) as info:
        validate_dataset(dataset)
    assert info.value.codes == ["duplicate_observation"]


def test_ep_error_message_is_readable(dataset):
    """EP-49 (выход): сообщение об ошибке называет поле и код; длинный список сокращается."""
    for obs in dataset["observations"][:8]:
        obs["rentals"] = -1
    with pytest.raises(ValidationError) as info:
        validate_dataset(dataset)
    assert len(info.value.errors) == 8
    assert_that(str(info.value), contains_string("observations[0].rentals: out_of_range"))
    assert_that(str(info.value), contains_string("и ещё 3"))
