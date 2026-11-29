"""Техника 2 (по спецификации): анализ граничных значений, трёхзначный вариант.

Для каждой границы диапазона проверяются само граничное значение и два соседних.
"""
from __future__ import annotations

import pytest
from hamcrest import assert_that, has_item, not_

from bikecast.errors import ValidationError
from bikecast.recommend import LARGE_SHARE, URGENT_HOURS, advise_station, classify_priority
from bikecast.validation import (CAPACITY_MAX, CAPACITY_MIN, COUNT_MAX, COUNT_MIN, HORIZON_MAX, HORIZON_MIN,
                                 MIN_HISTORY_HOURS, PRECIP_MAX, PRECIP_MIN, STATION_ID_MAX_LEN, TEMP_MAX,
                                 TEMP_MIN, check_int_range, check_number_range, validate_dataset,
                                 validate_station)

OK, OUT = None, "out_of_range"


@pytest.mark.parametrize("value, expected", [
    (HORIZON_MIN - 1, OUT), (HORIZON_MIN, OK), (HORIZON_MIN + 1, OK),      # BV-01..03: 0, 1, 2
    (HORIZON_MAX - 1, OK), (HORIZON_MAX, OK), (HORIZON_MAX + 1, OUT),      # BV-04..06: 23, 24, 25
])
def test_bva_horizon(value, expected):
    assert check_int_range(value, HORIZON_MIN, HORIZON_MAX) == expected


@pytest.mark.parametrize("value, expected", [
    (CAPACITY_MIN - 1, OUT), (CAPACITY_MIN, OK), (CAPACITY_MIN + 1, OK),   # BV-07..09: 0, 1, 2
    (CAPACITY_MAX - 1, OK), (CAPACITY_MAX, OK), (CAPACITY_MAX + 1, OUT),   # BV-10..12: 99, 100, 101
])
def test_bva_capacity(station, value, expected):
    station["capacity"], station["bikes_available"] = value, 0
    codes = [code for _, code in validate_station(station, 0)]
    assert codes == ([expected] if expected else [])


@pytest.mark.parametrize("value, expected", [
    (COUNT_MIN - 1, OUT), (COUNT_MIN, OK), (COUNT_MIN + 1, OK),            # BV-13..15: -1, 0, 1
    (COUNT_MAX - 1, OK), (COUNT_MAX, OK), (COUNT_MAX + 1, OUT),            # BV-16..18: 199, 200, 201
])
def test_bva_hourly_count(value, expected):
    assert check_int_range(value, COUNT_MIN, COUNT_MAX) == expected


@pytest.mark.parametrize("value, expected", [
    (TEMP_MIN - 0.1, OUT), (TEMP_MIN, OK), (TEMP_MIN + 0.1, OK),           # BV-19..21
    (TEMP_MAX - 0.1, OK), (TEMP_MAX, OK), (TEMP_MAX + 0.1, OUT),           # BV-22..24
])
def test_bva_temperature(value, expected):
    assert check_number_range(value, TEMP_MIN, TEMP_MAX) == expected


@pytest.mark.parametrize("value, expected", [
    (PRECIP_MIN - 0.1, OUT), (PRECIP_MIN, OK), (PRECIP_MIN + 0.1, OK),     # BV-25..27
    (PRECIP_MAX - 0.1, OK), (PRECIP_MAX, OK), (PRECIP_MAX + 0.1, OUT),     # BV-28..30
])
def test_bva_precipitation(value, expected):
    assert check_number_range(value, PRECIP_MIN, PRECIP_MAX) == expected


@pytest.mark.parametrize("delta, expected", [(-1, OK), (0, OK), (1, OUT)])    # BV-31..33
def test_bva_bikes_against_capacity(station, delta, expected):
    """Верхняя граница остатка зависит от вместимости станции."""
    station["bikes_available"] = station["capacity"] + delta
    codes = [code for _, code in validate_station(station, 0)]
    assert codes == ([expected] if expected else [])


@pytest.mark.parametrize("length, valid", [
    (STATION_ID_MAX_LEN - 1, True), (STATION_ID_MAX_LEN, True), (STATION_ID_MAX_LEN + 1, False),   # BV-34..36
    (1, True),                                                                                      # BV-37
])
def test_bva_station_id_length(station, length, valid):
    station["station_id"] = "S" * length
    errors = validate_station(station, 0)
    matcher = not_(has_item(("stations[0].station_id", "id_too_long")))
    assert_that(errors, matcher if valid else has_item(("stations[0].station_id", "id_too_long")))


@pytest.mark.parametrize("hours, valid", [
    (MIN_HISTORY_HOURS - 1, False), (MIN_HISTORY_HOURS, True), (MIN_HISTORY_HOURS + 1, True),      # BV-38..40
])
def test_bva_history_length(dataset, hours, valid):
    """Граница минимальной истории: 95, 96 и 97 наблюдений на станцию."""
    first = dataset["stations"][0]["station_id"]
    kept, seen = [], 0
    for obs in dataset["observations"]:
        if obs["station_id"] == first:
            seen += 1
            if seen > hours:
                continue
        kept.append(obs)
    dataset["observations"] = kept
    if valid:
        assert validate_dataset(dataset) is dataset
    else:
        with pytest.raises(ValidationError) as info:
            validate_dataset(dataset)
        assert info.value.codes == ["history_too_short"]


# ------------------------------------------------------------------ границы правил рекомендаций
@pytest.mark.parametrize("hours, expected", [
    (URGENT_HOURS - 1, "urgent"), (URGENT_HOURS, "urgent"), (URGENT_HOURS + 1, "planned"),         # BV-41..43
])
def test_bva_urgent_hours(hours, expected):
    assert classify_priority(True, hours, amount=1, capacity=40) == expected


@pytest.mark.parametrize("amount, expected", [(19, "planned"), (20, "urgent"), (21, "urgent")])   # BV-44..46
def test_bva_large_amount(amount, expected):
    """Крупным считается объём от половины вместимости: для 40 мест граница равна 20."""
    assert LARGE_SHARE * 40 == 20
    assert classify_priority(True, 10, amount, capacity=40) == expected


@pytest.mark.parametrize("bikes, action", [(4, "deliver"), (5, "watch"), (6, "watch")])           # BV-47..49
def test_bva_shortage_threshold(bikes, action):
    """Дефицит наступает, когда запас опускается ниже нуля: при запасе ровно 0 дефицита ещё нет."""
    advice = advise_station("S1", capacity=30, bikes_available=bikes, rentals=[5], returns=[0])
    assert advice.action == action


@pytest.mark.parametrize("bikes, action", [(24, "watch"), (25, "watch"), (26, "remove")])         # BV-50..52
def test_bva_overflow_threshold(bikes, action):
    """Переполнение наступает, когда запас превышает вместимость: ровно 30 из 30 - ещё не переполнение."""
    advice = advise_station("S1", capacity=30, bikes_available=bikes, rentals=[0], returns=[5])
    assert advice.action == action


@pytest.mark.parametrize("bikes, action", [(5, "watch"), (6, "ok"), (7, "ok")])                   # BV-53..55
def test_bva_low_stock_zone(bikes, action):
    """Зона наблюдения снизу: запас ниже 20 % вместимости (для 30 мест - меньше 6)."""
    advice = advise_station("S1", capacity=30, bikes_available=bikes, rentals=[0], returns=[0])
    assert advice.action == action


@pytest.mark.parametrize("bikes, action", [(23, "ok"), (24, "ok"), (25, "watch")])                # BV-56..58
def test_bva_high_stock_zone(bikes, action):
    """Зона наблюдения сверху: заполнение выше 80 % вместимости (для 30 мест - больше 24)."""
    advice = advise_station("S1", capacity=30, bikes_available=bikes, rentals=[0], returns=[0])
    assert advice.action == action
