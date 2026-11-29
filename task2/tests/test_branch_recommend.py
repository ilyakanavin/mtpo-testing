"""Техника 3 (по структуре): тестирование ветвей (branch testing).

Объект - модуль bikecast.recommend. Идентификаторы B-xx соответствуют ветвям
графа потока управления из отчёта; каждая ветвь проходится хотя бы одним тестом.
"""
from __future__ import annotations

import pytest
from hamcrest import assert_that, contains_string, equal_to, has_properties

from bikecast.recommend import Advice, advise_all, advise_station, classify_priority, stock_trajectory


# ------------------------------------------------------------------ stock_trajectory
def test_branch_trajectory_length_mismatch():
    """B-01: длины прогнозов различаются - исключение."""
    with pytest.raises(ValueError):
        stock_trajectory(10, [1, 2, 3], [1, 2])


def test_branch_trajectory_empty_loop():
    """B-02 и B-04: проверка длин пройдена, тело цикла не выполняется ни разу."""
    assert stock_trajectory(10, [], []) == []


def test_branch_trajectory_loop_body():
    """B-03: тело цикла выполняется; запас меняется на (возвраты - аренды)."""
    assert stock_trajectory(10, [3, 1, 0], [0, 4, 2]) == [7.0, 10.0, 12.0]


# ------------------------------------------------------------------ advise_station
def test_branch_empty_forecast():
    """B-05: прогноз пуст - ранний выход с действием ok."""
    advice = advise_station("S1", 30, 10, [], [])
    assert_that(advice, has_properties(action="ok", priority=None, hours_to_event=None, amount=0))


def test_branch_shortage():
    """B-06, B-07: найден час дефицита - действие deliver, объём равен глубине провала."""
    advice = advise_station("S1", capacity=30, bikes_available=3, rentals=[2, 4, 3], returns=[0, 1, 0])
    # запас: 1, -2, -5 -> дефицит во втором часу, максимум провала 5
    assert_that(advice, has_properties(action="deliver", hours_to_event=2, amount=5))


def test_branch_overflow():
    """B-08, B-09: дефицита нет, найдено переполнение - действие remove."""
    advice = advise_station("S1", capacity=20, bikes_available=18, rentals=[0, 0], returns=[1, 4])
    # запас: 19, 23 -> переполнение во втором часу на 3 велосипеда
    assert_that(advice, has_properties(action="remove", hours_to_event=2, amount=3))


def test_branch_no_event_ok():
    """B-10, B-12: событий нет, запас в безопасной зоне - действие ok."""
    advice = advise_station("S1", capacity=30, bikes_available=15, rentals=[1, 1], returns=[1, 1])
    assert advice.action == "ok"
    assert advice.priority is None
    assert_that(advice.message, contains_string("действий не требуется"))


def test_branch_no_event_watch():
    """B-10, B-11: событий нет, но запас в зоне наблюдения - действие watch."""
    advice = advise_station("S1", capacity=30, bikes_available=4, rentals=[1], returns=[0])
    assert advice.action == "watch"
    assert_that(advice.message, contains_string("наблюдать"))


def test_branch_urgent_message():
    """B-13: срочное событие помечается словом 'СРОЧНО'."""
    advice = advise_station("S1", capacity=30, bikes_available=1, rentals=[6], returns=[0])
    assert advice.priority == "urgent"
    assert_that(advice.message, contains_string("СРОЧНО довезти велосипеды — 5 шт., событие через 1 ч"))


def test_branch_planned_message():
    """B-14: несрочное событие помечается словом 'планово'."""
    advice = advise_station("S1", capacity=40, bikes_available=3, rentals=[0, 0, 0, 0, 5], returns=[0] * 5)
    assert advice.priority == "planned"
    assert_that(advice.message, contains_string("планово довезти велосипеды — 2 шт., событие через 5 ч"))


# ------------------------------------------------------------------ classify_priority
@pytest.mark.parametrize("has_event, hours, amount, expected", [
    (True, 1, 1, "urgent"),      # B-15: первое условие истинно
    (True, 9, 1, "planned"),     # B-16: событие есть, но не срочное
    (False, None, 0, None),      # B-17: события нет
])
def test_branch_classify_priority(has_event, hours, amount, expected):
    assert classify_priority(has_event, hours, amount, capacity=40) == expected


# ------------------------------------------------------------------ advise_all
def test_branch_advise_all_orders_by_priority():
    """B-18: рекомендации сортируются - срочные, плановые, остальные; внутри группы по идентификатору."""
    stations = [
        {"station_id": "C", "capacity": 30, "bikes_available": 15},     # ok
        {"station_id": "B", "capacity": 40, "bikes_available": 3},      # planned
        {"station_id": "A", "capacity": 30, "bikes_available": 1},      # urgent
        {"station_id": "D", "capacity": 30, "bikes_available": 15},     # ok
    ]
    calm = {"rentals": [1, 1, 1, 1, 1], "returns": [1, 1, 1, 1, 1]}
    forecast = {
        "A": {"rentals": [6, 0, 0, 0, 0], "returns": [0] * 5},
        "B": {"rentals": [0, 0, 0, 0, 5], "returns": [0] * 5},
        "C": calm, "D": calm,
    }
    advices = advise_all(stations, forecast)
    assert [a.station_id for a in advices] == ["A", "B", "C", "D"]
    assert [a.priority for a in advices] == ["urgent", "planned", None, None]


def test_advice_to_dict_roundtrip():
    """Рекомендация сериализуется в словарь со всеми полями (для JSON-вывода)."""
    advice = Advice("S1", "deliver", "urgent", 2, 5, "текст")
    assert_that(advice.to_dict(), equal_to({"station_id": "S1", "action": "deliver", "priority": "urgent",
                                            "hours_to_event": 2, "amount": 5, "message": "текст"}))
