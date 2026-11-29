"""Проверка входных данных по спецификации (см. README, раздел 'Формат входного файла').

Диапазоны допустимых значений заданы константами: по ним в отчёте построены
классы эквивалентности и граничные значения.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from bikecast_defects.errors import ValidationError

HORIZON_MIN, HORIZON_MAX = 1, 24          # горизонт прогноза, часов
CAPACITY_MIN, CAPACITY_MAX = 1, 100       # вместимость станции, мест
COUNT_MIN, COUNT_MAX = 0, 200             # аренды и возвраты за час
TEMP_MIN, TEMP_MAX = -50.0, 50.0          # температура воздуха, °C
PRECIP_MIN, PRECIP_MAX = 0.0, 100.0       # осадки, мм/ч
STATION_ID_MAX_LEN = 32
MIN_HISTORY_HOURS = 96                    # минимум наблюдений на станцию (4 суток)
_INT_PATTERN = re.compile(r"[+-]?[0-9]+")


def is_int(value: Any) -> bool:
    """Целое число, но не bool (в Python bool - подкласс int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value: Any) -> bool:
    """Целое или вещественное конечное число, но не bool."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return value == value and value not in (float("inf"), float("-inf"))


def parse_int(raw: Any) -> int | None:
    """Разбирает целое число, введённое с клавиатуры; None, если это не запись целого."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    # ДЕФЕКТ 1: вместо проверки по шаблону - isdigit(). Строки вроде "--5" и "²" проходят проверку,
    # а int() на них бросает ValueError, и меню падает.
    if not text.lstrip("+-").isdigit():
        return None
    return int(text)


def check_int_range(value: Any, low: int, high: int) -> str | None:
    """Возвращает код нарушения или None, если значение допустимо."""
    if value is None:
        return "missing"
    if not is_int(value):
        return "not_integer"
    if value < low or value > high:
        return "out_of_range"
    return None


def check_number_range(value: Any, low: float, high: float) -> str | None:
    if value is None:
        return "missing"
    if not is_number(value):
        return "not_number"
    if value < low or value > high:
        return "out_of_range"
    return None


def parse_hour(value: Any) -> datetime | None:
    """Разбирает метку времени ISO 8601 с точностью до часа; иначе None."""
    if not isinstance(value, str):
        return None
    try:
        ts = datetime.fromisoformat(value)
    except ValueError:
        return None
    if ts.minute != 0 or ts.second != 0 or ts.microsecond != 0:
        return None
    return ts.replace(tzinfo=None)


def validate_horizon(value: Any) -> list[tuple[str, str]]:
    code = check_int_range(value, HORIZON_MIN, HORIZON_MAX)
    return [("horizon_hours", code)] if code else []


def validate_station(station: Any, index: int) -> list[tuple[str, str]]:
    """Проверяет описание одной станции."""
    path = f"stations[{index}]"
    if not isinstance(station, dict):
        return [(path, "not_object")]
    errors: list[tuple[str, str]] = []
    sid = station.get("station_id")
    if not isinstance(sid, str) or not sid.strip():
        errors.append((f"{path}.station_id", "empty_id"))
    elif len(sid) > STATION_ID_MAX_LEN:
        errors.append((f"{path}.station_id", "id_too_long"))
    cap_code = check_int_range(station.get("capacity"), CAPACITY_MIN, CAPACITY_MAX)
    if cap_code:
        errors.append((f"{path}.capacity", cap_code))
    # число велосипедов сверяется с вместимостью, только если она сама корректна
    upper = station["capacity"] if cap_code is None else CAPACITY_MAX
    bikes_code = check_int_range(station.get("bikes_available"), 0, upper)
    if bikes_code:
        errors.append((f"{path}.bikes_available", bikes_code))
    return errors


def validate_observation(obs: Any, index: int, station_ids: set[str]) -> list[tuple[str, str]]:
    """Проверяет одно почасовое наблюдение."""
    path = f"observations[{index}]"
    if not isinstance(obs, dict):
        return [(path, "not_object")]
    errors: list[tuple[str, str]] = []
    if obs.get("station_id") not in station_ids:
        errors.append((f"{path}.station_id", "unknown_station"))
    if parse_hour(obs.get("ts")) is None:
        errors.append((f"{path}.ts", "bad_timestamp"))
    for field in ("rentals", "returns"):
        code = check_int_range(obs.get(field), COUNT_MIN, COUNT_MAX)
        if code:
            errors.append((f"{path}.{field}", code))
    code = check_number_range(obs.get("temperature"), TEMP_MIN, TEMP_MAX)
    if code:
        errors.append((f"{path}.temperature", code))
    code = check_number_range(obs.get("precipitation"), PRECIP_MIN, PRECIP_MAX)
    if code:
        errors.append((f"{path}.precipitation", code))
    return errors


def validate_weather_forecast(items: Any) -> list[tuple[str, str]]:
    """Проверяет необязательный прогноз погоды на будущие часы."""
    if items is None:
        return []
    if not isinstance(items, list):
        return [("weather_forecast", "not_list")]
    errors: list[tuple[str, str]] = []
    for i, item in enumerate(items):
        path = f"weather_forecast[{i}]"
        if not isinstance(item, dict):
            errors.append((path, "not_object"))
            continue
        if parse_hour(item.get("ts")) is None:
            errors.append((f"{path}.ts", "bad_timestamp"))
        code = check_number_range(item.get("temperature"), TEMP_MIN, TEMP_MAX)
        if code:
            errors.append((f"{path}.temperature", code))
        code = check_number_range(item.get("precipitation"), PRECIP_MIN, PRECIP_MAX)
        if code:
            errors.append((f"{path}.precipitation", code))
    return errors


def validate_dataset(data: Any) -> dict:
    """Проверяет весь набор данных; при нарушениях бросает ValidationError со всеми кодами."""
    if not isinstance(data, dict):
        raise ValidationError([("$", "not_object")])
    errors = validate_horizon(data.get("horizon_hours"))
    errors.extend(validate_weather_forecast(data.get("weather_forecast")))

    stations = data.get("stations")
    if not isinstance(stations, list) or not stations:
        errors.append(("stations", "empty_list"))
        stations = []
    station_ids: set[str] = set()
    for i, st in enumerate(stations):
        st_errors = validate_station(st, i)
        errors.extend(st_errors)
        if not st_errors:
            if st["station_id"] in station_ids:
                errors.append((f"stations[{i}].station_id", "duplicate_station"))
            station_ids.add(st["station_id"])

    observations = data.get("observations")
    if not isinstance(observations, list) or not observations:
        errors.append(("observations", "empty_list"))
        observations = []
    seen: set[tuple[str, str]] = set()
    per_station: dict[str, int] = {}
    for i, obs in enumerate(observations):
        obs_errors = validate_observation(obs, i, station_ids)
        errors.extend(obs_errors)
        if obs_errors:
            continue
        key = (obs["station_id"], parse_hour(obs["ts"]).isoformat())
        if key in seen:
            errors.append((f"observations[{i}]", "duplicate_observation"))
            continue
        seen.add(key)
        per_station[obs["station_id"]] = per_station.get(obs["station_id"], 0) + 1

    if not errors:
        for sid in sorted(station_ids):
            if per_station.get(sid, 0) < MIN_HISTORY_HOURS:
                errors.append((f"observations[station_id={sid}]", "history_too_short"))
    if errors:
        raise ValidationError(errors)
    return data
