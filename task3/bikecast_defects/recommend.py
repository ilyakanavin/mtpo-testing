"""Рекомендации диспетчеру по перераспределению велосипедов.

По прогнозу аренд и возвратов строится ожидаемое число велосипедов на станции
по часам. Если оно опускается ниже нуля - на станции возникнет дефицит, если
превышает вместимость - некуда будет вернуть велосипед.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

URGENT_HOURS = 3        # событие в ближайшие часы считается срочным
LARGE_SHARE = 0.5       # объём от половины вместимости считается крупным
LOW_SHARE = 0.2         # запас ниже 20 % вместимости - зона наблюдения
HIGH_SHARE = 0.8        # заполнение выше 80 % вместимости - зона наблюдения

ACTION_TEXT = {
    "deliver": "довезти велосипеды",
    "remove": "вывезти велосипеды",
    "watch": "наблюдать",
    "ok": "действий не требуется",
}


@dataclass
class Advice:
    station_id: str
    action: str                 # deliver | remove | watch | ok
    priority: str | None        # urgent | planned | None
    hours_to_event: int | None  # через сколько часов наступит событие
    amount: int                 # сколько велосипедов довезти или вывезти
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def stock_trajectory(bikes_available: int, rentals, returns) -> list[float]:
    """Ожидаемое число велосипедов на конец каждого часа горизонта (без ограничений)."""
    # ДЕФЕКТ 2: пропала проверка, что прогнозы одной длины, а цикл идёт по индексам аренд.
    # Если возвратов меньше, чем аренд, будет IndexError.
    stock, level = [], float(bikes_available)
    for hour in range(len(rentals)):
        level += float(returns[hour]) - float(rentals[hour])
        stock.append(level)
    return stock


def classify_priority(has_event: bool, hours_to_event: int | None, amount: int, capacity: int) -> str | None:
    """Срочность: событие срочное, если оно близко по времени или велико по объёму."""
    soon = hours_to_event is not None and hours_to_event <= URGENT_HOURS
    large = amount >= LARGE_SHARE * capacity
    if has_event and (soon or large):
        return "urgent"
    if has_event:
        return "planned"
    return None


def advise_station(station_id: str, capacity: int, bikes_available: int, rentals, returns) -> Advice:
    """Формирует рекомендацию по одной станции."""
    stock = stock_trajectory(bikes_available, rentals, returns)
    if not stock:
        return Advice(station_id, "ok", None, None, 0, f"Станция {station_id}: прогноз пуст, {ACTION_TEXT['ok']}")

    first_short = next((i for i, s in enumerate(stock) if s < 0), None)
    first_over = next((i for i, s in enumerate(stock) if s > capacity), None)

    if first_short is not None and (first_over is None or first_short <= first_over):
        action, hour = "deliver", first_short + 1
        amount = math.ceil(-min(stock))
    elif first_over is not None:
        action, hour = "remove", first_over + 1
        amount = math.ceil(max(stock) - capacity)
    else:
        action, hour, amount = None, None, 0

    priority = classify_priority(action is not None, hour, amount, capacity)
    if action is None:
        low, high = min(stock), max(stock)
        action = "watch" if low < LOW_SHARE * capacity or high > HIGH_SHARE * capacity else "ok"
        message = f"Станция {station_id}: {ACTION_TEXT[action]} (запас от {low:.0f} до {high:.0f} из {capacity})"
    else:
        tag = "СРОЧНО" if priority == "urgent" else "планово"
        message = f"Станция {station_id}: {tag} {ACTION_TEXT[action]} — {amount} шт., событие через {hour} ч"
    return Advice(station_id, action, priority, hour, amount, message)


def advise_all(stations: list[dict], forecast: dict[str, dict[str, list[float]]]) -> list[Advice]:
    """Рекомендации по всем станциям; срочные идут первыми."""
    order = {"urgent": 0, "planned": 1, None: 2}
    advices = [advise_station(s["station_id"], s["capacity"], s["bikes_available"],
                              forecast[s["station_id"]]["rentals"], forecast[s["station_id"]]["returns"])
               for s in stations]
    return sorted(advices, key=lambda a: (order[a.priority], a.station_id))
