"""Фаззинг совета по станции (модуль recommend, функция advise_station).

Что проверяем: при любых прогнозах функция либо отдаёт совет, либо отказывает понятной ошибкой
ValueError (прогнозы разной длины). Любое другое исключение - ошибка в коде.

Запуск:  python fuzz/fuzz_recommend.py -max_total_time=60
Какой пакет проверять, задаёт переменная BIKECAST_PKG: bikecast_defects (с ошибками) или bikecast (исправный).
"""
import os
import sys
from pathlib import Path

import atheris

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
PACKAGE = os.environ.get("BIKECAST_PKG", "bikecast_defects")

with atheris.instrument_imports():
    if PACKAGE == "bikecast":
        from bikecast import recommend
    else:
        from bikecast_defects import recommend

ACTIONS = {"deliver", "remove", "watch", "ok"}


def TestOneInput(data: bytes) -> None:
    fdp = atheris.FuzzedDataProvider(data)
    capacity = fdp.ConsumeIntInRange(1, 100)
    bikes = fdp.ConsumeIntInRange(0, capacity)
    rentals = fdp.ConsumeIntListInRange(fdp.ConsumeIntInRange(0, 24), 0, 200)
    returns = fdp.ConsumeIntListInRange(fdp.ConsumeIntInRange(0, 24), 0, 200)
    if os.environ.get("FUZZ_SHOW"):
        print(f"INPUT: capacity={capacity}, bikes={bikes}, rentals={rentals}, returns={returns}", flush=True)
    try:
        advice = recommend.advise_station("S1", capacity, bikes, rentals, returns)
    except ValueError:
        return                           # так и задумано: прогнозы разной длины
    assert advice.action in ACTIONS
    assert advice.amount >= 0


if __name__ == "__main__":
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()
