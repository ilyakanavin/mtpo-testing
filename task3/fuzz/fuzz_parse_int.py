"""Фаззинг разбора целого числа из меню (модуль validation, функция parse_int).

Что проверяем: на любую строку функция возвращает целое число или None и ничего не бросает.

Запуск:  python fuzz/fuzz_parse_int.py -max_total_time=60
Какой пакет проверять, задаёт переменная BIKECAST_PKG: bikecast_defects (с ошибками) или bikecast (исправный).
"""
import os
import sys
from pathlib import Path

import atheris

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
PACKAGE = os.environ.get("BIKECAST_PKG", "bikecast_defects")

with atheris.instrument_imports():      # фаззер следит, какие строки кода выполнились
    if PACKAGE == "bikecast":
        from bikecast import validation
    else:
        from bikecast_defects import validation


def TestOneInput(data: bytes) -> None:
    text = atheris.FuzzedDataProvider(data).ConsumeUnicodeNoSurrogates(16)
    if os.environ.get("FUZZ_SHOW"):
        print(f"INPUT: {text!r}", flush=True)
    result = validation.parse_int(text)
    assert result is None or isinstance(result, int)


if __name__ == "__main__":
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()
