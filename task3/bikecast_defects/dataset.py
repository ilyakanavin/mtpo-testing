"""Чтение и запись JSON, преобразование проверенных данных в таблицы pandas."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from bikecast_defects.errors import DataFileError
from bikecast_defects.validation import parse_hour, validate_dataset

WEATHER = ["temperature", "precipitation"]
TARGETS = ("rentals", "returns")


def load_json(path: str | Path) -> Any:
    """Читает JSON-файл произвольного размера; ошибки файла превращает в DataFileError."""
    p = Path(path)
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise DataFileError(f"Файл не найден: {p}") from None
    except json.JSONDecodeError as e:
        raise DataFileError(f"Файл {p} не является корректным JSON (строка {e.lineno})") from None
    except OSError as e:
        raise DataFileError(f"Не удалось прочитать файл {p}: {e}") from None


def save_json(path: str | Path, payload: Any) -> Path:
    """Записывает результат в JSON (UTF-8, с отступами); создаёт каталог при необходимости."""
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        # ДЕФЕКТ 6: имя временного файла выдаёт mktemp(); между выдачей имени и открытием файла
        # другой процесс может создать файл с этим именем
        tmp = tempfile.mktemp(suffix=".json")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, p)
    except OSError as e:
        raise DataFileError(f"Не удалось записать файл {p}: {e}") from None
    return p


def checksum(path: str | Path) -> str:
    """Контрольная сумма файла результата."""
    # ДЕФЕКТ 5: MD5 давно взломан, для контроля целостности он не годится
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_dataset(path: str | Path) -> dict:
    """Читает файл и проверяет его по спецификации."""
    return validate_dataset(load_json(path))


def stations_frame(data: dict) -> pd.DataFrame:
    """Таблица станций: station_id, name, capacity, bikes_available."""
    rows = [{"station_id": s["station_id"], "name": s.get("name", s["station_id"]),
             "capacity": s["capacity"], "bikes_available": s["bikes_available"]}
            for s in data["stations"]]
    return pd.DataFrame(rows)


def demand_frame(data: dict) -> pd.DataFrame:
    """Полная почасовая сетка 'станция - час' без пропусков.

    Пропущенные часы заполняются нулевым спросом, погода - ближайшим известным
    значением (так же устроена сетка в прототипе ВКР).
    """
    df = pd.DataFrame(data["observations"])[["station_id", "ts", *TARGETS, *WEATHER]].copy()
    df["ts"] = [parse_hour(v) for v in df["ts"]]
    start, end = df["ts"].min(), df["ts"].max()
    hours = pd.date_range(start, end, freq="h")
    ids = [s["station_id"] for s in data["stations"]]
    grid = pd.MultiIndex.from_product([ids, hours], names=["station_id", "ts"])
    full = df.set_index(["station_id", "ts"]).reindex(grid).reset_index()
    for t in TARGETS:
        full[t] = full[t].fillna(0).astype("float64")
    # погода одна на город: берём среднее по станциям за час и протягиваем пропуски
    weather = full.groupby("ts")[WEATHER].mean().ffill().bfill()
    full = full.drop(columns=WEATHER).merge(weather.reset_index(), on="ts", how="left")
    return full.sort_values(["station_id", "ts"]).reset_index(drop=True)
