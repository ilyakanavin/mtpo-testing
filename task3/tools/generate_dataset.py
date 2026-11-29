"""Генератор входных наборов данных.

Пример:
    python tools/generate_dataset.py --stations 3 --days 21 --output examples/input_demo.json

Число аренд и возвратов берётся из распределения Пуассона. Учитываются час
суток, день недели, погода и размер станции. При одном и том же --seed
набор получается одинаковый.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

# масштаб спроса: dense - аренды почти каждый час, sparse - большинство часов пустые
PROFILES = {"dense": (2.0, 9.0), "sparse": (0.05, 0.4)}

NAMES = ["Центральная", "Вокзал", "Университет", "Парк", "Набережная", "Рынок", "Стадион", "Больница"]


def hourly_profile(hour: int, weekend: bool) -> float:
    """Насколько оживлён данный час суток."""
    if weekend:
        return 0.15 + 0.85 * math.exp(-((hour - 14) ** 2) / 18.0)
    morning = math.exp(-((hour - 8) ** 2) / 4.0)
    evening = math.exp(-((hour - 18) ** 2) / 5.0)
    return 0.08 + 0.9 * morning + 1.0 * evening


def generate(stations: int, days: int, seed: int = 42, horizon: int = 24,
             start: datetime = datetime(2026, 6, 1), profile: str = "dense") -> dict:
    """Собирает набор данных в формате входного файла."""
    if stations < 1 or days < 4:
        raise ValueError("Нужно не меньше одной станции и четырёх суток истории")
    low, high = PROFILES[profile]
    rng = np.random.default_rng(seed)
    hours = [start + timedelta(hours=h) for h in range(days * 24)]

    # погода: температура меняется в течение суток, иногда идёт дождь
    drift = np.cumsum(rng.normal(0, 0.15, len(hours)))
    temperature = [round(float(16 + 6 * math.sin((ts.hour - 9) / 24 * 2 * math.pi) + drift[i]), 1)
                   for i, ts in enumerate(hours)]
    rain = rng.random(len(hours)) < 0.08
    precipitation = [round(float(rng.gamma(2.0, 1.2)), 1) if r else 0.0 for r in rain]

    station_rows, observations = [], []
    for s in range(stations):
        sid = f"S{s + 1:03d}"
        capacity = int(rng.integers(15, 41))
        scale = float(rng.uniform(low, high))           # насколько станция оживлённая
        shift = float(rng.uniform(-0.25, 0.25))        # перекос: чаще берут или чаще возвращают
        station_rows.append({"station_id": sid, "name": NAMES[s % len(NAMES)] + (f" {s // len(NAMES) + 1}" if s >= len(NAMES) else ""),
                             "capacity": capacity, "bikes_available": int(rng.integers(capacity // 4, capacity * 3 // 4 + 1))})
        for i, ts in enumerate(hours):
            weekend = ts.weekday() >= 5
            weather = max(0.2, 1.0 + 0.03 * (temperature[i] - 16) - 0.25 * precipitation[i])
            lam = scale * hourly_profile(ts.hour, weekend) * weather
            # утром перекос в одну сторону, вечером в другую
            tilt = shift if ts.hour < 13 else -shift
            observations.append({
                "station_id": sid, "ts": ts.isoformat(timespec="minutes"),
                "rentals": int(min(200, rng.poisson(lam * (1 + tilt)))),
                "returns": int(min(200, rng.poisson(lam * (1 - tilt)))),
                "temperature": temperature[i], "precipitation": precipitation[i],
            })
    return {"city": "Демонстрационный город", "horizon_hours": horizon,
            "stations": station_rows, "observations": observations}


def dataset_name(profile: str, stations: int, days: int) -> str:
    """Имя набора: тип (D - плотный, S - разреженный), число станций и суток. Пример: D-S003-D021."""
    return f"{profile[0].upper()}-S{stations:03d}-D{days:03d}"


def write_dataset(data: dict, path: Path, compact: bool = False) -> Path:
    """Записывает набор в файл. compact - без отступов, чтобы файл был меньше."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if compact:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(data, f, ensure_ascii=False, indent=1)
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Генератор наборов данных для bikecast")
    p.add_argument("--stations", type=int, default=3)
    p.add_argument("--days", type=int, default=21)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--profile", choices=sorted(PROFILES), default="dense")
    p.add_argument("--compact", action="store_true", help="писать файл без отступов")
    p.add_argument("--output", help="куда записать; по умолчанию datasets/<имя набора>.json")
    args = p.parse_args(argv)
    data = generate(args.stations, args.days, args.seed, args.horizon, profile=args.profile)
    path = Path(args.output or f"datasets/{dataset_name(args.profile, args.stations, args.days)}.json")
    write_dataset(data, path, args.compact)
    print(f"Записано: {path} (станций {args.stations}, наблюдений {len(data['observations'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
