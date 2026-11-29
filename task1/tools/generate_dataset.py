"""Генератор входных наборов данных произвольного размера.

Пример:
    python tools/generate_dataset.py --stations 3 --days 21 --output examples/input_demo.json

Спрос моделируется как пуассоновский поток с суточным профилем (утренний и
вечерний пики в будни, дневной пик в выходные), влиянием погоды и разным
масштабом станций. При одинаковом --seed результат воспроизводим.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

NAMES = ["Центральная", "Вокзал", "Университет", "Парк", "Набережная", "Рынок", "Стадион", "Больница"]


def hourly_profile(hour: int, weekend: bool) -> float:
    """Относительная интенсивность спроса в данный час суток."""
    if weekend:
        return 0.15 + 0.85 * math.exp(-((hour - 14) ** 2) / 18.0)
    morning = math.exp(-((hour - 8) ** 2) / 4.0)
    evening = math.exp(-((hour - 18) ** 2) / 5.0)
    return 0.08 + 0.9 * morning + 1.0 * evening


def generate(stations: int, days: int, seed: int = 42, horizon: int = 24,
             start: datetime = datetime(2026, 6, 1)) -> dict:
    """Возвращает набор данных в формате входного файла приложения."""
    if stations < 1 or days < 4:
        raise ValueError("Нужно не меньше одной станции и четырёх суток истории")
    rng = np.random.default_rng(seed)
    hours = [start + timedelta(hours=h) for h in range(days * 24)]

    # погода: суточный ход температуры плюс медленный дрейф, редкие дожди
    drift = np.cumsum(rng.normal(0, 0.15, len(hours)))
    temperature = [round(float(16 + 6 * math.sin((ts.hour - 9) / 24 * 2 * math.pi) + drift[i]), 1)
                   for i, ts in enumerate(hours)]
    rain = rng.random(len(hours)) < 0.08
    precipitation = [round(float(rng.gamma(2.0, 1.2)), 1) if r else 0.0 for r in rain]

    station_rows, observations = [], []
    for s in range(stations):
        sid = f"S{s + 1:03d}"
        capacity = int(rng.integers(15, 41))
        scale = float(rng.uniform(2.0, 9.0))           # масштаб спроса станции
        shift = float(rng.uniform(-0.25, 0.25))        # перекос: станция-донор или приёмник
        station_rows.append({"station_id": sid, "name": NAMES[s % len(NAMES)] + (f" {s // len(NAMES) + 1}" if s >= len(NAMES) else ""),
                             "capacity": capacity, "bikes_available": int(rng.integers(capacity // 4, capacity * 3 // 4 + 1))})
        for i, ts in enumerate(hours):
            weekend = ts.weekday() >= 5
            weather = max(0.2, 1.0 + 0.03 * (temperature[i] - 16) - 0.25 * precipitation[i])
            lam = scale * hourly_profile(ts.hour, weekend) * weather
            # утром станция с положительным перекосом отдаёт велосипеды, вечером принимает
            tilt = shift if ts.hour < 13 else -shift
            observations.append({
                "station_id": sid, "ts": ts.isoformat(timespec="minutes"),
                "rentals": int(min(200, rng.poisson(lam * (1 + tilt)))),
                "returns": int(min(200, rng.poisson(lam * (1 - tilt)))),
                "temperature": temperature[i], "precipitation": precipitation[i],
            })
    return {"city": "Демонстрационный город", "horizon_hours": horizon,
            "stations": station_rows, "observations": observations}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Генератор наборов данных для bikecast")
    p.add_argument("--stations", type=int, default=3)
    p.add_argument("--days", type=int, default=21)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    data = generate(args.stations, args.days, args.seed, args.horizon)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Записано: {path} (станций {args.stations}, наблюдений {len(data['observations'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
