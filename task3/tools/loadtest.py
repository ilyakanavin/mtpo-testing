"""Нагрузочные эксперименты: замеряем время и память на наборах разного размера.

Запуск всего эксперимента:
    python tools/loadtest.py ladder --out ../logs2

Один замер (запускается отдельным процессом):
    python tools/loadtest.py one --profile dense --stations 3 --days 21 --seed 9
"""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import platform
import pstats
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from generate_dataset import dataset_name, generate, write_dataset  # noqa: E402

# размеры наборов: (станций, суток); наблюдений = станций * суток * 24
LADDER = [(3, 21), (10, 30), (20, 45), (40, 60), (60, 90), (80, 90), (80, 120), (100, 130)]
SMALL = LADDER[0]
T1_SECONDS = 120.0        # порог для максимального набора, секунд
REPEAT_UNDER = 20.0       # замеры быстрее этого повторяем три раза
DATASETS = ROOT / "datasets"


def seed_for(stations: int, days: int) -> int:
    """Зерно генератора. Для маленького набора такое же, как в модульном тесте."""
    return 9 if (stations, days) == SMALL else 42


def peak_mb() -> float:
    """Пик памяти процесса, МБ."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def measure_one(profile: str, stations: int, days: int, seed: int, keep: bool) -> dict:
    """Один замер: все этапы от генерации набора до записи результата."""
    from bikecast.dataset import load_dataset, save_json
    from bikecast.service import build_report, run_forecast

    name = dataset_name(profile, stations, days)
    stages: list[dict] = []

    def stage(title: str, action):
        start = time.perf_counter()
        result = action()
        stages.append({"stage": title, "seconds": round(time.perf_counter() - start, 3), "peak_mb": peak_mb()})
        return result

    tmp = Path(tempfile.mkdtemp(prefix="bikecast_"))
    path = (DATASETS if keep else tmp) / f"{name}.json"

    data = stage("генерация набора", lambda: generate(stations, days, seed, 24, profile=profile))
    stage("запись набора в файл", lambda: write_dataset(data, path, compact=True))
    zero_share = sum(1 for o in data["observations"] if o["rentals"] == 0) / len(data["observations"])
    file_mb = round(path.stat().st_size / 1024 / 1024, 2)
    del data
    data = stage("загрузка и проверка", lambda: load_dataset(path))
    results = {}
    for algorithm in ("lightgbm", "catboost"):
        results[algorithm] = stage(f"прогноз {algorithm}", lambda: run_forecast(data, algorithm))
    report = stage("сравнение и рекомендации", lambda: build_report(data, results))
    stage("запись результата", lambda: save_json(tmp / "result.json", report))

    seconds = {s["stage"]: s["seconds"] for s in stages}
    return {
        "name": name, "profile": profile, "stations": stations, "days": days, "seed": seed,
        "observations": stations * days * 24, "file_mb": file_mb, "zero_share": round(zero_share, 3),
        "stages": stages,
        "train_seconds": {a: round(r.train_seconds, 3) for a, r in results.items()},
        "compare_seconds": round(seconds["прогноз lightgbm"] + seconds["прогноз catboost"]
                                 + seconds["сравнение и рекомендации"], 3),
        "total_seconds": round(sum(seconds.values()), 3),
        "peak_mb": peak_mb(),
        "metrics": {a: r.metrics for a, r in results.items()},
        "comparison": report["comparison"],
        "actions": [r["action"] for r in report["recommendations"]],
    }


def run_child(profile: str, stations: int, days: int, keep: bool, log) -> dict:
    """Запускает замер отдельным процессом, чтобы память считалась с нуля."""
    cmd = [sys.executable, __file__, "one", "--profile", profile, "--stations", str(stations), "--days", str(days),
           "--seed", str(seed_for(stations, days))] + (["--keep"] if keep else [])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        log(f"ОШИБКА {profile} {stations}x{days}: {proc.stderr[-2000:]}")
        raise SystemExit(1)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def environment() -> dict:
    def sh(cmd: str) -> str:
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    import catboost
    import lightgbm
    import numpy
    import pandas
    return {"os": platform.platform(), "macos": sh("sw_vers -productVersion"), "cpu": sh("sysctl -n machdep.cpu.brand_string"),
            "cores": os.cpu_count(), "ram_gb": round(int(sh("sysctl -n hw.memsize") or 0) / 1024 ** 3, 1),
            "python": platform.python_version(), "lightgbm": lightgbm.__version__, "catboost": catboost.__version__,
            "numpy": numpy.__version__, "pandas": pandas.__version__}


def ladder(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    DATASETS.mkdir(exist_ok=True)
    log_file = open(out / "50_loadtest_log.txt", "w", encoding="utf-8")

    def log(text: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {text}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    result: dict = {"environment": environment(), "t1_seconds": T1_SECONDS, "runs": [], "max_rung": None}
    log(f"окружение: {result['environment']}")

    # сначала ищем максимальный набор: увеличиваем размер, пока сравнение не займёт две минуты
    log("предварительный эксперимент на плотных наборах")
    max_index = len(LADDER) - 1
    for i, (stations, days) in enumerate(LADDER):
        run = run_child("dense", stations, days, True, log)
        run["repeat"] = 1
        result["runs"].append(run)
        log(f"{run['name']}: наблюдений {run['observations']}, сравнение {run['compare_seconds']} с, "
            f"всего {run['total_seconds']} с, память {run['peak_mb']} МБ")
        if run["compare_seconds"] >= T1_SECONDS:
            max_index = i
            break
    result["max_rung"] = list(LADDER[max_index])
    log(f"максимальный набор: {LADDER[max_index]}")

    log("те же размеры на разреженных наборах")
    for stations, days in LADDER[:max_index + 1]:
        run = run_child("sparse", stations, days, True, log)
        run["repeat"] = 1
        result["runs"].append(run)
        log(f"{run['name']}: сравнение {run['compare_seconds']} с, всего {run['total_seconds']} с, память {run['peak_mb']} МБ")

    log("повторы быстрых замеров")
    for first in [r for r in result["runs"] if r["total_seconds"] < REPEAT_UNDER]:
        for repeat in (2, 3):
            run = run_child(first["profile"], first["stations"], first["days"], False, log)
            run["repeat"] = repeat
            result["runs"].append(run)
            log(f"{run['name']} повтор {repeat}: сравнение {run['compare_seconds']} с")

    # в datasets оставляем только самый маленький и самый большой набор каждого типа
    keep = {dataset_name(p, *rung) for p in ("dense", "sparse") for rung in (SMALL, LADDER[max_index])}
    for path in DATASETS.glob("*.json"):
        if path.stem not in keep:
            path.unlink()
    result["kept"] = sorted(keep)
    (out / "51_loadtest.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    log("профиль по функциям на наборе 20 станций, 45 суток")
    proc = subprocess.run([sys.executable, __file__, "profile"], capture_output=True, text=True)
    (out / "52_cprofile.txt").write_text(proc.stdout + proc.stderr[-3000:], encoding="utf-8")
    log("готово")


def profile_functions() -> None:
    """Профиль по функциям на среднем наборе."""
    from bikecast.service import build_report, run_forecast
    from bikecast.validation import validate_dataset

    data = generate(20, 45, 42, 24)
    profiler = cProfile.Profile()
    profiler.enable()
    validate_dataset(data)
    results = {a: run_forecast(data, a) for a in ("lightgbm", "catboost")}
    build_report(data, results)
    profiler.disable()
    text = io.StringIO()
    pstats.Stats(profiler, stream=text).strip_dirs().sort_stats("cumulative").print_stats(45)
    print(text.getvalue())


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    one = sub.add_parser("one")
    one.add_argument("--profile", default="dense")
    one.add_argument("--stations", type=int, required=True)
    one.add_argument("--days", type=int, required=True)
    one.add_argument("--seed", type=int, default=42)
    one.add_argument("--keep", action="store_true", help="оставить файл набора в папке datasets")
    lad = sub.add_parser("ladder")
    lad.add_argument("--out", default="../logs2")
    sub.add_parser("profile")
    args = p.parse_args()
    if args.command == "one":
        print(json.dumps(measure_one(args.profile, args.stations, args.days, args.seed, args.keep), ensure_ascii=False))
    elif args.command == "ladder":
        ladder(Path(args.out))
    else:
        profile_functions()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
