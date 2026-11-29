"""Один запуск одного средства на одном этапе в отдельном процессе.

Отдельный процесс нужен, чтобы честно измерить память и время: библиотека
каждый раз загружается заново, как в настоящей задаче конвейера.
Таблицы этапа читаются из файлов parquet. Результат печатается одной строкой JSON.
"""
import argparse
import importlib
import json
import os
import subprocess
import sys
import time

from bv_rules import COUNTED, STAGE_FRAMES, rule_ids

RUNNERS = {"pandera": "bv_pandera", "dataframely": "bv_dataframely"}
_MARK = "@@RESULT@@"


def _ram_mb(field="VmHWM"):
    """Память процесса из /proc: VmHWM - пик, VmRSS - сейчас. Вне Linux возвращает None."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def measure(stage, tool, folder):
    out = {"stage": stage, "tool": tool}
    ids = rule_ids(stage)
    try:
        t = time.perf_counter()
        runner = importlib.import_module(RUNNERS[tool])
        out["import_ms"] = (time.perf_counter() - t) * 1000
        out["tool_version"] = runner.version()

        import polars as pl
        t = time.perf_counter()
        frames = {name: pl.read_parquet(os.path.join(folder, f"{name}.parquet")) for name in STAGE_FRAMES[stage]}
        out["load_ms"] = (time.perf_counter() - t) * 1000
        out["rows_total"] = sum(frames[n].height for n in COUNTED[stage])

        t = time.perf_counter()
        schemas = runner.build_schemas(stage, frames)
        out["schema_ms"] = (time.perf_counter() - t) * 1000

        ram_before = _ram_mb()
        cpu, t = time.process_time(), time.perf_counter()
        counts, native = runner.validate(schemas, frames, ids)
        out["duration_ms"] = (time.perf_counter() - t) * 1000
        out["cpu_ms"] = (time.process_time() - cpu) * 1000
        out["ram_peak_mb"] = _ram_mb()
        if ram_before is not None:
            out["ram_delta_mb"] = out["ram_peak_mb"] - ram_before

        out["counts"] = {k: int(v) for k, v in counts.items() if v}
        out["unmapped"] = [n for n in native if not n.get("rule")]
        out["status"] = "FAIL" if out["counts"] else "PASS"
    except Exception as exc:  # ошибка самого средства тоже результат: пишем её и идём дальше
        import traceback
        out["status"] = "ERROR"
        out["error_message"] = f"{exc!r}\n{traceback.format_exc()[-1500:]}"
    return out


def run_worker(stage, tool, folder, timeout=1800):
    """Запускает проверку в отдельном процессе и возвращает её результат."""
    here = os.path.dirname(os.path.abspath(__file__))
    proc = subprocess.run([sys.executable, os.path.join(here, "bv_worker.py"),
                           "--stage", stage, "--tool", tool, "--folder", os.path.abspath(folder)],
                          capture_output=True, text=True, timeout=timeout, cwd=here)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_MARK):
            return json.loads(line[len(_MARK):])
    return {"stage": stage, "tool": tool, "status": "ERROR",
            "error_message": (proc.stderr or proc.stdout)[-1500:]}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["E", "T", "L"])
    p.add_argument("--tool", required=True, choices=list(RUNNERS))
    p.add_argument("--folder", required=True)
    a = p.parse_args(argv)
    result = measure(a.stage, a.tool, a.folder)
    sys.stdout.write("\n" + _MARK + json.dumps(result, ensure_ascii=False, default=str) + "\n")


if __name__ == "__main__":
    main()
