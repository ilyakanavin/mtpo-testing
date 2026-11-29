"""Запускает оба фаззера: по три раза на коде с ошибками и по разу на исправном коде. Итог пишет в JSON."""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["fuzz_parse_int", "fuzz_recommend"]
SEEDS = [1, 2, 3]
LIMIT = 60          # секунд на один запуск


def stat(log: str, name: str):
    found = re.findall(rf"stat::{name}:\s+(\d+)", log)
    return int(found[-1]) if found else None


def run(target: str, package: str, seed: int, out: Path) -> dict:
    tag = f"{target}_{package}_s{seed}"
    prefix = out / "crashes" / f"{tag}_"
    env = dict(os.environ, BIKECAST_PKG=package)
    cmd = [sys.executable, f"fuzz/{target}.py", f"-seed={seed}", f"-max_total_time={LIMIT}", "-print_final_stats=1",
           f"-artifact_prefix={prefix}"]
    start = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, errors="replace")
    seconds = time.perf_counter() - start
    log = proc.stdout + proc.stderr
    (out / f"fuzz_{tag}.txt").write_text(" ".join(cmd) + "\n\n" + log, encoding="utf-8")
    progress = re.findall(r"#(\d+)\s+\w+\s+cov: (\d+) ft: (\d+)", log)
    crash = re.search(r"Test unit written to (\S+)", log)
    result = {"target": target, "package": package, "seed": seed, "returncode": proc.returncode, "seconds": round(seconds, 2),
              "executed": stat(log, "number_of_executed_units"), "exec_per_sec": stat(log, "average_exec_per_sec"),
              "peak_rss_mb": stat(log, "peak_rss_mb"), "cov": int(progress[-1][1]) if progress else None,
              "features": int(progress[-1][2]) if progress else None, "crash_file": crash.group(1) if crash else None}
    error = re.findall(r"^(\w+(?:Error|Exception)[^\n]*)$", log, flags=re.M)
    result["exception"] = error[-1] if error else None
    if crash:
        data = Path(crash.group(1)).read_bytes()
        result["crash_hex"] = data.hex()
        again = subprocess.run([sys.executable, f"fuzz/{target}.py", crash.group(1)], cwd=ROOT,
                               env=dict(env, FUZZ_SHOW="1"), capture_output=True, text=True, errors="replace")
        text = again.stdout + again.stderr
        shown = re.findall(r"INPUT: (.*)", text)
        result["crash_input"] = shown[-1] if shown else None
        (out / f"fuzz_{tag}_repro.txt").write_text(text, encoding="utf-8")
    print(f"{tag}: код возврата {proc.returncode}, {result['seconds']} с, запусков {result['executed']}, "
          f"ошибка: {result['exception']}", flush=True)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="../logs3")
    out = Path(p.parse_args().out).resolve()
    (out / "crashes").mkdir(parents=True, exist_ok=True)
    from importlib.metadata import version
    info = {"platform": platform.platform(), "python": platform.python_version(), "atheris": version("atheris"),
            "machine": platform.machine(), "limit_seconds": LIMIT}
    runs = []
    for target in TARGETS:
        for seed in SEEDS:
            runs.append(run(target, "bikecast_defects", seed, out))
        runs.append(run(target, "bikecast", 1, out))
    (out / "20_fuzz.json").write_text(json.dumps({"info": info, "runs": runs}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
