#!/bin/bash
# Прогон задания 2: BDD-тесты, нагрузочные эксперименты, сравнение с модульными тестами.
# Запуск:  bash run_task2.sh        (всё, около получаса)
#          bash run_task2.sh bdd    (без нагрузочных экспериментов)
cd "$(dirname "$0")" || exit 1
STAGE="${1:-all}"
LOGS="../logs2"; mkdir -p "$LOGS"
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES PYTHONDONTWRITEBYTECODE=1
PY="../../Задание 1/bikecast/.venv/bin/python"
if [ ! -x "$PY" ]; then echo "Не найдено окружение задания 1: $PY"; exit 1; fi

echo "== 1. установка pytest-bdd"
"$PY" -m pip install -q pytest-bdd > "$LOGS/00_pip.txt" 2>&1
"$PY" -m pip freeze > "$LOGS/01_versions.txt" 2>&1
{ "$PY" --version; sw_vers; sysctl -n machdep.cpu.brand_string; sysctl -n hw.memsize; } >> "$LOGS/01_versions.txt" 2>&1

echo "== 2. быстрые BDD-сценарии (загрузка данных и советы)"
"$PY" -m pytest tests_bdd -m "not load" -v -p no:cacheprovider --durations=0 > "$LOGS/10_bdd_fast.txt" 2>&1
tail -1 "$LOGS/10_bdd_fast.txt"

if [ "$STAGE" = "all" ]; then
  echo "== 3. нагрузочные эксперименты (самая долгая часть)"
  "$PY" tools/loadtest.py ladder --out "$LOGS" 2> "$LOGS/50_loadtest_err.txt"
fi

echo "== 4. BDD-сценарии сравнения алгоритмов, включая максимальные наборы"
"$PY" - "$LOGS/51_loadtest.json" <<'PYEOF'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1])
if p.exists():
    stations, days = json.loads(p.read_text(encoding="utf-8"))["max_rung"]
    f = pathlib.Path("features/compare_algorithms.feature")
    text = f.read_text(encoding="utf-8")
    for kind in "DS":
        text = text.replace(f"| {kind}-MAX       |", f"| {kind}-S{stations:03d}-D{days:03d} |")
    f.write_text(text, encoding="utf-8")
PYEOF
rm -f "$LOGS/61_bdd_results.jsonl"
export BIKECAST_BDD_LOG="$LOGS/61_bdd_results.jsonl"
{ time "$PY" -m pytest tests_bdd -m load -v -p no:cacheprovider --durations=0; } > "$LOGS/60_bdd_load.txt" 2>&1
tail -4 "$LOGS/60_bdd_load.txt" | head -1

echo "== 5. модульные тесты для сравнения"
{ time "$PY" -m pytest -m ml -v -p no:cacheprovider --durations=0; } > "$LOGS/70_unit_ml.txt" 2>&1
{ time "$PY" -m pytest -m "not ml" -q -p no:cacheprovider; } > "$LOGS/71_unit_fast.txt" 2>&1
{ time "$PY" -m pytest tests_bdd -m "not load" -q -p no:cacheprovider; } > "$LOGS/72_bdd_fast_time.txt" 2>&1
{ time "$PY" -m pytest tests/test_ep_validation.py tests/test_branch_recommend.py -q -p no:cacheprovider; } > "$LOGS/73_unit_same_modules.txt" 2>&1
"$PY" - > "$LOGS/74_unit_values.json" 2>&1 <<'PYEOF'
# тот же расчёт, что в модульном тесте tests/test_algorithms_real.py
import json, sys, time
sys.path.insert(0, "tools")
from generate_dataset import generate
from bikecast.service import compare, run_forecast
start = time.perf_counter()
data = generate(stations=3, days=21, seed=9, horizon=24)
results = {a: run_forecast(data, a) for a in ("lightgbm", "catboost")}
print(json.dumps({"seconds": round(time.perf_counter() - start, 3), "comparison": compare(results["lightgbm"], results["catboost"]),
                  "metrics": {a: r.metrics for a, r in results.items()}}, ensure_ascii=False, indent=1))
PYEOF
ls -l datasets > "$LOGS/80_datasets.txt" 2>&1
echo done > "$LOGS/DONE"
echo "== готово, журналы в папке logs2"
