#!/bin/bash
# Полный прогон для отчёта: окружение, тесты, покрытие, сверка алгоритмов, мутационное тестирование.
# Запуск:  bash run_all.sh          (всё)
#          bash run_all.sh mutation (только мутационное тестирование)
cd "$(dirname "$0")" || exit 1
STAGE="${1:-all}"
LOGS="../logs_mac"; mkdir -p "$LOGS"
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES PYTHONDONTWRITEBYTECODE=1
BASE_PY="../../../НИР2/код/bikeshare-forecast/.venv/bin/python"
[ -x "$BASE_PY" ] || BASE_PY="$(command -v python3.12 || command -v python3)"

echo "== 1. окружение"
if [ ! -x .venv/bin/python ]; then "$BASE_PY" -m venv .venv > "$LOGS/00_venv.txt" 2>&1; fi
.venv/bin/python -m pip install -q --upgrade pip >> "$LOGS/00_venv.txt" 2>&1
.venv/bin/python -m pip install -q -r requirements-dev.txt >> "$LOGS/00_venv.txt" 2>&1
.venv/bin/python -m pip freeze > "$LOGS/01_versions.txt" 2>&1
{ .venv/bin/python --version; sw_vers; sysctl -n machdep.cpu.brand_string; } >> "$LOGS/01_versions.txt" 2>&1
PY=.venv/bin/python

if [ "$STAGE" = "all" ]; then
  echo "== 2. быстрые тесты и покрытие"
  $PY -m pytest -m "not ml" -v -p no:cacheprovider > "$LOGS/10_pytest_fast.txt" 2>&1
  $PY -m coverage run -m pytest -m "not ml" -q -p no:cacheprovider > "$LOGS/11_coverage_run.txt" 2>&1
  $PY -m coverage report > "$LOGS/12_coverage_report.txt" 2>&1
  $PY -m coverage json -o "$LOGS/12_coverage.json" >> "$LOGS/11_coverage_run.txt" 2>&1

  for t in ep_validation bva_validation branch_recommend mcdc_recommend; do
    $PY -m coverage run -m pytest "tests/test_$t.py" -q -p no:cacheprovider > /dev/null 2>&1
    $PY -m coverage report --include="bikecast/validation.py,bikecast/recommend.py" > "$LOGS/13_cov_$t.txt" 2>&1
  done
  $PY -m coverage run -m pytest -q -p no:cacheprovider > "$LOGS/14_coverage_full_run.txt" 2>&1
  $PY -m coverage report > "$LOGS/14_coverage_full_report.txt" 2>&1

  echo "== 3. тесты с LightGBM и CatBoost"
  $PY -m pytest -m ml -v -p no:cacheprovider --durations=0 > "$LOGS/20_pytest_ml.txt" 2>&1

  echo "== 4. демонстрационный расчёт"
  { time $PY -m bikecast --input examples/input_demo.json --output examples/output_demo.json; } > "$LOGS/30_batch.txt" 2>&1
  printf '9\n1\nexamples/input_demo.json\n2\nS003\n2\n3\n12\n6\n7\n8\n%s\n0\n' "$LOGS/31_menu_result.json" \
    | $PY -m bikecast > "$LOGS/31_menu_session.txt" 2>&1
  $PY tools/generate_dataset.py --stations 40 --days 60 --output "$LOGS/big.json" > "$LOGS/32_big.txt" 2>&1
  { time $PY -m bikecast --input "$LOGS/big.json" --output "$LOGS/big_result.json" --algorithm lightgbm; } >> "$LOGS/32_big.txt" 2>&1
  ls -l "$LOGS/big.json" >> "$LOGS/32_big.txt"
fi

echo "== 5. мутационное тестирование (несколько минут)"
TAG="$(date +%H%M%S)"
rm -rf mutants
$PY -m mutmut --version > "$LOGS/40_mutmut_version.txt" 2>&1
{ time $PY -m mutmut run; } > "$LOGS/41_mutmut_run_$TAG.txt" 2>&1
$PY -m mutmut results > "$LOGS/42_mutmut_results_$TAG.txt" 2>&1
$PY -m mutmut results --all true > "$LOGS/42_mutmut_results_all_$TAG.txt" 2>&1
$PY -m mutmut export-cicd-stats > "$LOGS/43_mutmut_stats_$TAG.txt" 2>&1
cp mutants/mutmut-cicd-stats.json "$LOGS/43_mutmut_stats_$TAG.json" 2>/dev/null
: > "$LOGS/44_mutmut_survivors_$TAG.txt"
grep -v ": killed" "$LOGS/42_mutmut_results_$TAG.txt" | sed 's/:.*//' | sed 's/^ *//' | grep "__mutmut_" | while read -r name; do
  echo "##### $name" >> "$LOGS/44_mutmut_survivors_$TAG.txt"
  $PY -m mutmut show "$name" >> "$LOGS/44_mutmut_survivors_$TAG.txt" 2>&1
done
: > "$LOGS/46_mutmut_classify_priority_$TAG.txt"
grep "x_classify_priority__mutmut_" "$LOGS/42_mutmut_results_all_$TAG.txt" | sed 's/^ *//' | while IFS=: read -r name status; do
  echo "##### $name |$status" >> "$LOGS/46_mutmut_classify_priority_$TAG.txt"
  $PY -m mutmut show "$name" >> "$LOGS/46_mutmut_classify_priority_$TAG.txt" 2>&1
done
echo "$TAG" > "$LOGS/DONE_$STAGE"
echo "== готово, журналы в папке logs_mac"
