#!/bin/bash
# Прогон задания 3: фаззинг (Atheris) и статический анализ (Bandit, SonarQube).
# Запуск:  bash run_task3.sh            (всё)
#          bash run_task3.sh fuzz       (только фаззинг)
#          bash run_task3.sh static     (только статический анализ)
# Нужен запущенный Docker: в нём работает SonarQube.
cd "$(dirname "$0")" || exit 1
STAGE="${1:-all}"
LOGS="$(cd .. && pwd)/logs3"; mkdir -p "$LOGS"
export PYTHONDONTWRITEBYTECODE=1
PY="../../Задание 1/bikecast/.venv/bin/python"
if [ ! -x "$PY" ]; then echo "Не найдено окружение задания 1: $PY"; exit 1; fi
{ "$PY" --version; sw_vers; sysctl -n machdep.cpu.brand_string; sysctl -n hw.memsize; docker --version; } > "$LOGS/01_env.txt" 2>&1

if [ "$STAGE" = "all" ] || [ "$STAGE" = "fuzz" ]; then
  echo "== 1. фаззинг (Atheris), около 3 минут"
  "$PY" -m pip install -q atheris > "$LOGS/10_pip_atheris.txt" 2>&1
  if "$PY" -c "import atheris" 2>> "$LOGS/10_pip_atheris.txt"; then
    echo "native" > "$LOGS/11_fuzz_mode.txt"
    "$PY" fuzz/run_fuzz.py --out "$LOGS" 2>&1 | tee "$LOGS/12_fuzz_run.txt"
  else
    echo "   на macOS Atheris не установился, запускаю его в Docker"
    for PLATFORM in linux/arm64 linux/amd64; do
      echo "docker $PLATFORM" > "$LOGS/11_fuzz_mode.txt"
      docker run --rm --platform "$PLATFORM" -v "$(cd .. && pwd)":/work -w /work/bikecast python:3.12-slim \
        bash -c "pip install -q atheris && python fuzz/run_fuzz.py --out ../logs3" 2>&1 | tee "$LOGS/12_fuzz_run.txt"
      [ -f "$LOGS/20_fuzz.json" ] && break
    done
  fi
fi

if [ "$STAGE" = "all" ] || [ "$STAGE" = "static" ]; then
  echo "== 2. Bandit"
  "$PY" -m pip install -q bandit > "$LOGS/30_pip_bandit.txt" 2>&1
  "$PY" -m bandit --version > "$LOGS/31_bandit_version.txt" 2>&1
  { time "$PY" -m bandit -r bikecast bikecast_defects tools fuzz -f json -o "$LOGS/32_bandit.json"; } > "$LOGS/33_bandit_time.txt" 2>&1
  "$PY" -m bandit -r bikecast bikecast_defects tools fuzz > "$LOGS/34_bandit.txt" 2>&1
  "$PY" -m bandit -r tests tests_bdd -f json -o "$LOGS/35_bandit_tests.json" > /dev/null 2>&1
  tail -12 "$LOGS/34_bandit.txt"

  echo "== 3. SonarQube в Docker (первый раз скачиваются образы, это несколько минут)"
  PORT=9010      # порт 9000 часто занят другими программами
  HOST="http://localhost:$PORT"
  docker rm -f bikecast-sonar > /dev/null 2>&1
  docker run -d --name bikecast-sonar -p "$PORT":9000 sonarqube:community > "$LOGS/40_sonar_start.txt" 2>&1
  if ! docker ps --format "{{.Names}}" | grep -q "^bikecast-sonar$"; then
    echo "   SonarQube не запустился:"; tail -3 "$LOGS/40_sonar_start.txt"; exit 1
  fi
  echo "   жду, пока сервер запустится"
  for i in $(seq 1 120); do
    STATUS="$(curl -s "$HOST/api/system/status" | sed -n 's/.*"status":"\([A-Z_]*\)".*/\1/p')"
    [ "$STATUS" = "UP" ] && break
    sleep 5
  done
  echo "   состояние сервера: $STATUS"
  curl -s "$HOST/api/system/status" > "$LOGS/41_sonar_status.json"
  # у нового сервера учётная запись admin/admin; пароль сразу меняется на случайный и нигде не сохраняется
  NEWPASS="$("$PY" -c "import secrets; print('Bk' + secrets.token_urlsafe(18) + '!9a')")"
  curl -s -u admin:admin -X POST "$HOST/api/users/change_password" \
    --data-urlencode "login=admin" --data-urlencode "previousPassword=admin" --data-urlencode "password=$NEWPASS" > "$LOGS/42_sonar_password.txt" 2>&1
  TOKEN="$(curl -s -u "admin:$NEWPASS" -X POST "$HOST/api/user_tokens/generate" --data-urlencode "name=bikecast-$(date +%s)" \
    | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')"
  if [ -z "$TOKEN" ]; then echo "   не удалось получить токен SonarQube, см. $LOGS/42_sonar_password.txt"; fi
  echo "   анализ проекта"
  { time docker run --rm -e SONAR_HOST_URL="http://host.docker.internal:$PORT" -e SONAR_TOKEN="$TOKEN" \
      -v "$PWD":/usr/src sonarsource/sonar-scanner-cli \
      -Dsonar.projectKey=bikecast -Dsonar.projectName=bikecast \
      -Dsonar.sources=bikecast,bikecast_defects,tools,fuzz -Dsonar.tests=tests,tests_bdd \
      -Dsonar.python.version=3.12 -Dsonar.sourceEncoding=UTF-8 -Dsonar.scm.disabled=true \
      -Dsonar.working.directory=/tmp/scannerwork; } > "$LOGS/43_sonar_scan.txt" 2>&1
  grep -E "EXECUTION|ANALYSIS SUCCESSFUL|ERROR" "$LOGS/43_sonar_scan.txt" | head -5
  echo "   жду, пока сервер обработает отчёт"
  for i in $(seq 1 60); do
    ACT="$(curl -s -u "$TOKEN:" "$HOST/api/ce/component?component=bikecast")"
    echo "$ACT" > "$LOGS/44_sonar_ce.json"
    echo "$ACT" | grep -q '"queue":\[\]' && echo "$ACT" | grep -q '"status":"SUCCESS"' && break
    sleep 3
  done
  "$PY" tools/sonar_export.py "$HOST" "$TOKEN" bikecast "$LOGS/45_sonar.json"
  docker rm -f bikecast-sonar > /dev/null 2>&1
fi
rm -rf .scannerwork
echo done > "$LOGS/DONE"
echo "== готово, журналы в папке logs3"
