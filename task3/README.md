# bikecast — прогноз спроса на станциях велопроката

Консольное приложение для курса «Методы тестирования ПО» (задание 1). Основано на
прототипе выпускной работы: из него взяты построение признаков, метрики и две модели
градиентного бустинга. Приложение по истории аренд и возвратов прогнозирует спрос на
ближайшие часы двумя конкурирующими алгоритмами (LightGBM и CatBoost), сверяет их
прогнозы между собой и выдаёт рекомендации: куда довезти и откуда вывезти велосипеды.

## Установка

Нужен Python 3.11 или новее.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt          # для запуска (numpy, pandas, scikit-learn, lightgbm, catboost)
    pip install -r requirements-dev.txt      # для тестов

## Запуск

Меню:

    python -m bikecast

Пакетный режим (без меню):

    python -m bikecast --input examples/input_demo.json --output result.json
    python -m bikecast --input examples/input_demo.json --algorithm lightgbm

Пункты меню: 1 — загрузить JSON-файл, 2 — ввести число велосипедов на станции вручную,
3 — задать горизонт прогноза, 4 — прогноз LightGBM, 5 — прогноз CatBoost, 6 — сравнить
алгоритмы, 7 — показать рекомендации, 8 — сохранить результат в JSON, 9 — справка, 0 — выход.

## Формат входного файла

    {
      "city": "Демонстрационный город",
      "horizon_hours": 24,
      "stations": [
        {"station_id": "S001", "name": "Центральная", "capacity": 30, "bikes_available": 12}
      ],
      "observations": [
        {"station_id": "S001", "ts": "2026-06-01T00:00", "rentals": 1, "returns": 0,
         "temperature": 14.2, "precipitation": 0.0}
      ],
      "weather_forecast": [
        {"ts": "2026-06-22T00:00", "temperature": 13.0, "precipitation": 0.0}
      ]
    }

| Поле | Требование |
|---|---|
| `horizon_hours` | целое от 1 до 24 |
| `stations` | непустой список, идентификаторы не повторяются |
| `station_id` | непустая строка не длиннее 32 символов |
| `capacity` | целое от 1 до 100 |
| `bikes_available` | целое от 0 до `capacity` |
| `observations` | непустой список; на каждую станцию не меньше 96 часов; пара «станция, час» не повторяется |
| `ts` | дата и время в формате ISO 8601 с точностью до часа (минуты равны нулю) |
| `rentals`, `returns` | целые от 0 до 200 |
| `temperature` | число от −50 до 50 |
| `precipitation` | число от 0 до 100 |
| `weather_forecast` | необязательный список; если его нет, для будущих часов берётся погода того же часа вчера |

Все нарушения собираются в один список и выводятся вместе с путём к полю.
Размер файла не ограничен: набор любого размера создаёт генератор.

    python tools/generate_dataset.py --stations 50 --days 60 --output big.json

## Формат результата

В файл результата записываются: прогноз аренд и возвратов по станциям и часам для каждого
алгоритма, точность на отложенных часах (MAE, RMSE, сравнение с наивным прогнозом «тот же
час вчера»), расхождение двух алгоритмов и рекомендации по станциям. Пример —
`examples/output_demo.json`.

## Правило рекомендаций

Запас станции на каждый час считается как текущий запас минус прогноз аренд плюс прогноз
возвратов. Если запас опускается ниже нуля — довезти велосипеды; если превышает
вместимость — вывезти. Приоритет «срочно» ставится, когда событие наступит не позже чем
через 3 часа или объём составляет не меньше половины вместимости, иначе — «планово».
Если запас выходит из зоны 20–80 % вместимости, но не за её пределы, станция помечается
«наблюдать».

## Тесты

    pytest                      # все тесты
    pytest -m "not ml"          # быстрые, без обучения моделей
    pytest -m ml                # сверка LightGBM и CatBoost
    coverage run -m pytest -m "not ml" && coverage report
    mutmut run && mutmut results

## Структура

    bikecast/validation.py   проверка входных данных
    bikecast/dataset.py      чтение и запись JSON, почасовая сетка
    bikecast/features.py     признаки (календарь, история спроса, погода)
    bikecast/models.py       LightGBM и CatBoost под общим интерфейсом
    bikecast/metrics.py      MAE, RMSE, расхождение алгоритмов
    bikecast/recommend.py    рекомендации по станциям
    bikecast/service.py      сценарий расчёта и итоговый отчёт
    bikecast/cli.py          меню
    bikecast/__main__.py     точка входа, пакетный режим
    tools/generate_dataset.py  генератор наборов данных
    tests/                   модульные тесты

## Задание 2: сценарии поведения и нагрузочные эксперименты

Что добавлено к приложению из задания 1:

    features/                три файла сценариев на языке Gherkin
    tests_bdd/               шаги сценариев для pytest-bdd
    tools/loadtest.py        нагрузочные эксперименты: время и память по этапам
    datasets/                наборы данных для сценариев и экспериментов
    results/                 результаты прогона на компьютере автора
    run_task2.sh             весь прогон одной командой

Запуск:

    pip install -r requirements-dev.txt
    pytest tests_bdd -m "not load" -v          # сценарии загрузки данных и советов, меньше секунды
    pytest tests_bdd -m "load and not max" -v  # сравнение алгоритмов на маленьких наборах, около 20 секунд
    pytest tests_bdd -m load -v                # то же с максимальными наборами, около 9 минут
    python tools/loadtest.py ladder --out results   # все эксперименты, около 15 минут

Имена наборов: `<тип>-S<станций>-D<суток>`, тип D — плотный (аренды почти каждый час),
S — разреженный (большинство часов без аренд). Например, `D-S060-D090` — плотный набор,
60 станций, 90 суток. Набор любого размера делает генератор:

    python tools/generate_dataset.py --profile sparse --stations 20 --days 45 --compact

## Задание 3: фаззинг и статический анализ

Что добавлено:

    bikecast_defects/        копия пакета bikecast с семью намеренными ошибками (комментарии «ДЕФЕКТ n»)
    fuzz/                    цели для фаззера Atheris и скрипт их запуска
    tools/sonar_export.py    выгрузка результатов из SonarQube
    results/                 результаты прогона на компьютере автора
    run_task3.sh             весь прогон одной командой (нужен запущенный Docker)

Запуск:

    bash run_task3.sh fuzz      # фаззинг в контейнере Docker, около 3 минут
    bash run_task3.sh static    # Bandit и SonarQube

Один фаззер вручную (внутри контейнера python:3.12-slim, после pip install atheris):

    BIKECAST_PKG=bikecast_defects python fuzz/fuzz_parse_int.py -max_total_time=60
