"""Шаги для сценариев из папки features (pytest-bdd)."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import time
from pathlib import Path

import pytest
from pytest_bdd import given, parsers, scenarios, then, when

from bdd_support import ROOT, Console

from bikecast.cli import ConsoleApp
from bikecast.dataset import load_dataset
from bikecast.recommend import advise_all, advise_station
from bikecast.service import compare, run_forecast
from generate_dataset import generate, write_dataset

scenarios("../features")

DATASETS = ROOT / "datasets"
BDD_LOG = Path(os.environ.get("BIKECAST_BDD_LOG", ROOT / "bdd_results.jsonl"))
_cache: dict[str, dict] = {}       # расчёт долгий, считаем один раз на набор


# --- загрузка данных ---
@given("приложение запущено")
def app_started(world):
    world["console"] = Console()
    world["app"] = ConsoleApp(world["console"].inp, world["console"].out)


@given(parsers.parse("есть правильный набор данных: {stations:d} станции, {days:d} суток, горизонт {horizon:d} часов"))
def good_dataset(world, stations, days, horizon):
    world["data"] = generate(stations=stations, days=days, seed=7, horizon=horizon)


@given(parsers.parse('набор данных сохранён в файл "{name}"'))
def dataset_saved(world, tmp_path, name):
    write_dataset(world["data"], tmp_path / name)


@when(parsers.parse('я выбираю пункт меню "{item}"'))
def choose_item(world, item):
    world["choice"] = item          # пункт выполнится позже, когда будет ответ на его вопрос


@when(parsers.parse('на вопрос "{prompt}" я ввожу путь к файлу "{name}"'))
def answer_path(world, tmp_path, prompt, name):
    console = world["console"]
    console.answers.append(str(tmp_path / name))
    world["alive"] = world["app"].handle(world["choice"])
    assert console.prompts[-1].strip() == prompt.strip()


@given("в наборе данных станции описаны так:")
def stations_from_table(world, datatable):
    header, *rows = datatable
    stations = []
    for row in rows:
        station = dict(zip(header, row))
        stations.append({"station_id": station["station_id"], "name": "Станция",
                         "capacity": int(station["capacity"]), "bikes_available": int(station["bikes_available"])})
    world["data"]["stations"] = stations


@when("диспетчер загружает этот набор")
def load_this_dataset(world, tmp_path):
    write_dataset(world["data"], tmp_path / "broken.json")
    world["console"].answers.append(str(tmp_path / "broken.json"))
    world["alive"] = world["app"].handle("1")


@when(parsers.parse('диспетчер загружает файл "{name}"'))
def load_missing_file(world, tmp_path, name):
    world["console"].answers.append(str(tmp_path / name))
    world["alive"] = world["app"].handle("1")


@then(parsers.parse('я вижу строку "{line}"'))
def see_line(world, line):
    assert line in world["console"].lines


@then(parsers.parse('я не вижу строк, которые начинаются с "{prefix}"'))
def see_no_lines_with_prefix(world, prefix):
    assert not [text for text in world["console"].lines if text.startswith(prefix)]


@then("загрузка отклонена")
def load_rejected(world):
    assert world["console"].lines[-1].startswith("Ошибка: ")


@then(parsers.parse('в сообщении указано нарушение "{violation}"'))
def message_has_violation(world, violation):
    assert violation in world["console"].lines[-1]


@then(parsers.parse('в сообщении есть слова "{words}"'))
def message_has_words(world, words):
    assert words in world["console"].lines[-1]


@then("данные в приложении не появились")
def no_data_in_app(world):
    assert world["app"].data is None


@then("меню продолжает работать")
def menu_is_alive(world):
    assert world["alive"] is True


# --- советы ---
@given(parsers.parse("станция на {capacity:d} мест, где сейчас {bikes:d} велосипедов"))
def one_station(world, capacity, bikes):
    world["station"] = {"capacity": capacity, "bikes": bikes}


@given(parsers.parse("прогноз аренд {rentals} и возвратов {returns} по часам"))
def station_forecast(world, rentals, returns):
    world["station"]["rentals"] = json.loads(rentals)
    world["station"]["returns"] = json.loads(returns)


@when("диспетчер просит совет по станции")
def ask_one_advice(world):
    s = world["station"]
    world["advice"] = advise_station("S1", s["capacity"], s["bikes"], s["rentals"], s["returns"])


@then(parsers.parse('совет звучит так: "{text}"'))
def advice_text(world, text):
    assert world["advice"].message == f"Станция S1: {text}"


@given("станции и прогнозы на 5 часов:")
def stations_and_forecasts(world, datatable):
    header, *rows = datatable
    world["stations"], world["forecast"] = [], {}
    for row in rows:
        r = dict(zip(header, row))
        world["stations"].append({"station_id": r["станция"], "capacity": int(r["мест"]),
                                  "bikes_available": int(r["велосипедов"])})
        world["forecast"][r["станция"]] = {"rentals": json.loads(r["аренды"]), "returns": json.loads(r["возвраты"])}


@when("диспетчер просит советы по всем станциям")
def ask_all_advices(world):
    world["advices"] = advise_all(world["stations"], world["forecast"])


@then(parsers.parse('станции идут в порядке "{order}"'))
def stations_order(world, order):
    assert [a.station_id for a in world["advices"]] == [s.strip() for s in order.split(",")]


@then(parsers.parse('у станции "{station_id}" срочность "{priority}"'))
def station_priority(world, station_id, priority):
    assert {a.station_id: a.priority for a in world["advices"]}[station_id] == priority


@then(parsers.parse('у станции "{station_id}" срочность не указана'))
def station_without_priority(world, station_id):
    assert {a.station_id: a.priority for a in world["advices"]}[station_id] is None


# --- сравнение алгоритмов под нагрузкой ---
@given("установлены библиотеки LightGBM и CatBoost")
def libraries_installed():
    for name in ("lightgbm", "catboost"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(f"библиотека {name} не установлена")


def dataset_path(name: str) -> Path:
    """Путь к файлу набора. Если файла нет, генерируем его по имени."""
    path = DATASETS / f"{name}.json"
    if not path.exists():
        kind, stations, days = name.split("-")
        profile = {"D": "dense", "S": "sparse"}[kind]
        stations, days = int(stations[1:]), int(days[1:])
        seed = 9 if (stations, days) == (3, 21) else 42
        write_dataset(generate(stations, days, seed, 24, profile=profile), path, compact=True)
    return path


@given(parsers.parse('набор данных "{name}"'))
def named_dataset(world, name):
    world["name"] = name
    world["path"] = dataset_path(name)


@when("аналитик строит прогноз обоими алгоритмами")
def forecast_by_both(world):
    name = world["name"]
    if name not in _cache:
        start = time.perf_counter()
        data = load_dataset(world["path"])
        results = {algorithm: run_forecast(data, algorithm) for algorithm in ("lightgbm", "catboost")}
        comparison = compare(results["lightgbm"], results["catboost"])
        seconds = time.perf_counter() - start
        _cache[name] = {"stations": len(data["stations"]), "results": results, "comparison": comparison, "seconds": seconds}
        with open(BDD_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"name": name, "seconds": round(seconds, 3), "comparison": comparison,
                                "metrics": {a: r.metrics for a, r in results.items()}}, ensure_ascii=False) + "\n")
    world["run"] = _cache[name]


@then("оба прогноза полные и неотрицательные")
def forecasts_are_complete(world):
    run = world["run"]
    for result in run["results"].values():
        assert len(result.forecast) == run["stations"] * 24
        for column in ("rentals", "returns"):
            assert all(math.isfinite(v) and v >= 0 for v in result.forecast[column])


@then("каждый алгоритм точнее наивного прогноза")
def better_than_naive(world):
    for algorithm, result in world["run"]["results"].items():
        for target, m in result.metrics.items():
            assert m["mae"] < m["naive_mae"], f"{algorithm}, {target}: {m}"


@then(parsers.parse("относительное расхождение прогнозов не больше {limit:f}"))
def discrepancy_within(world, limit):
    comparison = world["run"]["comparison"]
    for target in ("rentals", "returns"):
        assert comparison[target]["relative"] <= limit, comparison


@then(parsers.parse("прогнозы алгоритмов расходятся в среднем не больше чем на {limit:f} аренды в час"))
def mean_gap_within(world, limit):
    comparison = world["run"]["comparison"]
    for target in ("rentals", "returns"):
        assert comparison[target]["mean_abs"] <= limit, comparison


@then(parsers.parse("расчёт занимает не больше {limit:d} секунд"))
def fast_enough(world, limit):
    assert world["run"]["seconds"] <= limit
