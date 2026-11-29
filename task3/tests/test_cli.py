"""Консольное меню: ввод подаётся сценарием, вывод собирается в список, расчёт заменён моком."""
from __future__ import annotations

import json
from unittest.mock import Mock

import pandas as pd
import pytest
from hamcrest import assert_that, contains_string, has_item, has_items, not_, starts_with

from bikecast.cli import HELP, MENU, ConsoleApp
from bikecast.service import ForecastResult, run_forecast
from conftest import fake_factory


class Console:
    """Сценарный ввод и накопление вывода."""

    def __init__(self, *answers: str):
        self.answers = list(answers)
        self.lines: list[str] = []

    def inp(self, prompt: str) -> str:
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)

    def out(self, text: str) -> None:
        self.lines.append(text)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def fake_forecast(data: dict, algorithm: str) -> ForecastResult:
    return run_forecast(data, algorithm, fake_factory)


def make_app(dataset, *answers, forecast=fake_forecast) -> tuple[ConsoleApp, Console]:
    console = Console(*answers)
    app = ConsoleApp(console.inp, console.out, forecast)
    app.data = dataset
    return app, console


@pytest.fixture
def input_file(tmp_path, dataset):
    path = tmp_path / "input.json"
    path.write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")
    return path


# ------------------------------------------------------------------ загрузка
def test_load_reads_file_and_resets_results(dataset, input_file):
    app, console = make_app(None, str(input_file))
    app.results = {"lightgbm": object()}
    app.load()
    assert app.data["stations"] == dataset["stations"]
    assert app.results == {}
    assert_that(console.text, contains_string("станций 2"))
    assert_that(console.text, contains_string("горизонт 6 ч"))


def test_load_error_is_reported_and_menu_continues(tmp_path):
    app, console = make_app(None, str(tmp_path / "нет.json"))
    assert app.handle("1") is True
    assert_that(console.lines[-1], starts_with("Ошибка: "))
    assert app.data is None


@pytest.mark.parametrize("choice", ["2", "3", "4", "5", "6"])
def test_actions_require_loaded_data(choice):
    app, console = make_app(None)
    assert app.handle(choice) is True
    assert console.lines == ["Сначала загрузите данные (пункт 1)."]


@pytest.mark.parametrize("choice", ["7", "8"])
def test_output_requires_forecast(dataset, choice):
    app, console = make_app(dataset)
    app.handle(choice)
    assert console.lines == ["Сначала постройте прогноз (пункты 4-6)."]


# ------------------------------------------------------------------ ручной ввод
def test_set_bikes_changes_station(dataset):
    app, console = make_app(dataset, "S002", " 7 ")
    app.set_bikes()
    assert dataset["stations"][1]["bikes_available"] == 7
    assert_that(console.lines, has_item("Станция S002: велосипедов 7"))


def test_set_bikes_unknown_station(dataset):
    app, console = make_app(dataset, "S999")
    app.set_bikes()
    assert console.lines == ["Такой станции нет в данных."]


@pytest.mark.parametrize("raw", ["-1", "1000", "много", "", "2.5", "--5", "²"])
def test_set_bikes_rejects_bad_value(dataset, raw):
    before = dataset["stations"][0]["bikes_available"]
    app, console = make_app(dataset, "S001", raw)
    app.set_bikes()
    assert dataset["stations"][0]["bikes_available"] == before
    assert_that(console.lines[-1], contains_string("значение не изменено"))


def test_set_bikes_accepts_boundaries(dataset):
    capacity = dataset["stations"][0]["capacity"]
    for raw, expected in (("0", 0), (str(capacity), capacity)):
        app, _ = make_app(dataset, "S001", raw)
        app.set_bikes()
        assert dataset["stations"][0]["bikes_available"] == expected


def test_set_horizon_changes_value_and_drops_old_results(dataset):
    app, console = make_app(dataset, "12")
    app.results = {"lightgbm": object()}
    app.set_horizon()
    assert dataset["horizon_hours"] == 12
    assert app.results == {}
    assert console.lines == ["Горизонт прогноза: 12 ч"]


@pytest.mark.parametrize("raw", ["0", "25", "сутки", "--5"])
def test_set_horizon_rejects_bad_value(dataset, raw):
    app, console = make_app(dataset, raw)
    kept = {"lightgbm": object()}
    app.results = dict(kept)
    app.set_horizon()
    assert dataset["horizon_hours"] == 6
    assert app.results.keys() == kept.keys()            # прежние прогнозы остаются в силе
    assert_that(console.lines[-1], contains_string("значение не изменено"))


# ------------------------------------------------------------------ расчёт
def test_forecast_calls_service_and_prints_metrics(dataset):
    result = ForecastResult("lightgbm", 6, pd.DataFrame(), train_seconds=1.26, metrics={
        "rentals": {"mae": 1.234, "naive_mae": 2.0, "improvement_pct": 38.3},
        "returns": {"mae": 0.5, "naive_mae": 1.0, "improvement_pct": 50.0}})
    service = Mock(return_value=result)
    app, console = make_app(dataset, forecast=service)

    app.handle("4")

    service.assert_called_once_with(dataset, "lightgbm")
    assert app.results == {"lightgbm": result}
    assert_that(console.lines, has_items(
        "Расчёт алгоритмом lightgbm...",
        "  rentals: MAE 1.23 (наивный прогноз 2.00), улучшение 38.3 %",
        "  returns: MAE 0.50 (наивный прогноз 1.00), улучшение 50.0 %",
        "  время обучения 1.3 с"))


def test_forecast_prints_placeholder_for_undefined_metric(dataset):
    """Наивная ошибка равна нулю - улучшение не определено, вместо числа печатается 'н/д'."""
    result = ForecastResult("lightgbm", 6, pd.DataFrame(), metrics={
        "rentals": {"mae": 0.0, "naive_mae": 0.0, "improvement_pct": None}})
    app, console = make_app(dataset, forecast=Mock(return_value=result))
    app.handle("4")
    assert_that(console.lines, has_item("  rentals: MAE 0.00 (наивный прогноз 0.00), улучшение н/д %"))


def test_compare_on_zero_demand_agrees(dataset):
    def zero(data, algorithm):
        result = fake_forecast(data, algorithm)
        result.forecast[["rentals", "returns"]] = 0.0
        return result

    app, console = make_app(dataset, forecast=zero)
    app.handle("6")
    assert console.lines[-1] == "Алгоритмы согласуются."


def test_menu_item_5_uses_catboost(dataset):
    service = Mock(side_effect=fake_forecast)
    app, _ = make_app(dataset, forecast=service)
    app.handle("5")
    service.assert_called_once_with(dataset, "catboost")
    assert list(app.results) == ["catboost"]


def test_compare_runs_missing_algorithm_only(dataset):
    service = Mock(side_effect=fake_forecast)
    app, console = make_app(dataset, forecast=service)
    app.handle("4")
    app.handle("6")
    assert [c.args[1] for c in service.call_args_list] == ["lightgbm", "catboost"]   # lightgbm не пересчитан
    assert_that(console.lines, has_item("Алгоритмы согласуются."))
    assert_that(console.text, contains_string("rentals: среднее расхождение 0.00, относительное 0.0 %"))


def test_compare_reports_disagreement(dataset):
    def biased(data, algorithm):
        result = fake_forecast(data, algorithm)
        if algorithm == "catboost":
            result.forecast["rentals"] = result.forecast["rentals"] * 3 + 5
        return result

    app, console = make_app(dataset, forecast=biased)
    app.handle("6")
    assert console.lines[-1] == "Внимание: прогнозы алгоритмов расходятся."
    assert_that(console.lines, not_(has_item("Алгоритмы согласуются.")))


def test_recommendations_are_printed(dataset):
    app, console = make_app(dataset)
    app.handle("4")
    console.lines.clear()
    app.handle("7")
    assert console.lines[0] == "Рекомендации по прогнозу lightgbm:"
    assert len(console.lines) == 1 + len(dataset["stations"])
    assert_that(console.lines[1], starts_with("  Станция "))


def test_save_writes_report(dataset, tmp_path):
    target = tmp_path / "out" / "result.json"
    app, console = make_app(dataset, str(target))
    app.handle("5")
    app.handle("8")
    report = json.loads(target.read_text(encoding="utf-8"))
    assert report["recommendation_basis"] == "catboost"
    assert len(report["recommendations"]) == 2
    assert_that(console.lines[-1], starts_with("Результат сохранён: "))


# ------------------------------------------------------------------ меню
def test_help_and_unknown_item():
    app, console = make_app(None)
    assert app.handle("9") is True
    assert app.handle("42") is True
    assert console.lines == [HELP, "Нет такого пункта. Введите число от 0 до 9."]


def test_exit_item_stops_menu():
    app, console = make_app(None)
    assert app.handle("0") is False
    assert console.lines == ["До свидания."]


def test_run_full_session(dataset, input_file, tmp_path):
    out_file = tmp_path / "result.json"
    console = Console("1", str(input_file), "3", "4", "6", "7", "8", str(out_file), " 0 ")
    ConsoleApp(console.inp, console.out, fake_forecast).run()
    assert console.lines.count(MENU) == 6
    assert console.lines[-1] == "До свидания."
    assert json.loads(out_file.read_text(encoding="utf-8"))["horizon_hours"] == 4


def test_run_stops_at_end_of_input():
    console = Console("9")
    ConsoleApp(console.inp, console.out, fake_forecast).run()
    assert console.lines == [MENU, HELP, MENU]
