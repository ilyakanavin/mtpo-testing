"""Тесты, добавленные по итогам мутационного тестирования.

Каждый тест убивает мутантов, выживших при первом прогоне mutmut: в комментариях
указано, какая замена в коде оставалась незамеченной.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pandas as pd
import pytest
from hamcrest import assert_that, contains_string, equal_to, has_entries, not_

from bikecast import service
from bikecast.__main__ import build_parser, run_batch
from bikecast.cli import ConsoleApp, fmt
from bikecast.dataset import demand_frame, save_json, stations_frame
from bikecast.errors import AlgorithmUnavailable, ValidationError
from bikecast.features import build_frame, history_block
from bikecast.metrics import discrepancy, mae
from bikecast.models import DemandForecaster, make_regressor
from bikecast.recommend import advise_all, advise_station, stock_trajectory
from bikecast.service import ForecastResult, _num, build_report, compare, evaluate, run_forecast
from bikecast.validation import parse_hour, validate_dataset
from conftest import fake_factory


# ------------------------------------------------------------------ metrics
def test_length_mismatch_message_is_exact():
    with pytest.raises(ValueError, match=r"^Массивы должны быть одной длины$"):
        mae([1.0, 2.0], [1.0])


def test_discrepancy_relative_uses_mean_level():
    """Замена level > 0 на level > 1: уровень между 0 и 1 должен давать число, а не nan."""
    d = discrepancy([0.5], [1.0])
    assert d["relative"] == pytest.approx(0.5 / 0.75)


def test_discrepancy_with_zero_level_and_nonzero_difference_is_nan():
    """Замены level >= 0 и nan -> None: при нулевом уровне относительное расхождение не определено."""
    d = discrepancy([-1.0], [1.0])
    assert d["mean_abs"] == 2.0
    assert isinstance(d["relative"], float) and math.isnan(d["relative"])


# ------------------------------------------------------------------ service
def test_num_rounds_to_four_digits_by_default():
    assert _num(1.23456789) == 1.2346
    assert _num(1.23456789, 2) == 1.23
    assert _num(float("nan")) is None


def test_to_dict_rows_are_exact():
    """Замены ключей rentals/returns и числа знаков округления."""
    ts = pd.to_datetime(["2026-06-07T00:00", "2026-06-07T01:00"])
    forecast = pd.DataFrame({"station_id": "S001", "ts": ts, "rentals": [1.23456, 2.0], "returns": [0.98765, 3.0]})
    payload = ForecastResult("lightgbm", 2, forecast, {"m": 1}, train_seconds=1.23456).to_dict()
    assert payload == {
        "metrics": {"m": 1}, "train_seconds": 1.235,
        "forecast": [{"station_id": "S001", "ts": "2026-06-07T00:00", "rentals": 1.23, "returns": 0.99},
                     {"station_id": "S001", "ts": "2026-06-07T01:00", "rentals": 2.0, "returns": 3.0}]}


def test_evaluate_trains_before_cutoff_and_tests_at_cutoff(dataset):
    """Замены диапазона шагов, строгого сравнения с границей обучения и момента прогноза."""
    demand = demand_frame(dataset)
    cutoff = demand["ts"].max() - pd.Timedelta(hours=6)
    with patch("bikecast.service.build_frame", wraps=build_frame) as spy:
        evaluate(demand, "lightgbm", 6, fake_factory)
    train_call, test_call = spy.call_args_list
    assert list(train_call.args[1]) == [1, 2, 3, 4, 5, 6]
    assert train_call.args[0]["ts"].max() == cutoff                 # граница входит в обучение
    assert test_call.kwargs["origins"] == [cutoff]                  # проверка - от границы вперёд


def test_evaluate_test_frame_covers_exactly_the_hidden_hours(dataset):
    regressor = Mock()
    regressor.predict.side_effect = lambda X: np.zeros(len(X))
    evaluate(demand_frame(dataset), "lightgbm", 6, lambda name: regressor)
    X = regressor.predict.call_args.args[0]
    assert len(X) == 2 * 6                                          # 2 станции на 6 скрытых часов
    assert sorted(X["horizon"].unique()) == [1, 2, 3, 4, 5, 6]


def test_evaluate_rounds_improvement_to_two_digits(dataset):
    with patch("bikecast.service.improvement", return_value=12.34567):
        metrics, _ = evaluate(demand_frame(dataset), "lightgbm", 6, fake_factory)
    assert metrics["rentals"]["improvement_pct"] == 12.35
    assert metrics["returns"]["improvement_pct"] == 12.35


def test_run_forecast_uses_weather_forecast_from_file(dataset):
    """Замена future_weather=... на None: прогноз погоды из файла должен доходить до признаков."""
    dataset["weather_forecast"] = [{"ts": "2026-06-07T00:00", "temperature": -40.0, "precipitation": 77.0}]
    with patch("bikecast.service.build_frame", wraps=build_frame) as spy:
        run_forecast(dataset, "lightgbm", fake_factory)
    future_call = spy.call_args_list[-1]
    weather = future_call.kwargs["future_weather"]
    assert future_call.kwargs["require_target"] is False
    assert weather.loc[0, "temperature"] == -40.0 and weather.loc[0, "precipitation"] == 77.0


def test_run_forecast_sums_training_time(dataset):
    """Замены суммы времени на разность и на значение по умолчанию; часы подменены счётчиком."""
    with patch("bikecast.models.time.perf_counter", side_effect=itertools.count(0.0, 1.0)):
        result = run_forecast(dataset, "lightgbm", fake_factory)
    assert result.train_seconds == 2.0          # два обучения по одной "секунде": оценка и итоговая модель


def test_build_report_compares_first_algorithm_with_second(dataset):
    a = run_forecast(dataset, "lightgbm", fake_factory)
    b = run_forecast(dataset, "catboost", fake_factory)
    b.forecast["rentals"] = b.forecast["rentals"] + 2.0
    report = build_report(dataset, {"lightgbm": a, "catboost": b})
    assert report["comparison"]["rentals"]["mean_abs"] == 2.0
    assert report["comparison"]["algorithms"] == ["lightgbm", "catboost"]


def test_build_report_city_defaults_to_empty_string(dataset):
    del dataset["city"]
    report = build_report(dataset, {"lightgbm": run_forecast(dataset, "lightgbm", fake_factory)})
    assert report["city"] == ""


def test_build_report_error_message_is_exact(dataset):
    with pytest.raises(ValueError, match=r"^Нет результатов расчёта$"):
        build_report(dataset, {})


# ------------------------------------------------------------------ models
@pytest.mark.parametrize("name", ["lightgbm", "catboost"])
def test_missing_library_message_is_exact(name):
    with patch.dict(sys.modules, {name: None}):
        with pytest.raises(AlgorithmUnavailable, match=rf"^Библиотека {name} не установлена$"):
            make_regressor(name)


@pytest.mark.parametrize("name", ["lightgbm", "catboost"])
def test_library_failure_is_reported_as_unavailable(name):
    """Дефект, найденный при запуске на реальных библиотеках: LightGBM без scikit-learn бросал
    собственное исключение, и меню завершалось аварийно."""
    broken = MagicMock()
    broken.LGBMRegressor.side_effect = RuntimeError("scikit-learn is required")
    broken.CatBoostRegressor.side_effect = RuntimeError("нет ядра")
    with patch.dict(sys.modules, {name: broken}):
        with pytest.raises(AlgorithmUnavailable, match=rf"^Алгоритм {name} недоступен: "):
            make_regressor(name)


def test_forecaster_messages_and_initial_state(dataset):
    frame = build_frame(demand_frame(dataset), [1])
    forecaster = DemandForecaster("lightgbm", fake_factory)
    assert forecaster.train_seconds == 0.0
    with pytest.raises(RuntimeError, match=r"^Модель не обучена$"):
        forecaster.predict(frame)
    with pytest.raises(ValueError, match=r"^Нет строк для обучения$"):
        forecaster.fit(frame.iloc[0:0])


def test_fit_measures_elapsed_time(dataset):
    frame = build_frame(demand_frame(dataset), [1])
    with patch("bikecast.models.time.perf_counter", side_effect=[10.0, 12.5]):
        forecaster = DemandForecaster("lightgbm", fake_factory).fit(frame)
    assert forecaster.train_seconds == 2.5


def test_missing_feature_is_replaced_by_minus_one(dataset):
    """Замена маркера пропуска -1.0 на +1.0."""
    frame = build_frame(demand_frame(dataset), [1]).reset_index(drop=True)
    frame.loc[0, "r_last1"] = np.nan
    regressor = Mock()
    DemandForecaster("lightgbm", lambda name: regressor).fit(frame)
    X = regressor.fit.call_args.args[0]
    assert X.loc[0, "r_last1"] == -1.0


# ------------------------------------------------------------------ dataset
def test_stations_frame_keeps_names_and_defaults_to_id(dataset):
    del dataset["stations"][1]["name"]
    frame = stations_frame(dataset)
    assert list(frame["name"]) == ["Центральная", "S002"]


def test_demand_frame_has_exact_columns_and_index(dataset):
    frame = demand_frame(dataset)
    assert list(frame.columns) == ["station_id", "ts", "rentals", "returns", "temperature", "precipitation"]
    assert list(frame.index) == list(range(len(frame)))
    assert frame["rentals"].dtype == "float64"


def test_save_json_format_and_nested_directory(tmp_path):
    """Замены отступа, ensure_ascii и создания вложенных каталогов."""
    target = tmp_path / "a" / "b" / "результат.json"
    save_json(target, {"город": "Тверь", "n": [1]})
    assert target.read_bytes() == '{\n  "город": "Тверь",\n  "n": [\n    1\n  ]\n}'.encode("utf-8")


def test_save_json_always_writes_utf8(tmp_path):
    """Замена encoding="utf-8" на значение по умолчанию: кодировка не должна зависеть от системы."""
    with patch("bikecast.dataset.open", create=True) as fake_open:
        fake_open.return_value.__enter__.return_value.write = lambda text: None
        save_json(tmp_path / "x.json", {})
    assert fake_open.call_args.kwargs["encoding"].lower() == "utf-8"
    assert fake_open.call_args.args[1] == "w"


# ------------------------------------------------------------------ features
def test_build_frame_error_message_and_index(dataset):
    demand = demand_frame(dataset)
    with pytest.raises(ValueError, match=r"^Горизонты должны быть положительными$"):
        build_frame(demand, [0])
    frame = build_frame(demand, [1, 2])
    assert list(frame.index) == list(range(len(frame)))
    assert "index" not in frame.columns and "level_0" not in frame.columns
    assert frame["is_weekend"].dtype.kind == "i"


def test_history_mean24_uses_exactly_24_hours():
    """Замена окна 24 на 25: среднее считается по последним 24 часам, включая текущий."""
    ts = pd.date_range("2026-06-01", periods=30, freq="h")
    d = pd.DataFrame({"station_id": "S1", "ts": ts, "rentals": [100.0] + [0.0] * 29})
    block = history_block(d, "rentals", "r")
    assert block["r_mean24"].iloc[23] == pytest.approx(100.0 / 24)
    assert block["r_mean24"].iloc[24] == 0.0                # выброс первого часа вышел из окна
    assert list(block.index) == list(d.index)


def test_history_is_computed_per_station_in_original_order():
    """Замены параметров группировки: ряды двух станций не должны смешиваться."""
    ts = list(pd.date_range("2026-06-01", periods=3, freq="h"))
    d = pd.DataFrame({"station_id": ["B"] * 3 + ["A"] * 3, "ts": ts * 2,
                      "rentals": [10.0, 20.0, 30.0, 1.0, 2.0, 3.0]})
    block = history_block(d, "rentals", "r")
    assert list(block["r_mean6"]) == [10.0, 15.0, 20.0, 1.0, 1.5, 2.0]
    assert list(block["r_last1"]) == [10.0, 20.0, 30.0, 1.0, 2.0, 3.0]


def test_future_weather_does_not_replace_known_weather(dataset):
    """Замены в drop_duplicates: для часа с известной погодой берётся факт, а не прогноз."""
    demand = demand_frame(dataset)
    last = demand["ts"].max()
    known = float(demand.loc[demand["ts"] == last, "temperature"].iloc[0])
    future = pd.DataFrame({"ts": [last, last + pd.Timedelta(hours=1)],
                           "temperature": [-33.0, -44.0], "precipitation": [55.0, 66.0]})
    frame = build_frame(demand, [1], origins=[last - pd.Timedelta(hours=1), last],
                        require_target=False, future_weather=future)
    by_target = frame.set_index(["station_id", "target_ts"])["temperature"]
    assert by_target[("S001", last)] == known
    assert by_target[("S001", last + pd.Timedelta(hours=1))] == -44.0
    assert len(frame) == 4


# ------------------------------------------------------------------ recommend
def test_trajectory_error_message_is_exact():
    with pytest.raises(ValueError, match=r"^Прогнозы аренд и возвратов должны быть одной длины$"):
        stock_trajectory(1, [1], [])


def test_empty_forecast_advice_is_complete():
    advice = advise_station("S7", 30, 10, [], [])
    assert advice.to_dict() == {"station_id": "S7", "action": "ok", "priority": None, "hours_to_event": None,
                                "amount": 0, "message": "Станция S7: прогноз пуст, действий не требуется"}


@pytest.mark.parametrize("bikes, action", [(15, "ok"), (4, "watch")])
def test_no_event_means_zero_amount(bikes, action):
    advice = advise_station("S1", 30, bikes, [0], [0])
    assert (advice.action, advice.amount, advice.hours_to_event) == (action, 0, None)


def test_advise_all_priority_beats_identifier():
    """Замены весов сортировки: срочная станция идёт первой, плановая - раньше спокойной, даже если
    по идентификатору порядок обратный."""
    stations = [{"station_id": "A", "capacity": 30, "bikes_available": 15},     # спокойная
                {"station_id": "B", "capacity": 40, "bikes_available": 3},      # плановая
                {"station_id": "C", "capacity": 30, "bikes_available": 1}]      # срочная
    forecast = {"A": {"rentals": [1] * 5, "returns": [1] * 5},
                "B": {"rentals": [0, 0, 0, 0, 5], "returns": [0] * 5},
                "C": {"rentals": [6, 0, 0, 0, 0], "returns": [0] * 5}}
    assert [a.station_id for a in advise_all(stations, forecast)] == ["C", "B", "A"]


# ------------------------------------------------------------------ errors
def make_errors(n: int) -> list[tuple[str, str]]:
    return [(f"p{i}", "c") for i in range(n)]


def test_validation_error_message_with_five_errors():
    assert str(ValidationError(make_errors(5))) == "Данные не прошли проверку: p0: c; p1: c; p2: c; p3: c; p4: c"


def test_validation_error_message_with_six_errors():
    assert str(ValidationError(make_errors(6))) == \
        "Данные не прошли проверку: p0: c; p1: c; p2: c; p3: c; p4: c (и ещё 1)"


# ------------------------------------------------------------------ validation
def test_parse_hour_rejects_seconds_and_microseconds():
    """Замена or на and в проверке 'целый час'."""
    assert parse_hour("2026-06-01T08:00:30") is None
    assert parse_hour("2026-06-01T08:00:00.000500") is None
    assert parse_hour("2026-06-01T08:00:00") is not None


def test_dataset_root_error_path():
    with pytest.raises(ValidationError) as info:
        validate_dataset([])
    assert info.value.errors == [("$", "not_object")]


def test_dataset_checks_weather_forecast(dataset):
    dataset["weather_forecast"] = "завтра дождь"
    with pytest.raises(ValidationError) as info:
        validate_dataset(dataset)
    assert info.value.errors == [("weather_forecast", "not_list")]


def test_dataset_error_path_contains_station_index(dataset):
    dataset["stations"][1]["capacity"] = 0
    with pytest.raises(ValidationError) as info:
        validate_dataset(dataset)
    assert ("stations[1].capacity", "out_of_range") in info.value.errors


def test_dataset_keeps_checking_after_duplicate_observation(dataset):
    """Замена continue на break: после повтора проверка остальных наблюдений продолжается."""
    dataset["observations"].insert(1, dict(dataset["observations"][0]))
    dataset["observations"][5]["rentals"] = -1
    with pytest.raises(ValidationError) as info:
        validate_dataset(dataset)
    assert info.value.errors == [("observations[1]", "duplicate_observation"),
                                 ("observations[5].rentals", "out_of_range")]


def test_station_without_observations_has_too_short_history(dataset):
    dataset["observations"] = [o for o in dataset["observations"] if o["station_id"] == "S001"]
    with pytest.raises(ValidationError) as info:
        validate_dataset(dataset)
    assert info.value.errors == [("observations[station_id=S002]", "history_too_short")]


# ------------------------------------------------------------------ cli и точка входа
def test_fmt_scale_and_placeholder():
    assert fmt(0.5, 1, 100) == "50.0"
    assert fmt(1.005, 2) == "1.00" or fmt(1.005, 2) == "1.01"       # зависит от двоичного представления
    assert fmt(None) == "н/д"


def test_new_app_has_no_data():
    assert ConsoleApp().data is None


def test_prompts_are_exact(dataset, tmp_path):
    """Замены текста приглашений ко вводу: проверяется, что пользователь видит именно эти строки."""
    source = tmp_path / "in.json"
    source.write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")
    answers = iter(["1", str(source), "2", "S001", "3", "3", "5", "4", "8", str(tmp_path / "out.json"), "0"])
    inp = Mock(side_effect=lambda prompt: next(answers))
    ConsoleApp(inp, lambda text: None, lambda data, name: run_forecast(data, name, fake_factory)).run()
    prompts = [c.args[0] for c in inp.call_args_list]
    assert prompts == ["Выберите пункт: ", "Путь к файлу: ",
                       "Выберите пункт: ", "Идентификатор станции: ", f"Велосипедов сейчас (0-{dataset['stations'][0]['capacity']}): ",
                       "Выберите пункт: ", "Горизонт, часов (1-24): ",
                       "Выберите пункт: ",
                       "Выберите пункт: ", "Путь к файлу результата: ",
                       "Выберите пункт: "]


def test_rejection_message_is_exact(dataset):
    lines: list[str] = []
    answers = iter(["S001", "сто", "ноль"])
    app = ConsoleApp(lambda prompt: next(answers), lines.append)
    app.data = dataset
    app.set_bikes()
    app.set_horizon()
    assert lines == ["Нужно целое число в указанных пределах, значение не изменено."] * 2


def test_compare_prints_relative_discrepancy_in_percent(dataset):
    def forecast(data, name):
        ts = pd.to_datetime(["2026-06-07T00:00"])
        value = 2.0 if name == "lightgbm" else 6.0
        return ForecastResult(name, 1, pd.DataFrame({"station_id": "S001", "ts": ts, "rentals": [value], "returns": [value]}))

    lines: list[str] = []
    app = ConsoleApp(lambda prompt: "", lines.append, forecast)
    app.data = dataset
    app.compare_algorithms()
    assert_that(lines, equal_to(["Расчёт алгоритмом lightgbm...", "  время обучения 0.0 с",
                                 "Расчёт алгоритмом catboost...", "  время обучения 0.0 с",
                                 "  rentals: среднее расхождение 4.00, относительное 100.0 %",
                                 "  returns: среднее расхождение 4.00, относительное 100.0 %",
                                 "Внимание: прогнозы алгоритмов расходятся."]))


def test_batch_prints_recommendation_messages(dataset, tmp_path):
    source = tmp_path / "in.json"
    source.write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")
    lines: list[str] = []
    run_batch(str(source), None, "lightgbm", lines.append, lambda data, name: run_forecast(data, name, fake_factory))
    assert len(lines) == 2 and all(line.startswith("Станция S00") for line in lines)


def test_parser_texts():
    parser = build_parser()
    text = parser.format_help()
    assert parser.prog == "bikecast"
    assert parser.description == "Прогноз спроса на станциях велопроката"
    helps = {a.dest: a.help for a in parser._actions}
    assert_that(helps, has_entries(input="входной JSON-файл; без него запускается меню",
                                   output="файл результата (JSON)",
                                   algorithm="алгоритм прогноза (по умолчанию оба)"))
    assert_that(text, contains_string("--input INPUT"))
    assert_that(text, not_(contains_string("XX")))
    args = parser.parse_args(["--input", "a.json", "--output", "b.json", "--algorithm", "catboost"])
    assert (args.input, args.output, args.algorithm) == ("a.json", "b.json", "catboost")
