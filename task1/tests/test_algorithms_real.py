"""Тесты с настоящими LightGBM и CatBoost (маркер ml): сверка двух алгоритмов между собой.

Запуск: pytest -m ml. В быстрых прогонах и при мутационном тестировании эти тесты
исключаются (pytest -m "not ml"), потому что обучение моделей занимает секунды.
"""
from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np
import pytest
from hamcrest import assert_that, greater_than, has_length, less_than, less_than_or_equal_to

from bikecast.__main__ import main
from bikecast.service import AGREEMENT_TOLERANCE, build_report, compare, run_forecast
from generate_dataset import generate

pytestmark = pytest.mark.ml

HAS_LIGHTGBM = importlib.util.find_spec("lightgbm") is not None
HAS_CATBOOST = importlib.util.find_spec("catboost") is not None


@pytest.fixture(scope="module")
def data() -> dict:
    return generate(stations=3, days=21, seed=9, horizon=24)


@pytest.fixture(scope="module")
def results(data) -> dict:
    # Assumption: без обеих библиотек сверка невозможна - тест пропускается, а не падает.
    if not (HAS_LIGHTGBM and HAS_CATBOOST):
        pytest.skip("нужны обе библиотеки: lightgbm и catboost")
    return {name: run_forecast(data, name) for name in ("lightgbm", "catboost")}


def test_both_algorithms_return_full_forecast(results):
    for result in results.values():
        assert_that(result.forecast, has_length(3 * 24))
        values = result.forecast[["rentals", "returns"]].to_numpy()
        assert np.isfinite(values).all() and (values >= 0).all()
        assert_that(float(values.max()), less_than(200.0))          # прогноз в пределах допустимого спроса


@pytest.mark.parametrize("algorithm", ["lightgbm", "catboost"])
def test_algorithm_beats_naive_forecast(results, algorithm):
    """Оба алгоритма точнее сезонного наивного прогноза 'тот же час вчера'."""
    for target in ("rentals", "returns"):
        m = results[algorithm].metrics[target]
        assert_that(m["mae"], less_than(m["naive_mae"]))
        assert_that(m["improvement_pct"], greater_than(0.0))


def test_algorithms_agree_with_each_other(results):
    """Сверка основного алгоритма (LightGBM) со вторым (CatBoost)."""
    c = compare(results["lightgbm"], results["catboost"])
    assert c["points"] == 72
    for target in ("rentals", "returns"):
        assert_that(c[target]["relative"], less_than_or_equal_to(AGREEMENT_TOLERANCE))
    assert c["agree"] is True


def test_recommendations_do_not_depend_on_algorithm_much(data, results):
    """Действия по станциям, выбранные по двум прогнозам, совпадают не менее чем для 2 станций из 3."""
    by_algorithm = {}
    for name in results:
        report = build_report(data, {name: results[name]})
        by_algorithm[name] = {r["station_id"]: r["action"] for r in report["recommendations"]}
    same = sum(by_algorithm["lightgbm"][s] == by_algorithm["catboost"][s] for s in by_algorithm["lightgbm"])
    assert same >= 2


def test_forecast_is_reproducible(data):
    lightgbm = pytest.importorskip("lightgbm")                      # assumption на уровне одного теста
    assert lightgbm.__version__
    first = run_forecast(data, "lightgbm").forecast
    second = run_forecast(data, "lightgbm").forecast
    np.testing.assert_allclose(first["rentals"], second["rentals"], rtol=1e-9)


@pytest.mark.skipif(sys.platform == "win32", reason="пути с кириллицей в консоли Windows не проверялись")
def test_batch_mode_end_to_end(data, tmp_path, capsys):
    if not (HAS_LIGHTGBM and HAS_CATBOOST):
        pytest.skip("нужны обе библиотеки: lightgbm и catboost")
    source, target = tmp_path / "вход.json", tmp_path / "результат.json"
    source.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert main(["--input", str(source), "--output", str(target)]) == 0
    report = json.loads(target.read_text(encoding="utf-8"))
    assert set(report["algorithms"]) == {"lightgbm", "catboost"}
    assert len(report["recommendations"]) == 3
    assert "Результат сохранён" in capsys.readouterr().out
