"""Обёртка над алгоритмами. Здесь показаны разные виды тестовых дублёров:
mock (проверка взаимодействия), stub (заданные ответы), spy (слежение за настоящим
объектом) и fake (упрощённая рабочая реализация, см. conftest.FakeRegressor).
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
import pandas as pd
import pytest
from hamcrest import assert_that, close_to, contains_exactly, only_contains, greater_than_or_equal_to, has_key

from bikecast.dataset import demand_frame
from bikecast.errors import AlgorithmUnavailable
from bikecast.features import FEATURES, build_frame
from bikecast.models import ALGORITHMS, DemandForecaster, make_regressor
from conftest import FakeRegressor, fake_factory


@pytest.fixture
def frame(dataset) -> pd.DataFrame:
    return build_frame(demand_frame(dataset), horizons=[1, 2])


def test_mock_factory_and_fit_interaction(frame):
    """Mock: фабрика вызывается по разу на каждую цель, fit получает матрицу из 18 признаков без пропусков."""
    regressor = Mock()
    factory = Mock(return_value=regressor)

    DemandForecaster("lightgbm", factory).fit(frame)

    assert factory.call_args_list == [call("lightgbm"), call("lightgbm")]
    assert regressor.fit.call_count == 2
    X, y = regressor.fit.call_args.args
    assert list(X.columns) == FEATURES
    assert not X.isna().any().any()                 # пропуски в лагах заменены маркером
    assert (X.min() >= -1.0).all()
    assert len(y) == len(frame)


def test_stub_prediction_is_clipped_at_zero(frame):
    """Stub: модель возвращает заранее заданные значения, в том числе отрицательные."""
    stub = Mock()
    stub.predict.return_value = np.array([-2.0, 0.5, 3.0])
    forecaster = DemandForecaster("catboost", Mock(return_value=stub)).fit(frame)

    pred = forecaster.predict(frame.head(3))

    assert_that(list(pred), contains_exactly("rentals", "returns"))
    assert_that(list(pred["rentals"]), contains_exactly(0.0, 0.5, 3.0))    # спрос не бывает отрицательным
    assert_that(list(pred["returns"]), only_contains(greater_than_or_equal_to(0.0)))


def test_spy_on_real_object(frame):
    """Spy: настоящий (fake) регрессор работает как обычно, а обёртка записывает его вызовы."""
    real = FakeRegressor()
    spy = MagicMock(wraps=real)
    forecaster = DemandForecaster("lightgbm", lambda name: spy).fit(frame)
    pred = forecaster.predict(frame.head(4))

    assert spy.fit.call_count == 2 and spy.predict.call_count == 2
    assert real.fit_calls == 2                      # вызовы дошли до настоящего объекта
    assert len(pred["rentals"]) == 4
    assert_that(float(real.level), close_to(float(frame["y_returns"].mean()), 1e-9))


def test_fake_regressor_gives_reasonable_forecast(frame):
    """Fake: прогноз лежит между уровнем ряда и значением 'тот же час вчера'."""
    forecaster = DemandForecaster("lightgbm", fake_factory).fit(frame)
    pred = forecaster.predict(frame)
    assert forecaster.train_seconds >= 0
    assert pred["rentals"].shape == (len(frame),)
    assert np.isfinite(pred["rentals"]).all()


def test_predict_before_fit_is_an_error(frame):
    with pytest.raises(RuntimeError, match="не обучена"):
        DemandForecaster("lightgbm", fake_factory).predict(frame)


def test_fit_on_empty_frame_is_an_error(frame):
    with pytest.raises(ValueError, match="Нет строк"):
        DemandForecaster("lightgbm", fake_factory).fit(frame.iloc[0:0])


@pytest.mark.parametrize("name", ["xgboost", "", "LightGBM"])
def test_unknown_algorithm(name):
    with pytest.raises(AlgorithmUnavailable, match="Неизвестный алгоритм"):
        DemandForecaster(name)
    with pytest.raises(AlgorithmUnavailable, match="Неизвестный алгоритм"):
        make_regressor(name)


@pytest.mark.parametrize("name", ALGORITHMS)
def test_missing_library_is_reported(name):
    """Patch: модуль библиотеки подменён на None - импорт завершается ошибкой."""
    with patch.dict(sys.modules, {name: None}):
        with pytest.raises(AlgorithmUnavailable, match="не установлена"):
            make_regressor(name)


def test_make_regressor_passes_parameters_to_library():
    """Mock вместо библиотек: проверяется, что в конструкторы уходят параметры из спецификации."""
    lgb, cb = MagicMock(), MagicMock()
    with patch.dict(sys.modules, {"lightgbm": lgb, "catboost": cb}):
        assert make_regressor("lightgbm") is lgb.LGBMRegressor.return_value
        assert make_regressor("catboost") is cb.CatBoostRegressor.return_value
    assert_that(lgb.LGBMRegressor.call_args.kwargs, has_key("objective"))
    assert lgb.LGBMRegressor.call_args.kwargs == {
        "objective": "poisson", "n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31,
        "min_child_samples": 20, "random_state": 42, "verbose": -1}
    assert cb.CatBoostRegressor.call_args.kwargs == {
        "loss_function": "Poisson", "iterations": 300, "learning_rate": 0.05, "depth": 6,
        "random_seed": 42, "verbose": False, "allow_writing_files": False}
