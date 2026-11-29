"""Точка входа и пакетный режим."""
from __future__ import annotations

import json
from unittest.mock import Mock, patch

import pytest
from hamcrest import assert_that, contains_string, has_length, starts_with

from bikecast.__main__ import build_parser, main, run_batch
from bikecast.service import run_forecast
from conftest import fake_factory


def fake_forecast(data, algorithm):
    return run_forecast(data, algorithm, fake_factory)


@pytest.fixture
def input_file(tmp_path, dataset):
    path = tmp_path / "input.json"
    path.write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_parser_defaults():
    args = build_parser().parse_args([])
    assert (args.input, args.output, args.algorithm) == (None, None, "both")


def test_parser_rejects_unknown_algorithm(capsys):
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(["--algorithm", "xgboost"])
    assert exit_info.value.code == 2
    assert_that(capsys.readouterr().err, contains_string("invalid choice"))


def test_run_batch_with_both_algorithms(input_file, tmp_path):
    lines: list[str] = []
    output = tmp_path / "result.json"
    report = run_batch(input_file, str(output), "both", lines.append, fake_forecast)
    assert list(report["algorithms"]) == ["lightgbm", "catboost"]
    assert report["comparison"]["agree"] is True
    assert_that(lines, has_length(3))                               # 2 станции и строка о сохранении
    assert_that(lines[-1], starts_with("Результат сохранён: "))
    assert json.loads(output.read_text(encoding="utf-8")) == report


def test_run_batch_with_single_algorithm_and_no_output(input_file):
    service = Mock(side_effect=fake_forecast)
    lines: list[str] = []
    report = run_batch(input_file, None, "catboost", lines.append, service)
    assert service.call_count == 1 and service.call_args.args[1] == "catboost"
    assert report["comparison"] is None
    assert_that(lines, has_length(2))


def test_main_without_input_starts_menu():
    with patch("bikecast.__main__.ConsoleApp") as app_class:
        assert main([]) == 0
    app_class.return_value.run.assert_called_once_with()


def test_main_batch_success(input_file, tmp_path):
    with patch("bikecast.__main__.run_batch") as batch:
        assert main(["--input", input_file, "--output", "o.json", "--algorithm", "lightgbm"]) == 0
    batch.assert_called_once_with(input_file, "o.json", "lightgbm")


def test_main_reports_error_and_returns_1(tmp_path, capsys):
    assert main(["--input", str(tmp_path / "missing.json")]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert_that(captured.err, starts_with("Ошибка: "))
