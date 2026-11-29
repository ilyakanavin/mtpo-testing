"""Точка входа: меню (python -m bikecast) или пакетный режим (python -m bikecast --input ... --output ...)."""
from __future__ import annotations

import argparse
import sys
from typing import Callable

from bikecast_defects.cli import ConsoleApp
from bikecast_defects.dataset import load_dataset, save_json
from bikecast_defects.errors import BikecastError
from bikecast_defects.models import ALGORITHMS
from bikecast_defects.service import ForecastResult, build_report, run_forecast


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bikecast", description="Прогноз спроса на станциях велопроката")
    p.add_argument("--input", help="входной JSON-файл; без него запускается меню")
    p.add_argument("--output", help="файл результата (JSON)")
    p.add_argument("--algorithm", choices=[*ALGORITHMS, "both"], default="both",
                   help="алгоритм прогноза (по умолчанию оба)")
    return p


def run_batch(input_path: str, output_path: str | None, algorithm: str,
              out: Callable[[str], None] = print,
              forecast: Callable[[dict, str], ForecastResult] = run_forecast) -> dict:
    """Расчёт без меню: загрузка, прогноз, запись результата и печать рекомендаций."""
    data = load_dataset(input_path)
    names = list(ALGORITHMS) if algorithm == "both" else [algorithm]
    report = build_report(data, {name: forecast(data, name) for name in names})
    for rec in report["recommendations"]:
        out(rec["message"])
    if output_path:
        out(f"Результат сохранён: {save_json(output_path, report)}")
    return report


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input:
        ConsoleApp().run()
        return 0
    try:
        run_batch(args.input, args.output, args.algorithm)
    except BikecastError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":      # pragma: no cover
    sys.exit(main())
