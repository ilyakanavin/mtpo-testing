"""Консольное меню. Ввод и вывод передаются параметрами, чтобы меню можно было тестировать."""
from __future__ import annotations

import os
from typing import Callable

from bikecast_defects.dataset import checksum, load_dataset, save_json
from bikecast_defects.errors import BikecastError
from bikecast_defects.models import ALGORITHMS
from bikecast_defects.service import ForecastResult, build_report, compare, run_forecast
from bikecast_defects.validation import HORIZON_MAX, HORIZON_MIN, check_int_range, parse_int

MENU = """
=== Прогноз спроса на велопрокат ===
1. Загрузить данные из JSON-файла
2. Ввести число велосипедов на станции вручную
3. Задать горизонт прогноза
4. Прогноз алгоритмом LightGBM
5. Прогноз алгоритмом CatBoost
6. Сравнить два алгоритма
7. Показать рекомендации
8. Сохранить результат в JSON-файл
9. Справка
0. Выход"""

HELP = """Программа прогнозирует почасовые аренды и возвраты на станциях велопроката
и подсказывает, куда довезти или откуда вывезти велосипеды.
Порядок работы: загрузите файл (пункт 1), при необходимости уточните остатки
(пункт 2) и горизонт (пункт 3), постройте прогноз (пункты 4-6), посмотрите
рекомендации (пункт 7) и сохраните результат (пункт 8).
Формат входного файла описан в README.md, пример — examples/input_demo.json."""


def fmt(value: float | None, digits: int = 2, scale: float = 1.0) -> str:
    """Число для вывода; 'н/д', если значение не определено."""
    return "н/д" if value is None else f"{value * scale:.{digits}f}"


class ConsoleApp:
    """Состояние сеанса и обработчики пунктов меню."""

    def __init__(self, inp: Callable[[str], str] = input, out: Callable[[str], None] = print,
                 forecast: Callable[[dict, str], ForecastResult] = run_forecast):
        self.inp, self.out, self._forecast = inp, out, forecast
        self.data: dict | None = None
        self.results: dict[str, ForecastResult] = {}

    # ---------------------------------------------------------------- служебное
    def _require_data(self) -> bool:
        if self.data is None:
            self.out("Сначала загрузите данные (пункт 1).")
            return False
        return True

    def _station(self, station_id: str) -> dict | None:
        return next((s for s in self.data["stations"] if s["station_id"] == station_id), None)

    # ---------------------------------------------------------------- пункты меню
    def load(self) -> None:
        path = self.inp("Путь к файлу: ").strip()
        self.data = load_dataset(path)
        self.results = {}
        self.out(f"Загружено: станций {len(self.data['stations'])}, "
                 f"наблюдений {len(self.data['observations'])}, горизонт {self.data['horizon_hours']} ч")

    def set_bikes(self) -> None:
        if not self._require_data():
            return
        station = self._station(self.inp("Идентификатор станции: ").strip())
        if station is None:
            self.out("Такой станции нет в данных.")
            return
        value = parse_int(self.inp(f"Велосипедов сейчас (0-{station['capacity']}): "))
        if check_int_range(value, 0, station["capacity"]) is not None:
            self.out("Нужно целое число в указанных пределах, значение не изменено.")
            return
        station["bikes_available"] = value
        self.out(f"Станция {station['station_id']}: велосипедов {value}")

    def set_horizon(self) -> None:
        if not self._require_data():
            return
        # ДЕФЕКТ 3: введённая строка выполняется как код Python
        value = eval(self.inp(f"Горизонт, часов ({HORIZON_MIN}-{HORIZON_MAX}): "))
        if check_int_range(value, HORIZON_MIN, HORIZON_MAX) is not None:
            self.out("Нужно целое число в указанных пределах, значение не изменено.")
            return
        self.data["horizon_hours"] = value
        self.results = {}          # прежние прогнозы построены для другого горизонта
        self.out(f"Горизонт прогноза: {value} ч")

    def forecast(self, algorithm: str) -> None:
        if not self._require_data():
            return
        self.out(f"Расчёт алгоритмом {algorithm}...")
        result = self._forecast(self.data, algorithm)
        self.results[algorithm] = result
        for target, m in result.metrics.items():
            self.out(f"  {target}: MAE {fmt(m['mae'])} (наивный прогноз {fmt(m['naive_mae'])}), "
                     f"улучшение {fmt(m['improvement_pct'], 1)} %")
        self.out(f"  время обучения {result.train_seconds:.1f} с")

    def compare_algorithms(self) -> None:
        if not self._require_data():
            return
        for algorithm in ALGORITHMS:
            if algorithm not in self.results:
                self.forecast(algorithm)
        c = compare(self.results[ALGORITHMS[0]], self.results[ALGORITHMS[1]])
        for target in ("rentals", "returns"):
            self.out(f"  {target}: среднее расхождение {fmt(c[target]['mean_abs'])}, "
                     f"относительное {fmt(c[target]['relative'], 1, 100)} %")
        self.out("Алгоритмы согласуются." if c["agree"] else "Внимание: прогнозы алгоритмов расходятся.")

    def recommendations(self) -> None:
        if not self.results:
            self.out("Сначала постройте прогноз (пункты 4-6).")
            return
        report = build_report(self.data, self.results)
        self.out(f"Рекомендации по прогнозу {report['recommendation_basis']}:")
        for rec in report["recommendations"]:
            self.out("  " + rec["message"])

    def save(self) -> None:
        if not self.results:
            self.out("Сначала постройте прогноз (пункты 4-6).")
            return
        path = self.inp("Путь к файлу результата: ").strip()
        saved = save_json(path, build_report(self.data, self.results))
        self.out(f"Результат сохранён: {saved}")
        self.out(f"Контрольная сумма: {checksum(saved)}")
        # ДЕФЕКТ 7: путь, введённый пользователем, подставляется в команду оболочки
        os.system("open " + str(saved))

    # ---------------------------------------------------------------- цикл меню
    def handle(self, choice: str) -> bool:
        """Выполняет пункт меню; возвращает False, когда пора выходить."""
        actions = {
            "1": self.load, "2": self.set_bikes, "3": self.set_horizon,
            "4": lambda: self.forecast("lightgbm"), "5": lambda: self.forecast("catboost"),
            "6": self.compare_algorithms, "7": self.recommendations, "8": self.save,
            "9": lambda: self.out(HELP),
        }
        if choice == "0":
            self.out("До свидания.")
            return False
        action = actions.get(choice)
        if action is None:
            self.out("Нет такого пункта. Введите число от 0 до 9.")
            return True
        try:
            action()
        except BikecastError as e:
            self.out(f"Ошибка: {e}")
        return True

    def run(self) -> None:
        running = True
        while running:
            self.out(MENU)
            try:
                choice = self.inp("Выберите пункт: ").strip()
            except EOFError:
                break
            running = self.handle(choice)
