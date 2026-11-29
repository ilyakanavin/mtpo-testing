"""Исключения приложения: все ожидаемые сбои наследуются от BikecastError."""
from __future__ import annotations


class BikecastError(Exception):
    """Базовый класс ожидаемых ошибок: меню показывает их текст и продолжает работу."""


class DataFileError(BikecastError):
    """Файл не найден, не читается или не является корректным JSON."""


class AlgorithmUnavailable(BikecastError):
    """Библиотека выбранного алгоритма не установлена или алгоритм неизвестен."""


class ValidationError(BikecastError):
    """Входные данные нарушают спецификацию.

    errors - список пар (путь к полю, код нарушения), например
    ("stations[0].capacity", "out_of_range"). Коды используются в тестах.
    """

    def __init__(self, errors: list[tuple[str, str]]):
        self.errors = list(errors)
        shown = "; ".join(f"{path}: {code}" for path, code in self.errors[:5])
        more = f" (и ещё {len(self.errors) - 5})" if len(self.errors) > 5 else ""
        super().__init__(f"Данные не прошли проверку: {shown}{more}")

    @property
    def codes(self) -> list[str]:
        return [code for _, code in self.errors]
