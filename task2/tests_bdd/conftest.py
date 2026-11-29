"""Общее для BDD-тестов."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bdd_support  # noqa: E402,F401  (добавляет в пути папки с кодом)


@pytest.fixture
def world() -> dict:
    """Словарь, через который шаги передают данные друг другу."""
    return {}
