"""Пути к коду и замена консоли для тестов."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


class Console:
    """Вместо клавиатуры и экрана: отдаёт готовые ответы и запоминает вывод."""

    def __init__(self):
        self.answers: list[str] = []
        self.prompts: list[str] = []
        self.lines: list[str] = []

    def inp(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)

    def out(self, text: str) -> None:
        self.lines.append(text)
