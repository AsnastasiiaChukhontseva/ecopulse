"""Загрузка конфигурации из ``config.yaml`` и секретов из ``.env``."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Корень проекта: на два уровня выше src/ecopulse.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    """Настройки приложения.

    Attributes:
        raw: словарь, прочитанный из YAML, без изменений.
        root: папка, относительно которой разрешаются пути из конфига.
    """

    raw: dict[str, Any]
    root: Path

    def section(self, name: str) -> dict[str, Any]:
        """Вернуть раздел конфига (например, ``alerts``) или пустой словарь."""
        return self.raw.get(name, {}) or {}

    def path(self, relative: str) -> Path:
        """Превратить путь из конфига в абсолютный относительно корня проекта."""
        p = Path(relative)
        return p if p.is_absolute() else self.root / p

    @property
    def db_path(self) -> Path:
        return self.path(self.section("storage").get("db_path", "data/ecopulse.duckdb"))

    @property
    def raw_dir(self) -> Path:
        d = self.path(self.section("storage").get("raw_dir", "data/raw"))
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def secret(name: str) -> str | None:
        """Прочитать секрет (ключ API, токен бота) из переменных окружения.

        Пустая строка считается отсутствием значения.
        """
        value = os.environ.get(name, "").strip()
        return value or None


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Прочитать конфиг и переменные окружения.

    Args:
        config_path: путь к YAML. По умолчанию ``config.yaml`` в корне проекта
            или путь из переменной ``ECOPULSE_CONFIG``.
    """
    # .env необязателен: без него работают все источники, кроме FIRMS API и Telegram.
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:  # pragma: no cover - python-dotenv входит в зависимости
        pass

    path = Path(config_path or os.environ.get("ECOPULSE_CONFIG") or PROJECT_ROOT / "config.yaml")
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Settings(raw=raw, root=path.resolve().parent)
