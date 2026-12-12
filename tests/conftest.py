"""Общие фикстуры: временная база и контур территории."""

import pytest

from ecopulse.geo import Territory
from ecopulse.storage import Storage


@pytest.fixture
def db(tmp_path):
    with Storage(tmp_path / "test.duckdb") as s:
        yield s


@pytest.fixture
def square():
    """Квадрат 1×1 градус: долгота 131–132, широта 43–44."""
    return Territory("test", [[131, 43], [132, 43], [132, 44], [131, 44], [131, 43]])
