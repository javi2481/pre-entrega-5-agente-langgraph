"""Fixtures compartidas: cada test usa una base SQLite nueva en una carpeta temporal,
asi no se toca data/tienda.db ni importa el orden de los tests."""

import pytest

import tools
from seed_db import create_database


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "tienda.db"
    create_database(path)
    monkeypatch.setattr(tools, "DB_PATH", path)
    return path
