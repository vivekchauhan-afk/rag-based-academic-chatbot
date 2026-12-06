"""Shared test fixtures: keep the conversation database out of the real storage directory."""

import pytest

from backend import state as backend_state


@pytest.fixture(autouse=True)
def _isolated_app_database(tmp_path, monkeypatch):
    """Every test gets its own SQLite file and no cached store from a previous test."""
    monkeypatch.setattr(backend_state, "APP_DB_PATH", tmp_path / "app-test.db")
    monkeypatch.setattr(backend_state.container, "store", None)
