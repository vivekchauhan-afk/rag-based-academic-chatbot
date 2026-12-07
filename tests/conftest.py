"""Shared test fixtures: keep the conversation database out of the real storage directory."""

import os

# Tests never touch the network. Without this, loading the cached tokenizer first asks the Hugging Face
# Hub for updates, and one test took 30 s (and a full run 46 min) whenever the network was slow.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pytest  # noqa: E402

from backend import state as backend_state


@pytest.fixture(autouse=True)
def _isolated_app_database(tmp_path, monkeypatch):
    """Every test gets its own SQLite file and no cached store from a previous test."""
    monkeypatch.setattr(backend_state, "APP_DB_PATH", tmp_path / "app-test.db")
    monkeypatch.setattr(backend_state.container, "store", None)
