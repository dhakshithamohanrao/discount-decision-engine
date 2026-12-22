import pytest

from engine.config import load_config
from engine.data import lake


def test_the_test_set_stays_closed_without_a_log_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(lake, "opening_log", lambda: tmp_path / "openings.md")
    with pytest.raises(PermissionError):
        lake.load(load_config("criteo"), "test")
