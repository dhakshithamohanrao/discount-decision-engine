"""Shared fixtures. The Hillstrom file (0.4 MB) is downloaded once and hash-checked."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))  # so tests can import jobs/


@pytest.fixture(scope="session")
def spark():
    from engine.data.spark import spark_session

    session = spark_session("tests", cores=2, memory="1g")
    yield session
    session.stop()


@pytest.fixture(scope="session")
def hillstrom_lake(spark, tmp_path_factory) -> Path:
    from engine.config import load_config
    from engine.data.download import download
    from jobs.prepare import prepare

    config = load_config("hillstrom")
    target = tmp_path_factory.mktemp("lake") / "hillstrom"
    prepare(spark, config, download("hillstrom"), target)
    return target
