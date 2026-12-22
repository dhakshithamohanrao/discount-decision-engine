"""Where files live. Everything stays inside the project folder."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("ENGINE_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RAW = DATA / "raw"
LAKE = DATA / "lake"
CACHE = ROOT / ".cache"
REPORTS = ROOT / "reports"
RESULTS = REPORTS / "results"
IMAGES = ROOT / "docs" / "images"
CONFIGS = ROOT / "configs"
SQL = ROOT / "sql"
MODELS = ROOT / "models"
PREDICTIONS = DATA / "predictions"
