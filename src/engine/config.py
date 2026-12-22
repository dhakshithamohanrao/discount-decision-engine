"""Dataset configuration: one YAML file per dataset, so the three layers are never mixed."""

from __future__ import annotations

from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from engine.paths import CONFIGS


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Split(_Strict):
    salt: str
    train: int
    validation: int
    test: int

    @model_validator(mode="after")
    def _adds_up(self) -> Split:
        if self.train + self.validation + self.test != 100:
            raise ValueError("the three split shares must add up to 100")
        return self


class ReportSettings(_Strict):
    group_feature: str
    outcome: str
    voucher_eur: float


class Expected(_Strict):
    rows: int
    unique_feature_rows: int | None = None
    treated_share: float
    rates: list[tuple[int, str, float, float]] = []


class DatasetConfig(_Strict):
    name: str
    layer: str
    source: str
    features: list[str]
    treatment: str
    labels: list[str]
    extra: list[str] = []
    derive: dict[str, str] = {}
    funnel: dict[str, str] = {}
    control_never: list[str] = []
    split: Split
    files_per_split: dict[str, int]
    report: ReportSettings
    expected: Expected


def load_yaml(name: str) -> dict[str, Any]:
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))


def load_config(name: str) -> DatasetConfig:
    return DatasetConfig(**load_yaml(name))
