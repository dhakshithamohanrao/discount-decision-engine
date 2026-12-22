"""Read prepared Parquet tables with Polars."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from engine.config import DatasetConfig
from engine.paths import LAKE, REPORTS


@dataclass
class Table:
    """One split as arrays: features x, treatment group t, and one array per label."""

    x: np.ndarray
    t: np.ndarray
    y: dict[str, np.ndarray]
    customer: np.ndarray  # feature hash; equal features share one value

    def __len__(self) -> int:
        return len(self.t)

    def take(self, rows: np.ndarray) -> Table:
        labels = {k: v[rows] for k, v in self.y.items()}
        return Table(self.x[rows], self.t[rows], labels, self.customer[rows])


def load(
    config: DatasetConfig,
    split: str,
    *,
    fraction: float = 1.0,
    seed: int = 0,
    root: Path = LAKE,
) -> Table:
    """Load one split, or a repeatable share of its customers.

    A share is drawn by feature hash, so duplicates of a customer stay together. The features
    are written to one .npy file and mapped from disk, so Windows and Linux can drop them from
    memory whenever another program needs the space.
    Opening the test split needs an entry in the opening log first.
    """
    if split == "test" and not test_set_is_open(config.name):
        raise PermissionError(
            f"the {config.name} test set is closed until every choice is fixed (docs/decisions/004)"
        )
    keep = pl.lit(True)
    if fraction < 1:
        bucket = pl.col("feature_hash").hash(seed=1000 + seed) % 1_000_000
        keep = bucket < int(fraction * 1_000_000)
    files = sorted((root / config.name / f"split={split}").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {config.name} data yet: run `uv run engine data {config.name}`")
    sizes = [pl.scan_parquet(f).filter(keep).select(pl.len()).collect().item() for f in files]
    total = sum(sizes)
    labels = [*config.labels, *config.extra]
    folder = root / f"{config.name}_arrays"
    folder.mkdir(parents=True, exist_ok=True)
    share = "" if fraction == 1 else f"_{fraction:.6f}_{seed}"
    path = folder / f"{split}{share}_{_fingerprint(files)}.npy"
    ready = path.exists()
    pending = path.with_suffix(f".{os.getpid()}.tmp")
    if not ready:
        x = np.lib.format.open_memmap(
            pending, mode="w+", dtype=np.float32, shape=(total, len(config.features))
        )
    t = np.empty(total, dtype=np.int8)
    customer = np.empty(total, dtype=np.int64)
    y = {c: np.empty(total, dtype=np.float32 if c in config.extra else np.int8) for c in labels}
    start = 0
    for file, size in zip(files, sizes, strict=True):
        part = pl.scan_parquet(file).filter(keep).collect()
        end = start + size
        if not ready:
            x[start:end] = part.select(config.features).cast(pl.Float32).to_numpy()
        t[start:end] = part[config.treatment].to_numpy()
        customer[start:end] = part["feature_hash"].to_numpy()
        for c in labels:
            y[c][start:end] = part[c].to_numpy()
        start = end
    if not ready:
        x.flush()
        del x
        os.replace(pending, path)
    return Table(np.load(path, mmap_mode="r"), t, y, customer)


def _fingerprint(files: list[Path]) -> str:
    """Changes when the Spark job writes new files, so old arrays are never reused."""
    names = "|".join(f"{f.name}{f.stat().st_size}" for f in files)
    return hashlib.sha256(names.encode()).hexdigest()[:12]


def opening_log() -> Path:
    return REPORTS / "test_set_openings.md"


def test_set_is_open(name: str) -> bool:
    log = opening_log()
    return log.exists() and f"| {name} |" in log.read_text(encoding="utf-8")


test_set_is_open.__test__ = False  # type: ignore[attr-defined]  # not a pytest test
