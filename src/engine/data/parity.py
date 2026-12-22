"""Count the raw file again with Polars, without Spark, to prove both pipelines agree.

The file is read in batches, so this needs a few hundred MB of memory and not 14 million rows
at once.
"""

from __future__ import annotations

import gzip
import io
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import polars as pl

from engine.config import DatasetConfig


def _batches(path: Path, columns: list[str], batch_bytes: int = 24_000_000) -> Iterator[pl.DataFrame]:
    with gzip.open(path, "rb") as stream:
        header = stream.readline()
        while block := stream.read(batch_bytes):
            block += stream.readline()
            yield pl.read_csv(io.BytesIO(header + block), columns=columns)


def _count_unique(values: np.ndarray) -> int:
    values.sort()  # in place, so no second copy of 14 million hashes
    return int(np.count_nonzero(values[1:] != values[:-1])) + 1


def polars_counts(path: Path, config: DatasetConfig) -> dict[str, float]:
    """Rows, unique feature rows, and rate per label and group from the raw CSV."""
    labels = config.labels
    sums, hashes = [], []
    for batch in _batches(path, [*config.features, config.treatment, *labels]):
        features = pl.struct([(pl.col(c).cast(pl.Float32) + 0.0) for c in config.features])
        hashes.append(batch.select(features.hash(seed=7).alias("h"))["h"].to_numpy())
        sums.append(
            batch.group_by(config.treatment).agg(pl.len().alias("rows"), pl.col(labels).sum())
        )
    total = pl.concat(sums).group_by(config.treatment).agg(pl.all().sum()).sort(config.treatment)
    result: dict[str, float] = {
        "rows": int(total["rows"].sum()),
        "unique feature rows": _count_unique(np.concatenate(hashes)),
    }
    for row in total.iter_rows(named=True):
        group = row[config.treatment]
        result[f"rows, group {group}"] = row["rows"]
        for label in labels:
            result[f"{label} count, group {group}"] = row[label]
    return result


def spark_counts(events, config: DatasetConfig) -> dict[str, float]:  # type: ignore[no-untyped-def]
    """The same numbers from the prepared Parquet table with Spark."""
    from pyspark.sql import functions as sf

    rows = (
        events.groupBy(config.treatment)
        .agg(sf.count("*").alias("rows"), *[sf.sum(c).alias(c) for c in config.labels])
        .orderBy(config.treatment)
        .collect()
    )
    result: dict[str, float] = {
        "rows": sum(r["rows"] for r in rows),
        "unique feature rows": events.select("feature_hash").distinct().count(),
    }
    for row in rows:
        group = row[config.treatment]
        result[f"rows, group {group}"] = row["rows"]
        for label in config.labels:
            result[f"{label} count, group {group}"] = row[label]
    return result
