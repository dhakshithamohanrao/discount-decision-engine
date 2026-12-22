"""What a valid table looks like: a Spark schema for the big file, Pandera for samples in CI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from engine.config import DatasetConfig
from engine.data.split import SPLITS

if TYPE_CHECKING:
    import pandera.polars as pa
    from pyspark.sql.types import StructType


def raw_schema(config: DatasetConfig, header: list[str]) -> StructType:
    """A fixed schema in the file's column order. Text is allowed only if a rule derives it."""
    from pyspark.sql import types as st

    needed = {*config.features, config.treatment, *config.labels, *config.extra}
    missing = needed - set(header) - set(config.derive)
    if missing:
        raise ValueError(f"columns missing from the {config.name} file: {sorted(missing)}")
    whole = {config.treatment, *config.labels}

    def kind(column: str) -> st.DataType:
        if column in whole and column not in config.derive:
            return st.IntegerType()
        if column in needed and column not in config.derive:
            return st.DoubleType()
        return st.StringType()

    return st.StructType([st.StructField(c, kind(c), nullable=True) for c in header])


def lake_schema(config: DatasetConfig, groups: int) -> pa.DataFrameSchema:
    """The rules a prepared table must follow."""
    import pandera.polars as pa

    columns = {c: pa.Column(float, coerce=True, nullable=False) for c in config.features}
    columns[config.treatment] = pa.Column(
        int, pa.Check.isin(list(range(groups))), coerce=True, nullable=False
    )
    for label in config.labels:
        columns[label] = pa.Column(int, pa.Check.isin([0, 1]), coerce=True, nullable=False)
    columns["split"] = pa.Column(str, pa.Check.isin(list(SPLITS)), nullable=False)
    checks = [
        pa.Check(
            lambda data, late=late, early=early: data.lazyframe.select(
                pl.col(late) <= pl.col(early)
            ),
            error=f"{late} without {early}",
        )
        for late, early in config.funnel.items()
    ]
    return pa.DataFrameSchema(columns, checks=checks, strict=False)
