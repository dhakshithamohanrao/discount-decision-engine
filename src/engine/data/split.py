"""Split by feature hash, so that identical customers never sit on both sides of a split."""

from __future__ import annotations

from typing import TYPE_CHECKING

from engine.config import DatasetConfig

if TYPE_CHECKING:
    from pyspark.sql import DataFrame

SPLITS = ("train", "validation", "test")


def add_split(frame: DataFrame, config: DatasetConfig) -> DataFrame:
    """Add feature_hash and split. Rows with equal features always get the same split."""
    from pyspark.sql import functions as sf

    share = config.split
    # Hash the 32-bit values, because that is what the models read. Two rows that differ only in
    # the 9th digit are the same customer to a model. Hashing the 64-bit text values instead put
    # 0.5 million such rows at risk of crossing splits.
    # -0.0 and 0.0 are equal numbers with different bytes, so adding 0.0 makes them hash alike.
    columns = [(sf.col(c).cast("float") + sf.lit(0.0).cast("float")) for c in config.features]
    bucket = sf.pmod(sf.xxhash64(sf.lit(share.salt), *columns), sf.lit(100))
    return frame.withColumn("feature_hash", sf.xxhash64(*columns)).withColumn(
        "split",
        sf.when(bucket < share.train, "train")
        .when(bucket < share.train + share.validation, "validation")
        .otherwise("test"),
    )
