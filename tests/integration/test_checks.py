"""Every SQL check must pass on good data and fail when its rule is broken."""

import polars as pl
import pytest
from pandera.errors import SchemaError, SchemaErrors
from pyspark.sql import functions as sf

from engine.config import load_config
from engine.data.checks import run_checks, run_report
from engine.data.download import download
from engine.data.schema import lake_schema

pytestmark = pytest.mark.spark
CONFIG = load_config("hillstrom")


@pytest.fixture(scope="module")
def events(spark, hillstrom_lake):
    return spark.read.parquet(str(hillstrom_lake)).cache()


def _failed(spark, frame, config=CONFIG):
    return {c["file"][:2] for c in run_checks(spark, frame, config) if not c["passed"]}


def test_all_checks_pass_on_hillstrom(spark, events):
    assert _failed(spark, events) == set()


def test_each_check_notices_its_own_problem(spark, events):
    first = events.limit(1)
    assert "01" in _failed(spark, events.union(first))
    assert "02" in _failed(spark, events.withColumn("treatment", sf.lit(1).cast("tinyint")))
    assert "03" in _failed(spark, events.withColumn("visit", sf.lit(1).cast("tinyint")))
    moved = events.withColumn("split", sf.when(sf.rand(1) < 0.5, "test").otherwise("train"))
    assert {"05", "08"} <= _failed(spark, moved)
    no_visit = events.withColumn("visit", sf.lit(0).cast("tinyint"))
    assert "06" in _failed(spark, no_visit)
    unique = CONFIG.expected.model_copy(update={"unique_feature_rows": 5})
    assert "04" in _failed(spark, events, CONFIG.model_copy(update={"expected": unique}))
    leak = CONFIG.model_copy(update={"control_never": ["visit"]})
    assert "07" in _failed(spark, events, leak)


def test_a_missing_treatment_group_is_a_failure(spark, events):
    assert "03" in _failed(spark, events.where("treatment <> 2"))


def test_business_query_ranks_by_effect_per_euro(spark, events):
    rows = run_report(spark, events, CONFIG)
    ratios = [r["extra_per_euro"] for r in rows]
    assert ratios == sorted(ratios, reverse=True)
    assert sum(r["customers"] for r in rows) == 64_000
    assert rows[-1]["cumulative_effect_pct"] == pytest.approx(100)


def test_spark_and_polars_count_the_same(spark, hillstrom_lake):
    """Polars reads the raw file and applies the same rules on its own."""
    lake = spark.read.parquet(str(hillstrom_lake))
    from_spark = {
        r["treatment"]: (r["n"], r["visits"], r["buys"])
        for r in lake.groupBy("treatment")
        .agg(
            sf.count("*").alias("n"),
            sf.sum("visit").alias("visits"),
            sf.sum("conversion").alias("buys"),
        )
        .collect()
    }
    names = {"No E-Mail": 0, "Mens E-Mail": 1, "Womens E-Mail": 2}
    raw = pl.read_csv(download("hillstrom")).group_by("segment")
    from_polars = {
        names[r[0]]: r[1:]
        for r in raw.agg(pl.len(), pl.col("visit").sum(), pl.col("conversion").sum()).iter_rows()
    }
    assert from_spark == from_polars


def test_the_sample_schema_accepts_good_data_and_rejects_bad_data(hillstrom_lake):
    schema = lake_schema(CONFIG, groups=3)
    good = pl.read_parquet(hillstrom_lake / "**/*.parquet", hive_partitioning=True)
    schema.validate(good)
    for broken in (
        good.with_columns(pl.lit(5).alias("treatment")),
        good.with_columns(pl.lit(None).cast(pl.Float32).alias("recency")),
        good.with_columns(pl.lit(1).alias("conversion"), pl.lit(0).alias("visit")),
        good.drop("history"),
    ):
        with pytest.raises((SchemaError, SchemaErrors, pl.exceptions.ColumnNotFoundError)):
            schema.validate(broken)
