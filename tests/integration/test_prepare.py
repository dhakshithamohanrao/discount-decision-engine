import polars as pl
import pytest
from py4j.protocol import Py4JJavaError

from engine.config import load_config
from jobs.prepare import prepare

pytestmark = pytest.mark.spark


def test_no_feature_row_appears_in_two_splits(hillstrom_lake):
    config = load_config("hillstrom")
    lake = pl.read_parquet(hillstrom_lake / "**/*.parquet", hive_partitioning=True)
    per_customer = lake.group_by(config.features).agg(pl.col("split").n_unique().alias("splits"))
    assert lake.height == config.expected.rows
    assert per_customer.height < lake.height  # duplicates exist, so the test means something
    assert per_customer["splits"].max() == 1


def test_split_shares_are_close_to_60_20_20(hillstrom_lake):
    lake = pl.read_parquet(hillstrom_lake / "**/*.parquet", hive_partitioning=True)
    shares = dict(lake.group_by("split").agg(pl.len() / lake.height).iter_rows())
    assert shares["train"] == pytest.approx(0.6, abs=0.02)
    assert shares["test"] == pytest.approx(0.2, abs=0.02)


HEADER = "f0,f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,treatment,conversion,visit,exposure\n"
GOOD = ",".join(["1.5"] * 12) + ",1,0,1,0\n"


def _run(spark, tmp_path, text):
    source = tmp_path / "raw.csv"
    source.write_text(text, encoding="utf-8")
    return prepare(spark, load_config("criteo"), source, tmp_path / "lake")


def test_a_broken_file_is_refused(spark, tmp_path):
    with pytest.raises(Py4JJavaError, match="MALFORMED_RECORD"):
        _run(spark, tmp_path, HEADER + GOOD + GOOD.replace("1.5", "abc", 1))


def test_a_missing_column_is_refused(spark, tmp_path):
    with pytest.raises(ValueError, match="exposure"):
        _run(spark, tmp_path, HEADER.replace(",exposure", ",other") + GOOD)


def test_rows_with_gaps_or_impossible_labels_are_counted_and_removed(spark, tmp_path):
    gap = GOOD.replace("1.5", "", 1)
    impossible = GOOD.replace("1,0,1,0\n", "1,7,1,0\n")
    result = _run(spark, tmp_path, HEADER + GOOD + gap + impossible)
    assert (result["rows_written"], result["rows_rejected"]) == (1, 2)


def test_rows_that_are_equal_in_32_bit_get_the_same_split(spark, tmp_path):
    """Models read 32-bit numbers, so rows that differ only beyond that are duplicates."""
    pairs = "".join(
        GOOD.replace("1.5", f"{i}.123456789", 1) + GOOD.replace("1.5", f"{i}.123456788", 1)
        for i in range(10, 60)
    )
    _run(spark, tmp_path, HEADER + pairs)
    lake = pl.read_parquet(tmp_path / "lake" / "**/*.parquet", hive_partitioning=True)
    assert lake.group_by("f0").agg(pl.col("split").n_unique())["split"].max() == 1
    assert lake["feature_hash"].n_unique() == 50
