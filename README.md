# Discount decision engine

[![CI](https://github.com/dhakshithamohanrao/discount-decision-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/dhakshithamohanrao/discount-decision-engine/actions/workflows/ci.yml)

Decides who should get a voucher, how big it should be, and who should get nothing, so that a fixed budget creates the most extra profit.

**Status: phase 1 of 7, trustworthy data.** The Spark job turns the 13,979,592 rows of the Criteo uplift dataset into clean, split Parquet files.

## Quick start

You need [uv](https://docs.astral.sh/uv/). Java 17 is fetched into the project folder if it is missing.

```
git clone https://github.com/dhakshithamohanrao/discount-decision-engine.git
cd discount-decision-engine
uv sync --all-extras
uv run python jobs/prepare.py --dataset criteo
```

## Author

Dhakshitha Mohan Rao. Code: [MIT](LICENSE). The datasets are not included and keep their own terms: Criteo uplift is CC BY-NC-SA 4.0.
