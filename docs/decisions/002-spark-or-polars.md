# 002: When Spark is worth using, and when Polars is enough

**Decision.** Spark prepares the large tables and runs the SQL checks. Polars and NumPy do everything after that. Polars also recounts the raw file on its own, as a check on Spark.

**Being honest about size.** Spark is not needed for 14 million rows. On this project's laptop-class computer the Spark job took 1 to 2 minutes with 2 to 6 cores, and Polars read and counted the same file in under 30 seconds. Spark is here because a shop with billions of rows would need it, and because the same SQL files would run there unchanged.

| Use Spark when | Use Polars when |
|---|---|
| The data does not fit on one machine | The data fits on one machine |
| The company already runs a Spark platform | A person is waiting for the answer |
| Many teams share the same SQL checks | The job runs in CI or behind an API |

## Which step moves the most data?

The query plan of `jobs/prepare.py` has four steps: scan the CSV, filter, compute the new columns, and one **Exchange**. The exchange is the shuffle, `hashpartitioning(feature_hash, 20)`, and it moves every row to another task once. It is needed because one gzip file cannot be read in parallel: without the shuffle, a single task would also do all the writing.

The checks add one more shuffle each where they group by `feature_hash`. The table is already distributed by that column, but Spark does not know this after reading it back from Parquet. With a much larger table, saving it bucketed by `feature_hash` would avoid the repeated shuffle.

## What the comparison found

Spark and Polars agreed with each other from the start, but both counted 12,353,333 unique customers instead of the expected 11,859,441. The cause was precision. The CSV has more digits than a 32-bit number can hold, and the models read 32-bit numbers. About 0.5 million rows looked different in the file but identical to a model, so identical customers could have landed in both training and test data. The split now hashes the 32-bit values, and `tests/integration/test_prepare.py` guards it.
