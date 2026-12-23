# Discount decision engine

[![CI](https://github.com/dhakshithamohanrao/discount-decision-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/dhakshithamohanrao/discount-decision-engine/actions/workflows/ci.yml)

Decides who should get a voucher, how big it should be, and who should get nothing, so that a fixed budget creates the most extra profit.

**At half of the voucher spend, targeting likely buyers keeps 43% of the extra sales. This engine keeps 67%, and 71% when it is trained for profit directly.** Measured once, on 2.8 million customers of a randomized ad experiment that no choice had touched.

![Extra sales kept for every budget](docs/images/final_test.png)

<!-- table:final_test -->
| Voucher spend | Profit-trained | Two-step | Likely buyers | Likely buyers, from conversions | Random | Profit-trained minus two-step |
|---|---|---|---|---|---|---|
| 25% | 44.0 (39.0 to 50.3) | 40.4 (35.7 to 46.2) | 16.9 (11.2 to 22.1) | 13.0 (6.9 to 18.4) | 25.1 (18.2 to 30.9) | +3.6 (−0.4 to +7.8) |
| 50% | 70.6 (64.4 to 78.2) | 67.3 (61.1 to 74.4) | 43.0 (37.1 to 48.7) | 42.2 (35.8 to 48.4) | 50.4 (43.5 to 57.6) | +3.4 (−2.3 to +9.0) |
| 75% | 83.0 (78.1 to 88.9) | 85.2 (79.9 to 91.4) | 72.0 (66.5 to 76.8) | 73.8 (69.3 to 78.3) | 75.3 (69.9 to 82.0) | −2.2 (−7.3 to +3.0) |
<!-- /table -->

Share of all extra sales kept, in %, with 95% intervals. The difference between the engine's two versions is **not** clear: +3.4 points at half the spend, with an interval from −2.3 to +9.0. That is why the two-step version stays the default. The rule for this verdict was [published before the test](docs/decisions/004-final-choices.md). [Full report](reports/profit_training_report.md).

## Why it matters

Shops often send vouchers to the customers who are most likely to buy. Many of them would have bought anyway, so the voucher costs money and changes nothing. The engine looks for customers who buy *because of* the voucher, picks the voucher value, and stops when more budget no longer pays.

![Changing the budget in the dashboard](docs/gifs/budget.gif)

## Three data layers, never mixed

| Layer | What it shows |
|---|---|
| Criteo: 14 million real, randomized ad impressions | Which model ranks customers best. No euros |
| Hillstrom: 64,000 real, randomized e-mails | Whether a personal choice between treatments pays |
| A simulated shop | Euros, voucher values and the dashboard |

## In the simulated shop

True profit with a €20,000 budget, mean of five shops. The engine sends nothing when the test does not prove a profit.

<!-- table:worlds -->
| World | Best possible | Engine | Random | Likely buyers | Campaign recommended | Largest solver gap |
|---|---|---|---|---|---|---|
| Strong effects | €26,650 | €17,347 | −€302 | −€4,434 | 5 of 5 | 0.24% |
| Weak effects | €2,554 | €0 | −€12,830 | −€14,901 | 0 of 5 | 0.00% |
| No effect | €0 | €0 | −€20,084 | −€20,283 | 0 of 5 | 0.00% |
| Noisy details, small test | €26,634 | €0 | −€292 | −€3,155 | 0 of 5 | 0.31% |
<!-- /table -->

## What did not work

- **Personal choice between two e-mails.** One e-mail for everybody did as well: [report](reports/coupon_report.md).
- **Usual ranking scores.** Qini and AUUC prefer likely buyers, the worst choice once vouchers cost money: [decision 003](docs/decisions/003-which-effect-model.md).
- **Training for profit as a sure win.** It leads on average in the final test, but not clearly. In the simulator it earns more in two worlds and does worse when vouchers have no effect: [report](reports/simulator_report.md).
- **A small, noisy test.** The engine then sends nothing and misses a real profit.

## Read more

[Decision memo](reports/decision_memo_en.md) · [Deutsch](README.de.md) · [Model comparison](reports/effect_models_report.md) · [Data report](reports/data_report_criteo.md) · [Simulator](reports/simulator_report.md) · [Model card](reports/model_card.md) · [Live test design](reports/test_design.md) · [Running it on Azure](infra/README.md)

## Quick start

You need [uv](https://docs.astral.sh/uv/). Java 17 is fetched into the project folder if it is missing. `engine data` downloads the data, runs the Spark job and writes the data report. On a computer with little free memory, set `ENGINE_SPARK_CORES=2`, `ENGINE_SPARK_MEMORY=900m` and `POLARS_MAX_THREADS=4` first.

```
git clone https://github.com/dhakshithamohanrao/discount-decision-engine.git
cd discount-decision-engine
uv sync --all-extras
uv run engine data
uv run streamlit run app/dashboard.py
```

The dashboard and the API (`uv run uvicorn engine.api.main:app`) use only the simulated shop, so they also run without the data. `uv run engine reproduce` repeats every study, and `uv run engine results` redraws all charts and tables.

## Author

Dhakshitha Mohan Rao. Code: [MIT](LICENSE). The datasets are not included and keep their own terms: Criteo uplift is CC BY-NC-SA 4.0.
