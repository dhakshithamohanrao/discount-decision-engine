# Discount decision engine

[![CI](https://github.com/dhakshithamohanrao/discount-decision-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/dhakshithamohanrao/discount-decision-engine/actions/workflows/ci.yml)

Decides who should get a voucher, how big it should be, and who should get nothing, so that a fixed budget creates the most extra profit.

**At half of the voucher spend, targeting likely buyers keeps 42% of the extra sales. This engine's best model keeps 69%.** Measured on 2.8 million validation customers of a randomized ad experiment. The final test set is still closed. [All models and intervals](reports/effect_models_report.md).

![Extra conversions for every budget](docs/images/model_budget_curves.png)

## Why it matters

Shops often send vouchers to the customers who are most likely to buy. Many of them would have bought anyway, so the voucher costs money and changes nothing. The engine looks for customers who buy *because of* the voucher, picks the voucher value, and stops when more budget no longer pays.

![The dashboard](docs/images/dashboard_plan.png)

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
- **Training for profit when vouchers have no effect.** It earns more in two simulated worlds and does worse in this one: [report](reports/simulator_report.md).
- **A small, noisy test.** The engine then sends nothing and misses a real profit.

## Read more

[Data report](reports/data_report_criteo.md) · [Simulator](reports/simulator_report.md) · [Model card](reports/model_card.md) · [Live test design](reports/test_design.md) · [Running it on Azure](infra/README.md)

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
