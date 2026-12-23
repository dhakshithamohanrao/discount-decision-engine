# Effect models on Criteo validation data

**Layer: real online ads.** 2,796,342 validation customers with 8,141 conversions, five seeds, 95% bootstrap intervals that cover customers and training seeds. The outcome is always a conversion, also for models trained on visits. Vouchers are an assumption: every purchase by a contacted customer costs one.

**Kept at half the spend** is the deciding number. It says how many of all extra conversions remain when only half of the vouchers are paid for. Random order keeps about half.

<!-- table:effect_models -->
| Model | Learned from | Ranking | Kept at half the spend, % | Kept with the top 20% of customers, % | Qini | AUUC |
|---|---|---|---|---|---|---|
| DR-learner | visit | effect per voucher | 69.4 (62.8 to 76.6) | 5.1 (3.0 to 7.3) | -0.094 | -0.003 |
| DR-learner | visit | largest effect | 68.6 (62.0 to 75.5) | 95.8 (90.7 to 102.2) | 0.199 | 0.006 |
| X-learner | visit | effect per voucher | 68.3 (61.8 to 74.9) | 8.7 (6.2 to 11.2) | -0.091 | -0.003 |
| T-learner | visit | effect per voucher | 66.6 (60.6 to 73.5) | 22.2 (18.6 to 25.8) | -0.026 | -0.001 |
| T-learner | visit | largest effect | 66.5 (60.3 to 73.6) | 91.4 (85.7 to 97.3) | 0.177 | 0.006 |
| X-learner | visit | largest effect | 66.0 (59.7 to 72.3) | 93.4 (87.4 to 99.4) | 0.195 | 0.006 |
| DR-learner | conversion | effect per voucher | 62.8 (57.0 to 69.5) | 2.8 (1.2 to 4.4) | -0.112 | -0.004 |
| X-learner | conversion | effect per voucher | 62.0 (55.8 to 68.1) | 7.5 (4.9 to 10.7) | -0.090 | -0.003 |
| T-learner | conversion | effect per voucher | 60.5 (54.3 to 67.9) | 22.2 (16.5 to 28.3) | -0.011 | -0.000 |
| Causal forest | conversion | effect per voucher | 58.7 (52.0 to 66.6) | 7.0 (−1.0 to 19.8) | -0.092 | -0.003 |
| Causal forest | visit | effect per voucher | 58.5 (50.7 to 66.6) | 6.0 (2.3 to 11.6) | -0.123 | -0.004 |
| Causal forest | visit | largest effect | 56.8 (48.9 to 64.8) | 95.0 (91.6 to 98.4) | 0.196 | 0.006 |
| T-learner | conversion | largest effect | 52.2 (46.0 to 58.3) | 86.5 (80.6 to 93.4) | 0.158 | 0.005 |
| Random | nothing | random | 50.0 (41.7 to 56.9) | 20.2 (12.4 to 26.8) | -0.001 | -0.000 |
| DR-learner | conversion | largest effect | 49.0 (42.8 to 54.7) | 92.7 (88.5 to 96.8) | 0.192 | 0.006 |
| X-learner | conversion | largest effect | 48.5 (42.7 to 53.3) | 93.2 (89.8 to 97.0) | 0.194 | 0.006 |
| Purchase probability | visit | likely buyers | 47.8 (42.1 to 53.0) | 95.0 (92.3 to 98.1) | 0.200 | 0.006 |
| Causal forest | conversion | largest effect | 44.0 (35.7 to 51.7) | 92.4 (88.5 to 96.1) | 0.190 | 0.006 |
| Purchase probability | conversion | likely buyers | 41.9 (36.3 to 47.3) | 95.9 (93.2 to 98.7) | 0.204 | 0.007 |
<!-- /table -->

![Every ranking at half the spend](../docs/images/model_ranking.png)

![Extra conversions for every budget](../docs/images/model_budget_curves.png)

![Calibration of the DR-learner trained on conversions](../docs/images/calibration.png)

Decision and reasons: [003](../docs/decisions/003-which-effect-model.md).
