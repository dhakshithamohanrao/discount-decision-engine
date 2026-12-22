# Training for profit against predicting first

**Layer: real online ads (Criteo).** Share of all extra conversions kept, in %, with 95% intervals over five seeds and 1,000 bootstrap samples. The cost of one voucher per conversion is an assumption.

## Final test

2,794,732 test customers with 8,169 conversions. The test set was opened [once](test_set_openings.md), after [decision 004](../docs/decisions/004-final-choices.md).

<!-- table:final_test -->
| Voucher spend | Profit-trained | Two-step | Likely buyers | Likely buyers, from conversions | Random | Profit-trained minus two-step |
|---|---|---|---|---|---|---|
| 25% | 44.0 (39.0 to 50.3) | 40.4 (35.7 to 46.2) | 16.9 (11.2 to 22.1) | 13.0 (6.9 to 18.4) | 25.1 (18.2 to 30.9) | +3.6 (−0.4 to +7.8) |
| 50% | 70.6 (64.4 to 78.2) | 67.3 (61.1 to 74.4) | 43.0 (37.1 to 48.7) | 42.2 (35.8 to 48.4) | 50.4 (43.5 to 57.6) | +3.4 (−2.3 to +9.0) |
| 75% | 83.0 (78.1 to 88.9) | 85.2 (79.9 to 91.4) | 72.0 (66.5 to 76.8) | 73.8 (69.3 to 78.3) | 75.3 (69.9 to 82.0) | −2.2 (−7.3 to +3.0) |
<!-- /table -->

**No clear winner.** The profit-trained model is ahead at 25% and 50% of the spend and behind at 75%. Every interval of the difference includes zero. Both approaches clearly beat likely buyers at every budget.

![Final test](../docs/images/final_test.png)

## Validation

These customers chose the settings, so the numbers are slightly too good.

<!-- table:final_validation -->
| Voucher spend | Profit-trained | Two-step | Likely buyers | Likely buyers, from conversions | Random | Profit-trained minus two-step |
|---|---|---|---|---|---|---|
| 25% | 43.7 (39.2 to 49.5) | 39.1 (34.3 to 44.6) | 17.9 (12.2 to 23.2) | 17.2 (11.5 to 22.5) | 25.9 (18.5 to 31.7) | +4.6 (+0.4 to +8.7) |
| 50% | 73.6 (67.2 to 81.5) | 71.6 (65.0 to 79.0) | 47.2 (41.3 to 52.8) | 41.9 (36.0 to 47.4) | 50.0 (41.6 to 56.8) | +2.0 (−3.5 to +8.1) |
| 75% | 90.7 (85.1 to 97.4) | 88.7 (83.1 to 96.0) | 74.4 (69.6 to 79.1) | 74.1 (69.3 to 78.9) | 74.1 (67.3 to 80.5) | +2.0 (−2.4 to +6.6) |
<!-- /table -->

On validation the profit-trained model led at all three budgets, and its lead at 25% was just clear. The final test did not confirm that. This is why the test set stays closed until the end.

## When to use which

| Situation | Use |
|---|---|
| Vouchers may annoy some customers, or may not work at all | Two-step. The profit-trained model cannot represent a zero or negative effect |
| You need predicted sales and euros, not only a ranking | Two-step |
| The effect is proven, the budget is small, and only the order of customers matters | Profit-trained is worth testing. It led at small budgets here and in the [simulator](simulator_report.md) |
| Training time matters | Profit-trained. It learns from buyers and visitors only: about 3 seconds instead of 50 |

The two-step engine stays the default.
