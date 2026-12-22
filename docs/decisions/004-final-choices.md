# 004: All choices before the Criteo test set is opened

Written and pushed **before** the test set was opened. Nothing below may change afterwards.

| Choice | Value | Why |
|---|---|---|
| Two-step engine | DR-learner, from visits, small trees | Best of its six tuning runs |
| Profit-trained model | From visits, small trees | Best of its six tuning runs |
| Tuning | Six validation runs each: three sizes, visits or conversions | The same effort for both |
| Outcome | Conversions | A visit is not a sale |
| Cost | One voucher per conversion of a contacted customer | An assumption. Criteo has ads |
| Deciding number | Extra conversions kept at 50% of the full voucher spend | Fixed before phase 2 |
| Also reported | 25% and 75% of the spend | Fixed in the plan |
| Seeds and intervals | Five seeds, 1,000 paired bootstrap samples, 95% | Covers customers and training luck |
| Likely buyers in the headline | Purchase model learned from visits | The stronger version on validation, so the comparison is not flattering. The version learned from conversions is reported too |

## How we will read the result

- The profit-trained model **wins** only if the 95% interval of its difference to the two-step engine at half the spend lies above zero. It **loses** if the interval lies below zero. Otherwise there is **no clear winner**.
- Without a clear winner, the two-step engine stays the default in the product. It can represent customers who react badly to a voucher, and it predicts euros as well as a ranking.
- The result is published whatever it shows.

## What validation showed

The profit-trained model was ahead at all three budgets, but at half the spend the interval of the difference included zero: +2.0 points (−3.5 to +8.1). Validation data chose the settings, so these numbers are slightly too good for both approaches.
