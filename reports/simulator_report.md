# Simulator report

**Layer: simulated customers.** All euros here come from a shop we made up. Its rules were fixed before the optimizer was written, and all four worlds are reported.

## Does the engine find a profitable plan?

Budget €20,000, 100,000 customers, mean of five simulated shops. "Best possible" knows every customer's true probabilities, which nobody has in real life. All profits are true profits.

<!-- table:worlds -->
| World | Best possible | Engine | Random | Likely buyers | Campaign recommended | Largest solver gap |
|---|---|---|---|---|---|---|
| Strong effects | €26,650 | €17,347 | −€302 | −€4,434 | 5 of 5 | 0.24% |
| Weak effects | €2,554 | €0 | −€12,830 | −€14,901 | 0 of 5 | 0.00% |
| No effect | €0 | €0 | −€20,084 | −€20,283 | 0 of 5 | 0.00% |
| Noisy details, small test | €26,634 | €0 | −€292 | −€3,155 | 0 of 5 | 0.31% |
<!-- /table -->

- **Strong effects.** The engine earns most of what is possible, while random customers and likely buyers lose money.
- **Weak effects and noisy details.** The engine sends nothing, because the test does not prove a profit. With weak effects that avoids a loss. With noisy details it is too careful and misses a profit, which is the price of asking for evidence first.
- **No effect.** The engine recommends an empty plan in every shop, as it should.
- **Where profit is lost.** The fast solver is within 0.4% of the exact solution. Almost all of the gap to the best possible plan comes from predictions, not from the optimizer.

![Profit for every budget](../docs/images/simulator_budget_curve.png)

![Who receives a voucher](../docs/images/voucher_mix.png)

## Two-step engine or training for profit?

Both approaches learn from the same test, use the same planner and get the same budget. They only differ in how they value a voucher. The numbers are true profits of the plan each one found, **before** the evidence rule, so that the choice of customers is compared and not the caution.

<!-- table:profit_worlds -->
| World | Spend | Two-step | Profit-trained | Difference |
|---|---|---|---|---|
| Strong effects | 25% | €16,980 | €18,977 | €1,997 (€1,571 to €2,422) |
| Strong effects | 50% | €22,110 | €23,428 | €1,318 (€431 to €2,205) |
| Strong effects | 75% | €21,704 | €23,167 | €1,462 (€395 to €2,530) |
| Weak effects | 25% | −€2,062 | −€1,846 | €216 (−€618 to €1,050) |
| Weak effects | 50% | −€2,062 | −€1,846 | €216 (−€618 to €1,050) |
| Weak effects | 75% | −€2,062 | −€1,846 | €216 (−€618 to €1,050) |
| No effect | 25% | −€6 | −€2,255 | −€2,249 (−€2,658 to −€1,839) |
| No effect | 50% | −€6 | −€2,255 | −€2,249 (−€2,658 to −€1,839) |
| No effect | 75% | −€6 | −€2,255 | −€2,249 (−€2,658 to −€1,839) |
| Noisy details, small test | 25% | €4,113 | €7,816 | €3,704 (€2,818 to €4,589) |
| Noisy details, small test | 50% | €5,413 | €9,108 | €3,696 (€2,329 to €5,062) |
| Noisy details, small test | 75% | €4,265 | €9,101 | €4,836 (€3,181 to €6,492) |
<!-- /table -->

- **Strong effects, and noisy details:** training for profit earns clearly more at every budget.
- **Weak effects:** no clear difference. Both plans would lose money, and the evidence rule stops both.
- **No effect:** training for profit is clearly worse. Its ratio cannot fall to zero or below, so it still finds customers who seem worth a voucher. The evidence rule stopped this plan in all five shops. Without that rule, do not use the profit-trained model when vouchers may not work at all.

![Difference between both approaches](../docs/images/simulator_profit.png)

## Rebuild

`uv run python -m engine.studies.simulator_gaps` and `uv run python -m engine.studies.simulator_profit`, then `uv run engine results`.
