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

## Rebuild

`uv run python -m engine.studies.simulator_gaps`, then `uv run engine results`.
