# Decision memo: who should get a voucher?

**Recommendation.** Stop sending vouchers to the customers who are most likely to buy. Run a live test of the engine's plan with a random control group, and launch only if the test shows a profit.

**All euros in this memo come from a simulated shop. They show how the engine decides, not what your shop will earn.**

## Why

- Likely buyers often buy anyway. In a real, randomized ad experiment with 2.8 million customers, targeting them kept only **43%** of the extra sales at half of the voucher spend. That is no better than choosing at random. The engine kept **67%** (95% interval 61 to 74).
- The engine also says when to stop. In the simulated shop, more budget stopped adding profit at about €38,000.

## What the plan looks like

Simulated shop with 100,000 customers and a budget of €20,000:

| Plan | Vouchers | Expected profit | 95% interval |
|---|---|---|---|
| **Engine** | 22,600 | **€15,654** | €10,638 to €20,670 |
| Random customers | 26,187 | €1,621 | −€2,869 to €6,112 |
| Likely buyers | 16,673 | −€4,295 | −€9,097 to €507 |

10,000 customers receive nothing on purpose. They are the control group that shows later what the vouchers really did.

## Risks

- **The effect may be too small.** The engine then recommends sending nothing. In two of four simulated worlds that was right. In a third, with a small and noisy test, it missed a profit.
- **Customers may learn to wait for vouchers.** Nothing here measures that. Keep a control group after the launch.
- **Vouchers do not reach all age groups equally.** In the simulated shop, 30% of customers under 30 received one, and 17% of those over 60. Check this with your own customers.

## Open legal points

- German law (Art. 246a § 1 EGBGB) requires shops to say when a price was personalized by automated decision-making. **Whether a personal voucher counts is a question for a lawyer, before the test.**
- Profiling needs a legal basis under the GDPR, and customers need a working way to opt out.

## The decision we ask for

Approve a [live test](test_design.md) with three groups: no voucher, today's rule, and the engine. With a purchase rate near 8%, finding a 10% change takes about 19,200 customers per group. With a rate of 0.31% it takes about 530,000.
