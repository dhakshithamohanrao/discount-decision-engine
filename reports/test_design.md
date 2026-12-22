# Live test before a full launch

**Question.** Does the engine's plan earn more per customer than sending nothing, and more than the shop's current voucher rule?

**Groups.** Customers are assigned at random, once, before any model looks at them.

| Group | Receives |
|---|---|
| Control | No voucher |
| Current rule | What the shop would send today |
| Engine | The engine's plan with the same budget |

**Main number.** Profit per customer after voucher and message costs, over everybody in the group. Counting only the people who got a voucher would be wrong, because the engine chose them.

**Size.** For 80% power and a two-sided 5% test:

| Purchase rate without voucher | Smallest change worth finding | Customers per group |
|---|---|---|
| 0.31% | 10% relative | about 530,000 |
| 7.9%, the simulated shop | 10% relative | about 19,200 |

These sizes are for the purchase rate. Profit varies more from customer to customer, so recompute the size with the shop's own profit data before the start.

**Rules.**
1. Fix the size, the duration and the main number before the start. Do not stop early because the numbers look good.
2. Run at least two full buying cycles, so that purchases which only moved forward in time are counted.
3. Exclude customers who opted out before the random assignment.
4. Stop early only for harm: if the engine's group is clearly less profitable than control, using a stricter limit of 99.9%.
5. Keep a random control group of 5 to 10% after the launch. It is the only way to notice when the effect fades.

**Decision.** Launch if the 95% interval of engine minus control is above zero, and engine minus current rule is not clearly below zero. In every other case, keep the current rule and publish the result inside the company anyway.

The dashboard's test design page computes the size for other rates.
