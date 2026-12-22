# 001: Three data layers, and why Criteo is not called discount data

**Decision.** The project uses three separate data layers. Each has its own configuration, models and results, and every table and dashboard page names the layer it comes from.

| Layer | What it proves | What it cannot prove |
|---|---|---|
| Criteo uplift v2.1: real ads, 13,979,592 rows | The effect models work at scale on a real experiment | Anything about discounts or euros |
| MT-LIFT: real coupons in five groups, 5,541,842 rows | Choosing between several coupon types | Coupon values in euros, which are not published |
| Our own simulator | The optimizer finds the right answer, because the true effect is known | That real customers behave this way |

**Why.** No public dataset has randomized vouchers, prices, margins and customer details together. Criteo recorded what happened when some users were shown *ads*. It has no voucher and no price. Calling it discount data would be untrue, and anyone who knows the dataset would notice at once.

On Criteo we therefore state costs only as an assumption, for example "each conversion redeems one voucher of equal value", and we never turn a Criteo result into euros of profit.

**Terms.** Criteo publishes the dataset [on Hugging Face](https://huggingface.co/datasets/criteo/criteo-uplift) under CC BY-NC-SA 4.0: name the source, no commercial use, share adaptations alike. This repository contains only summary results. It contains neither the data nor models trained on it. The [MT-LIFT page](https://github.com/MTDJDSP/MT-LIFT) states no licence, so nothing derived from single rows is published.
