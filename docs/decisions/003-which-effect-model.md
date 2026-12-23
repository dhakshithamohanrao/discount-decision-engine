# 003: Which effect model the two-step engine uses

**Decision.** The two-step engine for Criteo uses the **DR-learner, trained on visits, ranked by extra conversions per redeemed voucher**. The choice was made on validation data only. The test set is still closed.

**The deciding number was fixed before the results:** the share of extra conversions kept at half of the full voucher spend, averaged over five seeds. A redeemed voucher is one purchase by a contacted customer. Criteo has ads and not vouchers, so this cost is an assumption.

## What we saw

The [full table](../../reports/effect_models_report.md) has every model and interval.

- **Likely buyers are the wrong target when vouchers cost money.** With the top 20% of customers they keep 95% of the extra conversions, which looks excellent. At half of the voucher spend they keep only 42% to 48%, which is no better than random order.
- **Divide by the cost.** Ranking by effect per voucher beats ranking by the largest effect for every model trained on conversions, and never loses clearly for models trained on visits.
- **Learn from visits.** Conversions are rare, 0.29% of customers. Visits are about 16 times as common, and models trained on them rank conversions better. A visit is still not a sale, so the outcome we measure is always a conversion.
- **The three learners are close.** Their intervals overlap. The DR-learner has the best average, but we do not claim that it is better than the X-learner.
- **Qini and AUUC would have chosen another model.** They reward likely buyers, because they count contacted customers and not redeemed vouchers. Several rankings with a negative Qini are the best ones for the budget.

## Checks

- Weighting for the small imbalance between the groups moves single results by up to 7 points. The leading rankings stay in front, and likely buyers fall further behind.
- The predicted effects agree with the observed ones in 7 to 9 of 10 customer groups. Calibration helps the DR-learner and does not help the T-learner.

## Added later: the causal forest

The causal forests finished after this decision and after the final test, because the computer ran short of memory. They changed no choice. A forest trained on 500,000 customers keeps 59% at half the spend: better than likely buyers, below the DR-learner's 69%. A different family of models therefore agrees that effect per voucher is the right ranking. The forests saw 6% of the training customers, so this is not a fair contest between model families.
