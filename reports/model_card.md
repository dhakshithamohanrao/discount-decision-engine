# Model card

**What it is.** An engine that proposes which customers get a voucher, how large it is, and who gets nothing. It has two interchangeable models: a two-step engine, which predicts purchases and then optimizes, and a profit-trained model, which learns extra margin per euro directly. A person approves every plan before it can be exported.

## Data

| Layer | Used for | Not used for |
|---|---|---|
| Criteo uplift: 13,979,592 rows of randomized online ads | Comparing models and rankings | Euros. Criteo has no vouchers and no prices |
| Hillstrom: 64,000 randomized e-mails | Choosing between treatments, automated tests | Large claims. It is small |
| Simulated shop | Euros, voucher sizes, the dashboard | Claims about real customers |

Results are never carried from one layer to another. All customers are anonymized or invented. The datasets are not in this repository.

## Intended use

- Planning a voucher campaign for a shop that has run a **randomized test** with the same vouchers.
- Showing when a campaign should not run at all.

## Do not use it

- Without a randomized test. Ordinary sales data cannot show what a voucher changes.
- For voucher values that were never tested. The engine refuses them.
- To set prices, credit terms or access to essential goods.
- To contact people who opted out. Pass them as excluded customers.
- With real customers before the legal questions below are answered.

## Limits

- **Evidence rule.** The engine recommends nothing unless the test proves a profit with 95% confidence. In the simulated shop with noisy details and a small test, that misses a profitable campaign.
- **Sleeping dogs.** The profit-trained model cannot represent customers who buy less because of a voucher. It gives them a value near zero. The two-step engine can represent them.
- **Costs.** One redeemed voucher per purchase of a contacted customer is an assumption.
- **Time.** The models know one moment. Customers may learn to wait for vouchers, and nothing here measures that.
- **Imbalance.** The Criteo groups are not perfectly balanced: a model can guess the treatment slightly better than chance (AUC 0.512). The [data report](data_report_criteo.md) has the details.

## Fairness

The models do not see age or region. In the simulated shop, vouchers still do not reach all age groups equally, because younger customers were made more price sensitive. Share of customers who receive a voucher, strong effects, €20,000 budget:

<!-- table:fairness -->
|  | Group | Receives a voucher |
|---|---|---|
| Age | 18-29 | 29.6% |
| Age | 30-44 | 21.9% |
| Age | 45-59 | 21.4% |
| Age | 60+ | 17.4% |
| Region | East | 22.6% |
| Region | North | 23.4% |
| Region | South | 22.9% |
| Region | West | 22.8% |
<!-- /table -->

Region makes no visible difference. Age does. Leaving a field out does not remove its influence, so a real shop has to check this with its own customers, and decide whether the difference is acceptable.

## Monitoring

`engine.monitor.drift` compares new customers and voucher shares with the training period and raises an alarm when they shift. After a campaign it compares the promised profit with the profit measured against the random control group.

## Legal questions for a real shop

- **GDPR.** Profiling needs a legal basis, and customers need a working way to opt out of direct marketing.
- **Personal prices.** German law (Art. 246a § 1 EGBGB) requires shops to say when a price was personalized by automated decision-making. Whether a personal voucher counts is an open question for a lawyer.
