-- Which customer groups give the most extra conversions per euro?
-- Assumption for this example: every conversion in the treated group redeems one voucher of
-- EUR ${voucher_eur}. Criteo has no vouchers, so this shows the method, not a real cost.
WITH cuts AS (
  SELECT PERCENTILE_APPROX(${group_feature}, ARRAY(0.2, 0.4, 0.6, 0.8), 10000) AS q FROM events
),
grouped AS (
  SELECT 1 + IF(${group_feature} > q[0], 1, 0) + IF(${group_feature} > q[1], 1, 0)
           + IF(${group_feature} > q[2], 1, 0) + IF(${group_feature} > q[3], 1, 0) AS customer_group,
         IF(${treatment} > 0, 1, 0) AS treated,
         ${outcome} AS outcome
  FROM events CROSS JOIN cuts
),
rates AS (
  SELECT customer_group,
         COUNT(*) AS customers,
         AVG(IF(treated = 1, outcome, NULL)) AS treated_rate,
         AVG(IF(treated = 0, outcome, NULL)) AS control_rate
  FROM grouped
  GROUP BY customer_group
),
economics AS (
  SELECT *,
         1000 * (treated_rate - control_rate) AS extra_per_1000,
         1000 * treated_rate * ${voucher_eur} AS cost_per_1000,
         (treated_rate - control_rate) / NULLIF(treated_rate * ${voucher_eur}, 0) AS effect_per_euro
  FROM rates
)
SELECT RANK() OVER (ORDER BY effect_per_euro DESC) AS rank,
       customer_group,
       customers,
       ROUND(1000 * control_rate, 3) AS control_per_1000,
       ROUND(1000 * treated_rate, 3) AS treated_per_1000,
       ROUND(extra_per_1000, 3) AS extra_per_1000,
       ROUND(cost_per_1000, 2) AS cost_eur_per_1000,
       ROUND(effect_per_euro, 4) AS extra_per_euro,
       ROUND(100 * SUM(extra_per_1000 * customers) OVER (ORDER BY effect_per_euro DESC)
             / SUM(extra_per_1000 * customers) OVER (), 1) AS cumulative_effect_pct
FROM economics
ORDER BY rank
