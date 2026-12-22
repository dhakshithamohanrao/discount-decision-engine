-- Do the visit and conversion rates per group match the published ones?
WITH expected (treatment_group, label, rate, tolerance) AS (VALUES ${rate_rows}),
long AS (
  SELECT ${treatment} AS treatment_group, STACK(${label_count}, ${label_stack}) AS (label, value)
  FROM events
),
observed AS (
  SELECT treatment_group, label, AVG(value) AS rate FROM long GROUP BY treatment_group, label
)
SELECT CONCAT(e.label, ' rate, group ', e.treatment_group) AS check_name,
       o.rate AS observed,
       CAST(e.rate AS DOUBLE) AS expected,
       ABS(o.rate - e.rate) <= e.tolerance AS passed
FROM expected AS e LEFT JOIN observed AS o USING (treatment_group, label)
ORDER BY check_name
