-- Nobody can buy without visiting first.
SELECT 'conversions without a visit' AS check_name,
       CAST(COUNT(*) AS DOUBLE) AS observed,
       0.0D AS expected,
       COUNT(*) = 0 AS passed
FROM events
WHERE ${funnel_broken}
