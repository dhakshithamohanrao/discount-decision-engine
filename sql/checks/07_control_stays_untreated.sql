-- Did anybody in the control group see the ad?
SELECT 'control customers exposed' AS check_name,
       CAST(COUNT(*) AS DOUBLE) AS observed,
       0.0D AS expected,
       COUNT(*) = 0 AS passed
FROM events
WHERE ${treatment} = 0 AND (${control_exposed})
