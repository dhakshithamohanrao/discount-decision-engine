-- Does any feature row sit in more than one split? Then the test set would leak into training.
SELECT 'feature rows in two splits' AS check_name,
       CAST(COUNT(*) AS DOUBLE) AS observed,
       0.0D AS expected,
       COUNT(*) = 0 AS passed
FROM (
  SELECT feature_hash FROM events GROUP BY feature_hash HAVING MIN(split) <> MAX(split)
)
