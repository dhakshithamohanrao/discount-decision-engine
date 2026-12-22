-- Is the share of treated customers what the publisher describes?
SELECT 'share treated' AS check_name,
       AVG(IF(${treatment} > 0, 1, 0)) AS observed,
       CAST(${treated_share} AS DOUBLE) AS expected,
       ABS(AVG(IF(${treatment} > 0, 1, 0)) - ${treated_share}) < 0.001 AS passed
FROM events
