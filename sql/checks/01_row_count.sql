-- Is every row of the source file here?
SELECT 'row count' AS check_name,
       CAST(COUNT(*) AS DOUBLE) AS observed,
       CAST(${expected_rows} AS DOUBLE) AS expected,
       COUNT(*) = ${expected_rows} AS passed
FROM events
