-- How many different feature rows exist? The rest are duplicates, which the split must respect.
SELECT 'unique feature rows' AS check_name,
       CAST(COUNT(DISTINCT feature_hash) AS DOUBLE) AS observed,
       CAST(${unique_rows} AS DOUBLE) AS expected,
       ${unique_rows} IS NULL OR COUNT(DISTINCT feature_hash) = ${unique_rows} AS passed
FROM events
