-- Are the splits about 60, 20 and 20 percent?
WITH expected (split, share) AS (VALUES ${share_rows}),
observed AS (
  SELECT split, COUNT(*) / SUM(COUNT(*)) OVER () AS share FROM events GROUP BY split
)
SELECT CONCAT('share in ', split) AS check_name,
       o.share AS observed,
       CAST(e.share AS DOUBLE) AS expected,
       ABS(o.share - e.share) < 0.02 AS passed
FROM expected AS e LEFT JOIN observed AS o USING (split)
ORDER BY check_name
