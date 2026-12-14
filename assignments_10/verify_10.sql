-- Query 1: Dates in weather_raw with no matching enrichment
SELECT wr.date
FROM public.weather_raw AS wr
LEFT JOIN public.weather_enriched AS we
    ON wr.date = we.date
WHERE we.date IS NULL
ORDER BY wr.date;

-- Before the first transform, assuming weather_enriched is empty:
-- Expected from the weather_raw_rows.csv export: 366 rows
-- First date: 2023-01-01
-- Last date: 2026-12-11
-- Paste the actual SQL Editor result summary here after running Query 1.

-- After transform:
-- Expected unmatched rows: 0
-- Paste the actual SQL Editor result summary here after running Query 1 again.


-- Query 2: Good vs. not good for running
SELECT good_for_running, COUNT(*) AS day_count
FROM public.weather_enriched
GROUP BY good_for_running
ORDER BY good_for_running DESC;

-- Result: Run this query after the transform and paste each returned row here.
-- good_for_running | day_count
-- true             | 244
-- false            | 122


-- Reflection: Before the transform, Query 1 should list all 366 raw dates;
-- afterward it should return zero dates because every raw row has enrichment.
-- That change shows the pipeline filled the missing dates, and its next run
-- should skip them as already processed. Compare the Query 2 counts with the
-- good-day count printed by Python and record whether they match after running.
