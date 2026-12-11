-- Query 1: Row count and date range
SELECT
    COUNT(*) AS total_rows,
    MIN(date) AS earliest_date,
    MAX(date) AS latest_date
FROM public.weather_raw;

-- Result: Run this query in the Supabase SQL Editor and paste the result here.
-- total_rows | earliest_date | latest_date
-- ...        | ...           | ...


-- Query 2: Rows missing one or more weather values
SELECT COUNT(*) AS rows_with_missing_weather_values
FROM public.weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum IS NULL
   OR wind_speed_10m_max IS NULL;

-- Result: Run this query in the Supabase SQL Editor and paste the result here.
-- rows_with_missing_weather_values
-- ...


-- Reflection: After running both queries, compare their results with the
-- Python verification output. 2023 has 365 days. If the table contains more
-- rows or a later date, check whether earlier warmup/test inserts or other
-- pipeline runs added dates outside 2023. Replace this comment with your
-- actual comparison and explanation after running the queries.
