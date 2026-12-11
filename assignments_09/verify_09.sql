-- Query 1: Row count and date range
SELECT
    COUNT(*) AS total_rows,
    MIN(date) AS earliest_date,
    MAX(date) AS latest_date
FROM public.weather_raw;

-- Result from the weather_raw_rows.csv export:
-- total_rows | earliest_date | latest_date
-- 366        | 2023-01-01    | 2026-12-11


-- Query 2: Rows missing one or more weather values
SELECT COUNT(*) AS rows_with_missing_weather_values
FROM public.weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum IS NULL
   OR wind_speed_10m_max IS NULL;

-- Result from the weather_raw_rows.csv export:
-- rows_with_missing_weather_values
-- 0


-- Reflection: The CSV export shows 366 rows, from 2023-01-01 through
-- 2026-12-11, with no NULL values in the four weather columns. These results
-- should match the Python verification output if it was run against the same
-- table state. The 2023 API load contributes 365 daily records; the extra
-- row dated 2026-12-11 is the test record inserted by Warmup Question 1.
