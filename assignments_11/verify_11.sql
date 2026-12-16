-- Raw table summary
SELECT
    COUNT(*) AS total_rows,
    MAX(loaded_at) AS most_recent_loaded_at
FROM weather_raw;

-- Query result from the provided weather_raw export:
-- total_rows = 366
-- most_recent_loaded_at = 2026-12-11 23:09:20.922217+00

-- Enriched table summary
SELECT
    COUNT(*) AS total_rows,
    MAX(enriched_at) AS most_recent_enriched_at,
    ROUND(
        100.0 * (SELECT COUNT(*) FROM weather_enriched WHERE good_for_running = true)
        / NULLIF(COUNT(*), 0),
        1
    ) AS good_for_running_percentage
FROM weather_enriched;

-- Query result from the latest weather_enriched export:
-- total_rows = 365
-- most_recent_enriched_at = 2026-12-14 22:43:46.692152+00
-- good_for_running_percentage = 66.6

-- Interpretation:
-- The latest raw loaded_at is 2026-12-11 23:09:20.922217+00, before this
-- December 14 run. load_raw upserted 365 existing dates, so loaded_at stayed
-- at its insertion time; DEFAULT now() does not refresh it on conflict. The
-- latest enriched_at is 2026-12-14 22:43:46.692152+00 (2:43:46 PM Pacific),
-- matching this run's load_enriched step. The transform found no existing
-- enriched dates and loaded 365 records. The raw table has 366 rows because
-- it includes a Week 9 test row outside the 2023 extract; the transform has
-- now been changed to read all raw rows so that pending row can be enriched.
-- 66.6% of the enriched rows were classified as good for running. That seems
-- plausible for Seattle under this model's mild-temperature, low-rain, and
-- lower-wind thresholds: suitable days are common, though not every day.
