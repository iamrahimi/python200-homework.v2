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

-- Query result from the provided weather_enriched export:
-- total_rows = 366
-- most_recent_enriched_at = 2026-12-14 20:04:45.686905+00
-- good_for_running_percentage = 66.7

-- Interpretation:
-- The latest raw loaded_at is 2026-12-11 23:09:20.922217+00, before the
-- pipeline's December 14 enriched_at timestamp, so the raw rows were originally
-- loaded before this run. The upsert did not refresh loaded_at for existing
-- dates; DEFAULT now() is applied when a row is inserted. All 366 enriched
-- rows have enriched_at = 2026-12-14 20:04:45.686905+00 (12:04:45 PM Pacific),
-- matching the enrichment export from the run completed on December 14.
-- The identical enriched_at values indicate those rows were enriched together;
-- dates skipped by the incremental transform would retain an older timestamp.
-- 66.7% of the enriched rows were classified as good for running. That seems
-- plausible for Seattle under this model's mild-temperature, low-rain, and
-- lower-wind thresholds: suitable days are common, though not every day.
