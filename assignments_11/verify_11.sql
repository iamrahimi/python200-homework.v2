-- Raw table summary
SELECT
    COUNT(*) AS total_rows,
    MAX(loaded_at) AS most_recent_loaded_at
FROM weather_raw;

-- Query result: total_rows = 366. The provided weather_enriched CSV does not
-- include loaded_at, so enter the exact most_recent_loaded_at returned by this
-- raw-table query here; it cannot be calculated from the enriched export.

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
-- All 366 enriched rows in the export have enriched_at =
-- 2026-12-14 20:04:45.686905+00 (12:04:45 PM Pacific). They appear to have
-- been written together at that time. This is the run just completed only if
-- its Prefect run time matches; transform-skipped dates retain their earlier
-- DEFAULT now() timestamp. DEFAULT now() is assigned when a row is inserted,
-- so loaded_at must be compared with this run's time using the raw query above.
-- 66.7% of the enriched rows were classified as good for running. That seems
-- plausible for Seattle under this model's mild-temperature, low-rain, and
-- lower-wind thresholds: suitable days are common, though not every day.
