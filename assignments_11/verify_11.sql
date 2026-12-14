-- Raw table summary
SELECT
    COUNT(*) AS total_rows,
    MAX(loaded_at) AS most_recent_loaded_at
FROM weather_raw;

-- Results from Supabase SQL Editor: 
-- total_rows: 366
-- 2026-12-11 23:09:20.922217+00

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

-- Results from Supabase SQL Editor: 
-- total_rows: most_recent_enriched_at: good_for_running_percentage
-- 366 : 2026-12-14 20:04:45.686905+00 : 66.7

-- Interpretation (complete after running the pipeline and both queries):
-- Record whether loaded_at and enriched_at are from this run. DEFAULT now() is
-- evaluated when a row is inserted; conflict updates and dates skipped by the
-- incremental transform can leave these timestamps unchanged. Explain what
-- happened to the rows in this run, using the actual timestamps above.
-- My good-running percentage was [X.X]%. This [did/did not] match my expectation
-- for Seattle because [brief explanation based on the result and weather].
