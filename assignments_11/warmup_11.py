# --- Prefect Orchestration ---

# Prefect Question 1
# A @flow defines and runs the overall workflow: it organizes tasks and their
# dependencies and provides a flow run that Prefect can track. A @task wraps an
# individual unit of work inside a flow, so Prefect can track its state, retries,
# logging, and caching.
#
# I would leave a Celsius-to-Fahrenheit helper undecorated. It is a fast,
# deterministic in-memory calculation with no I/O, so task orchestration adds
# overhead without providing much practical value. I would make it a task if it
# needed task-level observability, retries, or other orchestration features.

# Prefect Question 2
# @task(retries=3, retry_delay_seconds=30)


# Prefect Question 3
# Open the flow run in the Prefect UI, then select the failed transform task
# run. Check its Logs and task-run Details/State information. I would expect to
# find the exception message and traceback, the log lines immediately before
# the failure, the task's final Failed state, and any available run inputs or
# parameters. This should identify the failing operation and line. The
# load_enriched task did not run because it depends on the failed transform.

# --- Production Patterns ---

# Production Question 1
# response.raise_for_status() checks the HTTP response status and raises an
# HTTPError for unsuccessful 4xx or 5xx responses. In a pipeline task, that
# exception marks the task as Failed (and can trigger configured retries), so
# dependent downstream tasks are not run with a bad response.
#
# By contrast, printing an error does not raise an exception. The task can
# appear Completed, and downstream tasks may continue with missing or invalid
# data, potentially loading incorrect results.

# Production Question 2
# An upsert inserts a row when its conflict key is new, and updates the
# existing row when that key already exists. With date as the conflict key,
# rerunning load_raw after a partial pipeline failure updates the same daily
# rows instead of creating duplicate rows. This makes the load safe to repeat.
#
# With plain insert, a rerun could create duplicate dates if the table permits
# them. If date has a uniqueness constraint, the insert would instead fail on
# the existing date and could stop the pipeline.

# Production Question 3
from prefect import get_run_logger, task


@task
def log_enrichment_upsert(enrichment_records: list):
    logger = get_run_logger()
    logger.info("Upserted %d enrichment records", len(enrichment_records))


# Production Question 4
# The incremental processing check identifies records that already have
# enrichment and skips their ML/LLM work. Combined with upserting results by a
# stable key, reruns can process only missing or changed records without
# duplicating output, which supports idempotent behavior.
#
# Without the check, every run would repeat model inference and LLM calls for
# all 365 records, increasing runtime and API/model costs. Reprocessing could
# also overwrite existing results with different outputs (especially from a
# nondeterministic LLM), making previously stored data change unnecessarily.
