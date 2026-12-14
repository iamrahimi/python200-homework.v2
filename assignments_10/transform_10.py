"""Incrementally classify and enrich raw weather records."""

# Video link: https://youtu.be/2ZV3JTBTQZQ 

from __future__ import annotations

import os
import importlib.util
from pathlib import Path
import sys

from dotenv import load_dotenv
from openai import OpenAI
from prefect import flow, task
from supabase import Client, create_client

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
CLASSIFIER_FILE = SCRIPT_DIRECTORY / "models" / "classifier.py"
if not CLASSIFIER_FILE.is_file():
    raise FileNotFoundError(
        f"Classifier code not found at {CLASSIFIER_FILE}. Keep the models "
        "folder beside transform_10.py, with classifier.py inside it."
    )

# Load this assignment's classifier directly from its file path. This avoids
# conflicts with unrelated Python packages that may also be named "models".
classifier_spec = importlib.util.spec_from_file_location(
    "ctd_weather_classifier", CLASSIFIER_FILE
)
if classifier_spec is None or classifier_spec.loader is None:
    raise ImportError(f"Could not load classifier module at {CLASSIFIER_FILE}.")
classifier_module = importlib.util.module_from_spec(classifier_spec)
sys.modules[classifier_spec.name] = classifier_module
classifier_spec.loader.exec_module(classifier_module)
WeatherClassifier = classifier_module.WeatherClassifier


TABLE_RAW = "weather_raw"
TABLE_ENRICHED = "weather_enriched"
PAGE_SIZE = 1000
LLM_MODEL = "gpt-4o-mini"
FALLBACK_SUMMARY = "A recommendation could not be generated for this day."


def get_supabase_client() -> Client:
    """Build a Supabase client from credentials in the repository .env file."""
    load_dotenv()
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    if not url or not key:
        missing = []
        if not url:
            missing.append("SUPABASE_URL")
        if not key:
            missing.append("SUPABASE_KEY")
        raise ValueError(
            f"Missing {', '.join(missing)}. Add them to your .env file."
        )
    return create_client(url, key)


def fetch_all_rows(supabase: Client, table_name: str, columns: str) -> list[dict]:
    """Fetch every row in pages, avoiding the API's default row limit."""
    rows = []
    start = 0
    while True:
        result = (
            supabase.table(table_name)
            .select(columns)
            .order("date")
            .range(start, start + PAGE_SIZE - 1)
            .execute()
        )
        page = result.data or []
        rows.extend(page)
        if len(page) < PAGE_SIZE:
            break
        start += PAGE_SIZE
    return rows


# --- Step 1: Incremental Read ---
@task(name="Read unprocessed weather")
def read_unprocessed_records() -> list[dict]:
    supabase = get_supabase_client()
    raw_records = fetch_all_rows(supabase, TABLE_RAW, "*")
    enriched_records = fetch_all_rows(supabase, TABLE_ENRICHED, "date")
    enriched_dates = {row["date"] for row in enriched_records}
    unprocessed = [
        row for row in raw_records if row["date"] not in enriched_dates
    ]

    print(f"Raw records: {len(raw_records)}")
    print(f"Already enriched: {len(enriched_records)}")
    print(f"To process this run: {len(unprocessed)}")
    return unprocessed


# --- Step 2: ML Transform ---
@task(name="Classify weather")
def classify_records(records: list[dict]) -> list[dict]:
    if not records:
        print("No unprocessed records to classify.")
        return []

    model_path = SCRIPT_DIRECTORY / "models" / "weather_classifier.pkl"
    classifier = WeatherClassifier(model_path)
    predictions = classifier.predict(records)

    enriched = []
    for record, prediction in zip(records, predictions):
        enriched.append(
            {
                "date": record["date"],
                "temperature_2m_max": record["temperature_2m_max"],
                "temperature_2m_min": record["temperature_2m_min"],
                "precipitation_sum": record["precipitation_sum"],
                "wind_speed_10m_max": record["wind_speed_10m_max"],
                "good_for_running": prediction.label == "good",
                "confidence": prediction.probability,
            }
        )

    good_count = sum(row["good_for_running"] for row in enriched)
    probabilities = [row["confidence"] for row in enriched]
    print(f"Classified {good_count} of {len(enriched)} days as good for running.")
    print(
        "Probability range for good-running conditions: "
        f"{min(probabilities):.3f} to {max(probabilities):.3f}"
    )
    return enriched


# --- Step 3: LLM Transform ---
SYSTEM_PROMPT = (
    "You are a concise weather recommendation assistant. Based on the supplied "
    "weather measurements and the ML model's good-or-skip prediction, write "
    "exactly one sentence recommending whether it is a good day for running. "
    "Briefly mention the most relevant weather conditions. Do not change or "
    "contradict the model's prediction, and do not add facts not in the input."
)


def make_user_message(record: dict) -> str:
    prediction = "good for running" if record["good_for_running"] else "skip running"
    return (
        f"Date: {record['date']}\n"
        f"Maximum temperature: {record['temperature_2m_max']} °C\n"
        f"Minimum temperature: {record['temperature_2m_min']} °C\n"
        f"Precipitation: {record['precipitation_sum']} mm\n"
        f"Maximum wind speed: {record['wind_speed_10m_max']} km/h\n"
        f"ML classifier prediction: {prediction}\n"
        f"Probability of good-running conditions: {record['confidence']:.3f}"
    )


@task(name="Generate LLM recommendations")
def enrich_with_llm(records: list[dict]) -> list[dict]:
    if not records:
        print("No unprocessed records need LLM enrichment.")
        return []

    try:
        load_dotenv()
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    except Exception as error:
        print(f"Could not initialize the OpenAI client: {error}")
        client = None

    for index, record in enumerate(records, start=1):
        summary = FALLBACK_SUMMARY
        if client is not None:
            try:
                response = client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": make_user_message(record)},
                    ],
                )
                generated = response.choices[0].message.content
                if generated and generated.strip():
                    summary = generated.strip()
            except Exception as error:
                print(f"LLM request failed for {record['date']}: {error}")

        record["llm_summary"] = summary
        if index % 50 == 0:
            print(f"Generated recommendations for {index}/{len(records)} records.")

    print(f"Finished LLM enrichment for {len(records)} records.")
    return records


# --- Step 4: Load ---
@task(name="Load enriched weather")
def load_enriched_records(records: list[dict]) -> None:
    if records:
        supabase = get_supabase_client()
        rows_to_save = [
            {
                "date": record["date"],
                "good_for_running": record["good_for_running"],
                "confidence": record["confidence"],
                "llm_summary": record["llm_summary"],
            }
            for record in records
        ]
        result = (
            supabase.table(TABLE_ENRICHED)
            .upsert(rows_to_save, on_conflict="date")
            .execute()
        )
        print(f"Upserted {len(rows_to_save)} enrichment records.")
        if result.data is not None:
            print(f"Rows returned by Supabase: {len(result.data)}")
    else:
        print("No enrichment records to load.")

    verify_enriched_table()


def verify_enriched_table() -> None:
    supabase = get_supabase_client()
    count_result = (
        supabase.table(TABLE_ENRICHED)
        .select("date", count="exact")
        .limit(1)
        .execute()
    )
    total = count_result.count or 0
    sample_result = (
        supabase.table(TABLE_ENRICHED)
        .select("date, good_for_running, confidence, llm_summary")
        .order("date")
        .limit(5)
        .execute()
    )
    good_result = (
        supabase.table(TABLE_ENRICHED)
        .select("date", count="exact")
        .eq("good_for_running", True)
        .limit(1)
        .execute()
    )

    print(f"Total rows in {TABLE_ENRICHED}: {total}")
    print("Five sample rows:")
    for row in sample_result.data or []:
        print(row)
    print(f"Days classified as good for running: {good_result.count or 0}")


# --- Step 7: Orchestrate with Prefect ---
@flow(name="Double-Transform Weather Pipeline", log_prints=True)
def weather_pipeline() -> None:
    raw_records = read_unprocessed_records()
    classified_records = classify_records(raw_records)
    enriched_records = enrich_with_llm(classified_records)
    load_enriched_records(enriched_records)


if __name__ == "__main__":
    weather_pipeline()


# --- Step 5: Review the LLM summaries ---
# Strong example (2023-01-09): the classifier predicted skip (good_for_running
# is false; probability of good conditions is about 0.00013). The LLM wrote,
# "It is not a good day for running due to the 9.3 mm of precipitation and high
# wind speed of 30.8 km/h." This is accurate: the raw row has 9.3 mm of
# precipitation and 30.8 km/h maximum wind.
#
# Weak example (2023-01-05): the classifier predicted skip (good_for_running is
# false; probability of good conditions is about 0.03472). The LLM wrote,
# "It is not a good day for running due to the likelihood of rain and high wind
# speed." The wind explanation is supported by the 32.1 km/h measurement, but
# the raw precipitation total is only 2.9 mm, so claiming a likelihood of rain
# is not well supported by the supplied daily total. The model likely predicted
# skip because the wind exceeded its 30 km/h threshold; the LLM instead focused
# on a loosely described rain explanation. This may reflect the LLM turning a
# daily precipitation amount into a forecast-like claim that was not provided.


# --- Step 8: Reflection ---
# The classifier was trained on Seattle weather data from 2023, and the Week 9
# data was also collected for Seattle, so I expect it to be more reliable on
# this data than on weather from a very different city. A different city may
# have a different climate and weather distribution, so the model could make
# less accurate predictions outside the data it learned from. The LLM uses the
# model's prediction and weather features to write a recommendation; it does
# not change the boolean prediction stored in the database. This makes the LLM
# additive, though a poorly worded summary could still confuse someone about
# the model's result. For 50,000 records, my main concerns would be LLM cost,
# processing time, and API rate limits because the pipeline sends one request
# per record. Incremental processing reduces repeat work, and batching or
# controlled parallel requests with caching could help manage cost and latency.
