"""Full Seattle weather extract, load, classify, enrich, and load flow."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv
from openai import OpenAI
from prefect import flow, task
from supabase import Client, create_client


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
CLASSIFIER_FILE = SCRIPT_DIRECTORY / "models" / "classifier.py"
MODEL_FILE = SCRIPT_DIRECTORY / "models" / "weather_classifier.pkl"
TABLE_RAW = "weather_raw"
TABLE_ENRICHED = "weather_enriched"
PAGE_SIZE = 1000
LLM_MODEL = "gpt-4o-mini"
FALLBACK_SUMMARY = "A recommendation could not be generated for this day."
VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]

# Load the class from the assignment's models/classifier.py file. The classifier
# itself loads the saved model from the path passed to its constructor.
if not CLASSIFIER_FILE.is_file():
    raise FileNotFoundError(
        f"Classifier code not found at {CLASSIFIER_FILE}. Keep models/classifier.py "
        "and models/weather_classifier.pkl beside etl_pipeline.py."
    )
classifier_spec = importlib.util.spec_from_file_location(
    "ctd_weather_classifier", CLASSIFIER_FILE
)
if classifier_spec is None or classifier_spec.loader is None:
    raise ImportError(f"Could not load classifier module at {CLASSIFIER_FILE}.")
classifier_module = importlib.util.module_from_spec(classifier_spec)
sys.modules[classifier_spec.name] = classifier_module
classifier_spec.loader.exec_module(classifier_module)
WeatherClassifier = classifier_module.WeatherClassifier


def get_supabase_client() -> Client:
    """Create a Supabase client from SUPABASE_URL and SUPABASE_KEY."""
    load_dotenv()
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    if not url or not key:
        missing = [name for name, value in (("SUPABASE_URL", url), ("SUPABASE_KEY", key)) if not value]
        raise ValueError(f"Missing {', '.join(missing)}. Add them to your .env file.")
    return create_client(url, key)


def fetch_all_rows(client: Client, table_name: str, columns: str) -> list[dict]:
    """Read every row in pages so Supabase's default result limit is avoided."""
    rows = []
    start = 0
    while True:
        result = (
            client.table(table_name)
            .select(columns)
            .order("date")
            .range(start, start + PAGE_SIZE - 1)
            .execute()
        )
        page = result.data or []
        rows.extend(page)
        if len(page) < PAGE_SIZE:
            return rows
        start += PAGE_SIZE


@task(retries=2, retry_delay_seconds=10)
def extract() -> list[dict]:
    """Fetch Seattle's 2023 daily weather from the Open-Meteo archive API."""
    params = {
        "latitude": 47.6062,
        "longitude": -122.3321,
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "daily": ",".join(VARIABLES),
        "timezone": "America/Los_Angeles",
    }
    response = requests.get(
        "https://archive-api.open-meteo.com/v1/archive", params=params, timeout=60
    )
    response.raise_for_status()
    daily = response.json()["daily"]
    records = [
        {
            "date": day,
            **{variable: daily[variable][index] for variable in VARIABLES},
        }
        for index, day in enumerate(daily["time"])
    ]
    print(f"Extracted {len(records)} weather records.")
    return records


@task(retries=2, retry_delay_seconds=5)
def load_raw(records: list[dict]) -> None:
    """Upsert raw weather rows using date as the conflict key."""
    if not records:
        print("No raw weather records to load.")
        return
    result = (
        get_supabase_client()
        .table(TABLE_RAW)
        .upsert(records, on_conflict="date")
        .execute()
    )
    count = len(result.data) if result.data is not None else len(records)
    print(f"Upserted {count} records into {TABLE_RAW}.")


SYSTEM_PROMPT = (
    "You are a concise weather recommendation assistant. Based on the supplied "
    "weather measurements and the ML model's good-or-skip prediction, write "
    "exactly one sentence recommending whether it is a good day for running. "
    "Briefly mention the most relevant weather conditions. Do not contradict "
    "the model or add facts not in the input."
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


@task
def transform(raw_records: list[dict]) -> list[dict]:
    """Incrementally classify unprocessed dates and add LLM recommendations."""
    if not raw_records:
        print("No raw records to transform.")
        return []

    client = get_supabase_client()
    enriched_rows = fetch_all_rows(client, TABLE_ENRICHED, "date")
    enriched_dates = {row["date"] for row in enriched_rows}
    records = [row for row in raw_records if row["date"] not in enriched_dates]
    print(
        f"Raw records: {len(raw_records)}; already enriched: {len(enriched_dates)}; "
        f"to process: {len(records)}."
    )
    if not records:
        return []

    classifier = WeatherClassifier(MODEL_FILE)
    predictions = classifier.predict(records)
    results = []
    for record, prediction in zip(records, predictions):
        results.append(
            {
                "date": record["date"],
                "temperature_2m_max": record["temperature_2m_max"],
                "temperature_2m_min": record["temperature_2m_min"],
                "precipitation_sum": record["precipitation_sum"],
                "wind_speed_10m_max": record["wind_speed_10m_max"],
                "good_for_running": prediction.label == "good",
                "confidence": float(prediction.probability),
            }
        )

    try:
        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")
        openai_client = OpenAI(api_key=api_key) if api_key else None
    except Exception as error:
        print(f"Could not initialize the OpenAI client: {error}")
        openai_client = None

    for index, record in enumerate(results, start=1):
        summary = FALLBACK_SUMMARY
        if openai_client is not None:
            try:
                response = openai_client.chat.completions.create(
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
            print(f"Processed {index}/{len(results)} enrichment records.")

    print(f"Prepared {len(results)} enrichment records.")
    return results


@task(retries=2, retry_delay_seconds=5)
def load_enriched(records: list[dict]) -> None:
    """Upsert only the columns stored by the Assignment 10 enriched table."""
    if not records:
        print("No enrichment records to load.")
        return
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
        get_supabase_client()
        .table(TABLE_ENRICHED)
        .upsert(rows_to_save, on_conflict="date")
        .execute()
    )
    count = len(result.data) if result.data is not None else len(rows_to_save)
    print(f"Upserted {count} records into {TABLE_ENRICHED}.")


@flow(name="Full Weather ETL Pipeline", log_prints=True)
def weather_pipeline() -> None:
    records = extract()
    load_raw(records)
    enriched_records = transform(records)
    load_enriched(enriched_records)
    print("Weather ETL pipeline completed.")


if __name__ == "__main__":
    weather_pipeline()
