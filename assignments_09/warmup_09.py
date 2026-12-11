# Load SUPABASE_URL and SUPABASE_KEY from a local .env file.
from datetime import date
import os

from dotenv import load_dotenv
from supabase import create_client


# --- Supabase Connection ---

# Q1
# supabase-py needs the project URL and an API key to connect.
# Find them in the Supabase dashboard under Project Settings > API.
# Keep them out of Python scripts because scripts may be shared or pushed
# to GitHub, which could expose credentials and allow unwanted access.

# Q2
def get_client():
    load_dotenv()

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    if not url:
        raise ValueError("SUPABASE_URL is missing. Add it to your .env file.")
    if not key:
        raise ValueError("SUPABASE_KEY is missing. Add it to your .env file.")

    return create_client(url, key)


# Q3
# Row Level Security (RLS) is a database feature that controls which rows
# a user can read or change. We disabled it on the course tables to make
# basic practice queries work without setting up access policies.
# In a real application, such as a banking app, RLS should stay enabled so
# users can access only their own account data.


# --- supabase-py CRUD ---

# Q1
def insert_test_record(supabase):
    record = {
        "date": date.today().isoformat(),
        "temperature_2m_max": 18.5,
        "temperature_2m_min": 7.2,
        "precipitation_sum": 2.5,
        "wind_speed_10m_max": 14.0,
    }

    result = supabase.table("weather_raw").insert(record).execute()
    print("Inserted record:", result.data)
    return result.data


# Running this function twice may insert duplicate rows, or fail if the
# date column has a uniqueness constraint. To make repeat runs safe, use
# upsert with on_conflict="date", assuming date is unique in the table.


# Q2
def get_records_by_date_range(supabase, start, end):
    result = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", start)
        .lte("date", end)
        .execute()
    )
    return result.data


# Q3
# insert adds a new row and may fail if that row conflicts with an existing
# unique key. upsert adds a row or updates the existing row when its conflict
# key matches. Use insert for a new one-time record; use upsert when refreshing
# weather data for a date that may already exist.
def safe_upsert(supabase, records):
    result = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )
    print(f"Rows affected: {len(result.data)}")
    return result.data


# --- Idempotency ---

# Q1
# Idempotency matters because pipelines may be retried after an error.
# If a script loads 100 rows and crashes after inserting 60, restarting a
# non-idempotent script could insert those 60 rows again. Using a stable
# conflict key with upsert lets the pipeline safely retry those records.


if __name__ == "__main__":
    client = get_client()

    inserted = insert_test_record(client)

    today = date.today().isoformat()
    rows = get_records_by_date_range(client, today, today)
    print("Records for today:", rows)

    # Example:
    # safe_upsert(client, inserted)