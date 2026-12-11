"""Extract 2023 daily weather for Seattle and load it into Supabase."""

from datetime import date
import os

import requests
from dotenv import load_dotenv
from supabase import Client, create_client


# --- Configuration ---
CITY = "Seattle"
LATITUDE = 47.6062
LONGITUDE = -122.3321
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"
TABLE_NAME = "weather_raw"
WEATHER_COLUMNS = (
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
)
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"


# --- Supabase Connection ---
def get_client() -> Client:
    """Create a Supabase client from credentials in the local .env file."""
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
            f"Missing {', '.join(missing)}. Add them to a .env file in the project folder."
        )

    return create_client(url, key)


# --- Step 1: Extract ---
def fetch_weather() -> dict:
    """Fetch Seattle's daily weather data for 2023 from Open-Meteo."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(WEATHER_COLUMNS),
        "timezone": "America/Los_Angeles",
    }
    response = requests.get(OPEN_METEO_URL, params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()

    print(f"Received weather response for {CITY}.")
    print(f"Coordinates: {payload.get('latitude')}, {payload.get('longitude')}")
    print(f"Timezone: {payload.get('timezone')}")
    print(f"Requested dates: {START_DATE} through {END_DATE}")
    print(f"Daily dates returned: {len(payload.get('daily', {}).get('time', []))}")
    return payload


# --- Step 2: Transform ---
def transform_weather(payload: dict) -> list[dict]:
    """Convert Open-Meteo's columnar daily response into row dictionaries."""
    daily = payload.get("daily", {})
    dates = daily.get("time", [])
    values_by_column = {name: daily.get(name, []) for name in WEATHER_COLUMNS}

    lengths = {"date": len(dates)}
    lengths.update({name: len(values) for name, values in values_by_column.items()})
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Open-Meteo returned mismatched daily data lengths: {lengths}")

    records = []
    for index, weather_date in enumerate(dates):
        record = {"date": weather_date}
        record.update(
            {name: values[index] for name, values in values_by_column.items()}
        )
        records.append(record)

    print("First record:", records[0] if records else "No records returned")
    print("Last record:", records[-1] if records else "No records returned")

    # A full non-leap year has 365 days. The actual count is printed below;
    # a short count could indicate a partial API response or missing dates.
    print(f"Expected 365 records for 2023; got {len(records)}.")
    return records


# --- Step 3: Load ---
def upsert_weather(supabase: Client, records: list[dict]) -> int:
    """Upsert weather rows using date as the conflict key."""
    if not records:
        print("No records to upsert.")
        return 0

    result = supabase.table(TABLE_NAME).upsert(
        records, on_conflict="date"
    ).execute()
    affected = len(result.data or [])
    print(f"Upserted {affected} rows into {TABLE_NAME}.")
    return affected


# --- Step 4: Verify ---
def verify_weather(supabase: Client) -> None:
    """Print table count, date bounds, and July 4 (or nearest available date)."""
    count_result = (
        supabase.table(TABLE_NAME).select("date", count="exact").limit(1).execute()
    )
    total_rows = count_result.count or 0

    earliest_result = (
        supabase.table(TABLE_NAME)
        .select("date")
        .order("date")
        .limit(1)
        .execute()
    )
    latest_result = (
        supabase.table(TABLE_NAME)
        .select("date")
        .order("date", desc=True)
        .limit(1)
        .execute()
    )

    earliest = earliest_result.data[0]["date"] if earliest_result.data else None
    latest = latest_result.data[0]["date"] if latest_result.data else None
    print(f"Total rows in {TABLE_NAME}: {total_rows}")
    print(f"Earliest date: {earliest}")
    print(f"Latest date: {latest}")

    target = date(2023, 7, 4)
    exact_result = (
        supabase.table(TABLE_NAME)
        .select("*")
        .eq("date", target.isoformat())
        .limit(1)
        .execute()
    )
    if exact_result.data:
        print("Record for 2023-07-04:", exact_result.data[0])
        return

    before_result = (
        supabase.table(TABLE_NAME)
        .select("*")
        .lt("date", target.isoformat())
        .order("date", desc=True)
        .limit(1)
        .execute()
    )
    after_result = (
        supabase.table(TABLE_NAME)
        .select("*")
        .gt("date", target.isoformat())
        .order("date")
        .limit(1)
        .execute()
    )
    candidates = before_result.data or []
    candidates += after_result.data or []

    if not candidates:
        print("No rows are available near 2023-07-04.")
        return

    nearest = min(
        candidates,
        key=lambda row: abs(
            (date.fromisoformat(row["date"]) - target).days
        ),
    )
    print("2023-07-04 is missing; nearest record:", nearest)


def main() -> None:
    payload = fetch_weather()
    records = transform_weather(payload)
    supabase = get_client()

    # Run the script again to check that upserting the same dates does not
    # increase the row count. This demonstrates idempotency: retries update
    # the rows with matching dates instead of creating duplicates.
    upsert_weather(supabase, records)
    verify_weather(supabase)


if __name__ == "__main__":
    main()


# Video like: https://youtu.be/aycQMmoW8EU