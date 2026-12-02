"""School holidays in Baden-Württemberg from the OpenHolidays API.

Fetched from the first counting year until the end of next year, so forecasts
always know the coming holidays.
"""

from __future__ import annotations

from datetime import date

import httpx
import pandas as pd

from . import config, http

URL = "https://openholidaysapi.org/SchoolHolidays"


def parse(payload: list[dict]) -> pd.DataFrame:
    rows = [
        {
            "start": date.fromisoformat(h["startDate"]),
            "end": date.fromisoformat(h["endDate"]),
            "name": next((n["text"] for n in h.get("name", []) if n["language"] == "DE"), ""),
        }
        for h in payload
    ]
    df = pd.DataFrame(rows, columns=["start", "end", "name"])
    return df.drop_duplicates().sort_values("start").reset_index(drop=True)


def fetch(client: httpx.Client, start: date, end: date) -> pd.DataFrame:
    """One request per three years; the API limits the date range per call."""
    parts = []
    year = start.year
    while year <= end.year:
        last = min(year + 2, end.year)
        res = http.get(client, URL, params={
            "countryIsoCode": "DE",
            "subdivisionCode": config.SCHOOL_HOLIDAY_REGION,
            "languageIsoCode": "DE",
            "validFrom": f"{year}-01-01",
            "validTo": f"{last}-12-31",
        })
        res.raise_for_status()
        parts.append(parse(res.json()))
        year = last + 1
    return pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)


def update(today: date | None = None) -> pd.DataFrame:
    today = today or date.today()
    with httpx.Client(timeout=60) as client:
        df = fetch(client, date.fromisoformat(config.FIRST_MONTH + "-01"),
                   date(today.year + 1, 12, 31))
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.SCHOOL_HOLIDAYS_FILE, index=False)
    return df


def load() -> pd.DataFrame:
    if not config.SCHOOL_HOLIDAYS_FILE.exists():
        raise FileNotFoundError("No school holidays yet. Run `bikecast update`.")
    return pd.read_parquet(config.SCHOOL_HOLIDAYS_FILE)


def holiday_days(holidays: pd.DataFrame) -> set[date]:
    """Every calendar day that falls into a school holiday."""
    days: set[date] = set()
    for start, end in zip(holidays["start"], holidays["end"], strict=True):
        days.update(d.date() for d in pd.date_range(start, end, freq="D"))
    return days
