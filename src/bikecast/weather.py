"""Hourly weather for Freiburg from Open-Meteo.

History comes from the reanalysis archive, which lags a few days behind; the
forecast endpoint fills the gap (``past_days``) and covers the next days.
All timestamps are UTC.
"""

from __future__ import annotations

from datetime import date, timedelta

import httpx
import pandas as pd

from . import config

VARIABLES = ["temperature_2m", "precipitation", "wind_speed_10m"]
COLUMNS = {"temperature_2m": "temp", "precipitation": "precip", "wind_speed_10m": "wind"}


def _to_frame(payload: dict) -> pd.DataFrame:
    hourly = payload["hourly"]
    df = pd.DataFrame(hourly).rename(columns={"time": "timestamp", **COLUMNS})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize("UTC")
    return df.dropna(subset=list(COLUMNS.values()), how="all")


def _get(client: httpx.Client, url: str, **params) -> pd.DataFrame:
    res = client.get(url, params={
        "latitude": config.LATITUDE,
        "longitude": config.LONGITUDE,
        "hourly": ",".join(VARIABLES),
        "timezone": "GMT",
        **params,
    })
    res.raise_for_status()
    return _to_frame(res.json())


def fetch_history(client: httpx.Client, start: date, end: date) -> pd.DataFrame:
    """Archive data, one request per year to keep responses small."""
    parts = []
    year_start = start
    while year_start <= end:
        year_end = min(date(year_start.year, 12, 31), end)
        parts.append(_get(client, config.WEATHER_ARCHIVE_URL,
                          start_date=year_start.isoformat(), end_date=year_end.isoformat()))
        year_start = year_end + timedelta(days=1)
    return pd.concat(parts, ignore_index=True)


def fetch_forecast(client: httpx.Client, *, past_days: int = 10, days: int = 3) -> pd.DataFrame:
    return _get(client, config.WEATHER_FORECAST_URL, past_days=past_days, forecast_days=days)


def merge(*frames: pd.DataFrame | None) -> pd.DataFrame:
    """Combine weather tables; for the same hour, a later argument wins."""
    df = pd.concat([f for f in frames if f is not None], ignore_index=True)
    df = df.drop_duplicates("timestamp", keep="last")
    return df.sort_values("timestamp").reset_index(drop=True)


def update(start: date | None = None, today: date | None = None) -> pd.DataFrame:
    """Refresh ``weather.parquet``: reuse stored history, fetch what is missing."""
    today = today or date.today()
    start = start or date.fromisoformat(config.FIRST_MONTH + "-01")
    stored = None
    if config.WEATHER_FILE.exists():
        stored = pd.read_parquet(config.WEATHER_FILE)
        # The archive lags by about five days; refetch the last two weeks.
        start = max(start, (stored["timestamp"].max() - pd.Timedelta(days=14)).date())

    with httpx.Client(timeout=120) as client:
        history = fetch_history(client, start, today - timedelta(days=1))
        recent = fetch_forecast(client)

    # Priority: fresh archive > fresh forecast > what was stored before.
    weather = merge(stored, recent, history)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    weather.to_parquet(config.WEATHER_FILE, index=False)
    return weather
