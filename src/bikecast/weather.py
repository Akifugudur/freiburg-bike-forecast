"""Hourly weather for Freiburg from Open-Meteo.

History comes from the reanalysis archive, which lags a few days behind; the
forecast endpoint fills the gap (``past_days``) and covers the next days.
Forecasts made one and two days ahead are kept separately, to test the model
with the weather it would really have been given.
All timestamps are UTC.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import httpx
import pandas as pd

from . import config, http

log = logging.getLogger(__name__)

VARIABLES = ["temperature_2m", "precipitation", "wind_speed_10m"]
COLUMNS = {"temperature_2m": "temp", "precipitation": "precip", "wind_speed_10m": "wind"}


def _to_frame(payload: dict) -> pd.DataFrame:
    hourly = payload["hourly"]
    df = pd.DataFrame(hourly).rename(columns={"time": "timestamp", **COLUMNS})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize("UTC")
    return df.dropna(subset=list(COLUMNS.values()), how="all")


def _get(client: httpx.Client, url: str, **params) -> pd.DataFrame:
    res = http.get(client, url, params={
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


LEAD_DAYS = (1, 2)
PAST_FORECAST_DAYS = 200


def parse_past_forecasts(payload: dict) -> pd.DataFrame:
    """One row per hour and lead time: the weather as forecast ``lead_days`` earlier."""
    hourly = payload["hourly"]
    stamps = pd.to_datetime(hourly["time"]).tz_localize("UTC")
    parts = []
    for lead in LEAD_DAYS:
        part = pd.DataFrame({"timestamp": stamps, "lead_days": lead})
        for variable, column in COLUMNS.items():
            part[column] = hourly[f"{variable}_previous_day{lead}"]
        parts.append(part.dropna(subset=list(COLUMNS.values()), how="all"))
    return pd.concat(parts, ignore_index=True)


def fetch_past_forecasts(client: httpx.Client, start: date, end: date) -> pd.DataFrame:
    """Forecasts made one and two days before each hour (Open-Meteo previous runs)."""
    names = [f"{v}_previous_day{lead}" for lead in LEAD_DAYS for v in VARIABLES]
    res = http.get(client, config.WEATHER_PREVIOUS_RUNS_URL, params={
        "latitude": config.LATITUDE,
        "longitude": config.LONGITUDE,
        "hourly": ",".join(names),
        "timezone": "GMT",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
    })
    res.raise_for_status()
    return parse_past_forecasts(res.json())


def update_past_forecasts(client: httpx.Client, today: date) -> pd.DataFrame | None:
    """Keep the past forecasts for the last ``PAST_FORECAST_DAYS`` days.

    When some are stored, only the last two weeks are fetched again. They are
    only used to evaluate the model, so a failed download is logged and the
    daily update carries on with what is stored.
    """
    stored = None
    start = today - timedelta(days=PAST_FORECAST_DAYS)
    if config.PAST_FORECASTS_FILE.exists():
        stored = pd.read_parquet(config.PAST_FORECASTS_FILE)
        start = max(start, (stored["timestamp"].max() - pd.Timedelta(days=14)).date())
    try:
        fresh = fetch_past_forecasts(client, start, today - timedelta(days=1))
    except httpx.HTTPError as err:
        log.warning("past weather forecasts not updated: %s", err)
        return stored
    past = pd.concat([stored, fresh], ignore_index=True) if stored is not None else fresh
    past = past.drop_duplicates(["timestamp", "lead_days"], keep="last")
    cutoff = pd.Timestamp(today - timedelta(days=PAST_FORECAST_DAYS), tz="UTC")
    past = past[past["timestamp"] >= cutoff]
    past = past.sort_values(["lead_days", "timestamp"]).reset_index(drop=True)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    past.to_parquet(config.PAST_FORECASTS_FILE, index=False)
    return past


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
        update_past_forecasts(client, today)

    # Priority: fresh archive > fresh forecast > what was stored before.
    weather = merge(stored, recent, history)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    weather.to_parquet(config.WEATHER_FILE, index=False)
    return weather
