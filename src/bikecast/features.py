"""Feature table for the forecasting model.

One row per station and hour. Every feature must be known at the time the
forecast is made: calendar and weather (forecast) for the target hour, and
counts from at least ``MIN_LAG_HOURS`` earlier. The published counts lag up to
two days behind real time and we forecast two days ahead, so the shortest lag
is four days.
"""

from __future__ import annotations

from functools import lru_cache

import holidays
import pandas as pd

from . import config
from .school import holiday_days

MIN_LAG_HOURS = 96
WEEK = 168
LAGS = [MIN_LAG_HOURS, WEEK, 2 * WEEK, 3 * WEEK, 4 * WEEK]

FEATURES = [
    "site_id", "hour", "dow", "month", "doy", "is_holiday", "is_school_holiday",
    "is_christmas_break",
    "temp", "precip", "precip_3h", "wind",
    "lag_96", "lag_168", "lag_336", "mean_4w",
]
CATEGORICAL = ["site_id"]
TARGET = "count"


@lru_cache(maxsize=1)
def _holidays(years: tuple[int, ...]) -> holidays.HolidayBase:
    return holidays.Germany(subdiv="BW", years=years)


def add_calendar(df: pd.DataFrame, school_days: set | None = None) -> pd.DataFrame:
    """Calendar features in local time. ``school_days`` are dates without school."""
    local = df["timestamp"].dt.tz_convert(config.TIMEZONE)
    years = tuple(range(local.dt.year.min(), local.dt.year.max() + 1))
    days = local.dt.date
    return df.assign(
        is_school_holiday=days.isin(school_days or set()).astype("int8"),
        hour=local.dt.hour.astype("int8"),
        dow=local.dt.day_of_week.astype("int8"),
        month=local.dt.month.astype("int8"),
        doy=local.dt.day_of_year.astype("int16"),
        is_holiday=days.map(lambda d: d in _holidays(years)).astype("int8"),
        # 24 Dec – 6 Jan: offices, schools and the university are mostly closed.
        is_christmas_break=(
            ((local.dt.month == 12) & (local.dt.day >= 24))
            | ((local.dt.month == 1) & (local.dt.day <= 6))
        ).astype("int8"),
    )


def add_weather(df: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    w = weather.sort_values("timestamp").copy()
    w["precip_3h"] = w["precip"].rolling(3, min_periods=1).sum()
    cols = ["timestamp", "temp", "precip", "precip_3h", "wind"]
    return df.merge(w[cols], on="timestamp", how="left")


def add_lags(df: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Join the count of the same station ``lag`` hours earlier."""
    base = counts[["site_id", "timestamp", "count"]]
    for lag in LAGS:
        shifted = base.assign(timestamp=base["timestamp"] + pd.Timedelta(hours=lag))
        shifted = shifted.rename(columns={"count": f"lag_{lag}"})
        df = df.merge(shifted, on=["site_id", "timestamp"], how="left")
    weekly = [f"lag_{lag}" for lag in LAGS if lag % WEEK == 0]
    df["mean_4w"] = df[weekly].mean(axis=1)
    return df.drop(columns=[f"lag_{lag}" for lag in LAGS[3:]])


def build(
    rows: pd.DataFrame,
    counts: pd.DataFrame,
    weather: pd.DataFrame,
    school_holidays: pd.DataFrame,
    sites: list[int] | None = None,
) -> pd.DataFrame:
    """Features for ``rows`` (columns ``site_id``, ``timestamp``, optional ``count``).

    ``school_holidays`` has ``start`` and ``end`` dates (see :mod:`bikecast.school`).
    ``sites`` fixes the categories of ``site_id`` so training and prediction agree.
    """
    df = rows.copy()
    df = add_calendar(df, holiday_days(school_holidays))
    df = add_weather(df, weather)
    df = add_lags(df, counts)
    categories = sorted(sites if sites is not None else counts["site_id"].unique())
    df["site_id"] = pd.Categorical(df["site_id"], categories=categories)
    return df
