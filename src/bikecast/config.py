"""Paths and data sources."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("BIKECAST_HOME", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
FORECAST_DIR = DATA_DIR / "forecasts"
SITE_DIR = ROOT / "site"
MODEL_DIR = ROOT / "models"

COUNTS_FILE = DATA_DIR / "counts.parquet"
SITES_FILE = DATA_DIR / "sites.parquet"
WEATHER_FILE = DATA_DIR / "weather.parquet"
SCHOOL_HOLIDAYS_FILE = DATA_DIR / "school_holidays.parquet"
# Weather as it was forecast one and two days ahead, for an honest backtest.
PAST_FORECASTS_FILE = DATA_DIR / "weather_past_forecasts.parquet"
MODEL_FILE = MODEL_DIR / "model.txt"
QUANTILE_FILES = {"lower": MODEL_DIR / "model_q10.txt", "upper": MODEL_DIR / "model_q90.txt"}
INTERVAL_FILE = MODEL_DIR / "interval.json"
METRICS_FILE = MODEL_DIR / "metrics.json"

TIMEZONE = "Europe/Berlin"
SCHOOL_HOLIDAY_REGION = "DE-BW"

# Eco-Counter data for Baden-Württemberg, published by MobiData BW (dl-de/by-2-0).
ECO_COUNTER_BASE = "https://mobidata-bw.de/daten/eco-counter/v2"
MONTHLY_URL = ECO_COUNTER_BASE + "/fahrradzaehler_stundenwerten_{yyyymm}.csv.gz"
LATEST_URL = ECO_COUNTER_BASE + "/fahrradzaehler_stundenwerten.csv"
FIRST_MONTH = "2013-01"

# The counters belong to the domain "Stadt Freiburg"; matching on the name keeps
# the filter readable and survives a change of the numeric domain id.
DOMAIN_MATCH = "freiburg"

# One weather point for the whole city (the counters are within ~10 km).
LATITUDE = 47.995
LONGITUDE = 7.85
WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
