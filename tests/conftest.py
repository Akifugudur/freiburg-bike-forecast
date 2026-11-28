import numpy as np
import pandas as pd
import pytest

from bikecast import config


def synthetic_counts(days: int = 42, sites=(1, 2), end="2026-06-30 23:00") -> pd.DataFrame:
    """Hourly counts with a commuter-like daily shape and quieter weekends."""
    stamps = pd.date_range(end=pd.Timestamp(end, tz="UTC"), periods=days * 24, freq="h")
    rows = []
    for i, site in enumerate(sites):
        hour = stamps.tz_convert(config.TIMEZONE).hour
        weekend = stamps.tz_convert(config.TIMEZONE).day_of_week >= 5
        shape = 20 + 200 * np.exp(-((hour - 8) ** 2) / 4) + 180 * np.exp(-((hour - 17) ** 2) / 5)
        count = shape * (0.5 if i else 1.0) * np.where(weekend, 0.6, 1.0)
        rows.append(pd.DataFrame({"site_id": site, "timestamp": stamps,
                                  "count": count.round().astype("int32")}))
    return pd.concat(rows, ignore_index=True)


def synthetic_weather(start="2026-05-01", end="2026-07-10") -> pd.DataFrame:
    stamps = pd.date_range(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"), freq="h")
    return pd.DataFrame({"timestamp": stamps, "temp": 18.0, "precip": 0.0, "wind": 8.0})


def synthetic_school_holidays() -> pd.DataFrame:
    from datetime import date

    return pd.DataFrame({"start": [date(2026, 6, 2)], "end": [date(2026, 6, 13)],
                         "name": ["Pfingstferien"]})


@pytest.fixture
def data_home(tmp_path, monkeypatch):
    """Point every data path at a temporary folder."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "data" / "raw")
    monkeypatch.setattr(config, "FORECAST_DIR", tmp_path / "data" / "forecasts")
    monkeypatch.setattr(config, "SNAPSHOT_DIR", tmp_path / "data" / "snapshots")
    monkeypatch.setattr(config, "SITE_DIR", tmp_path / "site")
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "COUNTS_FILE", tmp_path / "data" / "counts.parquet")
    monkeypatch.setattr(config, "SITES_FILE", tmp_path / "data" / "sites.parquet")
    monkeypatch.setattr(config, "WEATHER_FILE", tmp_path / "data" / "weather.parquet")
    monkeypatch.setattr(config, "SCHOOL_HOLIDAYS_FILE",
                        tmp_path / "data" / "school_holidays.parquet")
    monkeypatch.setattr(config, "PAST_FORECASTS_FILE",
                        tmp_path / "data" / "weather_past_forecasts.parquet")
    monkeypatch.setattr(config, "MODEL_FILE", tmp_path / "models" / "model.txt")
    monkeypatch.setattr(config, "METRICS_FILE", tmp_path / "models" / "metrics.json")
    monkeypatch.setattr(config, "QUANTILE_FILES", {
        "lower": tmp_path / "models" / "model_q10.txt",
        "upper": tmp_path / "models" / "model_q90.txt",
    })
    monkeypatch.setattr(config, "INTERVAL_FILE", tmp_path / "models" / "interval.json")
    (tmp_path / "data").mkdir()
    return tmp_path
