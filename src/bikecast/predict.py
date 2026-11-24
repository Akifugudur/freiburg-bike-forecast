"""Make forecasts with the trained model and keep a log of them.

Every forecast run is stored in ``data/forecasts``. Once the real counts arrive,
:func:`score` compares the two, which measures the model the way it is used:
with forecast weather and data that is a day or two old.
"""

from __future__ import annotations

from datetime import UTC, datetime

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, features

HORIZON_HOURS = 48
ACTIVE_DAYS = 14


def load_model() -> lgb.Booster:
    return lgb.Booster(model_file=str(config.MODEL_FILE))


def active_sites(sites: pd.DataFrame, counts: pd.DataFrame) -> list[int]:
    """Stations that reported data in the last ``ACTIVE_DAYS`` days."""
    cutoff = counts["timestamp"].max() - pd.Timedelta(days=ACTIVE_DAYS)
    recent = counts.loc[counts["timestamp"] >= cutoff, "site_id"].unique()
    return sorted(int(s) for s in recent if s in set(sites["site_id"]))


def forecast(
    model: lgb.Booster,
    counts: pd.DataFrame,
    weather: pd.DataFrame,
    sites: pd.DataFrame,
    school_holidays: pd.DataFrame,
    now: datetime | None = None,
    hours: int = HORIZON_HOURS,
) -> pd.DataFrame:
    """Hourly forecasts for every active station from the next full hour on."""
    now = pd.Timestamp(now or datetime.now(UTC)).tz_convert("UTC")
    start = now.floor("h") + pd.Timedelta(hours=1)
    stamps = pd.date_range(start, periods=hours, freq="h")
    ids = active_sites(sites, counts)
    rows = pd.DataFrame(
        [(s, t) for s in ids for t in stamps], columns=["site_id", "timestamp"]
    )
    categories = model.pandas_categorical[0] if model.pandas_categorical else None
    table = features.build(rows, counts, weather, school_holidays, categories)
    prediction = model.predict(table[features.FEATURES])
    out = rows.copy()
    out["forecast"] = np.clip(prediction, 0, None).round(1)
    out["issued_at"] = now
    return out


def save(fc: pd.DataFrame) -> None:
    config.FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    issued = fc["issued_at"].iloc[0].strftime("%Y%m%dT%H%M")
    fc.to_parquet(config.FORECAST_DIR / f"{issued}.parquet", index=False)


def forecast_files() -> list:
    """Stored forecast runs, oldest first."""
    if not config.FORECAST_DIR.exists():
        return []
    return sorted(config.FORECAST_DIR.glob("*.parquet"))


def score(counts: pd.DataFrame) -> dict | None:
    """Accuracy of stored forecasts for hours whose counts are now known."""
    files = forecast_files()
    if not files:
        return None
    logged = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    # If several runs covered the same hour, keep the earliest (longest-range) forecast.
    logged = logged.sort_values("issued_at").drop_duplicates(["site_id", "timestamp"])
    joined = logged.merge(counts, on=["site_id", "timestamp"], how="inner")
    if joined.empty:
        return None
    err = (joined["count"] - joined["forecast"]).abs().sum()
    return {
        "hours_scored": len(joined),
        "runs": len(files),
        "from": joined["timestamp"].min().isoformat(),
        "to": joined["timestamp"].max().isoformat(),
        "wape": float(err / joined["count"].sum()) if joined["count"].sum() else None,
    }
