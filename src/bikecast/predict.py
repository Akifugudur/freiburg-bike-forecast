"""Make forecasts with the trained model and keep a log of them.

Every forecast run is stored in ``data/forecasts``. Once the real counts arrive,
:func:`score` compares the two, which measures the model the way it is used:
with forecast weather and data that is a day or two old.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, features
from .train import apply_offsets

HORIZON_HOURS = 48
ACTIVE_DAYS = 14

# Features whose effect on a forecast is shown on the map. Everything else
# (station, time of day and week, season, recent counts) makes up the usual
# level for that hour.
EFFECT_GROUPS = {
    "temp": ["temp"],
    "rain": ["precip", "precip_3h"],
    "wind": ["wind"],
    "holiday": ["is_holiday", "is_christmas_break"],
    "school": ["is_school_holiday"],
}


@dataclass
class Models:
    """The point forecast and, when trained, the 10 % / 90 % range around it."""

    median: lgb.Booster
    lower: lgb.Booster | None = None
    upper: lgb.Booster | None = None
    offsets: dict | None = None


def load_models() -> Models:
    models = Models(lgb.Booster(model_file=str(config.MODEL_FILE)))
    files = config.QUANTILE_FILES
    if all(f.exists() for f in files.values()) and config.INTERVAL_FILE.exists():
        models.lower = lgb.Booster(model_file=str(files["lower"]))
        models.upper = lgb.Booster(model_file=str(files["upper"]))
        models.offsets = json.loads(config.INTERVAL_FILE.read_text(encoding="utf-8"))
    return models


def active_sites(sites: pd.DataFrame, counts: pd.DataFrame) -> list[int]:
    """Stations that reported data in the last ``ACTIVE_DAYS`` days."""
    cutoff = counts["timestamp"].max() - pd.Timedelta(days=ACTIVE_DAYS)
    recent = counts.loc[counts["timestamp"] >= cutoff, "site_id"].unique()
    return sorted(int(s) for s in recent if s in set(sites["site_id"]))


def forecast(
    models: Models,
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
    model = models.median
    categories = model.pandas_categorical[0] if model.pandas_categorical else None
    table = features.build(rows, counts, weather, school_holidays, categories)
    X = table[features.FEATURES]
    median = np.clip(model.predict(X), 0, None)
    out = rows.copy()
    out["forecast"] = median.round(1)
    if models.lower is not None and models.upper is not None:
        lower, upper = apply_offsets(median, models.lower.predict(X), models.upper.predict(X),
                                     models.offsets or {"lower": 0.0, "upper": 0.0})
        out["lower"] = lower.round(1)
        out["upper"] = upper.round(1)
    out = out.join(effects(model, X))
    out["is_holiday"] = (table["is_holiday"] | table["is_christmas_break"]).to_numpy()
    out["is_school_holiday"] = table["is_school_holiday"].to_numpy()
    out["issued_at"] = now
    return out


def effects(model: lgb.Booster, X: pd.DataFrame) -> pd.DataFrame:
    """What each group of features adds to the forecast, on the log scale.

    With the Poisson objective the model predicts ``exp(sum of contributions)``,
    so ``exp(effect) - 1`` is the relative change caused by a group, compared
    with average conditions in the training data (SHAP values, computed exactly
    for trees by LightGBM).
    """
    contrib = pd.DataFrame(model.predict(X, pred_contrib=True)[:, :-1],
                           columns=model.feature_name(), index=X.index)
    return pd.DataFrame({
        f"effect_{group}": contrib[columns].sum(axis=1).astype("float32")
        for group, columns in EFFECT_GROUPS.items()
    })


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
    result = {
        "hours_scored": len(joined),
        "runs": len(files),
        "from": joined["timestamp"].min().isoformat(),
        "to": joined["timestamp"].max().isoformat(),
        "wape": float(err / joined["count"].sum()) if joined["count"].sum() else None,
        "coverage": None,
    }
    # Older runs were stored without a range.
    if {"lower", "upper"} <= set(joined.columns):
        ranged = joined.dropna(subset=["lower", "upper"])
        if len(ranged):
            inside = ranged["count"].between(ranged["lower"], ranged["upper"])
            result["coverage"] = float(inside.mean())
    return result
