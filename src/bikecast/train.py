"""Train the model and compare it with simple baselines on a held-out year."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, features

log = logging.getLogger(__name__)

PARAMS = {
    "objective": "poisson",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 42,
}


def wape(actual: pd.Series, predicted: pd.Series) -> float:
    """Weighted absolute percentage error: total absolute error / total volume."""
    total = float(np.abs(actual).sum())
    return float(np.abs(actual - predicted).sum()) / total if total else float("nan")


def mae(actual: pd.Series, predicted: pd.Series) -> float:
    return float(np.abs(actual - predicted).mean())


@dataclass
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def time_split(df: pd.DataFrame, *, test_days: int = 120, valid_days: int = 30) -> Split:
    """Chronological split: the newest ``test_days`` are never seen in training.

    Ten of the stations were installed in December 2025, so a full held-out year
    would leave them without training data; four months still cover summer
    holidays, the start of the semester and the first autumn rain.
    """
    end = df["timestamp"].max()
    test_start = end - pd.Timedelta(days=test_days)
    valid_start = test_start - pd.Timedelta(days=valid_days)
    return Split(
        train=df[df["timestamp"] < valid_start],
        valid=df[(df["timestamp"] >= valid_start) & (df["timestamp"] < test_start)],
        test=df[df["timestamp"] >= test_start],
    )


def load_training_table() -> tuple[pd.DataFrame, list[int]]:
    counts = pd.read_parquet(config.COUNTS_FILE)
    weather = pd.read_parquet(config.WEATHER_FILE)
    sites = sorted(counts["site_id"].unique().tolist())
    table = features.build(counts, counts, weather, sites)
    # A row needs a week of history and weather to be useful.
    table = table.dropna(subset=["lag_168", "temp"])
    return table, sites


def fit(train: pd.DataFrame, valid: pd.DataFrame | None, rounds: int = 3000) -> lgb.Booster:
    dtrain = lgb.Dataset(train[features.FEATURES], train[features.TARGET],
                         categorical_feature=features.CATEGORICAL)
    callbacks = [lgb.log_evaluation(200)]
    valid_sets = []
    if valid is not None:
        valid_sets = [lgb.Dataset(valid[features.FEATURES], valid[features.TARGET],
                                  reference=dtrain)]
        callbacks.append(lgb.early_stopping(100, verbose=False))
    return lgb.train(PARAMS, dtrain, num_boost_round=rounds,
                     valid_sets=valid_sets, callbacks=callbacks)


def evaluate(test: pd.DataFrame, prediction: np.ndarray, names: dict[int, str]) -> dict:
    df = test[["site_id", "timestamp", "count", "lag_168", "mean_4w", "precip"]].copy()
    df["model"] = prediction
    df["site_id"] = df["site_id"].astype(int)

    candidates = {
        "same hour last week": "lag_168",
        "mean of last 4 weeks": "mean_4w",
        "LightGBM": "model",
    }
    overall = {
        label: {"wape": wape(df["count"], df[col]), "mae": mae(df["count"], df[col])}
        for label, col in candidates.items()
    }

    local_day = df["timestamp"].dt.tz_convert(config.TIMEZONE).dt.date
    daily = df.groupby(["site_id", local_day])[["count", *candidates.values()]].sum()
    daily_wape = {label: wape(daily["count"], daily[col]) for label, col in candidates.items()}

    rainy = df["precip"] >= 0.5
    rain = {
        "rain": wape(df.loc[rainy, "count"], df.loc[rainy, "model"]),
        "dry": wape(df.loc[~rainy, "count"], df.loc[~rainy, "model"]),
    }

    per_site = []
    for site_id, g in df.groupby("site_id"):
        per_site.append({
            "site_id": int(site_id),
            "name": names.get(int(site_id), str(site_id)),
            "hours": len(g),
            "mean_count": float(g["count"].mean()),
            "wape_model": wape(g["count"], g["model"]),
            "wape_last_week": wape(g["count"], g["lag_168"]),
        })
    per_site.sort(key=lambda s: -s["mean_count"])

    return {
        "test_period": [df["timestamp"].min().isoformat(), df["timestamp"].max().isoformat()],
        "test_hours": len(df),
        "hourly": overall,
        "daily_wape": daily_wape,
        "model_wape_by_weather": rain,
        "per_site": per_site,
    }


def run() -> dict:
    table, sites = load_training_table()
    names = pd.read_parquet(config.SITES_FILE).set_index("site_id")["name"].to_dict()
    split = time_split(table)
    log.info("train %d, valid %d, test %d rows", len(split.train), len(split.valid),
             len(split.test))

    model = fit(split.train, split.valid)
    metrics = evaluate(split.test, model.predict(split.test[features.FEATURES]), names)
    metrics["best_iteration"] = model.best_iteration

    importance = dict(zip(model.feature_name(),
                          model.feature_importance("gain").tolist(), strict=True))
    total = sum(importance.values())
    metrics["feature_importance"] = {
        k: v / total for k, v in sorted(importance.items(), key=lambda kv: -kv[1])
    }

    # The served model sees all data, including the test year.
    final = fit(table, None, rounds=model.best_iteration or 1000)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    final.save_model(str(config.MODEL_FILE))
    config.METRICS_FILE.write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
    return metrics
