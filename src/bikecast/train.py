"""Train the model and compare it with simple baselines on held-out months."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, features, school
from .weather import merge as merge_weather

log = logging.getLogger(__name__)

# Quantiles for the forecast range: together an 80 % interval.
QUANTILES = {"lower": 0.1, "upper": 0.9}

# Feature groups left out one at a time to measure what each contributes.
ABLATIONS = {
    "without school holidays": ["is_school_holiday"],
    "without public holidays and Christmas": ["is_holiday", "is_christmas_break"],
    "without weather": ["temp", "precip", "precip_3h", "wind"],
}
WEATHER_COLUMNS = ABLATIONS["without weather"]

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
    table = features.build(counts, counts, weather, school.load(), sites)
    # A row needs a week of history and weather to be useful.
    table = table.dropna(subset=["lag_168", "temp"])
    return table, sites


def fit(
    train: pd.DataFrame,
    valid: pd.DataFrame | None,
    rounds: int = 3000,
    columns: list[str] | None = None,
    params: dict | None = None,
) -> lgb.Booster:
    columns = columns or features.FEATURES
    params = params or PARAMS
    dtrain = lgb.Dataset(train[columns], train[features.TARGET],
                         categorical_feature=[c for c in features.CATEGORICAL if c in columns])
    callbacks = []
    valid_sets = []
    if valid is not None:
        valid_sets = [lgb.Dataset(valid[columns], valid[features.TARGET], reference=dtrain)]
        callbacks.append(lgb.early_stopping(100, verbose=False))
    return lgb.train(params, dtrain, num_boost_round=rounds,
                     valid_sets=valid_sets, callbacks=callbacks)


def quantile_params(alpha: float) -> dict:
    return PARAMS | {"objective": "quantile", "alpha": alpha, "metric": "quantile"}


def evaluate_interval(test: pd.DataFrame, lower: np.ndarray, upper: np.ndarray) -> dict:
    """How often the real count fell inside the forecast range, and how wide it was."""
    actual = test["count"].to_numpy()
    inside = (actual >= lower) & (actual <= upper)
    rainy = (test["precip"] >= 0.5).to_numpy()
    return {
        "nominal": QUANTILES["upper"] - QUANTILES["lower"],
        "coverage": float(inside.mean()),
        "below": float((actual < lower).mean()),
        "above": float((actual > upper).mean()),
        "coverage_rain": float(inside[rainy].mean()) if rainy.any() else None,
        "coverage_dry": float(inside[~rainy].mean()) if (~rainy).any() else None,
        # Width relative to traffic, so busy and quiet stations are comparable.
        "relative_width": float((upper - lower).sum() / actual.sum()),
    }


def conformal_offsets(actual: np.ndarray, median: np.ndarray, lower: np.ndarray,
                      upper: np.ndarray) -> dict:
    """Split-conformal calibration of the quantile range, one side at a time.

    On hours the models were not trained on, measure how far the real count fell
    outside each bound, relative to the forecast. The offsets that would have put
    exactly 10 % of hours below and 10 % above are then applied to new forecasts.
    """
    scale = np.maximum(median, 1.0)
    n = len(actual)
    level = min(1.0, (1 - QUANTILES["lower"]) * (n + 1) / n)
    return {
        "lower": float(np.quantile((lower - actual) / scale, level)),
        "upper": float(np.quantile((actual - upper) / scale, level)),
    }


def apply_offsets(median: np.ndarray, lower: np.ndarray, upper: np.ndarray, offsets: dict):
    scale = np.maximum(median, 1.0)
    return order_interval(median, lower - offsets["lower"] * scale,
                          upper + offsets["upper"] * scale)


def order_interval(median: np.ndarray, lower: np.ndarray, upper: np.ndarray):
    """Separately trained quantile models can cross; keep lower <= median <= upper."""
    lower = np.clip(np.minimum(lower, median), 0, None)
    upper = np.maximum(upper, median)
    return lower, upper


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


def ablation(split: Split, full_wape: float, holiday: pd.Series) -> dict:
    """Retrain without each feature group and report the test error."""
    results = {"all features": {"wape": full_wape}}
    for label, dropped in ABLATIONS.items():
        columns = [c for c in features.FEATURES if c not in dropped]
        model = fit(split.train, split.valid, columns=columns)
        prediction = model.predict(split.test[columns])
        results[label] = {
            "wape": wape(split.test["count"], prediction),
            "wape_school_holidays": wape(split.test.loc[holiday, "count"],
                                         prediction[holiday.values]),
        }
        log.info("%s: WAPE %.4f", label, results[label]["wape"])
    return results


def daily_wape(rows: pd.DataFrame, prediction: np.ndarray) -> float:
    local_day = rows["timestamp"].dt.tz_convert(config.TIMEZONE).dt.date
    df = pd.DataFrame({"site_id": rows["site_id"].astype(int), "day": local_day,
                       "count": rows["count"], "model": prediction})
    daily = df.groupby(["site_id", "day"])[["count", "model"]].sum()
    return wape(daily["count"], daily["model"])


def evaluate_forecast_weather(test: pd.DataFrame, measured: pd.DataFrame,
                              past: pd.DataFrame | None, models: dict,
                              offsets: dict) -> dict | None:
    """Test again with the weather as it was forecast one and two days ahead.

    The test above gives the model measured weather, which it never has in real
    use. Here each test hour gets the forecast that was available one or two days
    before it. Only hours with such a forecast are compared, and the error with
    measured weather on the same hours is reported alongside. Rain and dry hours
    are still told apart by the measured rain.
    """
    if past is None or past.empty:
        return None
    results = {}
    for lead, forecast in past.groupby("lead_days"):
        covered = test["timestamp"].isin(forecast["timestamp"]).to_numpy()
        if not covered.any():
            continue
        rows = test[covered]
        weather = merge_weather(measured, forecast.drop(columns="lead_days"))
        rebuilt = features.add_weather(rows.drop(columns=WEATHER_COLUMNS), weather)
        x = rebuilt[features.FEATURES]
        median = models["median"].predict(x)
        lower, upper = apply_offsets(median, models["lower"].predict(x),
                                     models["upper"].predict(x), offsets)
        with_measured = models["median"].predict(rows[features.FEATURES])
        rainy = (rows["precip"] >= 0.5).to_numpy()
        results[f"{lead} day ahead"] = {
            "hours": int(covered.sum()),
            "wape": wape(rows["count"], median),
            "wape_measured_weather": wape(rows["count"], with_measured),
            "daily_wape": daily_wape(rows, median),
            "daily_wape_measured_weather": daily_wape(rows, with_measured),
            "wape_rain": wape(rows.loc[rainy, "count"], median[rainy]) if rainy.any() else None,
            "wape_rain_measured_weather": (wape(rows.loc[rainy, "count"], with_measured[rainy])
                                           if rainy.any() else None),
            "interval": evaluate_interval(rows, lower, upper),
        }
        log.info("weather forecast %d day ahead: WAPE %.4f (measured weather %.4f)",
                 lead, results[f"{lead} day ahead"]["wape"],
                 results[f"{lead} day ahead"]["wape_measured_weather"])
    return results or None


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

    holiday = split.test["is_school_holiday"] == 1
    prediction = model.predict(split.test[features.FEATURES])
    metrics["model_wape_by_school"] = {
        "school holidays": wape(split.test.loc[holiday, "count"], prediction[holiday.values]),
        "school days": wape(split.test.loc[~holiday, "count"], prediction[~holiday.values]),
    }
    metrics["ablation"] = ablation(split, metrics["hourly"]["LightGBM"]["wape"], holiday)

    # A range around the forecast: the 10 % and 90 % quantiles.
    test_bounds, valid_bounds, rounds = {}, {}, {}
    test_models = {"median": model}
    for name, alpha in QUANTILES.items():
        q_model = fit(split.train, split.valid, params=quantile_params(alpha))
        test_models[name] = q_model
        test_bounds[name] = q_model.predict(split.test[features.FEATURES])
        valid_bounds[name] = q_model.predict(split.valid[features.FEATURES])
        rounds[name] = q_model.best_iteration or 1000

    raw = order_interval(prediction, test_bounds["lower"], test_bounds["upper"])
    offsets = conformal_offsets(split.valid["count"].to_numpy(),
                                model.predict(split.valid[features.FEATURES]),
                                valid_bounds["lower"], valid_bounds["upper"])
    calibrated = apply_offsets(prediction, test_bounds["lower"], test_bounds["upper"], offsets)
    metrics["interval"] = {
        "quantile models": evaluate_interval(split.test, *raw),
        "calibrated": evaluate_interval(split.test, *calibrated),
        "offsets": offsets,
    }
    log.info("80 %% range covers %.1f %% of test hours (%.1f %% before calibration)",
             100 * metrics["interval"]["calibrated"]["coverage"],
             100 * metrics["interval"]["quantile models"]["coverage"])

    past = None
    if config.PAST_FORECASTS_FILE.exists():
        past = pd.read_parquet(config.PAST_FORECASTS_FILE)
    metrics["forecast_weather"] = evaluate_forecast_weather(
        split.test, pd.read_parquet(config.WEATHER_FILE), past, test_models, offsets)

    # The served models see all data, including the test period.
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    final = fit(table, None, rounds=model.best_iteration or 1000)
    final.save_model(str(config.MODEL_FILE))
    for name, alpha in QUANTILES.items():
        fit(table, None, rounds=rounds[name], params=quantile_params(alpha)).save_model(
            str(config.QUANTILE_FILES[name]))
    config.INTERVAL_FILE.write_text(json.dumps(offsets), encoding="utf-8")
    config.METRICS_FILE.write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
    return metrics
