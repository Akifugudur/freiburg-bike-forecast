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
    "without university lecture periods": ["is_lecture_period"],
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


# The range is calibrated on the most recent out-of-sample hours. A forecast can
# only use hours whose counts were already published when it was made.
CALIBRATION_DAYS = 30
CALIBRATION_DELAY = pd.Timedelta(hours=features.MIN_LAG_HOURS)


def conformity_scores(actual: np.ndarray, median: np.ndarray, lower: np.ndarray,
                      upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far each real count fell below the lower or above the upper bound,
    relative to the forecast (negative when it was inside)."""
    scale = np.maximum(median, 1.0)
    return (lower - actual) / scale, (actual - upper) / scale


def offsets_from_scores(below: np.ndarray, above: np.ndarray) -> dict:
    """The offsets that would have put exactly 10 % of hours on each side."""
    n = len(below)
    level = min(1.0, (1 - QUANTILES["lower"]) * (n + 1) / n)
    return {"lower": float(np.quantile(below, level)),
            "upper": float(np.quantile(above, level))}


def conformal_offsets(actual: np.ndarray, median: np.ndarray, lower: np.ndarray,
                      upper: np.ndarray) -> dict:
    """Split-conformal calibration of the quantile range, one side at a time."""
    return offsets_from_scores(*conformity_scores(actual, median, lower, upper))


def rolling_offsets(scores: pd.DataFrame, timestamps: pd.Series,
                    days: int = CALIBRATION_DAYS) -> pd.DataFrame:
    """Offsets for each hour, calibrated on the ``days`` before its forecast was made.

    ``scores`` has columns ``timestamp``, ``below`` and ``above``. Forecasts for a
    local day are made before it starts, when the counts of the last
    ``CALIBRATION_DELAY`` are not yet known. Hours with no earlier scores get no
    offset.
    """
    out = pd.DataFrame(0.0, index=timestamps.index, columns=["lower", "upper"])
    local_day = timestamps.dt.tz_convert(config.TIMEZONE).dt.normalize()
    for day, index in timestamps.groupby(local_day).groups.items():
        cutoff = day.tz_convert("UTC") - CALIBRATION_DELAY
        window = scores[(scores["timestamp"] < cutoff)
                        & (scores["timestamp"] >= cutoff - pd.Timedelta(days=days))]
        if len(window):
            o = offsets_from_scores(window["below"].to_numpy(), window["above"].to_numpy())
            out.loc[index, ["lower", "upper"]] = [o["lower"], o["upper"]]
    return out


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


def ablation(split: Split, full_prediction: np.ndarray, periods: dict[str, np.ndarray]) -> dict:
    """Retrain without each feature group and report the test error.

    ``periods`` are boolean masks over the test rows, such as school holidays,
    where a feature group should matter most; the error is reported for each.
    """
    def errors(prediction: np.ndarray) -> dict:
        out = {"wape": wape(split.test["count"], prediction)}
        for name, mask in periods.items():
            out[f"wape_{name}"] = (wape(split.test.loc[mask, "count"], prediction[mask])
                                   if mask.any() else None)
        return out

    results = {"all features": errors(full_prediction)}
    for label, dropped in ABLATIONS.items():
        columns = [c for c in features.FEATURES if c not in dropped]
        model = fit(split.train, split.valid, columns=columns)
        results[label] = errors(model.predict(split.test[columns]))
        log.info("%s: WAPE %.4f", label, results[label]["wape"])
    return results


def daily_wape(rows: pd.DataFrame, prediction: np.ndarray) -> float:
    local_day = rows["timestamp"].dt.tz_convert(config.TIMEZONE).dt.date
    df = pd.DataFrame({"site_id": rows["site_id"].astype(int), "day": local_day,
                       "count": rows["count"], "model": prediction})
    daily = df.groupby(["site_id", "day"])[["count", "model"]].sum()
    return wape(daily["count"], daily["model"])


def predict_range(models: dict, rows: pd.DataFrame):
    """Median forecast and the raw (uncalibrated) quantile range for ``rows``."""
    x = rows[features.FEATURES]
    median = models["median"].predict(x)
    lower, upper = order_interval(median, models["lower"].predict(x), models["upper"].predict(x))
    return median, lower, upper


def with_forecast_weather(rows: pd.DataFrame, measured: pd.DataFrame,
                          forecast: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with the weather as it was forecast instead of as it was measured."""
    weather = merge_weather(measured, forecast.drop(columns="lead_days"))
    return features.add_weather(rows.drop(columns=WEATHER_COLUMNS), weather)


def backtest(split: Split, models: dict, measured: pd.DataFrame,
             past: pd.DataFrame | None) -> tuple[dict, dict | None, dict]:
    """Test errors and range coverage, with measured and with forecast weather.

    The models were trained before the validation period, so validation and test
    hours are both out-of-sample. Each test day's range is calibrated on the 30
    days before its forecast was made (rolling calibration). With forecast
    weather, the scores of both lead times are pooled, as the served forecasts
    reach one and two days ahead. Rain and dry hours are told apart by the
    measured rain.

    Returns the range evaluation with measured weather, the evaluation with
    forecast weather (None without past forecasts) and the offsets for serving.
    """
    hours = pd.concat([split.valid, split.test], ignore_index=True)
    is_test = (hours["timestamp"] >= split.test["timestamp"].min()).to_numpy()
    sources = {"measured": (hours, np.ones(len(hours), dtype=bool))}
    for lead, forecast in (past.groupby("lead_days") if past is not None else []):
        covered = hours["timestamp"].isin(forecast["timestamp"]).to_numpy()
        if covered[is_test].any():
            sources[f"{lead} day ahead"] = (with_forecast_weather(hours, measured, forecast),
                                            covered)

    predictions, scores = {}, {}
    for name, (rows, covered) in sources.items():
        predictions[name] = predict_range(models, rows)
        below, above = conformity_scores(rows["count"].to_numpy(), *predictions[name])
        scores[name] = pd.DataFrame({"timestamp": rows["timestamp"], "below": below,
                                     "above": above})[covered]
    leads = [name for name in sources if name != "measured"]
    serving = pd.concat([scores[n] for n in leads]) if leads else scores["measured"]
    fixed = offsets_from_scores(scores["measured"]["below"].to_numpy()[~is_test],
                                scores["measured"]["above"].to_numpy()[~is_test])

    results = {}
    for name, (_, covered) in sources.items():
        mask = is_test & covered
        test = hours[mask]  # measured weather, for the rain split
        median, lower, upper = (a[mask] for a in predictions[name])
        rolling = rolling_offsets(scores["measured"] if name == "measured" else serving,
                                  test["timestamp"])
        rolled = {"lower": rolling["lower"].to_numpy(), "upper": rolling["upper"].to_numpy()}
        rainy = (test["precip"] >= 0.5).to_numpy()
        results[name] = {
            "hours": int(mask.sum()),
            "wape": wape(test["count"], median),
            "daily_wape": daily_wape(test, median),
            "wape_rain": wape(test.loc[rainy, "count"], median[rainy]) if rainy.any() else None,
            "interval": {
                "quantile models": evaluate_interval(test, lower, upper),
                "fixed calibration": evaluate_interval(
                    test, *apply_offsets(median, lower, upper, fixed)),
                "calibrated": evaluate_interval(
                    test, *apply_offsets(median, lower, upper, rolled)),
            },
        }

    measured_result = results.pop("measured")
    for name, result in results.items():
        # The same hours with measured weather, for comparison.
        mask = is_test & sources[name][1]
        test = hours[mask]
        median = predictions["measured"][0][mask]
        rainy = (test["precip"] >= 0.5).to_numpy()
        result["wape_measured_weather"] = wape(test["count"], median)
        result["daily_wape_measured_weather"] = daily_wape(test, median)
        result["wape_rain_measured_weather"] = (
            wape(test.loc[rainy, "count"], median[rainy]) if rainy.any() else None)
        log.info("weather forecast %s: WAPE %.4f (measured %.4f), range covers %.3f",
                 name, result["wape"], result["wape_measured_weather"],
                 result["interval"]["calibrated"]["coverage"])

    latest = serving[serving["timestamp"] > serving["timestamp"].max()
                     - pd.Timedelta(days=CALIBRATION_DAYS)]
    offsets = offsets_from_scores(latest["below"].to_numpy(), latest["above"].to_numpy())
    interval = measured_result["interval"] | {
        "offsets": offsets,
        "calibrated_on": "forecast weather" if leads else "measured weather",
    }
    return interval, results or None, offsets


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
    metrics["ablation"] = ablation(split, prediction, {
        "school_holidays": holiday.to_numpy(),
        "semester_change": features.near_semester_change(split.test["timestamp"]).to_numpy(),
    })

    # A range around the forecast: the 10 % and 90 % quantiles.
    rounds = {}
    test_models = {"median": model}
    for name, alpha in QUANTILES.items():
        test_models[name] = fit(split.train, split.valid, params=quantile_params(alpha))
        rounds[name] = test_models[name].best_iteration or 1000

    past = None
    if config.PAST_FORECASTS_FILE.exists():
        past = pd.read_parquet(config.PAST_FORECASTS_FILE)
    metrics["interval"], metrics["forecast_weather"], offsets = backtest(
        split, test_models, pd.read_parquet(config.WEATHER_FILE), past)
    log.info("80 %% range covers %.1f %% of test hours (%.1f %% with fixed calibration)",
             100 * metrics["interval"]["calibrated"]["coverage"],
             100 * metrics["interval"]["fixed calibration"]["coverage"])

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
