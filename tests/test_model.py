import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bikecast import api, config, features, predict, train

from .conftest import synthetic_counts, synthetic_school_holidays, synthetic_weather


def test_wape():
    actual = pd.Series([100, 0, 50])
    assert train.wape(actual, pd.Series([90, 10, 50])) == pytest.approx(20 / 150)


def test_time_split_is_chronological_and_complete():
    df = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=200 * 24, freq="h",
                                                  tz="UTC")})
    s = train.time_split(df, test_days=30, valid_days=10)

    assert s.train["timestamp"].max() < s.valid["timestamp"].min()
    assert s.valid["timestamp"].max() < s.test["timestamp"].min()
    assert len(s.train) + len(s.valid) + len(s.test) == len(df)


@pytest.fixture
def trained(data_home):
    """A small model trained on synthetic data, with files where the app expects them."""
    counts = synthetic_counts(days=60)
    weather = synthetic_weather(start="2026-04-01", end="2026-07-10")
    sites = pd.DataFrame({"site_id": [1, 2], "name": ["Wiwilibrücke", "Dreisam"],
                          "lat": [47.99, 48.0], "lon": [7.84, 7.86]})
    counts.to_parquet(config.COUNTS_FILE)
    weather.to_parquet(config.WEATHER_FILE)
    sites.to_parquet(config.SITES_FILE)
    school = synthetic_school_holidays()
    school.to_parquet(config.SCHOOL_HOLIDAYS_FILE)

    table = features.build(counts, counts, weather, school, [1, 2]).dropna(subset=["lag_168"])
    config.MODEL_DIR.mkdir()
    train.fit(table, None, rounds=30).save_model(str(config.MODEL_FILE))
    for name, alpha in train.QUANTILES.items():
        train.fit(table, None, rounds=30, params=train.quantile_params(alpha)).save_model(
            str(config.QUANTILE_FILES[name]))
    config.INTERVAL_FILE.write_text(json.dumps({"lower": 0.05, "upper": 0.05}))
    config.METRICS_FILE.write_text(json.dumps({"hourly": {}}))
    return counts, weather, sites, school


def test_forecast_covers_the_next_48_hours_for_each_station(trained):
    counts, weather, sites, school = trained
    now = pd.Timestamp("2026-07-01 10:20", tz="UTC")

    fc = predict.forecast(predict.load_models(), counts, weather, sites, school, now=now)

    assert sorted(fc["site_id"].unique()) == [1, 2]
    assert fc["timestamp"].min() == pd.Timestamp("2026-07-01 11:00", tz="UTC")
    assert fc.groupby("site_id").size().tolist() == [48, 48]
    assert (fc["forecast"] >= 0).all()
    # Rush hour should be busier than the middle of the night.
    one = fc[fc["site_id"] == 1].set_index(fc[fc["site_id"] == 1]["timestamp"].dt.hour)
    assert one.loc[6, "forecast"].max() > one.loc[1, "forecast"].max()
    # The range always contains the forecast and never goes below zero.
    assert (fc["lower"] <= fc["forecast"]).all()
    assert (fc["forecast"] <= fc["upper"]).all()
    assert (fc["lower"] >= 0).all()


def test_effects_explain_the_forecast(trained):
    counts, weather, sites, school = trained
    models = predict.load_models()
    # 2 June 2026 is the first day of the synthetic school holidays.
    fc = predict.forecast(models, counts, weather, sites, school,
                          now=pd.Timestamp("2026-06-01 10:30", tz="UTC"))

    # The model is exp(bias + contributions): removing every effect leaves the
    # part explained by station, time and recent counts, never a negative count.
    columns = [f"effect_{g}" for g in predict.EFFECT_GROUPS]
    assert fc[columns].notna().all().all()
    assert fc["is_school_holiday"].any() and not fc["is_school_holiday"].all()

    explanation = api.explain(fc[fc["site_id"] == 1])
    assert explanation["hours"] == 24
    assert set(explanation["effects"]) == {"temp", "rain", "wind", "school"}
    one = fc[(fc["site_id"] == 1)].head(24)
    usual = (one["forecast"] * np.exp(-one[["effect_temp", "effect_rain", "effect_wind",
                                            "effect_school"]].sum(axis=1))).sum()
    assert explanation["usual"] == round(usual)
    assert explanation["forecast"] == round(one["forecast"].sum())


def test_effects_add_up_to_the_prediction(trained):
    counts, weather, sites, school = trained
    model = predict.load_models().median
    table = features.build(counts.head(500), counts, weather, school, [1, 2])
    X = table[features.FEATURES]
    contrib = model.predict(X, pred_contrib=True)
    assert np.exp(contrib.sum(axis=1)) == pytest.approx(model.predict(X))
    assert list(predict.effects(model, X).columns) == [
        f"effect_{g}" for g in predict.EFFECT_GROUPS]


def test_forecast_without_range_models_still_works(trained):
    counts, weather, sites, school = trained
    config.QUANTILE_FILES["lower"].unlink()

    fc = predict.forecast(predict.load_models(), counts, weather, sites, school,
                          now=pd.Timestamp("2026-07-01 10:20", tz="UTC"))

    assert "lower" not in fc.columns
    assert len(fc) == 96


def test_conformal_offsets_reach_the_target_coverage():
    rng = np.random.default_rng(0)
    median = rng.uniform(50, 500, 20_000)
    actual = rng.poisson(median)
    # Deliberately far too narrow a range: it misses most hours.
    lower, upper = median * 0.99, median * 1.01

    offsets = train.conformal_offsets(actual, median, lower, upper)
    lo, hi = train.apply_offsets(median, lower, upper, offsets)

    fresh = rng.poisson(median)
    assert np.mean(fresh < lo) == pytest.approx(0.10, abs=0.015)
    assert np.mean(fresh > hi) == pytest.approx(0.10, abs=0.015)


def test_crossing_quantiles_are_put_in_order():
    lo, hi = train.order_interval(np.array([10.0, 0.0]), np.array([12.0, -3.0]),
                                  np.array([8.0, 1.0]))
    assert lo.tolist() == [10.0, 0.0]
    assert hi.tolist() == [10.0, 1.0]


class RainSensitive:
    """Stands in for a model: fewer bikes the more rain is in the features."""

    def __init__(self, base: float):
        self.base = base

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.base * (1 - x["precip"].clip(0, 0.9).to_numpy())


def test_backtest_with_forecast_weather(trained):
    counts, weather, sites, school = trained
    table = features.build(counts, counts, weather, school, [1, 2]).dropna(subset=["lag_168"])
    split = train.time_split(table, test_days=10, valid_days=10)
    models = {"median": RainSensitive(100), "lower": RainSensitive(80),
              "upper": RainSensitive(120)}
    hours = weather[weather["timestamp"] >= split.test["timestamp"].min() - pd.Timedelta(days=3)]
    exact = hours.assign(lead_days=1)
    wrong = hours.assign(lead_days=2, precip=0.5)

    interval, result, offsets = train.backtest(split, models, weather,
                                               pd.concat([exact, wrong]))

    one, two = result["1 day ahead"], result["2 day ahead"]
    assert one["hours"] == len(split.test)
    # A forecast equal to the measured weather gives the same error...
    assert one["wape"] == pytest.approx(one["wape_measured_weather"])
    # ...and a wrong one is used in place of the measured weather.
    assert two["wape"] != pytest.approx(two["wape_measured_weather"])
    assert set(interval) >= {"quantile models", "fixed calibration", "calibrated", "offsets"}
    assert set(offsets) == {"lower", "upper"}

    interval, result, _ = train.backtest(split, models, weather, None)
    assert result is None
    assert interval["calibrated_on"] == "measured weather"


def test_rolling_calibration_follows_recent_errors_and_never_looks_ahead():
    stamps = pd.date_range("2026-09-01", "2026-10-31 23:00", freq="h", tz="UTC")
    # The range is fine in September and far too narrow in October.
    october = (stamps >= pd.Timestamp("2026-10-01", tz="UTC"))
    scores = pd.DataFrame({"timestamp": stamps,
                           "below": np.where(october, 0.5, -0.1),
                           "above": np.where(october, 0.5, -0.1)})
    targets = pd.Series(pd.to_datetime(["2026-10-03 12:00", "2026-10-31 12:00"], utc=True))

    offsets = train.rolling_offsets(scores, targets)

    # On 3 October the October errors were not yet published: no widening.
    assert offsets.loc[0, "lower"] == pytest.approx(-0.1)
    # By the end of October the range has caught up.
    assert offsets.loc[1, "lower"] == pytest.approx(0.5)


def test_logged_forecasts_are_scored_once_counts_arrive(trained):
    counts, weather, sites, school = trained
    issued = pd.Timestamp("2026-06-28 00:00", tz="UTC")
    fc = predict.forecast(predict.load_models(), counts, weather, sites, school, now=issued)
    predict.save(fc)

    result = predict.score(counts)

    assert result["hours_scored"] == 2 * 48
    assert 0 <= result["wape"] < 1
    assert 0 <= result["coverage"] <= 1


def test_api(trained):
    counts, weather, sites, school = trained
    predict.save(predict.forecast(predict.load_models(), counts, weather, sites, school,
                                  now=pd.Timestamp("2026-07-01 00:00", tz="UTC")))
    client = TestClient(api.app)

    listing = client.get("/api/sites").json()
    assert [s["name"] for s in listing] == ["Wiwilibrücke", "Dreisam"]
    assert all(s["active"] and s["forecast_next_24h"] > 0 for s in listing)

    detail = client.get("/api/sites/1", params={"days": 2}).json()
    assert len(detail["history"]) == 48
    assert len(detail["forecast"]) == 48
    assert set(detail["forecast"][0]["effects"]) == set(predict.EFFECT_GROUPS)
    assert detail["explanation"]["hours"] == 24
    assert detail["history"][0]["t"].endswith("+02:00")  # shown in local time

    assert client.get("/api/sites/999").status_code == 404
    assert client.get("/api/metrics").json()["evaluation"] == {"hourly": {}}
    assert client.get("/").status_code == 200


def test_static_export_matches_the_api(trained):
    from bikecast import export

    counts, weather, sites, school = trained
    predict.save(predict.forecast(predict.load_models(), counts, weather, sites, school,
                                  now=pd.Timestamp("2026-07-01 00:00", tz="UTC")))

    out = export.export()

    listing = json.loads((out / "api" / "sites.json").read_text(encoding="utf-8"))
    assert [s["name"] for s in listing] == ["Wiwilibrücke", "Dreisam"]
    detail = json.loads((out / "api" / "sites" / "1.json").read_text(encoding="utf-8"))
    assert len(detail["forecast"]) == 48
    assert (out / "api" / "metrics.json").exists()
    page = (out / "index.html").read_text(encoding="utf-8")
    assert '<meta name="bikecast-mode" content="static">' in page


def test_api_without_data_says_what_to_do(data_home):
    res = TestClient(api.app).get("/api/sites")
    assert res.status_code == 503
    assert "bikecast update" in res.json()["detail"]
