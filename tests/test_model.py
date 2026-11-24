import json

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
    config.METRICS_FILE.write_text(json.dumps({"hourly": {}}))
    return counts, weather, sites, school


def test_forecast_covers_the_next_48_hours_for_each_station(trained):
    counts, weather, sites, school = trained
    now = pd.Timestamp("2026-07-01 10:20", tz="UTC")

    fc = predict.forecast(predict.load_model(), counts, weather, sites, school, now=now)

    assert sorted(fc["site_id"].unique()) == [1, 2]
    assert fc["timestamp"].min() == pd.Timestamp("2026-07-01 11:00", tz="UTC")
    assert fc.groupby("site_id").size().tolist() == [48, 48]
    assert (fc["forecast"] >= 0).all()
    # Rush hour should be busier than the middle of the night.
    one = fc[fc["site_id"] == 1].set_index(fc[fc["site_id"] == 1]["timestamp"].dt.hour)
    assert one.loc[6, "forecast"].max() > one.loc[1, "forecast"].max()


def test_logged_forecasts_are_scored_once_counts_arrive(trained):
    counts, weather, sites, school = trained
    issued = pd.Timestamp("2026-06-28 00:00", tz="UTC")
    predict.save(predict.forecast(predict.load_model(), counts, weather, sites, school, now=issued))

    result = predict.score(counts)

    assert result["hours_scored"] == 2 * 48
    assert 0 <= result["wape"] < 1


def test_api(trained):
    counts, weather, sites, school = trained
    predict.save(predict.forecast(predict.load_model(), counts, weather, sites, school,
                                  now=pd.Timestamp("2026-07-01 00:00", tz="UTC")))
    client = TestClient(api.app)

    listing = client.get("/api/sites").json()
    assert [s["name"] for s in listing] == ["Wiwilibrücke", "Dreisam"]
    assert all(s["active"] and s["forecast_next_24h"] > 0 for s in listing)

    detail = client.get("/api/sites/1", params={"days": 2}).json()
    assert len(detail["history"]) == 48
    assert len(detail["forecast"]) == 48
    assert detail["history"][0]["t"].endswith("+02:00")  # shown in local time

    assert client.get("/api/sites/999").status_code == 404
    assert client.get("/api/metrics").json()["evaluation"] == {"hourly": {}}
    assert client.get("/").status_code == 200


def test_static_export_matches_the_api(trained):
    from bikecast import export

    counts, weather, sites, school = trained
    predict.save(predict.forecast(predict.load_model(), counts, weather, sites, school,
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
