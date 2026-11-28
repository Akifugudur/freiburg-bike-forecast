import pandas as pd

from bikecast import weather


def test_past_forecasts_get_one_row_per_hour_and_lead_time():
    payload = {"hourly": {
        "time": ["2026-07-01T10:00", "2026-07-01T11:00"],
        "temperature_2m_previous_day1": [20.0, 21.0],
        "precipitation_previous_day1": [0.0, 1.2],
        "wind_speed_10m_previous_day1": [5.0, 6.0],
        "temperature_2m_previous_day2": [19.0, None],
        "precipitation_previous_day2": [0.4, None],
        "wind_speed_10m_previous_day2": [7.0, None],
    }}

    df = weather.parse_past_forecasts(payload)

    assert df["lead_days"].tolist() == [1, 1, 2]  # the empty hour is dropped
    assert df["timestamp"].iloc[0] == pd.Timestamp("2026-07-01 10:00", tz="UTC")
    assert df.loc[1, ["temp", "precip", "wind"]].tolist() == [21.0, 1.2, 6.0]
    assert df.loc[2, "precip"] == 0.4
