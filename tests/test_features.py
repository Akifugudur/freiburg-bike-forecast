import pandas as pd

from bikecast import features

from .conftest import synthetic_counts, synthetic_school_holidays, synthetic_weather


def rows_at(*stamps, site=1):
    utc = [pd.Timestamp(s) for s in stamps]
    utc = [t.tz_localize("UTC") if t.tzinfo is None else t for t in utc]
    return pd.DataFrame({"site_id": site, "timestamp": utc})


def test_calendar_uses_local_time_and_baden_wurttemberg_holidays():
    df = features.add_calendar(rows_at(
        "2026-10-03 06:00",   # Day of German Unity, 08:00 local
        "2026-01-06 12:00",   # Epiphany, a holiday in BW but not in Berlin
        "2026-10-05 06:00",   # ordinary Monday
    ))

    assert df["hour"].tolist() == [8, 13, 8]
    assert df["is_holiday"].tolist() == [1, 1, 0]
    assert df["is_christmas_break"].tolist() == [0, 1, 0]


def test_school_holidays_include_first_and_last_day_in_local_time():
    from bikecast.school import holiday_days

    days = holiday_days(synthetic_school_holidays())  # 2 – 13 June 2026
    df = features.add_calendar(rows_at(
        "2026-06-01 21:59",   # 23:59 local on 1 June: still a school day
        "2026-06-01 22:00",   # 00:00 local on 2 June: first holiday day
        "2026-06-13 21:00",   # last holiday day
        "2026-06-14 22:00",   # 15 June: school again
    ), days)

    assert df["is_school_holiday"].tolist() == [0, 1, 1, 0]


def test_lecture_periods_of_the_university():
    df = features.add_calendar(rows_at(
        "2026-10-18 21:59",   # Sunday 23:59 local: before the winter semester
        "2026-10-18 22:00",   # Monday 19 October 00:00 local: first lecture day
        "2027-02-13 12:00",   # last day
        "2027-02-15 12:00",   # lecture-free
        "2020-10-26 12:00",   # 2020: the pandemic moved the start to 2 November
    ))

    assert df["is_lecture_period"].tolist() == [0, 1, 1, 0, 0]


def test_lecture_period_table_is_complete_and_ordered():
    periods = pd.read_csv(features.LECTURE_PERIODS_FILE, parse_dates=["start", "end"])

    assert len(periods) == 31  # summer 2013 to summer 2028
    assert (periods["start"] < periods["end"]).all()
    assert (periods["end"].iloc[:-1].to_numpy() < periods["start"].iloc[1:].to_numpy()).all()
    assert (periods["start"].dt.day_of_week <= 1).all()  # Monday, or Tuesday after Easter
    assert (periods["end"].dt.day_of_week == 5).all()     # always a Saturday


def test_weeks_around_a_semester_change():
    stamps = pd.Series(pd.to_datetime(["2026-10-05 10:00", "2026-11-01 10:00",
                                       "2026-11-05 10:00"], utc=True))
    assert features.near_semester_change(stamps).tolist() == [True, True, False]


def test_lags_only_look_back_far_enough():
    counts = synthetic_counts()
    target = pd.Timestamp("2026-06-30 08:00", tz="UTC")
    df = features.add_lags(rows_at(target), counts)

    def actual(hours):
        hit = counts[(counts["site_id"] == 1)
                     & (counts["timestamp"] == target - pd.Timedelta(hours=hours))]
        return hit["count"].iloc[0]

    assert df["lag_96"].iloc[0] == actual(96)
    assert df["lag_168"].iloc[0] == actual(168)
    expected_mean = sum(actual(h) for h in (168, 336, 504, 672)) / 4
    assert df["mean_4w"].iloc[0] == expected_mean


def test_no_feature_uses_counts_from_the_last_four_days():
    counts = synthetic_counts()
    target = pd.Timestamp("2026-06-30 08:00", tz="UTC")
    recent = counts["timestamp"] > target - pd.Timedelta(hours=features.MIN_LAG_HOURS)
    weather = synthetic_weather()

    full = features.build(rows_at(target), counts, weather, synthetic_school_holidays())
    without_recent = features.build(rows_at(target), counts[~recent], weather,
                                    synthetic_school_holidays())

    pd.testing.assert_frame_equal(full, without_recent)


def test_build_has_every_model_feature():
    counts = synthetic_counts()
    df = features.build(rows_at("2026-06-30 08:00"), counts, synthetic_weather(),
                        synthetic_school_holidays(), sites=[1, 2])

    assert set(features.FEATURES) <= set(df.columns)
    assert list(df["site_id"].cat.categories) == [1, 2]
