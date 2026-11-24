import gzip

import pandas as pd

from bikecast import ingest

HEADER = (
    "operator_name,domain_name,domain_id,counter_site,counter_site_id,counter_serial,"
    "longitude,latitude,timezone,iso_timestamp,channels_in,channels_out,channels_unknown,"
    "channels_all,site_temperature,site_rain_accumulation,site_snow_accumulation\n"
)


def row(domain, site, site_id, ts, count, serial="X1"):
    return (f"Eco Counter GmbH,{domain},1,{site},{site_id},{serial},7.8,48.0,tz,{ts},"
            f"1,1,na,{count},na,na,na\n")


def test_keeps_only_freiburg_and_converts_to_utc():
    csv = HEADER + row("Stadt Freiburg", "Wiwilibrücke", 10, "2026-07-01T08:00:00+02:00", 512)
    csv += row("Stadt Tübingen", "Tunnel", 20, "2026-07-01T08:00:00+02:00", 99)

    df = ingest.parse_raw(gzip.compress(csv.encode()), compressed=True)

    assert df["site_id"].tolist() == [10]
    assert df["name"].iloc[0] == "Wiwilibrücke"
    assert df["timestamp"].iloc[0] == pd.Timestamp("2026-07-01 06:00", tz="UTC")


def test_timestamp_without_offset_is_read_as_local_time():
    values = pd.Series(["2020-12-16T10:00:00+01:00", "2020-12-16T11:00:00",
                        "2026-07-01T11:00:00"])

    out = ingest.parse_timestamps(values)

    assert out.tolist() == [
        pd.Timestamp("2020-12-16 09:00", tz="UTC"),
        pd.Timestamp("2020-12-16 10:00", tz="UTC"),  # winter: UTC+1
        pd.Timestamp("2026-07-01 09:00", tz="UTC"),  # summer: UTC+2
    ]


def test_missing_counts_are_dropped():
    csv = HEADER + row("Stadt Freiburg", "A", 1, "2026-07-01T08:00:00+02:00", "na")
    csv += row("Stadt Freiburg", "A", 1, "2026-07-01T09:00:00+02:00", 7)

    _, counts = ingest.split_sites(ingest.parse_raw(csv, compressed=False))

    assert counts["count"].tolist() == [7]


def test_replaced_device_continues_the_same_station():
    csv = HEADER + row("Stadt Freiburg", "A", 1, "2026-07-01T08:00:00+02:00", 5, serial="OLD")
    csv += row("Stadt Freiburg", "A", 1, "2026-07-01T09:00:00+02:00", 6, serial="NEW")
    # The same hour delivered twice (monthly file and seven-day file).
    csv += row("Stadt Freiburg", "A", 1, "2026-07-01T09:00:00+02:00", 6, serial="NEW")

    sites, counts = ingest.split_sites(ingest.parse_raw(csv, compressed=False))

    assert len(sites) == 1
    assert counts["count"].tolist() == [5, 6]


def test_outage_days_are_removed():
    stamps = pd.date_range("2026-07-01 22:00", periods=72, freq="h", tz="UTC")  # 3 local days
    counts = pd.DataFrame({"site_id": 1, "timestamp": stamps, "count": 10})
    day2 = stamps.tz_convert("Europe/Berlin").date == pd.Timestamp("2026-07-03").date()
    counts.loc[day2, "count"] = 0  # sensor dead all day
    counts = counts.drop(index=range(60, 70))  # day 3 mostly missing

    out = ingest.drop_outages(counts)

    days = set(out["timestamp"].dt.tz_convert("Europe/Berlin").dt.date.astype(str))
    assert days == {"2026-07-02"}


def test_month_range():
    assert ingest.month_range("2025-11", "2026-02") == ["202511", "202512", "202601", "202602"]
