"""Download Freiburg's hourly bicycle counts from MobiData BW.

The source publishes one gzipped CSV per month for all Eco-Counter stations in
Baden-Württemberg, plus a file with the last seven days that is refreshed daily.
Monthly files are cached in ``data/raw``; the current and previous month are
fetched again on every run because they are still being filled. Each daily
seven-day file is kept as a snapshot as well.
"""

from __future__ import annotations

import io
import logging
from datetime import date

import httpx
import pandas as pd

from . import config, http

log = logging.getLogger(__name__)

RAW_COLUMNS = {
    "counter_site_id": "site_id",
    "counter_site": "name",
    "latitude": "lat",
    "longitude": "lon",
    "iso_timestamp": "timestamp",
    "channels_all": "count",
}


def month_range(first: str, last: str) -> list[str]:
    """Months from ``first`` to ``last`` inclusive, as ``YYYYMM`` strings."""
    months = pd.period_range(first, last, freq="M")
    return [p.strftime("%Y%m") for p in months]


def parse_raw(data: bytes | str, *, compressed: bool) -> pd.DataFrame:
    """Parse one source file and keep the Freiburg stations."""
    source = io.BytesIO(data) if isinstance(data, bytes) else io.StringIO(data)
    df = pd.read_csv(
        source,
        compression="gzip" if compressed else None,
        usecols=["domain_name", *RAW_COLUMNS],
        dtype={"counter_site_id": "int64"},
        na_values=["na", ""],
    )
    df = df[df["domain_name"].str.lower().str.contains(config.DOMAIN_MATCH, na=False)]
    df = df.drop(columns="domain_name").rename(columns=RAW_COLUMNS)
    df["timestamp"] = parse_timestamps(df["timestamp"])
    return df.dropna(subset=["timestamp"]).reset_index(drop=True)


def parse_timestamps(values: pd.Series) -> pd.Series:
    """ISO timestamps to UTC.

    Almost all values carry an offset (``+01:00``); a few rows in the source do
    not, and those are local German time.
    """
    has_offset = values.str.contains(r"(?:[+-]\d{2}:\d{2}|Z)$", na=False)
    out = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
    out[has_offset] = pd.to_datetime(values[has_offset], utc=True, format="ISO8601")
    naive = pd.to_datetime(values[~has_offset], format="ISO8601", errors="coerce")
    out[~has_offset] = naive.dt.tz_localize(
        config.TIMEZONE, ambiguous="NaT", nonexistent="NaT"
    ).dt.tz_convert("UTC")
    return out


def split_sites(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate station metadata from the hourly counts.

    A station can appear with several hardware serials over the years; counts are
    keyed by station id, so a replaced device continues the same series.
    """
    sites = (
        raw.sort_values("timestamp")
        .groupby("site_id", as_index=False)
        .agg(name=("name", "last"), lat=("lat", "last"), lon=("lon", "last"),
             first_seen=("timestamp", "min"), last_seen=("timestamp", "max"))
    )
    counts = (
        raw[["site_id", "timestamp", "count"]]
        .dropna(subset=["count"])
        .drop_duplicates(["site_id", "timestamp"], keep="last")
        .sort_values(["site_id", "timestamp"])
        .reset_index(drop=True)
    )
    counts["count"] = counts["count"].astype("int32")
    return sites, counts


def drop_outages(counts: pd.DataFrame, *, min_hours: int = 20) -> pd.DataFrame:
    """Remove days on which a station was clearly not counting.

    A station with zero bikes all day, or with fewer than ``min_hours`` hourly
    values, is treated as broken for that day rather than as a day without cyclists.
    """
    local_day = counts["timestamp"].dt.tz_convert(config.TIMEZONE).dt.date
    daily = counts.groupby([counts["site_id"], local_day])["count"].agg(["sum", "size"])
    bad = daily[(daily["sum"] == 0) | (daily["size"] < min_hours)].index
    key = pd.MultiIndex.from_arrays([counts["site_id"], local_day])
    return counts[~key.isin(bad)].reset_index(drop=True)


def _fetch(client: httpx.Client, url: str) -> bytes | None:
    res = http.get(client, url)
    if res.status_code == 404:
        return None
    res.raise_for_status()
    return res.content


def download(client: httpx.Client, today: date | None = None) -> list[pd.DataFrame]:
    """Fetch every monthly file (cached) and the rolling seven-day file."""
    today = today or date.today()
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    this_month = pd.Period(today, freq="M")
    refresh = {this_month.strftime("%Y%m"), (this_month - 1).strftime("%Y%m")}

    frames = []
    for yyyymm in month_range(config.FIRST_MONTH, this_month.strftime("%Y-%m")):
        path = config.RAW_DIR / f"{yyyymm}.csv.gz"
        if yyyymm in refresh or not path.exists():
            data = _fetch(client, config.MONTHLY_URL.format(yyyymm=yyyymm))
            if data is None:
                log.info("no file for %s", yyyymm)
                continue
            path.write_bytes(data)
        frames.append(parse_raw(path.read_bytes(), compressed=True))

    # The monthly file of the running month is only refreshed now and then, while
    # the seven-day file is refreshed daily. Keeping every daily snapshot means a
    # job that runs at least once a week never loses an hour.
    # Snapshots hold only the Freiburg rows (a few kB a day), so they can be kept
    # in the repository's data branch by the daily job.
    latest = _fetch(client, config.LATEST_URL)
    if latest is not None:
        config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        parse_raw(latest, compressed=False).to_parquet(
            config.SNAPSHOT_DIR / f"{today:%Y%m%d}.parquet", index=False
        )
    if config.SNAPSHOT_DIR.exists():
        frames += [pd.read_parquet(p) for p in sorted(config.SNAPSHOT_DIR.glob("*.parquet"))]
    return frames


def update(today: date | None = None) -> pd.DataFrame:
    """Download the data and write ``counts.parquet`` and ``sites.parquet``."""
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        frames = download(client, today)
    sites, counts = split_sites(pd.concat(frames, ignore_index=True))
    counts = drop_outages(counts)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    sites.to_parquet(config.SITES_FILE, index=False)
    counts.to_parquet(config.COUNTS_FILE, index=False)
    log.info("%d stations, %d hourly counts up to %s",
             len(sites), len(counts), counts["timestamp"].max())
    return counts
