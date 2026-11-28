"""HTTP API and map page.

The API only reads files written by ``bikecast update`` / ``forecast``, so a
scheduled job can refresh the data while the server keeps running.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from . import config, predict

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Freiburg Bike Forecast", version="0.1.0")


class Store:
    """Parquet files cached in memory and reloaded when they change on disk."""

    def __init__(self) -> None:
        self._cache: dict[str, tuple[float, pd.DataFrame]] = {}

    def _read(self, path: Path) -> pd.DataFrame | None:
        if not path.exists():
            return None
        mtime = path.stat().st_mtime
        hit = self._cache.get(str(path))
        if hit and hit[0] == mtime:
            return hit[1]
        df = pd.read_parquet(path)
        self._cache[str(path)] = (mtime, df)
        return df

    def counts(self) -> pd.DataFrame:
        df = self._read(config.COUNTS_FILE)
        if df is None:
            raise HTTPException(503, "No data yet. Run `bikecast update`.")
        return df

    def sites(self) -> pd.DataFrame:
        df = self._read(config.SITES_FILE)
        if df is None:
            raise HTTPException(503, "No data yet. Run `bikecast update`.")
        return df

    def forecast(self) -> pd.DataFrame | None:
        files = predict.forecast_files()
        return self._read(files[-1]) if files else None


store = Store()


def _iso(ts: pd.Timestamp) -> str:
    return ts.tz_convert(config.TIMEZONE).isoformat()


EFFECT_COLUMNS = [f"effect_{g}" for g in predict.EFFECT_GROUPS]


def explain(fc: pd.DataFrame, hours: int = 24) -> dict | None:
    """Why the next ``hours`` look the way they do, for one station.

    Each effect is how much the total for these hours changes because of that
    group of features: the forecast total divided by the total without the
    group's effect, minus one. Weather is always shown; holidays only when one
    falls in these hours, since otherwise their effect is just "a normal day".
    ``usual`` is the total with all shown effects removed.
    """
    if not set(EFFECT_COLUMNS) <= set(fc.columns) or fc.empty:
        return None
    first = fc[fc["timestamp"] < fc["timestamp"].min() + pd.Timedelta(hours=hours)]
    total = first["forecast"].sum()
    if total <= 0:
        return None
    shown = ["temp", "rain", "wind"]
    if first["is_holiday"].any():
        shown.append("holiday")
    if first["is_school_holiday"].any():
        shown.append("school")
    columns = [f"effect_{g}" for g in shown]
    usual = (first["forecast"] * np.exp(-first[columns].sum(axis=1))).sum()
    return {
        "hours": len(first),
        "forecast": round(float(total)),
        "usual": round(float(usual)),
        "effects": {
            g: round(float(total / (first["forecast"] * np.exp(-first[f"effect_{g}"])).sum()
                           - 1), 4)
            for g in shown
        },
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/sites")
def list_sites() -> list[dict]:
    counts, sites, fc = store.counts(), store.sites(), store.forecast()
    last = counts.groupby("site_id")["timestamp"].max()
    active = set(predict.active_sites(sites, counts))
    next_24h = {}
    if fc is not None:
        first_day = fc[fc["timestamp"] < fc["timestamp"].min() + pd.Timedelta(hours=24)]
        next_24h = first_day.groupby("site_id")["forecast"].sum().round().to_dict()

    return [
        {
            "site_id": int(s.site_id),
            "name": s.name,
            "lat": s.lat,
            "lon": s.lon,
            "active": int(s.site_id) in active,
            "last_count_at": _iso(last[s.site_id]) if s.site_id in last else None,
            "forecast_next_24h": next_24h.get(s.site_id),
        }
        for s in sites.itertuples()
    ]


@app.get("/api/sites/{site_id}")
def site_detail(site_id: int, days: int = Query(7, ge=1, le=60)) -> dict:
    sites = store.sites()
    row = sites[sites["site_id"] == site_id]
    if row.empty:
        raise HTTPException(404, "Unknown station")
    counts = store.counts()
    series = counts[counts["site_id"] == site_id]
    since = series["timestamp"].max() - pd.Timedelta(days=days)
    series = series[series["timestamp"] > since]

    fc = store.forecast()
    forecast = []
    if fc is not None:
        mine = fc[fc["site_id"] == site_id]
        has_range = {"lower", "upper"} <= set(mine.columns)
        has_effects = set(EFFECT_COLUMNS) <= set(mine.columns)
        for r in mine.itertuples():
            point = {"t": _iso(r.timestamp), "forecast": r.forecast}
            if has_range:
                point |= {"lower": r.lower, "upper": r.upper}
            if has_effects:
                point["effects"] = {g: round(float(np.exp(getattr(r, f"effect_{g}")) - 1), 3)
                                    for g in predict.EFFECT_GROUPS}
            forecast.append(point)
    s = row.iloc[0]
    return {
        "site_id": site_id,
        "name": s["name"],
        "lat": s["lat"],
        "lon": s["lon"],
        "history": [
            {"t": _iso(t), "count": int(c)}
            for t, c in zip(series["timestamp"], series["count"], strict=True)
        ],
        "forecast": forecast,
        "explanation": None if fc is None else explain(fc[fc["site_id"] == site_id]),
        "issued_at": None if fc is None else _iso(fc["issued_at"].iloc[0]),
    }


@app.get("/api/metrics")
def metrics() -> dict:
    evaluation = None
    if config.METRICS_FILE.exists():
        evaluation = json.loads(config.METRICS_FILE.read_text(encoding="utf-8"))
    return {"evaluation": evaluation, "live": predict.score(store.counts())}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
