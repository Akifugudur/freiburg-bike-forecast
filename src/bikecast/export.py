"""Write the map page and its data as static files.

The result runs on any static host (GitHub Pages in the daily workflow): the
page reads ``api/*.json`` files instead of calling the API.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.encoders import jsonable_encoder

from . import api, config

HISTORY_DAYS = 7


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable_encoder(payload), ensure_ascii=False), encoding="utf-8")


def export(out: Path | None = None) -> Path:
    out = out or config.SITE_DIR
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    sites = api.list_sites()
    _write(out / "api" / "sites.json", sites)
    for site in sites:
        if site["active"]:
            _write(out / "api" / "sites" / f"{site['site_id']}.json",
                   api.site_detail(site["site_id"], days=HISTORY_DAYS))
    _write(out / "api" / "metrics.json", api.metrics())

    page = (api.STATIC / "index.html").read_text(encoding="utf-8")
    marker = '<meta name="bikecast-mode" content="api">'
    if marker not in page:
        raise RuntimeError("index.html is missing the bikecast-mode meta tag")
    page = page.replace(marker, '<meta name="bikecast-mode" content="static">')
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / ".nojekyll").write_text("")
    return out
