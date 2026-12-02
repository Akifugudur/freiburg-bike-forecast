"""HTTP requests that survive the occasional network hiccup.

The daily job downloads from three public services. A single timeout or a
short outage should not cost a day's forecast, so failed requests are retried
a few times with growing pauses.
"""

from __future__ import annotations

import logging
import time

import httpx

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}


def get(client: httpx.Client, url: str, *, attempts: int = 4, pause: float = 5.0,
        **kwargs) -> httpx.Response:
    """``client.get`` with retries on network errors, rate limits and server errors.

    Other responses, including 404, are returned as they are.
    """
    for attempt in range(1, attempts + 1):
        try:
            res = client.get(url, **kwargs)
            if res.status_code not in RETRY_STATUS or attempt == attempts:
                return res
            reason = f"HTTP {res.status_code}"
        except httpx.TransportError as err:
            if attempt == attempts:
                raise
            reason = repr(err)
        wait = pause * 2 ** (attempt - 1)
        log.warning("%s failed (%s), retrying in %.0f s", url, reason, wait)
        time.sleep(wait)
    raise AssertionError("unreachable")
