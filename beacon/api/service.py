"""Readout assembly and caching, kept out of the router.

## Why there is a cache at all

This one is a cost decision, not a performance one. Azure SQL serverless
auto-pause has a **one-hour minimum**: any query wakes the database and holds it
awake for at least an hour afterwards. At 0.5 vCore that is roughly 1,800
vCore-seconds per wake, so about 55 wakes exhausts the 100,000 vCore-second
monthly free grant. A readout endpoint that hit the database on every request
would let a handful of curious visitors -- or one uptime monitor polling every
five minutes -- burn a month of free compute in an afternoon.

Caching also happens to be the better engineering answer. A readout changes only
when a load runs, which is daily. Recomputing it per request was always wasted
work; the auto-pause economics just make the waste expensive enough to notice.

The cache is deliberately in-process and unshared. Container Apps scales to zero
and may run more than one replica, so this is a best-effort cost guard rather
than a correctness mechanism -- which is all it needs to be, since a cache miss
costs a query rather than a wrong answer.
"""

import logging
import threading
import time

from beacon.config import settings
from beacon.stats.readout import build_readout
from beacon.warehouse import repository

log = logging.getLogger("beacon.api")

_cache = {}
_lock = threading.Lock()


def cache_clear() -> None:
    with _lock:
        _cache.clear()


def cache_stats() -> dict:
    with _lock:
        return {
            "entries": len(_cache),
            "ttl_seconds": settings.READOUT_CACHE_TTL_SECONDS,
            "keys": sorted(_cache),
        }


def get_readout(db, experiment_id: str, use_cache: bool = True):
    """Build a readout for one experiment, or None if it does not exist."""
    now = time.monotonic()

    if use_cache:
        with _lock:
            entry = _cache.get(experiment_id)
        if entry and now - entry[0] < settings.READOUT_CACHE_TTL_SECONDS:
            return entry[1]

    meta = repository.experiment_meta(db, experiment_id)
    if meta is None:
        return None

    frame = repository.user_frame(db, experiment_id)
    if frame.empty:
        return None

    readout = build_readout(
        frame,
        experiment_id=experiment_id,
        allocation=meta["allocation"],
        ground_truth=None,
    )
    readout.name = meta["name"]
    readout.hypothesis = meta["hypothesis"]

    with _lock:
        _cache[experiment_id] = (now, readout)
    log.info("computed readout for %s (verdict=%s)", experiment_id, readout.verdict)
    return readout


def list_experiments(db) -> list:
    """Summary rows for the index page. Uses cached readouts where available."""
    summaries = []
    for experiment_id in repository.experiment_ids(db):
        meta = repository.experiment_meta(db, experiment_id)
        readout = get_readout(db, experiment_id)
        summaries.append(
            {
                "experiment_id": experiment_id,
                "name": meta["name"],
                "hypothesis": meta["hypothesis"],
                "start_date": meta["start_date"],
                "end_date": meta["end_date"],
                "verdict": readout.verdict if readout else "NO_DATA",
                "n_users": readout.n_users if readout else 0,
            }
        )
    return summaries
