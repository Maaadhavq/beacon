"""A real ingestion path: Wikipedia's live recent-changes feed.

    python -m beacon.ingest.wikipedia --limit 500

Everything else in Beacon consumes data it generated itself, which is exactly
what makes it a good test oracle and a poor proof that the pipeline survives
contact with reality. This module exists to close that gap: an auth-free public
endpoint, genuinely event-shaped, that breaks in ways a generator never would.

## Why this source

`action=query&list=recentchanges` needs no key, no account, and no rate-limit
negotiation, and each record is already an event -- an actor, a timestamp, a
type, and a stable id. It maps onto the same land-validate-load-audit path as
the experiment telemetry, so the quality layer is exercised against input nobody
designed to be clean.

## What the feed actually looks like

Measured over one live 500-record pull:

    categorize  251     edit  216     log  20     new  13

The single most common "change" is not an edit at all. `categorize` entries are
automatic category-membership updates emitted when a template changes, and they
outnumber human edits. A schema built by reading the field list and assuming
every record is somebody editing an article would model the majority case
wrongly -- which is the first useful thing a real source teaches you and a
generator never can.

Other real properties of that sample: unicode usernames and titles are routine
(2 of 500 actors were non-ASCII), and `formatversion=2` normalises absent length
fields to `0` rather than omitting them, so a log entry with no size and an edit
that genuinely changed nothing become indistinguishable downstream.

## What the quality rules are actually for

That 500-record pull rejected **nothing**. The failure modes the rules guard
against -- usernames suppressed by revision deletion, the same `rcid` arriving
twice across a pagination boundary, an unparseable timestamp -- are real but
uncommon, and an ordinary afternoon's sample will often contain none of them.

That is worth stating plainly rather than implying this path reliably produces
rejects. Its value is not that the live feed is dirty on any given run; it is
that the pipeline is exercised end to end against input nobody designed to be
clean, so the handling exists *before* the afternoon it is needed. The test
fixture deliberately over-represents each failure so the rules are covered
without depending on the network being unlucky.
"""

import argparse
import json
import logging
from datetime import date, datetime, timezone

import pandas as pd
import requests
from sqlalchemy import insert, select

from beacon.config import settings
from beacon.ingest import quality
from beacon.ingest.loader import (
    DataQualityError,
    _chunked_insert,
    _quarantine,
    _record_audit,
    _utcnow,
    already_loaded,
    existing_keys,
)
from beacon.landing import partitions
from beacon.landing.sinks import LandingZone, build_landing_zone
from beacon.warehouse.models import FctExternalEvent

log = logging.getLogger("beacon.ingest.wikipedia")

SOURCE = "wikipedia"
API_URL = "https://en.wikipedia.org/w/api.php"
# Wikimedia asks that automated clients identify themselves and a contact.
USER_AGENT = "Beacon-Experimentation-Platform/0.1 (https://github.com/Maaadhavq/beacon)"


def fetch_recent_changes(limit: int = 500, timeout: int = 20, session=None) -> list:
    """Pull the most recent changes. Returns raw records, unvalidated."""
    params = {
        "action": "query",
        "list": "recentchanges",
        "rcprop": "title|timestamp|ids|sizes|flags|user|comment",
        "rclimit": min(limit, 500),
        "format": "json",
        "formatversion": "2",
    }
    client = session or requests
    response = client.get(
        API_URL, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT}
    )
    response.raise_for_status()
    payload = response.json()
    return payload.get("query", {}).get("recentchanges", [])


def to_frame(records: list) -> pd.DataFrame:
    """Normalise the API's records onto Beacon's external event shape.

    Deliberately does *not* clean anything. Missing actors, absent sizes and
    duplicate ids are all passed through so the quality rules can catch them --
    a normaliser that quietly filled in defaults would hide exactly the failures
    this path exists to demonstrate.
    """
    if not records:
        return pd.DataFrame(
            columns=["external_id", "actor", "event_type", "event_ts", "title", "size_delta"]
        )

    rows = []
    for record in records:
        old_length, new_length = record.get("oldlen"), record.get("newlen")
        size_delta = (
            new_length - old_length
            if isinstance(old_length, int) and isinstance(new_length, int)
            else None
        )
        rows.append(
            {
                "external_id": record.get("rcid"),
                "actor": record.get("user"),  # absent when the username is suppressed
                "event_type": record.get("type"),
                "event_ts": record.get("timestamp"),
                "title": record.get("title"),
                "size_delta": size_delta,
            }
        )
    return pd.DataFrame(rows)


def land(zone: LandingZone, frame: pd.DataFrame, partition_dt: date = None) -> str:
    partition_dt = partition_dt or datetime.now(timezone.utc).date()
    return zone.write_parquet(frame, partitions.external_key(SOURCE, partition_dt))


def load_external_partition(
    db, zone: LandingZone, partition_dt: date, force: bool = False
) -> dict:
    """Validate and load one landed batch of external events."""
    source_key = partitions.external_key(SOURCE, partition_dt)
    started_at = _utcnow()

    if not zone.exists(source_key):
        return {"status": "missing", "source_key": source_key, "rows_loaded": 0}
    if not force and already_loaded(db, source_key):
        return {"status": "skipped", "source_key": source_key, "rows_loaded": 0}

    frame = zone.read_parquet(source_key)
    result = quality.validate(frame, quality.EXTERNAL_RULES, {"partition_dt": partition_dt})
    _quarantine(db, source_key, result.rejects, "external_id")
    db.commit()

    if result.reject_rate > settings.DQ_EXTERNAL_REJECT_THRESHOLD:
        detail = (
            f"reject rate {result.reject_rate:.2%} exceeds threshold "
            f"{settings.DQ_EXTERNAL_REJECT_THRESHOLD:.2%}: {result.counts_by_rule}"
        )
        _record_audit(
            db, source_key, partition_dt, "failed", started_at,
            {**result.summary(), "rows_loaded": 0}, detail,
        )
        raise DataQualityError(f"{source_key}: {detail}")

    clean = result.clean.copy()
    clean["external_id"] = clean["external_id"].astype(str)
    existing = existing_keys(db, FctExternalEvent.external_id, clean["external_id"])
    fresh = clean[~clean["external_id"].isin(existing)]
    duplicates = len(clean) - len(fresh)

    records = []
    for row in fresh.to_dict("records"):
        timestamp = pd.Timestamp(row["event_ts"]).tz_localize(None).to_pydatetime()
        size_delta = row.get("size_delta")
        records.append(
            {
                "source": SOURCE,
                "external_id": row["external_id"],
                "actor": (str(row["actor"])[:255] if row.get("actor") is not None else None),
                "event_type": row.get("event_type"),
                "event_ts": timestamp,
                "dt": timestamp.date(),
                "title": (str(row["title"])[:500] if row.get("title") is not None else None),
                "size_delta": None if size_delta is None or pd.isna(size_delta) else int(size_delta),
            }
        )
    _chunked_insert(db, FctExternalEvent, records)
    db.commit()

    stats = {**result.summary(), "rows_loaded": len(records), "rows_duplicate": duplicates}
    _record_audit(db, source_key, partition_dt, "success", started_at, stats)

    log.info(
        "%s: %d fetched, %d loaded, %d rejected (%s), %d duplicate",
        source_key, result.rows_read, len(records), result.rows_rejected,
        json.dumps(result.counts_by_rule), duplicates,
    )
    return {"status": "success", "source_key": source_key, **stats}


def run(db, zone: LandingZone, limit: int = 500, force: bool = False, session=None) -> dict:
    """Fetch, land, and load in one pass."""
    partition_dt = datetime.now(timezone.utc).date()
    records = fetch_recent_changes(limit=limit, session=session)
    frame = to_frame(records)
    land(zone, frame, partition_dt)
    result = load_external_partition(db, zone, partition_dt, force=force)
    return {"fetched": len(records), "partition_dt": partition_dt, **result}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Wikipedia recent changes")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out", help="Local lake root, when not using Azure Blob.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    from beacon.landing.sinks import LocalLandingZone
    from beacon.warehouse.database import SessionLocal, init_db

    init_db()
    zone = LocalLandingZone(args.out) if args.out else build_landing_zone()
    db = SessionLocal()
    try:
        summary = run(db, zone, limit=args.limit, force=args.force)
    finally:
        db.close()

    print()
    print(f"  fetched       {summary['fetched']:,} changes from en.wikipedia.org")
    print(f"  status        {summary['status']}"
          + ("   (this partition was already loaded -- pass --force to reload)"
             if summary["status"] == "skipped" else ""))
    print(f"  loaded        {summary.get('rows_loaded', 0):,}")
    print(f"  rejected      {summary.get('rows_rejected', 0):,}  "
          f"{summary.get('by_rule', {})}")
    print(f"  duplicate     {summary.get('rows_duplicate', 0):,}")
    print()


if __name__ == "__main__":
    main()
