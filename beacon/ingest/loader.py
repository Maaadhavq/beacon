"""Landing zone -> star schema. The testable core of the pipeline.

    python -m beacon.ingest.loader                        # yesterday's partition
    python -m beacon.ingest.loader --dt 2026-07-22        # one specific day
    python -m beacon.ingest.loader --all                  # every partition present
    python -m beacon.ingest.loader --dt 2026-07-22 --force

`run()` is deliberately separated from `main()`. The Azure Function in Phase 5 is
a fifteen-line timer trigger that calls `run()` and nothing else, so everything
of consequence is covered by pytest against SQLite rather than being reachable
only through a deployed Function.

## Idempotency, in two independent layers

1. **The audit ledger.** `etl_load_audit` records every attempt. A partition that
   already succeeded is skipped, so a Function timer that double-fires, a cron
   retry, or a manual backfill over the same day costs one SELECT.
2. **The natural key.** Any `event_id` already in `fct_events` is filtered out
   before insert. This catches the case the ledger cannot: a partition that was
   rewritten upstream with some rows the same and some new.

Either alone would mostly work. Both together mean re-running is boring, which
is the property that lets you retry a failed night's load without thinking.

## One Azure SQL constraint that shapes the code

SQL Server caps a statement at 2100 parameters. Filtering with
`WHERE event_id IN (...)` over a 6,000-row partition therefore fails on Azure
while passing on SQLite -- so the existing-key lookup is scoped by partition date
instead, and inserts are chunked. This is exactly the class of bug that only
appears on the first deploy.
"""

import argparse
import json
import logging
from datetime import date, datetime, timedelta, timezone

import pandas as pd
from sqlalchemy import insert, select

from beacon.config import settings
from beacon.generate.config import ExperimentConfig
from beacon.ingest import quality
from beacon.landing import partitions
from beacon.landing.sinks import LandingZone, build_landing_zone
from beacon.warehouse.models import (
    DimExperiment,
    DimUser,
    DqReject,
    EtlLoadAudit,
    FctAssignment,
    FctEvent,
)

log = logging.getLogger("beacon.ingest")

# Well under SQL Server's 2100-parameter ceiling at ~10 columns per row.
INSERT_CHUNK = 500


class DataQualityError(RuntimeError):
    """Raised when a batch exceeds the tolerable reject rate."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# --- Audit ledger ------------------------------------------------------------


def already_loaded(db, source_key: str) -> bool:
    stmt = select(EtlLoadAudit.audit_id).where(
        EtlLoadAudit.source_key == source_key, EtlLoadAudit.status == "success"
    )
    return db.execute(stmt).first() is not None


def _record_audit(db, source_key, partition_dt, status, started_at, stats, detail=None):
    db.add(
        EtlLoadAudit(
            source_key=source_key,
            partition_dt=partition_dt,
            status=status,
            rows_read=stats.get("rows_read", 0),
            rows_loaded=stats.get("rows_loaded", 0),
            rows_rejected=stats.get("rows_rejected", 0),
            rows_duplicate=stats.get("rows_duplicate", 0),
            reject_rate=stats.get("reject_rate", 0.0),
            detail=detail,
            started_at=started_at,
            finished_at=_utcnow(),
        )
    )
    db.commit()


def _quarantine(db, source_key: str, rejects: pd.DataFrame, id_column: str) -> None:
    if rejects.empty:
        return
    payload_columns = [c for c in rejects.columns if c not in ("rule", "detail")]
    records = [
        {
            "source_key": source_key,
            "record_id": str(row.get(id_column, ""))[:200],
            "rule": row["rule"],
            "detail": row["detail"],
            "payload": json.dumps(
                {k: row[k] for k in payload_columns}, default=str
            )[:4000],
        }
        for row in rejects.to_dict("records")
    ]
    _chunked_insert(db, DqReject, records)


def _chunked_insert(db, model, records: list) -> None:
    for start in range(0, len(records), INSERT_CHUNK):
        db.execute(insert(model), records[start : start + INSERT_CHUNK])


def existing_keys(db, column, values, chunk: int = INSERT_CHUNK) -> set:
    """Which of `values` are already present, asked in parameter-safe chunks.

    The obvious implementations are both wrong here. One `WHERE id IN (...)` over
    a 6,000-row partition blows SQL Server's 2100-parameter ceiling -- and passes
    on SQLite, so it survives the whole test suite and fails on first deploy.
    Selecting every existing id instead avoids that but scales with the warehouse
    rather than with the batch, which stops being viable long before the data
    does.

    Chunking the lookup keeps memory bounded by the batch and every statement
    inside the parameter limit. Scoping it by partition date would be cheaper
    still, but wrong: a re-generated experiment or an upstream timestamp
    correction can move an event to a different day, and the duplicate would then
    slip past a partition-scoped check straight into the unique constraint.

    At a scale where even this is too chatty, the move is a staging table plus a
    single anti-join -- one set operation in the database instead of N round
    trips. That is a different night's work, and it is not needed yet.
    """
    values = list(values)
    found = set()
    for start in range(0, len(values), chunk):
        batch = values[start : start + chunk]
        found.update(
            value for (value,) in db.execute(select(column).where(column.in_(batch))).all()
        )
    return found


# --- Dimensions --------------------------------------------------------------


def load_users(db, zone: LandingZone, experiment_id: str, force: bool = False) -> dict:
    """Load dim_experiment, dim_user and fct_assignment from the users snapshot.

    Runs before any event partition, because events reference users and the
    `unknown_user` quality rule needs the dimension populated to mean anything.
    """
    source_key = partitions.users_key(experiment_id)
    started_at = _utcnow()

    if not force and already_loaded(db, source_key):
        log.info("users for %s already loaded -- skipping", experiment_id)
        return {"status": "skipped", "source_key": source_key, "users": 0, "assignments": 0}

    users = zone.read_parquet(source_key)
    ground_truth = _read_ground_truth(zone, experiment_id)
    experiment_key = _upsert_experiment(db, experiment_id, ground_truth)

    existing_users = {
        user_id for (user_id,) in db.execute(select(DimUser.user_id)).all()
    }
    new_users = users[~users["user_id"].isin(existing_users)]
    _chunked_insert(
        db,
        DimUser,
        [
            {
                "user_id": row["user_id"],
                "first_seen_at": pd.Timestamp(row["assigned_at"]).to_pydatetime(),
                "pre_period_revenue": float(row["pre_period_revenue"]),
                "pre_period_purchases": int(row["pre_period_purchases"]),
            }
            for row in new_users.to_dict("records")
        ],
    )
    db.commit()

    user_keys = dict(db.execute(select(DimUser.user_id, DimUser.user_key)).all())
    assigned = {
        user_key
        for (user_key,) in db.execute(
            select(FctAssignment.user_key).where(
                FctAssignment.experiment_key == experiment_key
            )
        ).all()
    }
    assignments = [
        {
            "user_key": user_keys[row["user_id"]],
            "experiment_key": experiment_key,
            "variant": row["variant"],
            "assigned_at": pd.Timestamp(row["assigned_at"]).to_pydatetime(),
        }
        for row in users.to_dict("records")
        if user_keys[row["user_id"]] not in assigned
    ]
    _chunked_insert(db, FctAssignment, assignments)
    db.commit()

    stats = {"rows_read": len(users), "rows_loaded": len(new_users)}
    _record_audit(db, source_key, None, "success", started_at, stats)

    log.info(
        "users %s: %d read, %d new users, %d new assignments",
        experiment_id, len(users), len(new_users), len(assignments),
    )
    return {
        "status": "success",
        "source_key": source_key,
        "users": len(new_users),
        "assignments": len(assignments),
        "experiment_key": experiment_key,
    }


def _read_ground_truth(zone: LandingZone, experiment_id: str):
    key = partitions.ground_truth_key(experiment_id)
    return zone.read_json(key) if zone.exists(key) else None


def _upsert_experiment(db, experiment_id: str, ground_truth) -> int:
    """Portable upsert -- works identically on SQLite and Azure SQL.

    No dialect-specific MERGE or ON CONFLICT, because the test suite runs on one
    backend and production runs on the other, and a load path that differs
    between them is a load path only half of which is tested.
    """
    existing = db.execute(
        select(DimExperiment).where(DimExperiment.experiment_id == experiment_id)
    ).scalar_one_or_none()

    defaults = ExperimentConfig()
    config = (ground_truth or {}).get("config", {})
    start = config.get("start_date")
    start_date = date.fromisoformat(start) if isinstance(start, str) else None
    end_date = (
        start_date + timedelta(days=config.get("n_days", defaults.n_days))
        if start_date
        else None
    )
    fields = {
        "name": (ground_truth or {}).get("experiment_name", experiment_id),
        "hypothesis": (ground_truth or {}).get("hypothesis"),
        "start_date": start_date,
        "end_date": end_date,
        "allocation": json.dumps({"control": 0.5, "treatment": 0.5}),
    }

    if existing:
        for key, value in fields.items():
            setattr(existing, key, value)
        db.commit()
        return existing.experiment_key

    experiment = DimExperiment(experiment_id=experiment_id, **fields)
    db.add(experiment)
    db.commit()
    return experiment.experiment_key


# --- Facts -------------------------------------------------------------------


def load_events_partition(
    db, zone: LandingZone, partition_dt: date, experiment_id: str, force: bool = False
) -> dict:
    """Validate and load one day of events."""
    source_key = partitions.events_key(partition_dt, experiment_id)
    started_at = _utcnow()

    if not zone.exists(source_key):
        return {"status": "missing", "source_key": source_key, "rows_loaded": 0}
    if not force and already_loaded(db, source_key):
        log.info("%s already loaded -- skipping", source_key)
        return {"status": "skipped", "source_key": source_key, "rows_loaded": 0}

    frame = zone.read_parquet(source_key)
    user_keys = dict(db.execute(select(DimUser.user_id, DimUser.user_key)).all())
    experiment_key = db.execute(
        select(DimExperiment.experiment_key).where(
            DimExperiment.experiment_id == experiment_id
        )
    ).scalar_one_or_none()
    if experiment_key is None:
        raise ValueError(
            f"experiment {experiment_id!r} is not in dim_experiment -- load users first"
        )

    result = quality.validate(
        frame,
        quality.EVENT_RULES,
        {"partition_dt": partition_dt, "known_users": set(user_keys)},
    )
    _quarantine(db, source_key, result.rejects, "event_id")
    db.commit()

    if result.reject_rate > settings.DQ_REJECT_THRESHOLD:
        detail = (
            f"reject rate {result.reject_rate:.2%} exceeds threshold "
            f"{settings.DQ_REJECT_THRESHOLD:.2%}: {result.counts_by_rule}"
        )
        _record_audit(
            db, source_key, partition_dt, "failed", started_at,
            {**result.summary(), "rows_loaded": 0}, detail,
        )
        raise DataQualityError(f"{source_key}: {detail}")

    existing_ids = existing_keys(db, FctEvent.event_id, result.clean["event_id"])
    clean = result.clean
    fresh = clean[~clean["event_id"].isin(existing_ids)]
    duplicates = len(clean) - len(fresh)

    records = []
    for row in fresh.to_dict("records"):
        timestamp = pd.Timestamp(row["event_ts"]).to_pydatetime()
        revenue = row.get("revenue")
        records.append(
            {
                "event_id": row["event_id"],
                "user_key": user_keys[row["user_id"]],
                "experiment_key": experiment_key,
                # Taken from the file, but the file's variant was already checked
                # against dim_user's assignment by the invalid_variant rule.
                "variant": row["variant"],
                "event_type": row["event_type"],
                "event_ts": timestamp,
                "dt": timestamp.date(),
                "revenue": None if revenue is None or pd.isna(revenue) else float(revenue),
            }
        )
    _chunked_insert(db, FctEvent, records)
    db.commit()

    stats = {**result.summary(), "rows_loaded": len(records), "rows_duplicate": duplicates}
    _record_audit(db, source_key, partition_dt, "success", started_at, stats)

    log.info(
        "%s: %d read, %d loaded, %d rejected, %d duplicate",
        source_key, result.rows_read, len(records), result.rows_rejected, duplicates,
    )
    return {"status": "success", "source_key": source_key, **stats}


def run(
    db,
    zone: LandingZone,
    partition_dt: date = None,
    experiment_id: str = None,
    force: bool = False,
    load_all: bool = False,
) -> dict:
    """Load the user dimension, then one or every event partition."""
    experiment_id = experiment_id or ExperimentConfig().experiment_id

    users = load_users(db, zone, experiment_id, force=force)

    if load_all:
        dates = sorted(
            partitions.parse_dt(key)
            for key in zone.list_keys(partitions.events_prefix(experiment_id))
        )
    else:
        dates = [partition_dt or (date.today() - timedelta(days=1))]

    results = [
        load_events_partition(db, zone, dt, experiment_id, force=force) for dt in dates
    ]
    return {
        "experiment_id": experiment_id,
        "users": users,
        "partitions": results,
        "rows_loaded": sum(r.get("rows_loaded", 0) for r in results),
        "rows_rejected": sum(r.get("rows_rejected", 0) for r in results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Load landed Parquet into the star schema")
    parser.add_argument("--dt", help="Partition date (YYYY-MM-DD). Default: yesterday.")
    parser.add_argument("--all", action="store_true", help="Load every partition present.")
    parser.add_argument("--experiment-id")
    parser.add_argument("--force", action="store_true", help="Reload even if already loaded.")
    parser.add_argument("--out", help="Local lake root, when not using Azure Blob.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    from beacon.landing.sinks import LocalLandingZone
    from beacon.warehouse.database import SessionLocal, init_db

    init_db()
    zone = LocalLandingZone(args.out) if args.out else build_landing_zone()
    partition_dt = date.fromisoformat(args.dt) if args.dt else None

    db = SessionLocal()
    try:
        summary = run(
            db, zone,
            partition_dt=partition_dt,
            experiment_id=args.experiment_id,
            force=args.force,
            load_all=args.all,
        )
    finally:
        db.close()

    print()
    print(f"  experiment    {summary['experiment_id']}")
    print(f"  users         {summary['users']['users']:,} new, "
          f"{summary['users']['assignments']:,} assignments")
    print(f"  events        {summary['rows_loaded']:,} loaded, "
          f"{summary['rows_rejected']:,} rejected")
    for result in summary["partitions"]:
        if result["status"] != "missing":
            print(f"    {result['status']:<8} {result['source_key']}"
                  f"  ({result.get('rows_loaded', 0):,} rows)")
    print()


if __name__ == "__main__":
    main()
