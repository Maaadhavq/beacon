"""The scheduled loader, as an Azure Function timer trigger.

Deliberately thin. Every decision of consequence -- which partition, what
validation, how to stay idempotent, when to fail loudly -- lives in
`beacon.ingest.loader`, which runs under pytest against SQLite and is covered by
the suite. This file only answers "when", and translates a timer into a call.

That split is the whole reason the loader was written with `run()` separate from
`main()` back in Phase 3. Logic that can only be exercised by deploying a
Function is logic that is only ever tested in production.

## Schedule

02:30 UTC daily, which is 08:00 IST -- after midnight UTC has closed the previous
day's partition, and before anyone looks at a readout in the morning. The
function loads *yesterday* rather than today, because today's partition is still
being written to.

`run_on_startup=False` matters on a Consumption plan: with it enabled, every
scale-out event and every deployment fires the timer again, which is a surprising
amount of unnecessary load on an auto-pausing database.

## Idempotency is why this is safe to leave running

Azure guarantees at-least-once, not exactly-once, delivery for timer triggers. A
double fire, a retry after a host restart, or a manual invocation over the same
day all cost one SELECT against `etl_load_audit` and then stop. Nothing about
this file has to be careful, because the loader already is.
"""

import logging
import os
from datetime import date, timedelta

import azure.functions as func

from beacon.ingest.loader import run
from beacon.landing.sinks import build_landing_zone
from beacon.warehouse.database import SessionLocal, init_db

app = func.FunctionApp()

log = logging.getLogger("beacon.function")

# Overridable without a redeploy, via the Function App's application settings.
SCHEDULE = os.getenv("LOADER_SCHEDULE", "0 30 2 * * *")
EXPERIMENT_ID = os.getenv("LOADER_EXPERIMENT_ID", "exp_checkout_v2")


@app.timer_trigger(
    schedule=SCHEDULE,
    arg_name="timer",
    run_on_startup=False,
    use_monitor=True,
)
def load_daily_partition(timer: func.TimerRequest) -> None:
    """Load yesterday's landed partition into the warehouse."""
    if timer.past_due:
        log.warning("timer is past due; the previous invocation may have been missed")

    partition_dt = date.today() - timedelta(days=1)
    log.info("loading partition dt=%s for %s", partition_dt, EXPERIMENT_ID)

    init_db()
    db = SessionLocal()
    try:
        summary = run(
            db,
            build_landing_zone(),
            partition_dt=partition_dt,
            experiment_id=EXPERIMENT_ID,
        )
    finally:
        # Closed explicitly rather than left to the host. An Azure SQL serverless
        # database cannot auto-pause while a connection is open, and a leaked
        # connection is therefore a bill rather than a leak.
        db.close()

    partition = summary["partitions"][0] if summary["partitions"] else {}
    log.info(
        "dt=%s status=%s loaded=%d rejected=%d",
        partition_dt,
        partition.get("status", "unknown"),
        summary["rows_loaded"],
        summary["rows_rejected"],
    )


@app.timer_trigger(
    schedule=os.getenv("WIKIPEDIA_SCHEDULE", "0 0 */6 * * *"),
    arg_name="timer",
    run_on_startup=False,
    use_monitor=True,
)
def ingest_wikipedia(timer: func.TimerRequest) -> None:
    """Pull the live Wikipedia feed every six hours.

    Separate from the experiment loader on purpose: a third-party endpoint being
    slow or down must not stop the warehouse load, and the two have genuinely
    different cadences.
    """
    from beacon.ingest.wikipedia import run as ingest

    init_db()
    db = SessionLocal()
    try:
        summary = ingest(db, build_landing_zone(), limit=500)
        log.info(
            "wikipedia status=%s fetched=%d loaded=%d rejected=%d",
            summary.get("status"),
            summary.get("fetched", 0),
            summary.get("rows_loaded", 0),
            summary.get("rows_rejected", 0),
        )
    except Exception:
        # An external feed failing is an event worth seeing in App Insights, not
        # one worth failing the Function host over.
        log.exception("wikipedia ingestion failed")
    finally:
        db.close()
