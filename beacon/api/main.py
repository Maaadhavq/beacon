"""The Beacon API.

    uvicorn beacon.api.main:app --reload --port 8002

Serves the readout as JSON for machines and as HTML for people, plus the
operational endpoints that make the pipeline answerable: what loaded, what was
rejected, and why.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from sqlalchemy import text
from sqlalchemy.orm import Session

from beacon.api import service
from beacon.api.routers import experiments
from beacon.config import settings
from beacon.warehouse import repository
from beacon.warehouse.database import get_db, init_db

log = logging.getLogger("beacon.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # Idempotent; makes a fresh container against an empty database work rather
    # than 500 on the first request.
    init_db()

    if settings.APPLICATIONINSIGHTS_CONNECTION_STRING:
        try:
            from azure.monitor.opentelemetry import configure_azure_monitor

            configure_azure_monitor(
                connection_string=settings.APPLICATIONINSIGHTS_CONNECTION_STRING
            )
            log.info("Application Insights enabled")
        except ImportError:
            # Telemetry is not worth failing a deploy over.
            log.warning("azure-monitor-opentelemetry not installed; skipping App Insights")

    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=settings.APP_DESCRIPTION,
    lifespan=lifespan,
)


@app.get("/health", tags=["ops"])
def health(db: Session = Depends(get_db)):
    """Liveness plus a real database round trip.

    Deliberately does *not* touch the readout path. On Azure SQL serverless any
    query wakes an auto-paused database and holds it awake for an hour, so a
    health check polled every minute would keep it permanently awake and burn the
    free vCore grant. `SELECT 1` is the cheapest thing that still proves the
    connection works -- and even this should not be polled aggressively. See
    docs/COSTS.md.
    """
    try:
        db.execute(text("SELECT 1"))
        database = "up"
    except Exception as error:  # noqa: BLE001
        log.error("health check failed: %s", error)
        database = "down"

    return {
        "status": "ok" if database == "up" else "degraded",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT,
        "database": database,
    }


@app.get("/ops/quality", tags=["ops"])
def quality(limit: int = 25, db: Session = Depends(get_db)):
    """What loaded, what was quarantined, and how big the warehouse is."""
    return {
        "warehouse": repository.warehouse_counts(db),
        "data_quality": repository.dq_summary(db),
        "recent_loads": repository.load_audit(db, limit=limit),
        "readout_cache": service.cache_stats(),
    }


app.include_router(experiments.router)
