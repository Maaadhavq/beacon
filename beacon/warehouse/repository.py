"""Queries that turn the star schema back into analysis-ready frames.

The important one is `user_frame`, which produces exactly the shape
`beacon.stats.readout.build_readout` consumes -- one row per assigned user, with
their funnel flags, revenue, and pre-period covariate. It is the seam between
the warehouse and the statistics layer, and it is deliberately the *only* seam:
nothing in `beacon.stats` knows that a database exists.

Aggregation happens in SQL rather than in pandas. At demo scale either would do,
but pulling a row per event to pivot in Python would not survive a real
experiment, and the CASE-WHEN form used here is plain enough to run identically
on SQLite and Azure SQL.
"""

import json

import pandas as pd
from sqlalchemy import case, func, select

from beacon.warehouse.models import (
    DimExperiment,
    DimUser,
    DqReject,
    EtlLoadAudit,
    FctAssignment,
    FctEvent,
    FctExternalEvent,
)


def experiment_ids(db) -> list:
    return [row[0] for row in db.execute(select(DimExperiment.experiment_id)).all()]


def experiment_meta(db, experiment_id: str) -> dict:
    experiment = db.execute(
        select(DimExperiment).where(DimExperiment.experiment_id == experiment_id)
    ).scalar_one_or_none()
    if experiment is None:
        return None

    allocation = {"control": 0.5, "treatment": 0.5}
    if experiment.allocation:
        try:
            allocation = json.loads(experiment.allocation)
        except (TypeError, ValueError):
            pass

    return {
        "experiment_id": experiment.experiment_id,
        "experiment_key": experiment.experiment_key,
        "name": experiment.name,
        "hypothesis": experiment.hypothesis,
        "start_date": experiment.start_date,
        "end_date": experiment.end_date,
        "allocation": allocation,
    }


def _flag(event_type: str):
    """MAX(CASE WHEN type = x THEN 1 ELSE 0) -- 'did this user ever do x'."""
    return func.max(case((FctEvent.event_type == event_type, 1), else_=0))


def user_frame(db, experiment_id: str) -> pd.DataFrame:
    """One row per assigned user, in the shape the readout expects.

    A LEFT JOIN onto events, so users who did nothing after assignment still
    appear with zeros. That matters: dropping them would silently switch the
    denominator from intent-to-treat to per-protocol and bias every rate upward.
    """
    stmt = (
        select(
            DimUser.user_id,
            FctAssignment.variant,
            DimUser.pre_period_revenue,
            DimUser.pre_period_purchases,
            _flag("click").label("clicked"),
            _flag("signup").label("signed_up"),
            _flag("purchase").label("purchased"),
            func.coalesce(
                func.sum(case((FctEvent.event_type == "purchase", FctEvent.revenue), else_=0.0)),
                0.0,
            ).label("revenue"),
        )
        .select_from(FctAssignment)
        .join(DimUser, DimUser.user_key == FctAssignment.user_key)
        .join(DimExperiment, DimExperiment.experiment_key == FctAssignment.experiment_key)
        .outerjoin(
            FctEvent,
            (FctEvent.user_key == FctAssignment.user_key)
            & (FctEvent.experiment_key == FctAssignment.experiment_key),
        )
        .where(DimExperiment.experiment_id == experiment_id)
        .group_by(
            DimUser.user_id,
            FctAssignment.variant,
            DimUser.pre_period_revenue,
            DimUser.pre_period_purchases,
        )
    )

    frame = pd.DataFrame(db.execute(stmt).mappings().all())
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "user_id", "variant", "pre_period_revenue", "pre_period_purchases",
                "clicked", "signed_up", "purchased", "revenue",
            ]
        )

    for column in ("clicked", "signed_up", "purchased"):
        frame[column] = frame[column].astype(bool)
    frame["revenue"] = frame["revenue"].astype(float).fillna(0.0)
    frame["pre_period_revenue"] = frame["pre_period_revenue"].astype(float).fillna(0.0)
    return frame


def daily_counts(db, experiment_id: str) -> pd.DataFrame:
    """Purchases and assigned users per day per arm, for the sequential view."""
    stmt = (
        select(
            FctEvent.dt,
            FctEvent.variant,
            func.count().label("events"),
            func.sum(case((FctEvent.event_type == "purchase", 1), else_=0)).label("purchases"),
        )
        .select_from(FctEvent)
        .join(DimExperiment, DimExperiment.experiment_key == FctEvent.experiment_key)
        .where(DimExperiment.experiment_id == experiment_id)
        .group_by(FctEvent.dt, FctEvent.variant)
        .order_by(FctEvent.dt)
    )
    return pd.DataFrame(db.execute(stmt).mappings().all())


def load_audit(db, limit: int = 25) -> list:
    stmt = (
        select(EtlLoadAudit)
        .order_by(EtlLoadAudit.finished_at.desc(), EtlLoadAudit.audit_id.desc())
        .limit(limit)
    )
    return [
        {
            "source_key": row.source_key,
            "partition_dt": row.partition_dt,
            "status": row.status,
            "rows_read": row.rows_read,
            "rows_loaded": row.rows_loaded,
            "rows_rejected": row.rows_rejected,
            "rows_duplicate": row.rows_duplicate,
            "reject_rate": row.reject_rate,
            "detail": row.detail,
            "finished_at": row.finished_at,
        }
        for row in db.execute(stmt).scalars().all()
    ]


def dq_summary(db) -> dict:
    stmt = select(DqReject.rule, func.count().label("n")).group_by(DqReject.rule)
    by_rule = {rule: count for rule, count in db.execute(stmt).all()}
    return {"total": sum(by_rule.values()), "by_rule": by_rule}


def warehouse_counts(db) -> dict:
    """Row counts per table -- the cheapest possible health check."""
    return {
        model.__tablename__: db.execute(
            select(func.count()).select_from(model)
        ).scalar_one()
        for model in (
            DimExperiment, DimUser, FctAssignment, FctEvent, FctExternalEvent,
            EtlLoadAudit, DqReject,
        )
    }
