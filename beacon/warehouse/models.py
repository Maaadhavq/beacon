"""The star schema, plus the two tables that make the pipeline auditable.

    dim_user  <--+                    +-->  dim_experiment
                 |                    |
              fct_assignment          |
                 |                    |
                 +---  fct_events  ---+

## Modelling notes

**Grain.** One row in `fct_events` is one user doing one thing once. That is the
finest grain the source produces, and aggregating before storage would foreclose
questions nobody has asked yet.

**`variant` is denormalised onto `fct_events`.** Strictly it belongs only on
`fct_assignment` -- it is a property of the user's enrolment, not of the event.
It is copied onto the fact because every single analytical query splits by arm,
and on a 0.5-vCore serverless database making that a join is a real cost for no
modelling benefit. The loader derives it from the assignment rather than
trusting the file, so the two cannot disagree.

**Surrogate keys.** Facts reference integer surrogates rather than the natural
`user_id`/`experiment_id` strings. Narrower indexes, and a natural key that
changes upstream does not require rewriting the fact table.

**Column lengths are explicit.** SQL Server cannot put a unique index on an
unbounded VARCHAR, so every key column is a sized `String`. This is exactly the
kind of thing that works on SQLite and fails on the first deploy.

## The two operational tables

`etl_load_audit` is what makes loads idempotent: one row per partition per
attempt, so a re-run can see the partition already succeeded and decline to do
it again. `dq_rejects` is where rows that fail validation go, with the rule that
caught them -- quarantined rather than dropped, because a silently discarded row
is indistinguishable from one that never arrived.
"""

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)

from beacon.warehouse.database import Base


def _utcnow() -> datetime:
    # Naive UTC throughout -- see beacon/generate/funnel.py for why.
    return datetime.now(timezone.utc).replace(tzinfo=None)


class DimExperiment(Base):
    __tablename__ = "dim_experiment"

    experiment_key = Column(Integer, primary_key=True, autoincrement=True)
    experiment_id = Column(String(120), nullable=False, unique=True)
    name = Column(String(255))
    hypothesis = Column(Text)
    start_date = Column(Date)
    end_date = Column(Date)
    allocation = Column(String(255))  # JSON, e.g. {"control": 0.5, "treatment": 0.5}
    loaded_at = Column(DateTime, default=_utcnow, nullable=False)


class DimUser(Base):
    __tablename__ = "dim_user"

    user_key = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(120), nullable=False, unique=True)
    first_seen_at = Column(DateTime)
    # Pre-experiment covariates. Measured before assignment, which is what makes
    # them legitimate CUPED inputs rather than post-treatment contamination.
    pre_period_revenue = Column(Float, default=0.0)
    pre_period_purchases = Column(Integer, default=0)
    loaded_at = Column(DateTime, default=_utcnow, nullable=False)


class FctAssignment(Base):
    """Which arm a user was enrolled into, for which experiment.

    A bridge rather than a column on `dim_user`, because a user can be enrolled
    in several experiments at once -- the single-experiment case Beacon
    generates is the degenerate one, not the general one.
    """

    __tablename__ = "fct_assignment"

    assignment_key = Column(Integer, primary_key=True, autoincrement=True)
    user_key = Column(Integer, ForeignKey("dim_user.user_key"), nullable=False)
    experiment_key = Column(
        Integer, ForeignKey("dim_experiment.experiment_key"), nullable=False
    )
    variant = Column(String(40), nullable=False)
    assigned_at = Column(DateTime)
    loaded_at = Column(DateTime, default=_utcnow, nullable=False)

    __table_args__ = (
        # One enrolment per user per experiment. This is the constraint that
        # makes re-running the users load idempotent.
        UniqueConstraint("user_key", "experiment_key", name="uq_assignment"),
        Index("ix_assignment_experiment", "experiment_key", "variant"),
    )


class FctEvent(Base):
    __tablename__ = "fct_events"

    event_key = Column(Integer, primary_key=True, autoincrement=True)
    # The natural key from the source, and the backbone of idempotency: a
    # re-delivered partition cannot double-count because these already exist.
    event_id = Column(String(200), nullable=False, unique=True)
    user_key = Column(Integer, ForeignKey("dim_user.user_key"), nullable=False)
    experiment_key = Column(
        Integer, ForeignKey("dim_experiment.experiment_key"), nullable=False
    )
    variant = Column(String(40), nullable=False)
    event_type = Column(String(40), nullable=False)
    event_ts = Column(DateTime, nullable=False)
    dt = Column(Date, nullable=False)
    revenue = Column(Float)
    loaded_at = Column(DateTime, default=_utcnow, nullable=False)

    __table_args__ = (
        # The join the readout actually makes: every analytical query fans
        # fct_assignment out to this table on (user_key, experiment_key).
        # Without this index SQLite scans all 87k events once per assigned user
        # -- 60,000 x 87,677 row comparisons, which turns a sub-second query into
        # one that does not finish inside two minutes. On a 0.5-vCore serverless
        # Azure SQL database it would be worse, and it would burn the free
        # vCore-second grant doing it.
        Index("ix_events_user_experiment", "user_key", "experiment_key"),
        Index("ix_events_experiment_type", "experiment_key", "event_type"),
        Index("ix_events_dt", "dt"),
    )


class FctExternalEvent(Base):
    """Events from the real-world HTTP source, kept apart from experiment data.

    Wikipedia edits are genuine event telemetry and exercise the same landing,
    validation, and audit machinery -- but they are not an experiment, and
    modelling them as one to reuse `fct_events` would be a lie told for
    convenience. A separate table costs one CREATE and keeps the semantics
    honest.
    """

    __tablename__ = "fct_external_events"

    external_key = Column(Integer, primary_key=True, autoincrement=True)
    source = Column(String(60), nullable=False)
    external_id = Column(String(120), nullable=False)
    actor = Column(String(255))
    event_type = Column(String(60))
    event_ts = Column(DateTime, nullable=False)
    dt = Column(Date, nullable=False)
    title = Column(String(500))
    size_delta = Column(Integer)
    loaded_at = Column(DateTime, default=_utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("source", "external_id", name="uq_external_event"),
        Index("ix_external_dt", "source", "dt"),
    )


class EtlLoadAudit(Base):
    """One row per load attempt per partition.

    This is the idempotency ledger. Before loading a partition the loader asks
    whether it already succeeded; a cron retry, a Function timer firing twice, or
    a manual backfill over the same day therefore costs a SELECT rather than a
    duplicated day of data.
    """

    __tablename__ = "etl_load_audit"

    audit_id = Column(Integer, primary_key=True, autoincrement=True)
    source_key = Column(String(500), nullable=False)
    partition_dt = Column(Date)
    status = Column(String(40), nullable=False)  # success | failed | skipped
    rows_read = Column(Integer, default=0)
    rows_loaded = Column(Integer, default=0)
    rows_rejected = Column(Integer, default=0)
    rows_duplicate = Column(Integer, default=0)
    reject_rate = Column(Float, default=0.0)
    detail = Column(Text)
    started_at = Column(DateTime, nullable=False)
    finished_at = Column(DateTime, default=_utcnow, nullable=False)

    __table_args__ = (Index("ix_audit_source_status", "source_key", "status"),)


class DqReject(Base):
    """A row that failed validation, kept with the rule that caught it.

    Quarantined rather than dropped. A discarded row is indistinguishable from
    one that never arrived, which makes "we are missing Tuesday" unanswerable.
    """

    __tablename__ = "dq_rejects"

    reject_id = Column(Integer, primary_key=True, autoincrement=True)
    source_key = Column(String(500), nullable=False)
    record_id = Column(String(200))
    rule = Column(String(80), nullable=False)
    detail = Column(Text)
    payload = Column(Text)
    rejected_at = Column(DateTime, default=_utcnow, nullable=False)

    __table_args__ = (Index("ix_rejects_rule", "rule"),)


# Convenience for tests and the API layer.
ALL_TABLES = (
    DimExperiment,
    DimUser,
    FctAssignment,
    FctEvent,
    FctExternalEvent,
    EtlLoadAudit,
    DqReject,
)
