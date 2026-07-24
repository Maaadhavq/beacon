"""Loader tests: the star schema, idempotency, and the quality gate.

Runs against in-memory SQLite with a `StaticPool` so every session in a test
shares one database -- the same fixture shape as sensor-data-pipeline's
transform tests. Production is Azure SQL; the load path is written to avoid
anything dialect-specific precisely so this substitution is honest.
"""

from datetime import date, timedelta

import pandas as pd
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from beacon.generate.config import build_config
from beacon.generate.emit import run as emit_run
from beacon.ingest.loader import (
    DataQualityError,
    already_loaded,
    load_events_partition,
    load_users,
    run,
)
from beacon.landing import partitions
from beacon.landing.sinks import LocalLandingZone
from beacon.warehouse.database import Base
from beacon.warehouse.models import (
    DimExperiment,
    DimUser,
    DqReject,
    EtlLoadAudit,
    FctAssignment,
    FctEvent,
)
from beacon.warehouse.repository import (
    daily_counts,
    dq_summary,
    experiment_meta,
    load_audit,
    user_frame,
    warehouse_counts,
)


@pytest.fixture()
def db():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


@pytest.fixture()
def landed(tmp_path):
    """A small generated experiment, landed and ready to load."""
    cfg = build_config("tiny", n_users=4_000, n_days=3, seed=21)
    zone = LocalLandingZone(tmp_path)
    summary = emit_run(cfg, zone)
    return cfg, zone, summary


def count(db, model) -> int:
    return db.execute(select(func.count()).select_from(model)).scalar_one()


# --- Dimensions --------------------------------------------------------------


def test_users_load_populates_all_three_dimension_tables(db, landed):
    cfg, zone, _ = landed
    result = load_users(db, zone, cfg.experiment_id)

    assert result["status"] == "success"
    assert count(db, DimExperiment) == 1
    assert count(db, DimUser) == cfg.n_users
    assert count(db, FctAssignment) == cfg.n_users


def test_experiment_metadata_comes_from_the_ground_truth_sidecar(db, landed):
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)

    meta = experiment_meta(db, cfg.experiment_id)
    assert meta["name"] == cfg.experiment_name
    assert meta["hypothesis"] == cfg.hypothesis
    assert meta["start_date"] == cfg.start_date
    assert meta["end_date"] == cfg.start_date + timedelta(days=cfg.n_days)
    assert meta["allocation"] == {"control": 0.5, "treatment": 0.5}


def test_reloading_users_is_a_no_op(db, landed):
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    second = load_users(db, zone, cfg.experiment_id)

    assert second["status"] == "skipped"
    assert count(db, DimUser) == cfg.n_users
    assert count(db, FctAssignment) == cfg.n_users


def test_forcing_a_reload_still_does_not_duplicate(db, landed):
    """The ledger is bypassed, so this exercises the natural-key defence alone."""
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    forced = load_users(db, zone, cfg.experiment_id, force=True)

    assert forced["status"] == "success"
    assert forced["users"] == 0  # nothing new to insert
    assert forced["assignments"] == 0
    assert count(db, DimUser) == cfg.n_users


def test_experiment_upsert_updates_rather_than_duplicates(db, landed):
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    load_users(db, zone, cfg.experiment_id, force=True)
    assert count(db, DimExperiment) == 1


# --- Facts -------------------------------------------------------------------


def test_a_partition_loads_its_events(db, landed):
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    partition_dt = cfg.dates[0]

    result = load_events_partition(db, zone, partition_dt, cfg.experiment_id)

    landed_rows = len(zone.read_parquet(partitions.events_key(partition_dt, cfg.experiment_id)))
    assert result["status"] == "success"
    assert result["rows_loaded"] == landed_rows
    assert result["rows_rejected"] == 0  # generated data is clean by construction
    assert count(db, FctEvent) == landed_rows


def test_events_carry_resolved_surrogate_keys(db, landed):
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    load_events_partition(db, zone, cfg.dates[0], cfg.experiment_id)

    orphans = db.execute(
        select(func.count())
        .select_from(FctEvent)
        .outerjoin(DimUser, DimUser.user_key == FctEvent.user_key)
        .where(DimUser.user_key.is_(None))
    ).scalar_one()
    assert orphans == 0


def test_loading_every_partition_matches_the_landed_total(db, landed):
    cfg, zone, summary = landed
    result = run(db, zone, experiment_id=cfg.experiment_id, load_all=True)

    assert result["rows_loaded"] == summary["events"]
    assert count(db, FctEvent) == summary["events"]


def test_a_missing_partition_is_reported_not_raised(db, landed):
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    result = load_events_partition(db, zone, date(2001, 1, 1), cfg.experiment_id)
    assert result["status"] == "missing"
    assert result["rows_loaded"] == 0


def test_events_before_users_is_a_clear_error(db, landed):
    cfg, zone, _ = landed
    with pytest.raises(ValueError, match="load users first"):
        load_events_partition(db, zone, cfg.dates[0], cfg.experiment_id)


# --- Idempotency -------------------------------------------------------------


def test_rerunning_the_whole_load_changes_nothing(db, landed):
    """The property that makes a failed night's load safe to simply retry."""
    cfg, zone, _ = landed
    first = run(db, zone, experiment_id=cfg.experiment_id, load_all=True)
    events_after_first = count(db, FctEvent)

    second = run(db, zone, experiment_id=cfg.experiment_id, load_all=True)

    assert count(db, FctEvent) == events_after_first
    assert second["rows_loaded"] == 0
    assert all(p["status"] == "skipped" for p in second["partitions"])
    assert first["rows_loaded"] > 0


def test_forcing_a_partition_reload_deduplicates_on_the_natural_key(db, landed):
    """Bypasses the ledger, so only the event_id filter can prevent duplication."""
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    partition_dt = cfg.dates[0]
    first = load_events_partition(db, zone, partition_dt, cfg.experiment_id)
    forced = load_events_partition(db, zone, partition_dt, cfg.experiment_id, force=True)

    assert forced["status"] == "success"
    assert forced["rows_loaded"] == 0
    assert forced["rows_duplicate"] == first["rows_loaded"]
    assert count(db, FctEvent) == first["rows_loaded"]


def test_an_event_that_moved_to_a_different_day_is_still_deduplicated(db, landed):
    """Regression: the dedupe lookup must not be scoped by partition date.

    Re-generating an experiment over a shifted window, or an upstream timestamp
    correction, produces the same event_id under a *different* dt. A check
    scoped to the partition cannot see it, so the duplicate reaches the unique
    constraint and the load dies mid-insert -- which is exactly what happened
    the first time this pipeline met a lake containing two generator runs.
    """
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    original_dt = cfg.dates[0]
    load_events_partition(db, zone, original_dt, cfg.experiment_id)
    loaded = count(db, FctEvent)

    # Re-land that partition's rows under tomorrow's date, ids unchanged.
    frame = zone.read_parquet(partitions.events_key(original_dt, cfg.experiment_id))
    shifted_dt = original_dt + timedelta(days=90)
    frame["event_ts"] = pd.to_datetime(frame["event_ts"]) + pd.Timedelta(days=90)
    zone.write_parquet(frame, partitions.events_key(shifted_dt, cfg.experiment_id))

    result = load_events_partition(db, zone, shifted_dt, cfg.experiment_id)

    assert result["status"] == "success"
    assert result["rows_loaded"] == 0
    assert result["rows_duplicate"] == loaded
    assert count(db, FctEvent) == loaded


def test_existing_keys_chunks_below_the_parameter_ceiling(db, landed):
    """Lookups must stay under SQL Server's 2100-parameter statement limit."""
    from beacon.ingest.loader import existing_keys

    cfg, zone, _ = landed
    run(db, zone, experiment_id=cfg.experiment_id, load_all=True)

    stored = [e for (e,) in db.execute(select(FctEvent.event_id)).all()]
    assert len(stored) > 1_000  # enough rows that a single IN clause would fail

    found = existing_keys(db, FctEvent.event_id, stored + ["not-a-real-event"], chunk=100)
    assert found == set(stored)


def test_the_audit_ledger_records_every_attempt(db, landed):
    cfg, zone, _ = landed
    run(db, zone, experiment_id=cfg.experiment_id, load_all=True)
    run(db, zone, experiment_id=cfg.experiment_id, load_all=True)

    rows = load_audit(db, limit=50)
    assert any(r["status"] == "success" for r in rows)
    assert all(r["finished_at"] is not None for r in rows)
    # Only successes are recorded; skips short-circuit before the ledger write.
    successes = [r for r in rows if r["status"] == "success"]
    assert len(successes) == len(cfg.dates) + 1 + 1  # partitions + spillover + users


def test_already_loaded_reflects_the_ledger(db, landed):
    cfg, zone, _ = landed
    key = partitions.events_key(cfg.dates[0], cfg.experiment_id)
    assert not already_loaded(db, key)
    run(db, zone, experiment_id=cfg.experiment_id, load_all=True)
    assert already_loaded(db, key)


# --- Data quality ------------------------------------------------------------


def _corrupt(zone, partition_dt, experiment_id, mutate):
    """Rewrite a landed partition through `mutate`, to exercise the quality gate."""
    key = partitions.events_key(partition_dt, experiment_id)
    frame = zone.read_parquet(key)
    zone.write_parquet(mutate(frame), key)
    return key


def test_bad_rows_are_quarantined_with_the_rule_that_caught_them(db, landed):
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    partition_dt = cfg.dates[0]

    def mutate(frame):
        frame.loc[frame.index[:3], "event_type"] = "teleport"
        return frame

    _corrupt(zone, partition_dt, cfg.experiment_id, mutate)
    result = load_events_partition(db, zone, partition_dt, cfg.experiment_id)

    assert result["rows_rejected"] == 3
    assert result["by_rule"] == {"unknown_event_type": 3}
    rejects = db.execute(select(DqReject)).scalars().all()
    assert len(rejects) == 3
    assert {r.rule for r in rejects} == {"unknown_event_type"}
    assert all(r.payload for r in rejects)  # the original row is preserved


def test_a_rejected_row_is_not_loaded(db, landed):
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    partition_dt = cfg.dates[0]
    original = len(zone.read_parquet(partitions.events_key(partition_dt, cfg.experiment_id)))

    _corrupt(zone, partition_dt, cfg.experiment_id, lambda f: f.assign(
        variant=["martian"] * 2 + list(f["variant"][2:])
    ))
    result = load_events_partition(db, zone, partition_dt, cfg.experiment_id)

    assert result["rows_loaded"] == original - 2
    assert count(db, FctEvent) == original - 2


def test_each_reject_carries_exactly_one_reason(db, landed):
    """A row missing its user id trivially fails several rules; first match wins."""
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    partition_dt = cfg.dates[0]

    def mutate(frame):
        frame.loc[frame.index[:4], "user_id"] = None
        frame.loc[frame.index[:4], "event_type"] = None
        return frame

    _corrupt(zone, partition_dt, cfg.experiment_id, mutate)
    result = load_events_partition(db, zone, partition_dt, cfg.experiment_id)

    assert result["rows_rejected"] == 4
    assert result["by_rule"] == {"missing_required_field": 4}


def test_a_wholesale_break_fails_the_load_loudly(db, landed):
    """Past the threshold the pipeline stops rather than publishing partial data."""
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    partition_dt = cfg.dates[0]

    _corrupt(zone, partition_dt, cfg.experiment_id, lambda f: f.assign(event_type="teleport"))

    with pytest.raises(DataQualityError, match="exceeds threshold"):
        load_events_partition(db, zone, partition_dt, cfg.experiment_id)

    assert count(db, FctEvent) == 0
    failure = db.execute(
        select(EtlLoadAudit).where(EtlLoadAudit.status == "failed")
    ).scalar_one()
    assert "reject rate" in failure.detail
    # A failed load leaves no success in the ledger, so a retry will run again.
    assert not already_loaded(db, partitions.events_key(partition_dt, cfg.experiment_id))


def test_events_in_the_wrong_partition_are_caught(db, landed):
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    partition_dt = cfg.dates[0]

    def mutate(frame):
        frame.loc[frame.index[:2], "event_ts"] = pd.Timestamp("2019-01-01 12:00:00")
        return frame

    _corrupt(zone, partition_dt, cfg.experiment_id, mutate)
    result = load_events_partition(db, zone, partition_dt, cfg.experiment_id)
    assert result["by_rule"] == {"partition_mismatch": 2}


def test_events_referencing_unknown_users_are_caught(db, landed):
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    partition_dt = cfg.dates[0]

    def mutate(frame):
        frame.loc[frame.index[:2], "user_id"] = "u9999999"
        return frame

    _corrupt(zone, partition_dt, cfg.experiment_id, mutate)
    result = load_events_partition(db, zone, partition_dt, cfg.experiment_id)
    assert result["by_rule"] == {"unknown_user": 2}


def test_dq_summary_aggregates_by_rule(db, landed):
    cfg, zone, _ = landed
    load_users(db, zone, cfg.experiment_id)
    _corrupt(zone, cfg.dates[0], cfg.experiment_id, lambda f: f.assign(
        event_type=["teleport"] * 3 + list(f["event_type"][3:])
    ))
    load_events_partition(db, zone, cfg.dates[0], cfg.experiment_id)

    summary = dq_summary(db)
    assert summary["total"] == 3
    assert summary["by_rule"]["unknown_event_type"] == 3


# --- Repository --------------------------------------------------------------


def test_user_frame_matches_the_readout_contract(db, landed):
    cfg, zone, _ = landed
    run(db, zone, experiment_id=cfg.experiment_id, load_all=True)

    frame = user_frame(db, cfg.experiment_id)
    assert len(frame) == cfg.n_users
    assert {"user_id", "variant", "clicked", "signed_up", "purchased",
            "revenue", "pre_period_revenue"} <= set(frame.columns)
    assert frame["clicked"].dtype == bool
    assert set(frame["variant"].unique()) <= {"control", "treatment"}


def test_users_who_did_nothing_still_appear(db, landed):
    """A LEFT JOIN, not an inner one -- otherwise the denominator silently
    switches from intent-to-treat to per-protocol and every rate inflates."""
    cfg, zone, _ = landed
    run(db, zone, experiment_id=cfg.experiment_id, load_all=True)

    frame = user_frame(db, cfg.experiment_id)
    assert len(frame) == cfg.n_users
    assert (~frame["clicked"]).any()
    assert (frame.loc[~frame["purchased"], "revenue"] == 0).all()


def test_the_warehouse_reproduces_the_generators_funnel(db, landed):
    cfg, zone, summary = landed
    run(db, zone, experiment_id=cfg.experiment_id, load_all=True)
    frame = user_frame(db, cfg.experiment_id)
    truth = summary["ground_truth"]

    for arm in ("control", "treatment"):
        arm_rows = frame[frame["variant"] == arm]
        assert arm_rows["purchased"].mean() == pytest.approx(
            truth["realised_rates"][arm]["purchase"], abs=1e-9
        )
        assert arm_rows["clicked"].mean() == pytest.approx(
            truth["realised_rates"][arm]["click"], abs=1e-9
        )


def test_revenue_survives_the_round_trip(db, landed):
    cfg, zone, summary = landed
    run(db, zone, experiment_id=cfg.experiment_id, load_all=True)
    frame = user_frame(db, cfg.experiment_id)

    for arm in ("control", "treatment"):
        arm_rows = frame[frame["variant"] == arm]
        assert arm_rows["revenue"].mean() == pytest.approx(
            summary["ground_truth"]["realised_revenue_per_user"][arm], rel=1e-6
        )


def test_daily_counts_cover_the_experiment_window(db, landed):
    cfg, zone, _ = landed
    run(db, zone, experiment_id=cfg.experiment_id, load_all=True)

    daily = daily_counts(db, cfg.experiment_id)
    assert not daily.empty
    assert set(daily["variant"].unique()) == {"control", "treatment"}
    assert daily["dt"].nunique() >= cfg.n_days


def test_warehouse_counts_reports_every_table(db, landed):
    cfg, zone, _ = landed
    run(db, zone, experiment_id=cfg.experiment_id, load_all=True)

    counts = warehouse_counts(db)
    assert counts["dim_experiment"] == 1
    assert counts["dim_user"] == cfg.n_users
    assert counts["fct_events"] > 0
    assert counts["fct_external_events"] == 0


def test_an_unknown_experiment_yields_an_empty_frame(db):
    assert user_frame(db, "does_not_exist").empty
    assert experiment_meta(db, "does_not_exist") is None


