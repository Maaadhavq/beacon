"""Landing-zone round trips and the emit path.

`AzureLandingZone` is not exercised here -- it needs a real Blob account, and a
mock of the Azure SDK would only assert that the mock was called. What these
tests do guarantee is that both implementations are held to the same interface
and the same key layout, so the local zone is a faithful stand-in.
"""

from datetime import date

import pandas as pd
import pytest

from beacon.generate.config import build_config
from beacon.generate.emit import run
from beacon.landing import partitions
from beacon.landing.sinks import LandingZone, LocalLandingZone


@pytest.fixture()
def zone(tmp_path):
    return LocalLandingZone(tmp_path)


# --- Key layout --------------------------------------------------------------


EXP = "exp_checkout_v2"


def test_partition_keys_round_trip():
    key = partitions.events_key(date(2026, 7, 22), EXP)
    assert key == f"events/experiment_id={EXP}/dt=2026-07-22/events.parquet"
    assert partitions.parse_dt(key) == date(2026, 7, 22)


def test_experiments_do_not_share_partitions():
    """Experiment before date in the key. A shared `events/dt=.../` path would
    have concurrent experiments silently overwriting each other."""
    a = partitions.events_key(date(2026, 7, 22), "exp_a")
    b = partitions.events_key(date(2026, 7, 22), "exp_b")
    assert a != b
    assert partitions.events_prefix("exp_a") not in b


def test_a_key_without_a_partition_is_an_error():
    with pytest.raises(ValueError, match="no dt="):
        partitions.parse_dt("users/experiment_id=exp/users.parquet")


def test_both_zones_implement_the_same_interface():
    """Cheap insurance against the two implementations drifting apart."""
    from beacon.landing.sinks import AzureLandingZone

    required = {n for n in vars(LandingZone) if not n.startswith("_")}
    for impl in (LocalLandingZone, AzureLandingZone):
        assert required <= set(dir(impl))
        assert not getattr(impl, "__abstractmethods__", None)


# --- Round trips -------------------------------------------------------------


def test_parquet_round_trip(zone):
    df = pd.DataFrame({"user_id": ["u1", "u2"], "revenue": [10.5, None]})
    key = partitions.events_key(date(2026, 7, 22), EXP)
    dest = zone.write_parquet(df, key)
    assert "dt=2026-07-22" in dest
    pd.testing.assert_frame_equal(zone.read_parquet(key), df)


def test_json_round_trip(zone):
    payload = {"experiment_id": "exp", "configured_absolute_lift": {"purchase": 0.002}}
    zone.write_json(payload, partitions.ground_truth_key("exp"))
    assert zone.read_json(partitions.ground_truth_key("exp")) == payload


def test_exists_and_list_keys(zone):
    first = partitions.events_key(date(2026, 7, 22), EXP)
    second = partitions.events_key(date(2026, 7, 23), EXP)

    assert zone.exists(first) is False
    assert zone.list_keys() == []

    zone.write_parquet(pd.DataFrame({"a": [1]}), first)
    zone.write_parquet(pd.DataFrame({"a": [1]}), second)
    zone.write_json({"x": 1}, partitions.ground_truth_key("exp"))

    assert zone.exists(first) is True
    assert zone.list_keys(partitions.events_prefix(EXP)) == [first, second]
    assert len(zone.list_keys()) == 3


def test_listing_by_experiment_excludes_other_experiments(zone):
    zone.write_parquet(pd.DataFrame({"a": [1]}), partitions.events_key(date(2026, 7, 22), "exp_a"))
    zone.write_parquet(pd.DataFrame({"a": [1]}), partitions.events_key(date(2026, 7, 22), "exp_b"))

    assert len(zone.list_keys(partitions.events_prefix("exp_a"))) == 1
    assert len(zone.list_keys(partitions.events_prefix())) == 2


def test_local_zone_mirrors_the_blob_container_path(tmp_path):
    """The container name is a real path segment locally, so keys match prod."""
    zone = LocalLandingZone(tmp_path, container="raw")
    zone.write_parquet(pd.DataFrame({"a": [1]}), partitions.events_key(date(2026, 7, 22), EXP))
    assert (
        tmp_path / "raw" / "events" / f"experiment_id={EXP}" / "dt=2026-07-22" / "events.parquet"
    ).exists()


# --- The emit path -----------------------------------------------------------


def test_emit_lands_one_partition_per_day(zone):
    cfg = build_config("tiny", n_users=3_000, n_days=3, seed=11)
    summary = run(cfg, zone)

    keys = zone.list_keys(partitions.events_prefix())
    part_dates = {partitions.parse_dt(k) for k in keys}

    # Every assignment day is landed. There may be one extra spillover partition
    # on the following day: a purchase begun just before midnight on the last
    # day completes just after it, and events are partitioned by their own
    # timestamp -- which is the behaviour that makes late-arriving data land in
    # the right place instead of the day it was assigned.
    from datetime import timedelta

    assert set(cfg.dates) <= part_dates <= set(cfg.dates) | {cfg.dates[-1] + timedelta(days=1)}

    landed = sum(len(zone.read_parquet(k)) for k in keys)
    assert landed == summary["events"]


def test_emit_lands_users_and_ground_truth(zone):
    cfg = build_config("tiny", n_users=3_000, seed=11)
    summary = run(cfg, zone)

    users = zone.read_parquet(partitions.users_key(cfg.experiment_id))
    assert len(users) == cfg.n_users == summary["users"]
    assert set(users.columns) == {
        "user_id",
        "experiment_id",
        "variant",
        "assigned_at",
        "pre_period_revenue",
        "pre_period_purchases",
    }

    truth = zone.read_json(partitions.ground_truth_key(cfg.experiment_id))
    assert truth["configured_absolute_lift"]["purchase"] == pytest.approx(0.002)
    assert truth["n_users"] == cfg.n_users


def test_landed_events_carry_no_redundant_partition_column(zone):
    """`dt` lives in the key. Storing it twice invites the two to disagree."""
    cfg = build_config("tiny", n_users=1_000, n_days=2, seed=11)
    run(cfg, zone)
    for key in zone.list_keys(partitions.events_prefix()):
        assert "dt" not in zone.read_parquet(key).columns


def test_every_event_lands_in_the_partition_its_timestamp_implies(zone):
    """The integrity check the loader will later rely on, verified at the source."""
    cfg = build_config("tiny", n_users=5_000, n_days=4, seed=11)
    run(cfg, zone)
    for key in zone.list_keys(partitions.events_prefix()):
        expected = partitions.parse_dt(key)
        actual = zone.read_parquet(key)["event_ts"].dt.date
        assert (actual == expected).all(), f"{key} contains events from another day"


def test_emit_is_idempotent(zone):
    """Re-landing the same run overwrites its partitions rather than doubling them."""
    cfg = build_config("tiny", n_users=2_000, n_days=2, seed=11)
    first = run(cfg, zone)
    second = run(cfg, zone)

    assert first["partitions"] == second["partitions"]
    landed = sum(len(zone.read_parquet(k)) for k in zone.list_keys(partitions.events_prefix()))
    assert landed == first["events"]

