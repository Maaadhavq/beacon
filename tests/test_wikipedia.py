"""The real ingestion path, tested against the shapes the API actually returns.

Every awkward case in the fixture below -- a suppressed username, a log entry
with `pageid: 0` and no length fields, a duplicated rcid across a pagination
boundary -- is something `list=recentchanges` really emits, and each exercises a
different quality rule.

The fixture is not, however, a representative sample: it concentrates those
cases deliberately, at a far higher rate than any real pull. A live 500-record
fetch typically rejects nothing at all. Depending on the network to be unlucky
would leave the rules untested most of the time, so the mess is manufactured
here and the live endpoint is checked separately for shape.

CI never touches the network. One test does, marked `network`, for when you want
to confirm the endpoint still behaves: `pytest -m network`.
"""

from datetime import datetime, timezone

import pandas as pd
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from beacon.ingest import quality, wikipedia
from beacon.landing import partitions
from beacon.landing.sinks import LocalLandingZone
from beacon.warehouse.database import Base
from beacon.warehouse.models import DqReject, EtlLoadAudit, FctExternalEvent
from beacon.warehouse.repository import dq_summary

TODAY = datetime.now(timezone.utc).date()
STAMP = f"{TODAY:%Y-%m-%d}T12:00:00Z"


# Real record shapes, deliberately enriched for failure cases. See the module
# docstring: this is not what the proportions look like in a live pull.
RAW_CHANGES = [
    # An ordinary edit.
    {"type": "edit", "title": "Bengaluru", "pageid": 1234, "rcid": 900001,
     "user": "Wikipedian42", "oldlen": 51200, "newlen": 51380,
     "timestamp": STAMP, "comment": "expanded history section"},
    # An anonymous edit -- the "user" is an IP address, not an account.
    {"type": "edit", "title": "Filter coffee", "pageid": 5678, "rcid": 900002,
     "user": "203.0.113.44", "oldlen": 8100, "newlen": 8042,
     "timestamp": STAMP, "comment": ""},
    # A new page: no oldlen, so no size delta can be computed.
    {"type": "new", "title": "Draft:Some new topic", "pageid": 9012, "rcid": 900003,
     "user": "AnotherEditor", "newlen": 2400, "timestamp": STAMP,
     "comment": "created page"},
    # A log entry: pageid 0, no lengths, and it is not a page edit at all.
    {"type": "log", "title": "User:NewAccount", "pageid": 0, "rcid": 900004,
     "user": "NewAccount", "timestamp": STAMP, "comment": ""},
    # A revision-deleted edit: the username is suppressed entirely.
    {"type": "edit", "title": "Contentious article", "pageid": 3456, "rcid": 900005,
     "oldlen": 12000, "newlen": 11500, "timestamp": STAMP, "userhidden": True},
    # The same change again, as happens across a pagination boundary.
    {"type": "edit", "title": "Bengaluru", "pageid": 1234, "rcid": 900001,
     "user": "Wikipedian42", "oldlen": 51200, "newlen": 51380,
     "timestamp": STAMP, "comment": "expanded history section"},
    # Unicode in the comment, which must survive the round trip.
    {"type": "edit", "title": "Rangoli", "pageid": 7788, "rcid": 900006,
     "user": "ಕನ್ನಡಿಗ", "oldlen": 3000, "newlen": 3300,
     "timestamp": STAMP, "comment": "ಸೇರಿಸಲಾಗಿದೆ — added detail"},
]


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class FakeSession:
    """Stands in for `requests`, recording what it was asked for."""

    def __init__(self, changes=RAW_CHANGES):
        self.changes = changes
        self.calls = []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append({"url": url, "params": params, "headers": headers})
        return FakeResponse({"query": {"recentchanges": self.changes}})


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
def zone(tmp_path):
    return LocalLandingZone(tmp_path)


# --- Fetching ----------------------------------------------------------------


def test_the_request_is_auth_free_and_identifies_itself():
    """No key, no account -- and a User-Agent, which Wikimedia asks clients for."""
    session = FakeSession()
    wikipedia.fetch_recent_changes(limit=50, session=session)

    call = session.calls[0]
    assert call["url"] == wikipedia.API_URL
    assert "Beacon" in call["headers"]["User-Agent"]
    assert call["params"]["action"] == "query"
    assert call["params"]["list"] == "recentchanges"
    assert not any("token" in k or "key" in k for k in call["params"])


def test_the_page_size_is_capped_at_the_api_limit():
    session = FakeSession()
    wikipedia.fetch_recent_changes(limit=5_000, session=session)
    assert session.calls[0]["params"]["rclimit"] == 500


# --- Normalising -------------------------------------------------------------


def test_normalising_preserves_the_mess_rather_than_hiding_it():
    """A normaliser that filled in defaults would conceal the very failures
    this ingestion path exists to demonstrate."""
    frame = wikipedia.to_frame(RAW_CHANGES)

    assert len(frame) == len(RAW_CHANGES)
    # The suppressed username survives as a missing actor, not as "unknown".
    assert frame.loc[frame["external_id"] == 900005, "actor"].isna().all()
    # The duplicate is still present for the quality layer to catch.
    assert (frame["external_id"] == 900001).sum() == 2


def test_size_delta_is_computed_only_when_both_lengths_exist():
    # drop_duplicates first: rcid 900001 appears twice in the fixture on purpose,
    # so indexing by it would return two rows rather than a value.
    frame = wikipedia.to_frame(RAW_CHANGES).drop_duplicates("external_id").set_index(
        "external_id"
    )
    assert frame.loc[900001, "size_delta"] == 180
    assert frame.loc[900002, "size_delta"] == -58
    assert pd.isna(frame.loc[900003, "size_delta"])  # new page: no oldlen
    assert pd.isna(frame.loc[900004, "size_delta"])  # log entry: no lengths


def test_unicode_survives_normalising():
    frame = wikipedia.to_frame(RAW_CHANGES).set_index("external_id")
    assert frame.loc[900006, "actor"] == "ಕನ್ನಡಿಗ"


def test_an_empty_feed_yields_an_empty_frame_with_the_right_columns():
    frame = wikipedia.to_frame([])
    assert frame.empty
    assert "external_id" in frame.columns and "event_ts" in frame.columns


# --- Quality -----------------------------------------------------------------


def test_the_quality_rules_catch_what_the_feed_actually_breaks():
    frame = wikipedia.to_frame(RAW_CHANGES)
    result = quality.validate(frame, quality.EXTERNAL_RULES, {"partition_dt": TODAY})

    assert result.counts_by_rule == {"missing_actor": 1, "duplicate_external_id": 1}
    assert len(result.clean) == len(RAW_CHANGES) - 2
    assert result.reject_rate == pytest.approx(2 / 7)


def test_an_unparseable_timestamp_is_rejected():
    frame = wikipedia.to_frame(
        [{"rcid": 1, "user": "a", "type": "edit", "timestamp": "not-a-date", "title": "t"}]
    )
    result = quality.validate(frame, quality.EXTERNAL_RULES)
    assert result.counts_by_rule == {"unparseable_timestamp": 1}


# --- Landing and loading -----------------------------------------------------


def test_the_feed_lands_under_its_own_prefix(db, zone):
    wikipedia.run(db, zone, limit=50, session=FakeSession())

    keys = zone.list_keys(partitions.external_prefix("wikipedia"))
    assert len(keys) == 1
    assert keys[0] == partitions.external_key("wikipedia", TODAY)
    # ...and does not pollute the experiment partitions.
    assert zone.list_keys(partitions.events_prefix()) == []


def test_loading_stores_the_clean_rows_and_quarantines_the_rest(db, zone):
    result = wikipedia.run(db, zone, limit=50, session=FakeSession())

    assert result["status"] == "success"
    assert result["fetched"] == 7
    assert result["rows_loaded"] == 5
    assert result["rows_rejected"] == 2

    stored = db.execute(select(FctExternalEvent)).scalars().all()
    assert len(stored) == 5
    assert all(row.source == "wikipedia" for row in stored)
    assert all(row.dt == TODAY for row in stored)

    rejects = db.execute(select(DqReject)).scalars().all()
    assert {r.rule for r in rejects} == {"missing_actor", "duplicate_external_id"}


def test_the_ip_address_editor_is_kept_not_rejected(db, zone):
    """An IP is a valid actor. Rejecting it would discard real traffic."""
    wikipedia.run(db, zone, limit=50, session=FakeSession())
    actors = {row.actor for row in db.execute(select(FctExternalEvent)).scalars()}
    assert "203.0.113.44" in actors


def test_reingesting_the_same_batch_loads_nothing_new(db, zone):
    """Same idempotency guarantees as the experiment path, same machinery."""
    wikipedia.run(db, zone, limit=50, session=FakeSession())
    before = db.execute(select(func.count()).select_from(FctExternalEvent)).scalar_one()

    second = wikipedia.run(db, zone, limit=50, session=FakeSession())
    after = db.execute(select(func.count()).select_from(FctExternalEvent)).scalar_one()

    assert second["status"] == "skipped"
    assert after == before


def test_forcing_a_reload_deduplicates_on_the_natural_key(db, zone):
    wikipedia.run(db, zone, limit=50, session=FakeSession())
    forced = wikipedia.run(db, zone, limit=50, force=True, session=FakeSession())

    assert forced["rows_loaded"] == 0
    assert forced["rows_duplicate"] == 5
    count = db.execute(select(func.count()).select_from(FctExternalEvent)).scalar_one()
    assert count == 5


def test_the_load_is_recorded_in_the_same_audit_ledger(db, zone):
    wikipedia.run(db, zone, limit=50, session=FakeSession())
    audit = db.execute(select(EtlLoadAudit)).scalars().all()
    assert len(audit) == 1
    assert audit[0].status == "success"
    assert "external/wikipedia" in audit[0].source_key
    assert audit[0].rows_rejected == 2


def test_rejects_from_both_paths_share_one_summary(db, zone):
    """The external feed's failures show up in the same dashboard as the rest."""
    wikipedia.run(db, zone, limit=50, session=FakeSession())
    summary = dq_summary(db)
    assert summary["total"] == 2
    assert set(summary["by_rule"]) == {"missing_actor", "duplicate_external_id"}


def test_a_wholesale_break_fails_this_path_too(db, zone):
    broken = [{"rcid": i, "type": "edit", "timestamp": STAMP, "title": "t"} for i in range(20)]
    with pytest.raises(wikipedia.DataQualityError, match="exceeds threshold"):
        wikipedia.run(db, zone, limit=50, session=FakeSession(broken))

    count = db.execute(select(func.count()).select_from(FctExternalEvent)).scalar_one()
    assert count == 0


# --- Against the live endpoint ----------------------------------------------


@pytest.mark.network
def test_the_live_endpoint_still_returns_what_we_expect():
    """Opt-in. Confirms the real API has not changed shape underneath us."""
    records = wikipedia.fetch_recent_changes(limit=20)
    assert records, "endpoint returned no changes"

    frame = wikipedia.to_frame(records)
    assert frame["external_id"].notna().all()
    assert frame["event_ts"].notna().all()
    result = quality.validate(frame, quality.EXTERNAL_RULES)
    print(
        f"\n  live: {len(records)} changes, {len(result.clean)} clean, "
        f"{result.rows_rejected} rejected {result.counts_by_rule}"
    )
