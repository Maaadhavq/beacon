"""Data-quality rules, and what happens to the rows that fail them.

## The design

A rule is a predicate that marks rows as *bad*, evaluated over a whole frame at
once. Rules are ordered and the first match wins, so every quarantined row
carries exactly one reason rather than a set -- "why was this rejected?" should
have a single answer, and a row that is missing its user id will trivially fail
four other checks too.

Rejected rows are written to `dq_rejects` with the rule that caught them and the
original payload, never dropped. A silently discarded row is indistinguishable
from one that was never sent, which makes "are we missing Tuesday?"
unanswerable at exactly the moment somebody needs to know.

## The threshold, and why it exists

A handful of malformed rows is a dirty batch: quarantine them and carry on. Two
percent of them is a broken producer, and continuing would quietly publish a
readout computed on partial data. Above `DQ_REJECT_THRESHOLD` the load fails
loudly instead, on the principle that a pipeline which degrades silently is
worse than one that stops.
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from beacon.generate.config import FUNNEL_STEPS

VALID_VARIANTS = frozenset({"control", "treatment"})
VALID_EVENT_TYPES = frozenset(FUNNEL_STEPS)


@dataclass
class Rule:
    """`check` returns a boolean Series that is True where the row is BAD."""

    name: str
    description: str
    check: Callable


@dataclass
class ValidationResult:
    clean: pd.DataFrame
    rejects: pd.DataFrame
    rows_read: int
    counts_by_rule: dict = field(default_factory=dict)

    @property
    def rows_rejected(self) -> int:
        return len(self.rejects)

    @property
    def reject_rate(self) -> float:
        return self.rows_rejected / self.rows_read if self.rows_read else 0.0

    def summary(self) -> dict:
        return {
            "rows_read": self.rows_read,
            "rows_clean": len(self.clean),
            "rows_rejected": self.rows_rejected,
            "reject_rate": self.reject_rate,
            "by_rule": dict(self.counts_by_rule),
        }


# --- Shared predicates -------------------------------------------------------


def _missing(frame: pd.DataFrame, columns) -> pd.Series:
    absent = pd.Series(False, index=frame.index)
    for column in columns:
        if column not in frame.columns:
            return pd.Series(True, index=frame.index)
        absent |= frame[column].isna()
        if frame[column].dtype == object:
            absent |= frame[column].astype(str).str.strip().eq("")
    return absent


def _partition_mismatch(frame: pd.DataFrame, context: dict) -> pd.Series:
    """Every event must belong to the partition it was found in.

    Catches a writer that scattered events across the wrong dates -- a bug that
    is otherwise invisible until the daily totals quietly stop reconciling.
    """
    expected = context.get("partition_dt")
    if expected is None or "event_ts" not in frame.columns:
        return pd.Series(False, index=frame.index)
    timestamps = pd.to_datetime(frame["event_ts"], errors="coerce")
    return timestamps.dt.date.ne(expected) & timestamps.notna()


def _duplicates(column: str):
    def check(frame: pd.DataFrame, context: dict) -> pd.Series:
        if column not in frame.columns:
            return pd.Series(False, index=frame.index)
        # keep="first": the first arrival is kept, later copies are quarantined.
        return frame[column].duplicated(keep="first")

    return check


# --- Experiment event rules --------------------------------------------------

EVENT_RULES = [
    Rule(
        "missing_required_field",
        "event_id, user_id, event_type or event_ts is null or blank",
        lambda f, c: _missing(f, ["event_id", "user_id", "event_type", "event_ts"]),
    ),
    Rule(
        "unknown_event_type",
        f"event_type outside {sorted(VALID_EVENT_TYPES)}",
        lambda f, c: ~f["event_type"].isin(VALID_EVENT_TYPES),
    ),
    Rule(
        "invalid_variant",
        f"variant outside {sorted(VALID_VARIANTS)}",
        lambda f, c: ~f["variant"].isin(VALID_VARIANTS),
    ),
    Rule(
        "partition_mismatch",
        "event_ts falls on a different date than the partition it was found in",
        _partition_mismatch,
    ),
    Rule(
        "duplicate_event_id",
        "event_id repeated within the same file",
        _duplicates("event_id"),
    ),
    Rule(
        "negative_revenue",
        "revenue below zero",
        lambda f, c: f["revenue"].fillna(0) < 0,
    ),
    Rule(
        "revenue_without_purchase",
        "revenue recorded on an event that is not a purchase",
        lambda f, c: f["revenue"].notna() & f["event_type"].ne("purchase"),
    ),
    Rule(
        "unknown_user",
        "user_id absent from dim_user -- the event references nobody",
        lambda f, c: (
            ~f["user_id"].isin(c["known_users"])
            if c.get("known_users") is not None
            else pd.Series(False, index=f.index)
        ),
    ),
]


# --- External (Wikipedia) rules ---------------------------------------------
#
# A real feed breaks in ways a generator never would, so these rules are shaped
# by what the source actually does: suppressed usernames on revision-deleted
# edits, log entries carrying pageid 0, and absent length fields on entries that
# are not page edits at all.

EXTERNAL_RULES = [
    Rule(
        "missing_required_field",
        "external_id or event_ts is null",
        lambda f, c: _missing(f, ["external_id", "event_ts"]),
    ),
    Rule(
        "missing_actor",
        "no actor -- the edit was made anonymously or the username is suppressed",
        lambda f, c: _missing(f, ["actor"]),
    ),
    Rule(
        "unparseable_timestamp",
        "event_ts could not be parsed as a timestamp",
        lambda f, c: pd.to_datetime(f["event_ts"], errors="coerce", utc=True).isna(),
    ),
    Rule(
        "duplicate_external_id",
        "external_id repeated within the same batch",
        _duplicates("external_id"),
    ),
]


# --- The engine --------------------------------------------------------------


def validate(frame: pd.DataFrame, rules=None, context: dict = None) -> ValidationResult:
    """Split a frame into rows that pass every rule and rows that fail one.

    Rules are applied in order and the first match wins, so `rejects` carries one
    `rule` per row. Returns both halves plus per-rule counts for the audit trail.
    """
    rules = EVENT_RULES if rules is None else rules
    context = context or {}
    rows_read = len(frame)

    if rows_read == 0:
        empty = frame.assign(rule=pd.Series(dtype=str), detail=pd.Series(dtype=str))
        return ValidationResult(clean=frame, rejects=empty, rows_read=0)

    # `unassigned` tracks rows not yet claimed by an earlier rule, which is what
    # makes first-match-wins work without re-scanning.
    unassigned = pd.Series(True, index=frame.index)
    rule_of = pd.Series(np.nan, index=frame.index, dtype=object)
    detail_of = pd.Series(np.nan, index=frame.index, dtype=object)
    counts = {}

    for rule in rules:
        try:
            bad = rule.check(frame, context).fillna(True)
        except KeyError:
            # A rule whose column is absent entirely: treat every row as failing
            # it, which is the safe reading of a missing column.
            bad = pd.Series(True, index=frame.index)

        hits = bad & unassigned
        count = int(hits.sum())
        if count:
            rule_of[hits] = rule.name
            detail_of[hits] = rule.description
            unassigned &= ~hits
            counts[rule.name] = count

    clean = frame[unassigned].copy()
    rejects = frame[~unassigned].copy()
    rejects["rule"] = rule_of[~unassigned]
    rejects["detail"] = detail_of[~unassigned]

    return ValidationResult(
        clean=clean, rejects=rejects, rows_read=rows_read, counts_by_rule=counts
    )
