"""Object keys for the landing zone.

One module owns the layout so that the generator (which writes) and the loader
(which reads) can never drift apart on a path format. Hive-style `dt=` partitions
are used because they are the convention every downstream engine understands --
if Beacon ever grew a Synapse or Fabric layer, it could query this lake in place
with no reorganisation.

    events/dt=2026-07-22/events.parquet
    users/experiment_id=exp_checkout_v2/users.parquet
    users/experiment_id=exp_checkout_v2/ground_truth.json

Events are partitioned by date because that is how they are loaded (one
partition per Function run) and how they are analysed (cumulative by day, for
the sequential test). Users are partitioned by experiment because assignment is
a property of the experiment, not of a day.
"""

import re
from datetime import date, datetime

DT_PATTERN = re.compile(r"dt=(\d{4}-\d{2}-\d{2})")


def events_key(dt: date) -> str:
    return f"events/dt={dt:%Y-%m-%d}/events.parquet"


def events_prefix() -> str:
    return "events/"


def users_key(experiment_id: str) -> str:
    return f"users/experiment_id={experiment_id}/users.parquet"


def ground_truth_key(experiment_id: str) -> str:
    return f"users/experiment_id={experiment_id}/ground_truth.json"


def external_key(source: str, dt: date) -> str:
    """Real-world feeds land beside the generated data, under their own prefix."""
    return f"external/{source}/dt={dt:%Y-%m-%d}/events.parquet"


def external_prefix(source: str = "") -> str:
    return f"external/{source}" if source else "external/"


def parse_dt(key: str) -> date:
    """Recover the partition date from a key.

    The loader uses this to assert that every event in a partition actually
    belongs to it -- a writer bug that scattered events across the wrong dates
    would otherwise be invisible until the daily numbers quietly disagreed.
    """
    match = DT_PATTERN.search(key)
    if not match:
        raise ValueError(f"no dt= partition in key {key!r}")
    return datetime.strptime(match.group(1), "%Y-%m-%d").date()
