"""Generate an experiment and land it as partitioned Parquet.

    python -m beacon.generate.emit                         # demo profile, local lake
    python -m beacon.generate.emit --profile power         # the power-study scale
    python -m beacon.generate.emit --srm-skew 0.02         # a deliberately broken assignment
    python -m beacon.generate.emit --out data/lake-alt     # somewhere else

With AZURE_STORAGE_CONNECTION_STRING set, the same command lands in Blob
Storage instead; nothing else changes.

`run()` is separated from `main()` so tests drive the emit path directly with a
temp-directory zone, the same split that lets the Azure Function be a thin
wrapper in Phase 5.
"""

import argparse
import logging

from beacon.generate.config import PROFILES, build_config
from beacon.generate.funnel import simulate
from beacon.landing import partitions
from beacon.landing.sinks import LandingZone, LocalLandingZone, build_landing_zone

log = logging.getLogger("beacon.generate")


def run(cfg, zone: LandingZone) -> dict:
    """Simulate one experiment and land every partition. Returns a summary."""
    sim = simulate(cfg)

    zone.write_parquet(sim.users, partitions.users_key(cfg.experiment_id))
    zone.write_json(sim.ground_truth, partitions.ground_truth_key(cfg.experiment_id))

    written = []
    for dt, chunk in sim.events.groupby("dt", sort=True):
        key = partitions.events_key(dt, cfg.experiment_id)
        # `dt` is the partition key itself; keeping it as a column too would be
        # redundant and would let the two disagree.
        zone.write_parquet(chunk.drop(columns=["dt"]), key)
        written.append((key, len(chunk)))

    return {
        "experiment_id": cfg.experiment_id,
        "users": len(sim.users),
        "events": len(sim.events),
        "partitions": written,
        "ground_truth": sim.ground_truth,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and land experiment telemetry")
    parser.add_argument("--profile", default="demo", choices=sorted(PROFILES))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--n-users", type=int)
    parser.add_argument("--n-days", type=int)
    parser.add_argument("--experiment-id")
    parser.add_argument(
        "--srm-skew",
        type=float,
        help="Deliberately imbalance assignment, e.g. 0.02 for a 52/48 split.",
    )
    parser.add_argument("--out", help="Local lake root (ignored when Azure Blob is configured).")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    overrides = {
        k: v
        for k, v in {
            "seed": args.seed,
            "n_users": args.n_users,
            "n_days": args.n_days,
            "experiment_id": args.experiment_id,
            "srm_skew": args.srm_skew,
        }.items()
        if v is not None
    }
    cfg = build_config(args.profile, **overrides)

    zone = LocalLandingZone(args.out) if args.out else build_landing_zone()
    summary = run(cfg, zone)

    truth = summary["ground_truth"]
    print()
    print(f"  experiment      {summary['experiment_id']}  ({cfg.experiment_name})")
    print(f"  users           {summary['users']:,}")
    print(f"  events          {summary['events']:,}  across {len(summary['partitions'])} daily partitions")
    print(f"  allocation      control {truth['allocation']['control']:,} / "
          f"treatment {truth['allocation']['treatment']:,}")
    print()
    print("  ground truth (purchase rate, per assigned user)")
    print(f"    configured    control {cfg.control_rates['purchase']:.4%}  "
          f"treatment {cfg.treatment_rates['purchase']:.4%}  "
          f"(+{cfg.true_relative_lift()['purchase']:.2%} relative)")
    print(f"    realised      control {truth['realised_rates']['control']['purchase']:.4%}  "
          f"treatment {truth['realised_rates']['treatment']['purchase']:.4%}")
    print()


if __name__ == "__main__":
    main()
