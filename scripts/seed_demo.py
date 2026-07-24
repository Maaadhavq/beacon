"""Seed three experiments that together show what the platform actually does.

    python scripts/seed_demo.py            # generate, land, and load all three
    python scripts/seed_demo.py --reset    # wipe the warehouse and lake first

One experiment makes a poor demo, because whatever it happens to say is the only
thing the dashboard can say. These three are chosen so each lands on a different
verdict, and each verdict is one a real platform has to be able to reach:

1. **checkout_v2** -- a true +5% relative lift on a 4% baseline, run at 60k users.
   Comes back NOT SIGNIFICANT, which is *correct*: detecting 0.2pp needs about
   154k per arm, and the readout reports an MDE that says so. This is the case
   most dashboards get wrong by letting a null result read as "no effect".

2. **banner_copy** -- a large, obvious +30% relative lift. Comes back SIGNIFICANT
   and survives Benjamini-Hochberg. The control case proving the platform does
   detect real effects, not just decline to.

3. **pricing_page** -- a deliberately broken assignment (52/48 instead of 50/50).
   Comes back BLOCKED_SRM with no metrics at all, because a readout computed on
   a broken randomisation is worse than no readout.

Each experiment addresses a distinct user population (see `user_prefix`), since
`dim_user.user_id` is globally unique and sharing ids would make the second
experiment inherit the first one's pre-period covariates.
"""

import argparse
import logging
import shutil
import sys
from pathlib import Path

# Run as `python scripts/seed_demo.py` from anywhere: the repo root is not on
# sys.path when a script is executed by path rather than as a module.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from beacon.config import settings  # noqa: E402
from beacon.generate.config import build_config
from beacon.generate.emit import run as emit_run
from beacon.ingest.loader import run as load_run
from beacon.landing.sinks import build_landing_zone

log = logging.getLogger("beacon.seed")

EXPERIMENTS = [
    dict(
        experiment_id="exp_checkout_v2",
        experiment_name="One-click checkout",
        hypothesis=(
            "Removing the address-confirmation step raises purchase conversion "
            "without depressing average order value."
        ),
        user_prefix="c",
        n_users=60_000,
        seed=42,
        control_rates={"view": 1.0, "click": 0.30, "signup": 0.12, "purchase": 0.040},
        treatment_rates={"view": 1.0, "click": 0.30, "signup": 0.12, "purchase": 0.042},
    ),
    dict(
        experiment_id="exp_banner_copy",
        experiment_name="Homepage banner rewrite",
        hypothesis=(
            "Leading with the delivery promise rather than the discount attracts "
            "buyers with higher intent."
        ),
        user_prefix="b",
        n_users=60_000,
        seed=43,
        control_rates={"view": 1.0, "click": 0.30, "signup": 0.12, "purchase": 0.040},
        treatment_rates={"view": 1.0, "click": 0.33, "signup": 0.14, "purchase": 0.052},
    ),
    dict(
        experiment_id="exp_pricing_page",
        experiment_name="Pricing page redesign",
        hypothesis="A simplified three-tier pricing table increases signups.",
        user_prefix="p",
        n_users=60_000,
        seed=44,
        srm_skew=0.02,  # 52/48 -- invisible by eye, glaring to chi-square
        control_rates={"view": 1.0, "click": 0.30, "signup": 0.12, "purchase": 0.040},
        treatment_rates={"view": 1.0, "click": 0.31, "signup": 0.13, "purchase": 0.045},
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed the demo experiments")
    parser.add_argument("--reset", action="store_true", help="Wipe warehouse and lake first")
    parser.add_argument("--n-users", type=int, help="Override the size of each experiment")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if args.reset:
        db_path = settings.DATABASE_URL.replace("sqlite:///", "")
        if settings.DATABASE_URL.startswith("sqlite") and db_path:
            from pathlib import Path

            Path(db_path).unlink(missing_ok=True)
            print(f"  removed {db_path}")
        if settings.LOCAL_LAKE_ROOT.exists():
            shutil.rmtree(settings.LOCAL_LAKE_ROOT)
            print(f"  removed {settings.LOCAL_LAKE_ROOT}")

    from beacon.warehouse.database import SessionLocal, init_db

    init_db()
    zone = build_landing_zone()
    db = SessionLocal()

    print()
    print(f"  {'experiment':<20} {'users':>8} {'events':>9} {'loaded':>9}  expected verdict")
    print(f"  {'-' * 20} {'-' * 8} {'-' * 9} {'-' * 9}  {'-' * 20}")

    try:
        for spec in EXPERIMENTS:
            overrides = dict(spec)
            if args.n_users:
                overrides["n_users"] = args.n_users
            cfg = build_config("demo", **overrides)

            emitted = emit_run(cfg, zone)
            loaded = load_run(db, zone, experiment_id=cfg.experiment_id, load_all=True)

            expected = (
                "BLOCKED_SRM"
                if cfg.srm_skew
                else (
                    "SIGNIFICANT"
                    if cfg.treatment_rates["purchase"] / cfg.control_rates["purchase"] > 1.2
                    else "NOT_SIGNIFICANT"
                )
            )
            print(
                f"  {cfg.experiment_id:<20} {emitted['users']:>8,} {emitted['events']:>9,} "
                f"{loaded['rows_loaded']:>9,}  {expected}"
            )
    finally:
        db.close()

    print()
    print("  Start the API and see them:")
    print("    uvicorn beacon.api.main:app --reload --port 8002")
    print("    http://localhost:8002/experiments/exp_checkout_v2/readout.html")
    print()


if __name__ == "__main__":
    main()
