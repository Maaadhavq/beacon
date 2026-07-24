"""The event generator: a product funnel with a known, injected treatment effect.

## How the marginal rates end up exactly right

The naive way to simulate a funnel is to draw each step independently from its
own Bernoulli. That produces the right rates but no user-level structure -- every
user is interchangeable, so a pre-experiment covariate predicts nothing and CUPED
has nothing to remove. The other naive way is a logistic model on a latent
propensity, which produces structure but *changes the marginal rate*, so the
"ground truth" you configured is no longer the ground truth you generated.

Beacon uses a threshold (Gaussian-copula) construction that gets both:

    z_i ~ N(0, 1)                       one latent conversion propensity per user
    user converts at step s   iff   z_i > Phi^-1(1 - p_s)

Because z is standard normal by construction, the probability that it exceeds
the (1 - p_s) quantile is exactly p_s. The configured rate is the realised rate,
up to Monte Carlo error only -- while conversions still correlate across steps
and with the pre-period covariate through the shared z.

Two properties fall out of this for free:

1. **The funnel nests automatically.** Rarer steps have higher thresholds, and a
   single z is compared against all of them, so `z > t_purchase` implies
   `z > t_signup` implies `z > t_click`. Nobody can purchase without signing up,
   with no special-case code.
2. **The treatment effect is surgical.** Treatment shifts only the purchase
   threshold. Click and signup rates are identical across arms by construction,
   which is what makes the guardrail metrics and the Benjamini-Hochberg
   correction meaningful: there is exactly one true effect hiding among five
   metrics, and we know which one.

The cost of the single-z design is that the funnel is deterministic given z --
a user above the signup threshold always signs up, where a real user might drop
out for unrelated reasons. That trades a little behavioural realism for exact,
checkable ground truth, which is the right trade for a test oracle. The
funnel-monotonicity data-quality check is therefore never exercised by this
generator; it earns its place against the real Wikipedia ingestion path and
against loader bugs.

## Timestamps

All timestamps are UTC and stored naive. Beacon never persists a local time, so
there is no zone to lose; keeping them naive avoids the SQLite/SQL Server
timezone-affinity differences that would otherwise need per-backend handling.
"""

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import norm

from beacon.generate.config import FUNNEL_STEPS, ExperimentConfig

# Seconds after assignment at which each funnel step fires, before jitter. The
# gaps are all wider than the jitter window, which guarantees events stay in
# causal order per user -- a click can never be timestamped before its own view.
STEP_LAG_SECONDS = {"view": 0, "click": 300, "signup": 900, "purchase": 1800}
STEP_JITTER_SECONDS = 240


@dataclass
class SimulatedExperiment:
    """One generated run: the user dimension, the event stream, and the truth."""

    users: pd.DataFrame
    events: pd.DataFrame
    ground_truth: dict


def _correlated_normal(rng, base: np.ndarray, loading: float) -> np.ndarray:
    """Draw a standard normal correlated with `base` at exactly `loading`.

    Var(loading*base + sqrt(1 - loading^2)*eps) == 1 when base and eps are both
    standard normal and independent, so the result is marginally N(0,1) -- which
    is what keeps the threshold construction above exact.
    """
    noise = rng.standard_normal(base.shape[0])
    return loading * base + np.sqrt(1.0 - loading**2) * noise


def _thresholds(rates: dict) -> dict:
    """Phi^-1(1 - p) per step. A rate of 1.0 gives -inf, i.e. everyone."""
    return {step: float(norm.isf(rates[step])) for step in FUNNEL_STEPS}


def _validate(cfg: ExperimentConfig) -> None:
    for arm, rates in (("control", cfg.control_rates), ("treatment", cfg.treatment_rates)):
        missing = set(FUNNEL_STEPS) - set(rates)
        if missing:
            raise ValueError(f"{arm}_rates is missing steps: {sorted(missing)}")
        ordered = [rates[s] for s in FUNNEL_STEPS]
        if any(b > a for a, b in zip(ordered, ordered[1:])):
            raise ValueError(
                f"{arm}_rates must be non-increasing along the funnel "
                f"{FUNNEL_STEPS}, got {ordered}. A later step cannot be more "
                "common than an earlier one -- the funnel would not nest."
            )
    if not 0.0 <= 0.5 + cfg.srm_skew <= 1.0:
        raise ValueError(f"srm_skew {cfg.srm_skew} puts allocation outside [0, 1]")
    for name in ("funnel_loading", "revenue_loading", "pre_period_corr"):
        val = getattr(cfg, name)
        if not -1.0 <= val <= 1.0:
            raise ValueError(f"{name} must lie in [-1, 1], got {val}")


def simulate(cfg: ExperimentConfig) -> SimulatedExperiment:
    """Generate one experiment. Deterministic given `cfg.seed`."""
    _validate(cfg)
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_users

    # Latent structure: one persistent quality term per user, and three views of
    # it -- how they convert, how they spend, and what we saw of them before the
    # experiment started.
    quality = rng.standard_normal(n)
    z_funnel = _correlated_normal(rng, quality, cfg.funnel_loading)
    z_spend = _correlated_normal(rng, quality, cfg.revenue_loading)
    z_pre = _correlated_normal(rng, quality, cfg.pre_period_corr)

    # Assignment. srm_skew != 0 deliberately breaks randomisation.
    is_treatment = rng.random(n) < (0.5 + cfg.srm_skew)
    variant = np.where(is_treatment, "treatment", "control")

    thr_control = _thresholds(cfg.control_rates)
    thr_treatment = _thresholds(cfg.treatment_rates)
    converted = {
        step: z_funnel > np.where(is_treatment, thr_treatment[step], thr_control[step])
        for step in FUNNEL_STEPS
    }

    # Revenue: lognormal, so it is right-skewed the way real spend is. That skew
    # is precisely why the continuous metric needs Welch rather than a pooled-
    # variance t-test, and why CUPED pays off there.
    revenue = np.full(n, np.nan)
    purchasers = converted["purchase"]
    revenue[purchasers] = np.exp(
        cfg.revenue_log_mean + cfg.revenue_log_sd * z_spend[purchasers]
    )
    # Rounded to cents exactly once, here at the source. Money is stored in
    # cents, so if the ground truth were computed from unrounded values it would
    # disagree with the data it claims to describe -- by only a few parts per
    # million, which is precisely the kind of discrepancy that wastes an hour
    # later when a round-trip test fails for no visible reason.
    revenue = np.round(revenue, 2)

    # Pre-experiment covariates. Measured before assignment, so they cannot have
    # been affected by the treatment -- the condition CUPED requires.
    pre_revenue = np.exp(cfg.pre_revenue_log_mean + cfg.pre_revenue_log_sd * z_pre)
    pre_purchases = rng.poisson(np.exp(0.35 * z_pre))

    user_ids = np.char.add(cfg.user_prefix, np.char.zfill(np.arange(n).astype(str), 7))

    start = np.datetime64(cfg.start_date)
    assigned_at = (
        start
        + rng.integers(0, cfg.n_days, n) * np.timedelta64(1, "D")
        + rng.integers(0, 86_400, n) * np.timedelta64(1, "s")
    )

    users = pd.DataFrame(
        {
            "user_id": user_ids,
            "experiment_id": cfg.experiment_id,
            "variant": variant,
            "assigned_at": assigned_at,
            "pre_period_revenue": np.round(pre_revenue, 2),
            "pre_period_purchases": pre_purchases,
        }
    )

    events = _build_events(cfg, rng, user_ids, variant, assigned_at, converted, revenue)
    ground_truth = _ground_truth(cfg, is_treatment, converted, revenue, len(events))

    return SimulatedExperiment(users=users, events=events, ground_truth=ground_truth)


def _build_events(cfg, rng, user_ids, variant, assigned_at, converted, revenue) -> pd.DataFrame:
    """Pivot the per-user boolean masks into a long event stream."""
    frames = []
    for step in FUNNEL_STEPS:
        idx = np.flatnonzero(converted[step])
        if idx.size == 0:
            continue
        uids = user_ids[idx]
        lag = STEP_LAG_SECONDS[step] + rng.integers(0, STEP_JITTER_SECONDS, idx.size)
        frames.append(
            pd.DataFrame(
                {
                    # Deterministic rather than a UUID: re-running the generator
                    # with the same seed yields byte-identical ids, which is what
                    # lets the loader's idempotency be tested for real.
                    "event_id": np.char.add(
                        np.char.add(f"{cfg.experiment_id}:", uids), f":{step}"
                    ),
                    "user_id": uids,
                    "experiment_id": cfg.experiment_id,
                    "variant": variant[idx],
                    "event_type": step,
                    "event_ts": assigned_at[idx] + lag * np.timedelta64(1, "s"),
                    "revenue": revenue[idx] if step == "purchase" else np.nan,
                }
            )
        )

    events = pd.concat(frames, ignore_index=True)
    # Partition key is derived from the event's own timestamp, so the loader's
    # "timestamp belongs to its partition" check is a genuine integrity test of
    # the writer rather than a tautology.
    events["dt"] = events["event_ts"].dt.date
    return events.sort_values(["event_ts", "user_id"]).reset_index(drop=True)


def _ground_truth(cfg, is_treatment, converted, revenue, n_events) -> dict:
    """Configured truth alongside what this particular draw actually produced.

    The distinction matters. An unbiased estimator recovers the *configured*
    rate on average across many runs; on any single run it recovers the
    *realised* rate, which differs from it by sampling error. Tests that
    conflate the two either fail spuriously or hide real bias.
    """
    arms = {"control": ~is_treatment, "treatment": is_treatment}

    realised_rates = {
        arm: {step: float(converted[step][mask].mean()) for step in FUNNEL_STEPS}
        for arm, mask in arms.items()
    }
    realised_revenue_per_user = {
        arm: float(np.nan_to_num(revenue[mask]).sum() / mask.sum()) for arm, mask in arms.items()
    }

    return {
        "experiment_id": cfg.experiment_id,
        "experiment_name": cfg.experiment_name,
        "hypothesis": cfg.hypothesis,
        "generated_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds"),
        "seed": cfg.seed,
        "n_users": int(cfg.n_users),
        "n_events": int(n_events),
        "allocation": {arm: int(mask.sum()) for arm, mask in arms.items()},
        "srm_skew": cfg.srm_skew,
        "configured_rates": {
            "control": dict(cfg.control_rates),
            "treatment": dict(cfg.treatment_rates),
        },
        "configured_absolute_lift": cfg.true_absolute_lift(),
        "configured_relative_lift": cfg.true_relative_lift(),
        "realised_rates": realised_rates,
        "realised_revenue_per_user": realised_revenue_per_user,
        "config": cfg.to_dict(),
    }
