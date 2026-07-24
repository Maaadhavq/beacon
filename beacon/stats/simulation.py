"""Monte Carlo validation of the estimators in `beacon.stats`.

    python -m beacon.stats.simulation

Runs the full study and prints the headline numbers. These are the figures that
justify every claim Beacon makes about itself, so they are produced by running
the code rather than quoted from a textbook.

## Why this is vectorised, and why that matters

The obvious way to study a false-positive rate is to run the event generator
twenty thousand times and analyse each run. At the sample size needed for 80%
power -- about 154,000 users per arm -- that is six billion simulated users, and
it does not finish.

The trick is that none of these studies needs events. A two-proportion z-test
consumes exactly two numbers per arm: successes and trials. Successes are
Binomial(n, p) by definition, so a whole experiment collapses to a single draw
and twenty thousand experiments to one `rng.binomial(n, p, 20000)` call. The
studies below run in seconds instead of hours.

That shortcut is only legitimate because the generator's realised rates are
verified against its configured rates separately, in `tests/test_generator.py`.
The generator establishes that the model is right; these studies then explore
that model at a scale the generator itself could never reach.
"""

import argparse
import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from beacon.stats.power import achieved_power, mde_binary, required_sample_size
from beacon.stats.sequential import obf_boundaries

DEFAULT_SIMS = 20_000
DEFAULT_ALPHA = 0.05
BASELINE_RATE = 0.040
TREATMENT_RATE = 0.042


def _z_pooled(successes_c, n_c, successes_t, n_t):
    """Vectorised two-proportion z statistic, pooled standard error.

    Deliberately mirrors `inference.two_proportion_ztest`. The test suite asserts
    the two agree to floating-point tolerance -- if this fast path drifted from
    the library implementation, every number below would validate the wrong code.
    """
    p_c = successes_c / n_c
    p_t = successes_t / n_t
    p_pool = (successes_c + successes_t) / (n_c + n_t)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    return np.where(se > 0, (p_t - p_c) / np.where(se > 0, se, 1.0), 0.0)


@dataclass
class StudyResult:
    name: str
    values: dict

    def __getitem__(self, key):
        return self.values[key]


# --- 1. Calibration under a true null ---------------------------------------


def false_positive_study(
    n_sims: int = DEFAULT_SIMS,
    n_per_arm: int = 20_000,
    base_rate: float = BASELINE_RATE,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 20260724,
) -> StudyResult:
    """Both arms drawn from the same rate. A calibrated test rejects at alpha.

    This is the single most important check on an experimentation platform. A
    test that rejects too often manufactures wins out of noise; one that rejects
    too rarely quietly kills real improvements. Neither failure is visible from
    a single experiment -- only from many, under a null you control.
    """
    rng = np.random.default_rng(seed)
    successes_c = rng.binomial(n_per_arm, base_rate, n_sims)
    successes_t = rng.binomial(n_per_arm, base_rate, n_sims)

    z = _z_pooled(successes_c, n_per_arm, successes_t, n_per_arm)
    p_values = 2 * norm.sf(np.abs(z))
    fpr = float((p_values < alpha).mean())

    # Monte Carlo standard error of the estimated rate itself, so the reader can
    # judge whether a deviation from alpha is real or is sampling noise.
    se = math.sqrt(alpha * (1 - alpha) / n_sims)

    return StudyResult(
        "false_positive_rate",
        {
            "n_sims": n_sims,
            "n_per_arm": n_per_arm,
            "base_rate": base_rate,
            "alpha": alpha,
            "false_positive_rate": fpr,
            "monte_carlo_se": se,
            "deviation_in_se": (fpr - alpha) / se,
        },
    )


# --- 2. Power and effect recovery under a known effect ----------------------


def power_study(
    n_sims: int = DEFAULT_SIMS,
    n_per_arm: int = None,
    p_control: float = BASELINE_RATE,
    p_treatment: float = TREATMENT_RATE,
    alpha: float = DEFAULT_ALPHA,
    target_power: float = 0.80,
    seed: int = 20260725,
) -> StudyResult:
    """Inject a known lift; confirm the estimator finds it as often as promised
    and reports it without bias.

    Also measures the winner's curse (Type M error): the effect size *among the
    experiments that reached significance* is systematically larger than the
    truth, because significance requires a large estimate. Anyone who reads only
    the wins overestimates how much their changes accomplish, and the size of
    that inflation is a property of the power the experiment was run at.
    """
    true_effect = p_treatment - p_control
    if n_per_arm is None:
        n_per_arm = required_sample_size(p_control, true_effect, alpha, target_power)

    rng = np.random.default_rng(seed)
    successes_c = rng.binomial(n_per_arm, p_control, n_sims)
    successes_t = rng.binomial(n_per_arm, p_treatment, n_sims)

    z = _z_pooled(successes_c, n_per_arm, successes_t, n_per_arm)
    p_values = 2 * norm.sf(np.abs(z))
    significant = p_values < alpha

    estimated_effect = successes_t / n_per_arm - successes_c / n_per_arm
    mean_estimate = float(estimated_effect.mean())
    winners = estimated_effect[significant & (estimated_effect > 0)]

    return StudyResult(
        "power_and_recovery",
        {
            "n_sims": n_sims,
            "n_per_arm": n_per_arm,
            "p_control": p_control,
            "p_treatment": p_treatment,
            "true_absolute_effect": true_effect,
            "true_relative_effect": true_effect / p_control,
            "alpha": alpha,
            "target_power": target_power,
            "empirical_power": float(significant.mean()),
            "analytic_power": achieved_power(p_control, true_effect, n_per_arm, alpha),
            "mean_estimated_effect": mean_estimate,
            "bias": mean_estimate - true_effect,
            "bias_pp": (mean_estimate - true_effect) * 100,
            "effect_recovery_error_pp": abs(mean_estimate - true_effect) * 100,
            "winners_curse_mean_effect": float(winners.mean()) if winners.size else float("nan"),
            "winners_curse_inflation": (
                float(winners.mean() / true_effect) if winners.size else float("nan")
            ),
        },
    )


# --- 3. The cost of peeking, and the guardrail that fixes it ----------------


def peeking_study(
    n_sims: int = DEFAULT_SIMS,
    n_per_arm: int = 140_000,
    base_rate: float = BASELINE_RATE,
    n_looks: int = 14,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 20260726,
) -> StudyResult:
    """Fourteen daily looks at a null experiment, analysed three ways.

    * **fixed sample** -- test once, at the end. The promise: reject at alpha.
    * **naive peeking** -- test every day at the same alpha, stop at the first
      p < alpha. This is what most teams actually do.
    * **O'Brien-Fleming** -- test every day against an alpha-spending boundary.

    The gap between the first two numbers is the entire argument for sequential
    methods, and it is far larger than most people expect.
    """
    if n_per_arm % n_looks:
        n_per_arm -= n_per_arm % n_looks  # keep the daily increment whole
    per_look = n_per_arm // n_looks

    rng = np.random.default_rng(seed)
    daily_c = rng.binomial(per_look, base_rate, (n_sims, n_looks))
    daily_t = rng.binomial(per_look, base_rate, (n_sims, n_looks))

    cumulative_c = daily_c.cumsum(axis=1)
    cumulative_t = daily_t.cumsum(axis=1)
    cumulative_n = per_look * np.arange(1, n_looks + 1)

    z = _z_pooled(cumulative_c, cumulative_n, cumulative_t, cumulative_n)
    abs_z = np.abs(z)

    z_fixed = norm.isf(alpha / 2)
    fixed_sample_fpr = float((abs_z[:, -1] > z_fixed).mean())
    naive_fpr = float((abs_z > z_fixed).any(axis=1).mean())

    fractions = [(i + 1) / n_looks for i in range(n_looks)]
    boundaries = np.array([look.z_boundary for look in obf_boundaries(fractions, alpha)])
    obf_fpr = float((abs_z > boundaries).any(axis=1).mean())

    return StudyResult(
        "peeking",
        {
            "n_sims": n_sims,
            "n_per_arm": n_per_arm,
            "n_looks": n_looks,
            "users_per_look_per_arm": per_look,
            "alpha": alpha,
            "fixed_sample_fpr": fixed_sample_fpr,
            "naive_peeking_fpr": naive_fpr,
            "obrien_fleming_fpr": obf_fpr,
            "inflation_factor": naive_fpr / alpha,
            "independence_upper_bound": 1 - (1 - alpha) ** n_looks,
            "first_look_boundary": float(boundaries[0]),
            "final_look_boundary": float(boundaries[-1]),
        },
    )


# --- 4. What CUPED buys ------------------------------------------------------


def cuped_study(
    n_sims: int = 400,
    n_per_arm: int = 5_000,
    rho: float = 0.60,
    true_effect: float = 0.05,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 20260727,
) -> StudyResult:
    """Continuous outcome with a pre-period covariate correlated at `rho`.

    Confirms the two claims CUPED makes: variance falls by about rho^2, and the
    treatment effect estimate stays unbiased while it happens. The second claim
    is the one worth checking -- a variance reduction that moved the point
    estimate would be a bug dressed up as an improvement.
    """
    rng = np.random.default_rng(seed)
    shape = (n_sims, n_per_arm)
    scale = math.sqrt(1 - rho**2)

    x_c = rng.standard_normal(shape)
    x_t = rng.standard_normal(shape)
    y_c = rho * x_c + scale * rng.standard_normal(shape)
    y_t = rho * x_t + scale * rng.standard_normal(shape) + true_effect

    x_pool = np.concatenate([x_c, x_t], axis=1)
    y_pool = np.concatenate([y_c, y_t], axis=1)
    n_pool = x_pool.shape[1]

    x_mean = x_pool.mean(axis=1, keepdims=True)
    y_mean = y_pool.mean(axis=1, keepdims=True)
    covariance = ((x_pool - x_mean) * (y_pool - y_mean)).sum(axis=1) / (n_pool - 1)
    variance_x = ((x_pool - x_mean) ** 2).sum(axis=1) / (n_pool - 1)
    theta = (covariance / variance_x)[:, None]

    adj_c = y_c - theta * (x_c - x_mean)
    adj_t = y_t - theta * (x_t - x_mean)

    var_before = y_pool.var(axis=1, ddof=1)
    var_after = np.concatenate([adj_c, adj_t], axis=1).var(axis=1, ddof=1)
    reduction_pct = 100 * (1 - var_after / var_before)

    def _welch_reject(arm_c, arm_t):
        diff = arm_t.mean(axis=1) - arm_c.mean(axis=1)
        se = np.sqrt(arm_c.var(axis=1, ddof=1) / n_per_arm + arm_t.var(axis=1, ddof=1) / n_per_arm)
        # n is in the thousands, so the t distribution is normal to well past
        # the precision that matters here.
        return diff, (2 * norm.sf(np.abs(diff / se)) < alpha)

    diff_raw, reject_raw = _welch_reject(y_c, y_t)
    diff_adj, reject_adj = _welch_reject(adj_c, adj_t)

    return StudyResult(
        "cuped",
        {
            "n_sims": n_sims,
            "n_per_arm": n_per_arm,
            "rho": rho,
            "true_effect": true_effect,
            "theoretical_reduction_pct": 100 * rho**2,
            "mean_variance_reduction_pct": float(reduction_pct.mean()),
            "mean_theta": float(theta.mean()),
            "power_raw": float(reject_raw.mean()),
            "power_cuped": float(reject_adj.mean()),
            "mean_effect_raw": float(diff_raw.mean()),
            "mean_effect_cuped": float(diff_adj.mean()),
            "bias_raw": float(diff_raw.mean() - true_effect),
            "bias_cuped": float(diff_adj.mean() - true_effect),
        },
    )


# --- Reporting ---------------------------------------------------------------


def run_all(n_sims: int = DEFAULT_SIMS, seed: int = 20260724) -> dict:
    return {
        "false_positive": false_positive_study(n_sims=n_sims, seed=seed),
        "power": power_study(n_sims=n_sims, seed=seed + 1),
        "peeking": peeking_study(n_sims=n_sims, seed=seed + 2),
        "cuped": cuped_study(seed=seed + 3),
    }


def _print_report(studies: dict) -> None:
    fp = studies["false_positive"].values
    pw = studies["power"].values
    pk = studies["peeking"].values
    cp = studies["cuped"].values

    print()
    print("=" * 74)
    print("  BEACON STATISTICAL VALIDATION")
    print("=" * 74)

    print()
    print(f"  1. CALIBRATION UNDER A TRUE NULL      ({fp['n_sims']:,} simulated experiments)")
    print(f"     both arms at {fp['base_rate']:.1%}, {fp['n_per_arm']:,} users per arm")
    print(f"     nominal alpha            {fp['alpha']:.3f}")
    print(f"     empirical false-positive {fp['false_positive_rate']:.4f}"
          f"   ({fp['deviation_in_se']:+.2f} Monte Carlo SE)")

    print()
    print(f"  2. POWER AND EFFECT RECOVERY          ({pw['n_sims']:,} simulated experiments)")
    print(f"     {pw['p_control']:.1%} -> {pw['p_treatment']:.1%} "
          f"(+{pw['true_relative_effect']:.1%} relative), "
          f"{pw['n_per_arm']:,} users per arm")
    print(f"     target power             {pw['target_power']:.0%}")
    print(f"     empirical power          {pw['empirical_power']:.1%}"
          f"   (analytic {pw['analytic_power']:.1%})")
    print(f"     true lift                {pw['true_absolute_effect'] * 100:.4f} pp")
    print(f"     mean estimated lift      {pw['mean_estimated_effect'] * 100:.4f} pp")
    print(f"     recovery error           {pw['effect_recovery_error_pp']:.4f} pp")
    print(f"     winner's curse           significant runs overstate the effect by "
          f"{pw['winners_curse_inflation']:.2f}x")

    print()
    print(f"  3. THE COST OF PEEKING                ({pk['n_sims']:,} simulated null experiments)")
    print(f"     {pk['n_looks']} daily looks, {pk['users_per_look_per_arm']:,} users per arm per day")
    print(f"     fixed sample, tested once      {pk['fixed_sample_fpr']:.4f}   (target {pk['alpha']:.3f})")
    print(f"     naive daily peeking            {pk['naive_peeking_fpr']:.4f}"
          f"   <-- {pk['inflation_factor']:.1f}x the nominal rate")
    print(f"     O'Brien-Fleming guardrail      {pk['obrien_fleming_fpr']:.4f}   (controlled)")
    print(f"     boundary |z| required          {pk['first_look_boundary']:.2f} on day 1"
          f"  ->  {pk['final_look_boundary']:.2f} on day {pk['n_looks']}")

    print()
    print(f"  4. CUPED VARIANCE REDUCTION           ({cp['n_sims']:,} simulated experiments)")
    print(f"     covariate correlation    rho = {cp['rho']:.2f}")
    print(f"     theoretical reduction    {cp['theoretical_reduction_pct']:.1f}%  (rho^2)")
    print(f"     achieved reduction       {cp['mean_variance_reduction_pct']:.1f}%")
    print(f"     power, unadjusted        {cp['power_raw']:.1%}")
    print(f"     power, CUPED-adjusted    {cp['power_cuped']:.1%}"
          f"   <-- same users, more sensitivity")
    print(f"     bias introduced          {cp['bias_cuped']:+.5f}  (unadjusted {cp['bias_raw']:+.5f})")

    print()
    print("-" * 74)
    baseline = BASELINE_RATE
    for traffic in (20_000, 60_000, 154_000):
        result = mde_binary(baseline, traffic)
        print(f"  MDE at {traffic:>7,} users/arm, {baseline:.1%} baseline, 80% power:  "
              f"{result.absolute_mde * 100:.3f} pp  ({result.relative_mde:.1%} relative)")
    print("=" * 74)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Monte Carlo validation of beacon.stats")
    parser.add_argument("--sims", type=int, default=DEFAULT_SIMS)
    parser.add_argument("--seed", type=int, default=20260724)
    args = parser.parse_args()
    _print_report(run_all(n_sims=args.sims, seed=args.seed))


if __name__ == "__main__":
    main()
