"""The simulation harness: does the statistics layer behave as advertised at scale?

These are the tests that turn documentation claims into measured facts, and the
numbers they print are the ones quoted in the README. Each runs at a reduced
simulation count by default so the suite stays fast; the `slow` variants run the
full study.

Tolerances are derived from the Monte Carlo standard error rather than picked by
hand, so a test that passes is making a real statement about calibration, and one
that fails is reporting a real deviation rather than an unlucky seed.
"""

import math

import numpy as np
import pytest
from scipy.stats import norm

from beacon.stats.inference import two_proportion_ztest
from beacon.stats.simulation import (
    _z_pooled,
    cuped_study,
    false_positive_study,
    peeking_study,
    power_study,
)

FAST_SIMS = 4_000
FULL_SIMS = 20_000


def monte_carlo_se(rate: float, n_sims: int) -> float:
    return math.sqrt(rate * (1 - rate) / n_sims)


# --- The fast path must equal the library, or it validates nothing -----------


def test_vectorised_z_matches_the_library_implementation():
    """`simulation._z_pooled` is a fast rewrite of `two_proportion_ztest`.

    Every study below is computed with the fast path. If it had drifted from the
    implementation the API actually serves, these tests would be validating code
    that no user ever runs -- so the equivalence is asserted directly.
    """
    rng = np.random.default_rng(99)
    n = 30_000
    successes_c = rng.binomial(n, 0.04, 200)
    successes_t = rng.binomial(n, 0.042, 200)

    fast = _z_pooled(successes_c, n, successes_t, n)
    for i in range(200):
        reference = two_proportion_ztest(int(successes_c[i]), n, int(successes_t[i]), n)
        assert fast[i] == pytest.approx(reference.statistic, rel=1e-12)


# --- 1. Calibration ----------------------------------------------------------


def test_false_positive_rate_lands_near_alpha():
    """Under a true null the test must reject at almost exactly alpha.

    Too high and the platform manufactures wins from noise; too low and it
    silently kills real improvements. Both failures are invisible from any single
    experiment.
    """
    result = false_positive_study(n_sims=FAST_SIMS)
    fpr = result["false_positive_rate"]
    tolerance = 4 * monte_carlo_se(0.05, FAST_SIMS)

    print(f"\n  false-positive rate {fpr:.4f} vs alpha 0.050 (+/- {tolerance:.4f})")
    assert abs(fpr - 0.05) < tolerance


@pytest.mark.slow
def test_false_positive_rate_at_full_scale():
    result = false_positive_study(n_sims=FULL_SIMS)
    fpr = result["false_positive_rate"]
    print(f"\n  FULL: false-positive rate {fpr:.4f} over {FULL_SIMS:,} experiments")
    assert abs(fpr - 0.05) < 4 * monte_carlo_se(0.05, FULL_SIMS)


# --- 2. Power and unbiasedness ----------------------------------------------


def test_power_matches_the_analytic_target():
    result = power_study(n_sims=FAST_SIMS)
    empirical = result["empirical_power"]
    tolerance = 4 * monte_carlo_se(0.80, FAST_SIMS)

    print(
        f"\n  power {empirical:.1%} (analytic {result['analytic_power']:.1%}) "
        f"at n={result['n_per_arm']:,}/arm"
    )
    assert abs(empirical - 0.80) < tolerance
    assert abs(empirical - result["analytic_power"]) < tolerance


def test_the_estimator_recovers_the_true_lift_without_bias():
    """The central claim of the whole project: the effect we injected comes back."""
    result = power_study(n_sims=FAST_SIMS)
    true_effect = result["true_absolute_effect"]
    estimated = result["mean_estimated_effect"]

    # Standard error of the *mean* estimate across simulations.
    se_of_mean = math.sqrt(2 * 0.04 * 0.96 / result["n_per_arm"]) / math.sqrt(FAST_SIMS)
    print(
        f"\n  true lift {true_effect * 100:.4f} pp, "
        f"recovered {estimated * 100:.4f} pp, "
        f"error {abs(estimated - true_effect) * 100:.4f} pp"
    )
    assert abs(estimated - true_effect) < 4 * se_of_mean


def test_significant_runs_overstate_the_effect():
    """The winner's curse is real and worth surfacing.

    Significance requires a large estimate, so conditioning on it selects for
    overestimates. A team reading only its wins will systematically believe its
    changes did more than they did.
    """
    result = power_study(n_sims=FAST_SIMS)
    inflation = result["winners_curse_inflation"]
    print(f"\n  winner's curse: significant runs overstate by {inflation:.2f}x")
    assert inflation > 1.0
    assert inflation < 1.5  # at 80% power the distortion is real but modest


@pytest.mark.slow
def test_power_and_recovery_at_full_scale():
    result = power_study(n_sims=FULL_SIMS)
    print(
        f"\n  FULL: power {result['empirical_power']:.1%}, "
        f"recovery error {result['effect_recovery_error_pp']:.4f} pp, "
        f"n={result['n_per_arm']:,}/arm"
    )
    assert abs(result["empirical_power"] - 0.80) < 4 * monte_carlo_se(0.80, FULL_SIMS)
    assert result["effect_recovery_error_pp"] < 0.005


# --- 3. Peeking --------------------------------------------------------------


def test_naive_peeking_badly_inflates_the_false_positive_rate():
    """The headline result, and the reason `sequential.py` exists.

    Fourteen daily looks at alpha=0.05 does not give a 5% false-positive rate.
    It gives something closer to 20% -- roughly one "win" in five is a coin toss.
    """
    result = peeking_study(n_sims=FAST_SIMS)
    naive = result["naive_peeking_fpr"]

    print(
        f"\n  fixed sample {result['fixed_sample_fpr']:.4f}"
        f" | naive peeking {naive:.4f} ({result['inflation_factor']:.1f}x)"
        f" | O'Brien-Fleming {result['obrien_fleming_fpr']:.4f}"
    )
    assert naive > 0.15
    assert naive > 3 * result["fixed_sample_fpr"]
    # Far below the 1 - (1-alpha)^k an independence assumption predicts, because
    # successive looks share most of their data.
    assert naive < result["independence_upper_bound"]


def test_a_single_look_is_correctly_calibrated():
    """The control condition: testing once, at the end, behaves properly."""
    result = peeking_study(n_sims=FAST_SIMS)
    fixed = result["fixed_sample_fpr"]
    assert abs(fixed - 0.05) < 4 * monte_carlo_se(0.05, FAST_SIMS)


def test_the_sequential_guardrail_restores_control():
    """O'Brien-Fleming brings the error rate back to at most alpha.

    It lands *below* alpha rather than exactly on it: Beacon converts the
    spending function into per-look nominal alphas without solving for the
    correlation between looks, which is conservative. That is the safe direction
    for a guardrail, and it is asserted here so the conservatism is a documented
    property rather than an accident.
    """
    result = peeking_study(n_sims=FAST_SIMS)
    obf = result["obrien_fleming_fpr"]
    print(f"\n  O'Brien-Fleming false-positive rate {obf:.4f} (alpha 0.050)")
    assert obf <= 0.05
    assert obf < result["naive_peeking_fpr"] / 3


def test_early_boundaries_are_far_stricter_than_late_ones():
    result = peeking_study(n_sims=100)
    assert result["first_look_boundary"] > 7.0
    assert result["final_look_boundary"] < 3.0
    assert result["first_look_boundary"] > result["final_look_boundary"]


@pytest.mark.slow
def test_peeking_study_at_full_scale():
    result = peeking_study(n_sims=FULL_SIMS)
    print(
        f"\n  FULL: fixed {result['fixed_sample_fpr']:.4f}"
        f" | naive {result['naive_peeking_fpr']:.4f}"
        f" | OBF {result['obrien_fleming_fpr']:.4f}"
    )
    assert 0.15 < result["naive_peeking_fpr"] < 0.30
    assert result["obrien_fleming_fpr"] <= 0.05


# --- 4. CUPED ----------------------------------------------------------------


def test_cuped_delivers_the_variance_reduction_theory_predicts():
    result = cuped_study(n_sims=150, rho=0.60)
    achieved = result["mean_variance_reduction_pct"]
    print(f"\n  CUPED reduced variance by {achieved:.1f}% (rho^2 = {result['theoretical_reduction_pct']:.1f}%)")
    assert achieved == pytest.approx(result["theoretical_reduction_pct"], abs=1.5)


def test_cuped_buys_power_at_the_same_sample_size():
    """The practical payoff: more sensitivity from users you already have."""
    result = cuped_study(n_sims=150, rho=0.60)
    print(f"\n  power {result['power_raw']:.1%} -> {result['power_cuped']:.1%} with CUPED")
    assert result["power_cuped"] > result["power_raw"] + 0.05


def test_cuped_does_not_move_the_point_estimate():
    """A variance reduction that shifted the effect would be a bug, not a win."""
    result = cuped_study(n_sims=150, rho=0.60)
    assert abs(result["bias_cuped"]) < 0.01
    assert result["mean_effect_cuped"] == pytest.approx(result["true_effect"], abs=0.01)


def test_a_stronger_covariate_reduces_more_variance():
    weak = cuped_study(n_sims=80, rho=0.30)["mean_variance_reduction_pct"]
    strong = cuped_study(n_sims=80, rho=0.80)["mean_variance_reduction_pct"]
    assert strong > weak + 30


@pytest.mark.slow
def test_cuped_at_full_scale():
    result = cuped_study(n_sims=400, rho=0.60)
    print(
        f"\n  FULL: CUPED reduction {result['mean_variance_reduction_pct']:.1f}%, "
        f"power {result['power_raw']:.1%} -> {result['power_cuped']:.1%}"
    )
    assert result["mean_variance_reduction_pct"] == pytest.approx(36.0, abs=1.0)


# --- Determinism -------------------------------------------------------------


def test_studies_are_reproducible():
    """Same seed, same numbers -- otherwise the README cannot quote them."""
    for study in (false_positive_study, power_study, peeking_study):
        assert study(n_sims=500, seed=1).values == study(n_sims=500, seed=1).values
    assert cuped_study(n_sims=20, seed=1).values == cuped_study(n_sims=20, seed=1).values


def test_the_seed_actually_drives_the_draw():
    """Guards against a study that ignores its seed and silently returns a constant.

    Compared on a continuous statistic rather than on a rate: a false-positive
    rate over a few hundred simulations is quantised coarsely enough that two
    different seeds land on the same value a few percent of the time, which
    would make this test flaky for no good reason.
    """
    a = cuped_study(n_sims=20, seed=1)["mean_variance_reduction_pct"]
    b = cuped_study(n_sims=20, seed=2)["mean_variance_reduction_pct"]
    assert a != b
