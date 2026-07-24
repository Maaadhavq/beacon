"""SRM, CUPED, power, sequential boundaries, and BH correction.

Grouped in one module because each component is small; the simulation studies
that exercise them at scale live in `test_simulation.py`.
"""

import math

import numpy as np
import pytest
from scipy.stats import chisquare, false_discovery_control, norm

from beacon.stats.assignment import SRM_ALPHA, srm_check
from beacon.stats.correction import benjamini_hochberg
from beacon.stats.cuped import cuped_adjust, estimate_theta
from beacon.stats.power import achieved_power, mde_binary, required_sample_size
from beacon.stats.sequential import (
    obf_alpha_spent,
    obf_boundaries,
    peeking_warning,
    sequential_decision,
)


# =============================================================================
# Sample ratio mismatch
# =============================================================================


def test_srm_matches_scipy_chisquare():
    observed = {"control": 29_893, "treatment": 30_107}
    result = srm_check(observed)
    reference = chisquare([29_893, 30_107])

    assert result.chi_square == pytest.approx(reference.statistic, rel=1e-12)
    assert result.p_value == pytest.approx(reference.pvalue, rel=1e-12)


def test_a_balanced_split_does_not_fire():
    """The actual demo-run allocation. If this fired, the generator was broken."""
    result = srm_check({"control": 29_893, "treatment": 30_107})
    assert not result.fired
    assert result.verdict == "BALANCED"
    assert result.max_deviation_pct < 0.5


def test_a_52_48_split_fires_overwhelmingly():
    """The bug SRM exists to catch, at a scale where it is invisible by eye."""
    result = srm_check({"control": 48_000, "treatment": 52_000})
    assert result.fired
    assert result.verdict == "SRM_DETECTED"
    assert result.p_value < 1e-30


def test_srm_threshold_is_strict_by_design():
    """0.001, not 0.05 -- a check that runs daily cannot cry wolf one time in twenty."""
    assert SRM_ALPHA == 0.001
    # A 49.1/50.9 split on 20k users: chi-square 6.48, p ~ 0.011. A 0.05 test
    # would block this readout; the stricter threshold correctly lets it through.
    borderline = srm_check({"control": 9_820, "treatment": 10_180})
    assert 0.001 < borderline.p_value < 0.05
    assert not borderline.fired


def test_uneven_intended_allocation_is_respected():
    """A deliberate 90/10 holdout is not an SRM."""
    result = srm_check(
        {"control": 90_100, "treatment": 9_900},
        allocation={"control": 0.9, "treatment": 0.1},
    )
    assert not result.fired
    # ...but the same counts against a 50/50 intent obviously are.
    assert srm_check({"control": 90_100, "treatment": 9_900}).fired


def test_expected_counts_are_reported_for_diagnosis():
    result = srm_check({"control": 48_000, "treatment": 52_000})
    assert result.expected == {"control": 50_000.0, "treatment": 50_000.0}
    assert result.observed == {"control": 48_000, "treatment": 52_000}


@pytest.mark.parametrize(
    "observed,allocation,match",
    [
        ({}, None, "no arms"),
        ({"control": 0, "treatment": 0}, None, "no users"),
        ({"control": -5, "treatment": 10}, None, "negative"),
        ({"control": 10, "treatment": 10}, {"a": 0.5, "b": 0.5}, "do not match"),
    ],
)
def test_srm_rejects_nonsense(observed, allocation, match):
    with pytest.raises(ValueError, match=match):
        srm_check(observed, allocation)


def test_srm_serialises():
    payload = srm_check({"control": 100, "treatment": 100}).to_dict()
    assert payload["verdict"] == "BALANCED"
    assert "chi_square" in payload and "p_value" in payload


# =============================================================================
# CUPED
# =============================================================================


@pytest.fixture()
def correlated_arms():
    """Two arms whose outcome correlates ~0.6 with a pre-period covariate."""
    rng = np.random.default_rng(7)
    rho, n = 0.6, 20_000
    scale = math.sqrt(1 - rho**2)
    x_c, x_t = rng.standard_normal(n), rng.standard_normal(n)
    y_c = rho * x_c + scale * rng.standard_normal(n)
    y_t = rho * x_t + scale * rng.standard_normal(n) + 0.05
    return y_c, x_c, y_t, x_t


def test_theta_is_the_ols_slope():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(5_000)
    y = 3.0 * x + rng.standard_normal(5_000)
    assert estimate_theta(y, x) == pytest.approx(np.polyfit(x, y, 1)[0], rel=1e-10)


def test_variance_reduction_approximates_rho_squared(correlated_arms):
    """The headline CUPED claim: variance falls by about corr(Y, X)^2."""
    y_c, x_c, y_t, x_t = correlated_arms
    _, _, result = cuped_adjust(y_c, x_c, y_t, x_t)

    assert result.variance_reduction_pct == pytest.approx(100 * result.correlation**2, abs=0.5)
    assert 33 < result.variance_reduction_pct < 39  # rho = 0.6 -> ~36%
    assert result.variance_after < result.variance_before


def test_cuped_preserves_the_treatment_effect(correlated_arms):
    """Variance may fall; the point estimate may not move. Otherwise it is a bug."""
    y_c, x_c, y_t, x_t = correlated_arms
    adj_c, adj_t, _ = cuped_adjust(y_c, x_c, y_t, x_t)

    raw_effect = y_t.mean() - y_c.mean()
    adjusted_effect = adj_t.mean() - adj_c.mean()
    assert adjusted_effect == pytest.approx(raw_effect, abs=0.01)
    assert adjusted_effect == pytest.approx(0.05, abs=0.02)  # the injected truth


def test_cuped_keeps_the_outcome_on_its_original_scale(correlated_arms):
    """Re-centring on the pooled covariate mean keeps adjusted values comparable."""
    y_c, x_c, y_t, x_t = correlated_arms
    adj_c, adj_t, result = cuped_adjust(y_c, x_c, y_t, x_t)
    pooled_raw = np.concatenate([y_c, y_t]).mean()
    pooled_adj = np.concatenate([adj_c, adj_t]).mean()
    assert pooled_adj == pytest.approx(pooled_raw, abs=1e-9)
    assert result.covariate_mean == pytest.approx(np.concatenate([x_c, x_t]).mean())


def test_an_uninformative_covariate_is_a_no_op():
    rng = np.random.default_rng(3)
    y_c, y_t = rng.standard_normal(5_000), rng.standard_normal(5_000)
    x_c, x_t = rng.standard_normal(5_000), rng.standard_normal(5_000)
    _, _, result = cuped_adjust(y_c, x_c, y_t, x_t)
    assert abs(result.variance_reduction_pct) < 1.0


def test_a_constant_covariate_does_not_divide_by_zero():
    rng = np.random.default_rng(4)
    y_c, y_t = rng.standard_normal(500), rng.standard_normal(500)
    constant = np.ones(500)
    adj_c, adj_t, result = cuped_adjust(y_c, constant, y_t, constant)
    assert result.theta == 0.0
    np.testing.assert_allclose(adj_c, y_c)


def test_cuped_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        cuped_adjust(np.zeros(10), np.zeros(9), np.zeros(10), np.zeros(10))


# =============================================================================
# Power and MDE
# =============================================================================


def test_sample_size_and_mde_are_inverses():
    """Two independent code paths -- an iteration and a closed form -- must agree."""
    n = required_sample_size(0.04, 0.002, alpha=0.05, power=0.80)
    recovered = mde_binary(0.04, n, alpha=0.05, power=0.80)
    assert recovered.absolute_mde == pytest.approx(0.002, rel=0.005)


def test_the_headline_sample_size_is_what_the_readme_claims():
    n = required_sample_size(0.04, 0.002)
    assert 150_000 < n < 160_000


def test_achieved_power_agrees_with_the_size_calculation():
    n = required_sample_size(0.04, 0.002, power=0.80)
    assert achieved_power(0.04, 0.002, n) == pytest.approx(0.80, abs=0.005)


def test_more_traffic_detects_smaller_effects():
    small = mde_binary(0.04, 20_000).absolute_mde
    large = mde_binary(0.04, 160_000).absolute_mde
    assert large < small

    # MDE scales as 1/sqrt(n), so mde * sqrt(n) is roughly invariant. It is only
    # roughly so: the pooled variance term depends on the effect size itself, and
    # at low traffic the detectable effect is large enough to move it. That is a
    # property of the exact formula, not an approximation error.
    assert large * math.sqrt(160_000) == pytest.approx(small * math.sqrt(20_000), rel=0.05)


def test_higher_power_demands_more_users():
    assert required_sample_size(0.04, 0.002, power=0.95) > required_sample_size(
        0.04, 0.002, power=0.80
    )


def test_stricter_alpha_demands_more_users():
    assert required_sample_size(0.04, 0.002, alpha=0.01) > required_sample_size(
        0.04, 0.002, alpha=0.05
    )


def test_relative_mde_is_reported_alongside_absolute():
    result = mde_binary(0.04, 154_304)
    assert result.absolute_mde == pytest.approx(0.002, rel=0.01)
    assert result.relative_mde == pytest.approx(0.05, rel=0.01)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(baseline_rate=0.0, n_per_arm=1000),
        dict(baseline_rate=1.5, n_per_arm=1000),
        dict(baseline_rate=0.04, n_per_arm=1),
    ],
)
def test_mde_rejects_nonsense(kwargs):
    with pytest.raises(ValueError):
        mde_binary(**kwargs)


def test_sizing_a_zero_effect_is_rejected():
    with pytest.raises(ValueError, match="zero effect"):
        required_sample_size(0.04, 0.0)


def test_an_effect_leaving_the_unit_interval_is_rejected():
    with pytest.raises(ValueError, match="leaves"):
        required_sample_size(0.98, 0.05)


# =============================================================================
# Sequential testing
# =============================================================================


def test_spending_function_exhausts_exactly_alpha_at_full_information():
    assert obf_alpha_spent(1.0, 0.05) == pytest.approx(0.05, rel=1e-12)


def test_spending_function_is_miserly_early():
    """The defining property of O'Brien-Fleming: stop early only for the obvious."""
    assert obf_alpha_spent(0.1, 0.05) < 1e-5
    assert obf_alpha_spent(0.5, 0.05) < 0.01
    assert obf_alpha_spent(0.25) < obf_alpha_spent(0.5) < obf_alpha_spent(1.0)


def test_boundaries_relax_as_information_accumulates():
    looks = obf_boundaries([i / 14 for i in range(1, 15)])
    z_bounds = [look.z_boundary for look in looks]
    assert z_bounds == sorted(z_bounds, reverse=True)
    assert z_bounds[0] > 7.0  # day 1 demands overwhelming evidence
    assert z_bounds[-1] < 3.0


def test_cumulative_spend_never_exceeds_alpha():
    looks = obf_boundaries([i / 10 for i in range(1, 11)], alpha=0.05)
    assert looks[-1].cumulative_alpha_spent == pytest.approx(0.05, rel=1e-9)
    assert all(look.cumulative_alpha_spent <= 0.05 + 1e-12 for look in looks)
    assert sum(look.incremental_alpha for look in looks) == pytest.approx(0.05, rel=1e-9)


def test_an_early_borderline_result_does_not_stop_the_test():
    """z = 2.5 on day 2 clears the naive bar and must not clear the sequential one."""
    z_stats = [0.4, 2.5] + [0.5] * 12
    decision = sequential_decision(z_stats, [i / 14 for i in range(1, 15)])
    assert decision["stopped_at_look"] is None
    assert not decision["significant"]
    assert abs(z_stats[1]) > norm.isf(0.025)  # it *would* have been "significant"


def test_an_overwhelming_early_result_does_stop_it():
    decision = sequential_decision([9.0] + [9.0] * 13, [i / 14 for i in range(1, 15)])
    assert decision["stopped_at_look"] == 1
    assert decision["significant"]


def test_stopping_happens_at_the_first_crossing_only():
    z_stats = [0.1] * 12 + [3.5, 4.0]
    decision = sequential_decision(z_stats, [i / 14 for i in range(1, 15)])
    crossed = [look["index"] for look in decision["looks"] if look["crossed"]]
    assert crossed == [13]


def test_sequential_inputs_are_validated():
    with pytest.raises(ValueError, match="strictly increasing"):
        obf_boundaries([0.5, 0.5, 1.0])
    with pytest.raises(ValueError, match="one z statistic per"):
        sequential_decision([1.0], [0.5, 1.0])
    with pytest.raises(ValueError, match="information fraction"):
        obf_alpha_spent(1.5)


def test_peeking_warning_states_the_real_bar():
    warning = peeking_warning(0.5, looks_taken=7, alpha=0.05)
    assert warning.required_z > norm.isf(0.025)
    assert warning.required_p_value < 0.05
    assert "0.05" in warning.message and "50%" in warning.message


# =============================================================================
# Benjamini-Hochberg
# =============================================================================


def test_bh_matches_scipy():
    p_values = [0.001, 0.012, 0.031, 0.049, 0.44]
    mine = benjamini_hochberg(p_values)
    reference = false_discovery_control(p_values, method="bh")
    np.testing.assert_allclose(mine.q_values, reference, rtol=1e-12)


def test_bh_matches_scipy_on_unsorted_input():
    """Order independence: q-values must come back aligned to the input."""
    p_values = [0.44, 0.001, 0.049, 0.012, 0.031]
    mine = benjamini_hochberg(p_values)
    np.testing.assert_allclose(
        mine.q_values, false_discovery_control(p_values, method="bh"), rtol=1e-12
    )


def test_bh_is_less_strict_than_bonferroni():
    """The whole reason to prefer it for a product readout."""
    p_values = [0.001, 0.012, 0.031, 0.049, 0.44]
    result = benjamini_hochberg(p_values, alpha=0.05)
    bonferroni_rejects = sum(p < 0.05 / len(p_values) for p in p_values)
    assert result.n_rejected > bonferroni_rejects


def test_bh_demotes_a_marginal_metric_in_a_crowded_family():
    """One real effect among five metrics -- the guardrails must not ride along."""
    p_values = [0.0001, 0.20, 0.31, 0.44, 0.62]
    result = benjamini_hochberg(p_values)
    assert result.rejected == [True, False, False, False, False]
    assert result.q_values[0] < 0.05


def test_q_values_are_monotone_in_p():
    rng = np.random.default_rng(11)
    p_values = np.sort(rng.uniform(0, 1, 40))
    q_values = benjamini_hochberg(p_values).q_values
    assert q_values == sorted(q_values)


def test_q_values_never_exceed_one():
    result = benjamini_hochberg([0.9, 0.95, 0.99])
    assert all(q <= 1.0 for q in result.q_values)
    assert result.n_rejected == 0
    assert result.critical_p == 0.0


def test_a_single_test_is_left_alone():
    result = benjamini_hochberg([0.03])
    assert result.q_values == [pytest.approx(0.03)]
    assert result.rejected == [True]


@pytest.mark.parametrize(
    "p_values,match",
    [([], "no p-values"), ([0.1, 1.4], "must be real"), ([0.1, float("nan")], "must be real")],
)
def test_bh_rejects_nonsense(p_values, match):
    with pytest.raises(ValueError, match=match):
        benjamini_hochberg(p_values)
