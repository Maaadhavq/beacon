"""Inference tests, anchored to independent reference implementations.

Testing a statistical function against numbers you produced with the same
function proves only that it is deterministic. Where SciPy has an established
implementation, Beacon's is asserted equal to it; where it does not, the test
uses an algebraic identity that must hold if the implementation is right.
"""

import math

import numpy as np
import pytest
from scipy.stats import chi2_contingency, norm, ttest_ind

from beacon.stats.inference import TestResult, two_proportion_ztest, welch_ttest


# --- Two-proportion z-test ---------------------------------------------------


def test_z_squared_equals_the_chi_square_statistic():
    """z^2 == chi-square on the same 2x2 table.

    An exact algebraic identity, so any disagreement is a real bug rather than a
    tolerance question. This is the strongest available check on the pooled
    standard error, since SciPy has no direct two-proportion z-test.
    """
    x_c, n_c, x_t, n_t = 1200, 30_000, 1_320, 30_000
    result = two_proportion_ztest(x_c, n_c, x_t, n_t)

    table = [[x_c, n_c - x_c], [x_t, n_t - x_t]]
    chi2_stat, chi2_p, _, _ = chi2_contingency(table, correction=False)

    assert result.statistic**2 == pytest.approx(chi2_stat, rel=1e-10)
    assert result.p_value == pytest.approx(chi2_p, rel=1e-10)


def test_effect_and_interval_are_reported_correctly():
    result = two_proportion_ztest(1200, 30_000, 1_320, 30_000, metric="purchase_rate")

    assert result.control_value == pytest.approx(0.04)
    assert result.treatment_value == pytest.approx(0.044)
    assert result.absolute_effect == pytest.approx(0.004)
    assert result.relative_effect == pytest.approx(0.10)
    assert result.ci_low < result.absolute_effect < result.ci_high
    assert result.metric == "purchase_rate"
    assert result.kind == "proportion"


def test_interval_uses_unpooled_variance():
    """The CI half-width must match the unpooled standard error, not the pooled one.

    These differ by only a few percent, so a test that merely checked the
    interval contained the estimate would never notice the substitution -- yet
    getting it wrong makes p-values and intervals disagree at the boundary.
    """
    x_c, n_c, x_t, n_t = 1200, 30_000, 1_320, 30_000
    result = two_proportion_ztest(x_c, n_c, x_t, n_t)

    p_c, p_t = x_c / n_c, x_t / n_t
    se_unpooled = math.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    half_width = (result.ci_high - result.ci_low) / 2

    assert half_width == pytest.approx(norm.isf(0.025) * se_unpooled, rel=1e-12)
    assert result.standard_error == pytest.approx(se_unpooled, rel=1e-12)


def test_identical_arms_give_no_evidence():
    result = two_proportion_ztest(1200, 30_000, 1200, 30_000)
    assert result.statistic == pytest.approx(0.0)
    assert result.p_value == pytest.approx(1.0)
    assert result.ci_low < 0 < result.ci_high
    assert not result.significant


def test_alpha_widens_the_interval():
    narrow = two_proportion_ztest(1200, 30_000, 1_320, 30_000, alpha=0.05)
    wide = two_proportion_ztest(1200, 30_000, 1_320, 30_000, alpha=0.01)
    assert (wide.ci_high - wide.ci_low) > (narrow.ci_high - narrow.ci_low)
    assert wide.p_value == narrow.p_value  # alpha must not touch the p-value


def test_zero_variance_is_handled_rather_than_dividing_by_zero():
    result = two_proportion_ztest(0, 100, 0, 100)
    assert result.p_value == 1.0
    assert not result.significant


@pytest.mark.parametrize(
    "args",
    [(-1, 100, 5, 100), (5, 100, 200, 100), (5, 0, 5, 100)],
)
def test_impossible_counts_are_rejected(args):
    with pytest.raises(ValueError):
        two_proportion_ztest(*args)


# --- Welch's t-test ----------------------------------------------------------


@pytest.fixture()
def two_samples():
    rng = np.random.default_rng(42)
    # Deliberately unequal variances -- the case Welch exists for.
    return rng.normal(50, 10, 800), rng.normal(52, 25, 1_200)


def test_welch_matches_scipy(two_samples):
    control, treatment = two_samples
    mine = welch_ttest(control, treatment)
    reference = ttest_ind(treatment, control, equal_var=False)

    assert mine.statistic == pytest.approx(reference.statistic, rel=1e-12)
    assert mine.p_value == pytest.approx(reference.pvalue, rel=1e-12)
    assert mine.degrees_of_freedom == pytest.approx(reference.df, rel=1e-12)


def test_welch_interval_matches_scipy(two_samples):
    control, treatment = two_samples
    mine = welch_ttest(control, treatment)
    reference = ttest_ind(treatment, control, equal_var=False).confidence_interval(0.95)

    assert mine.ci_low == pytest.approx(reference.low, rel=1e-10)
    assert mine.ci_high == pytest.approx(reference.high, rel=1e-10)


def test_welch_differs_from_pooled_when_variances_differ(two_samples):
    """If these agreed, Welch would not be doing anything."""
    control, treatment = two_samples
    welch = welch_ttest(control, treatment)
    pooled = ttest_ind(treatment, control, equal_var=True)
    assert welch.p_value != pytest.approx(pooled.pvalue, rel=1e-6)


def test_welch_uses_sample_variance_not_population():
    """ddof=1. With ddof=0 every standard error is biased low."""
    control = np.array([1.0, 2.0, 3.0, 4.0])
    treatment = np.array([2.0, 3.0, 4.0, 5.0])
    result = welch_ttest(control, treatment)
    expected_se = math.sqrt(control.var(ddof=1) / 4 + treatment.var(ddof=1) / 4)
    assert result.standard_error == pytest.approx(expected_se, rel=1e-12)


def test_welch_needs_two_observations_per_arm():
    with pytest.raises(ValueError, match="at least two"):
        welch_ttest(np.array([1.0]), np.array([1.0, 2.0]))


def test_identical_constant_arms_give_no_evidence():
    constant = np.full(50, 7.0)
    result = welch_ttest(constant, constant)
    assert result.p_value == 1.0
    assert not result.significant


# --- The shared result contract ---------------------------------------------


def test_corrected_verdict_overrides_the_raw_one():
    """Once BH has run, `significant` must follow the q-value, not the p-value."""
    result = two_proportion_ztest(1200, 30_000, 1_320, 30_000)
    assert result.significant_raw is True
    assert result.significant is True

    result.q_value = 0.20  # correction demoted it
    assert result.significant is False
    assert result.significant_raw is True  # the raw verdict is preserved, not overwritten


def test_result_serialises_for_the_api():
    result = two_proportion_ztest(1200, 30_000, 1_320, 30_000)
    payload = result.to_dict()
    assert payload["metric"] == "conversion_rate"
    assert "significant" in payload and "ci_excludes_zero" in payload
    assert isinstance(payload["p_value"], float)


def test_ci_excludes_zero_tracks_the_interval():
    clear = two_proportion_ztest(1000, 30_000, 1_400, 30_000)
    null = two_proportion_ztest(1200, 30_000, 1_205, 30_000)
    assert clear.ci_excludes_zero is True
    assert null.ci_excludes_zero is False


def test_result_is_constructible_directly():
    """The API layer builds these from stored rows, not only from the tests."""
    result = TestResult(
        metric="m", kind="proportion", control_n=10, treatment_n=10,
        control_value=0.1, treatment_value=0.2, absolute_effect=0.1,
        relative_effect=1.0, standard_error=0.05, ci_low=0.0, ci_high=0.2,
        statistic=2.0, p_value=0.04, alpha=0.05,
    )
    assert result.significant_raw is True
