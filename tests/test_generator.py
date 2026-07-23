"""The generator is Beacon's test oracle, so it gets tested first and hardest.

Every later claim -- that the estimators are unbiased, that CUPED reduces
variance, that peeking inflates false positives -- is measured against numbers
this module produces. If the generator does not actually inject the effect it
claims to inject, the entire statistics suite is confidently wrong.
"""

import math

import numpy as np
import pandas as pd
import pytest

from beacon.generate.config import FUNNEL_STEPS, ExperimentConfig, build_config
from beacon.generate.funnel import simulate


def binomial_se(p: float, n: int) -> float:
    return math.sqrt(p * (1 - p) / n)


@pytest.fixture(scope="module")
def sim():
    """One reasonably-sized run, shared across tests (generation is ~1s)."""
    return simulate(build_config("tiny", n_users=50_000, seed=7))


# --- The core claim: configured truth is realised truth ----------------------


@pytest.mark.parametrize("arm", ["control", "treatment"])
def test_realised_rates_match_configured_rates(sim, arm):
    """Within Monte Carlo error, the arm converts at exactly the rate we set.

    Tolerance is four standard errors of a binomial proportion, not an arbitrary
    epsilon -- so the test tightens automatically as the sample grows, and a
    genuine bias of even a fraction of a percent is caught.
    """
    truth = sim.ground_truth
    n_arm = truth["allocation"][arm]

    for step in FUNNEL_STEPS:
        configured = truth["configured_rates"][arm][step]
        realised = truth["realised_rates"][arm][step]
        if configured == 1.0:
            assert realised == 1.0
            continue
        tolerance = 4 * binomial_se(configured, n_arm)
        assert abs(realised - configured) < tolerance, (
            f"{arm}/{step}: configured {configured:.5f}, realised {realised:.5f}, "
            f"tolerance {tolerance:.5f}"
        )


def test_treatment_moves_only_the_purchase_step(sim):
    """The guardrail metrics must be genuinely null.

    This is what makes the Benjamini-Hochberg correction meaningful later: there
    is exactly one true effect among the metrics evaluated, so a correction that
    flags two is demonstrably over-calling.
    """
    truth = sim.ground_truth
    n_c = truth["allocation"]["control"]
    n_t = truth["allocation"]["treatment"]

    for step in ("click", "signup"):
        rate_c = truth["realised_rates"]["control"][step]
        rate_t = truth["realised_rates"]["treatment"][step]
        se_diff = math.sqrt(binomial_se(rate_c, n_c) ** 2 + binomial_se(rate_t, n_t) ** 2)
        assert abs(rate_t - rate_c) < 4 * se_diff, f"{step} should be null but moved"

    # ...while purchase moved in the direction, and by the magnitude, configured.
    lift = (
        truth["realised_rates"]["treatment"]["purchase"]
        - truth["realised_rates"]["control"]["purchase"]
    )
    assert lift > 0
    assert abs(lift - truth["configured_absolute_lift"]["purchase"]) < 0.004


def test_configured_lift_is_stated_unambiguously():
    cfg = ExperimentConfig()
    assert cfg.control_rates["purchase"] == 0.040
    assert cfg.treatment_rates["purchase"] == 0.042
    assert cfg.true_absolute_lift()["purchase"] == pytest.approx(0.002)
    assert cfg.true_relative_lift()["purchase"] == pytest.approx(0.05)


# --- Structural invariants ---------------------------------------------------


def test_funnel_nests(sim):
    """Nobody purchases without signing up, clicking, and viewing first."""
    by_user = sim.events.groupby("user_id")["event_type"].agg(set)
    for step, prerequisite in (("purchase", "signup"), ("signup", "click"), ("click", "view")):
        offenders = by_user[by_user.apply(lambda s, a=step, b=prerequisite: a in s and b not in s)]
        assert offenders.empty, f"{len(offenders)} users have {step} without {prerequisite}"


def test_events_are_in_causal_order_per_user(sim):
    """A click is never timestamped before its own view."""
    order = {step: i for i, step in enumerate(FUNNEL_STEPS)}
    df = sim.events.assign(rank=sim.events["event_type"].map(order))
    df = df.sort_values(["user_id", "rank"])
    deltas = df.groupby("user_id")["event_ts"].diff().dropna()
    assert (deltas > pd.Timedelta(0)).all()


def test_event_ids_are_unique_and_deterministic(sim):
    assert sim.events["event_id"].is_unique
    # Same seed, byte-identical output -- this is what makes the loader's
    # idempotency test meaningful rather than vacuous.
    again = simulate(build_config("tiny", n_users=50_000, seed=7))
    pd.testing.assert_frame_equal(sim.events, again.events)
    pd.testing.assert_frame_equal(sim.users, again.users)


def test_a_different_seed_gives_a_different_draw():
    a = simulate(build_config("tiny", seed=1))
    b = simulate(build_config("tiny", seed=2))
    assert a.ground_truth["realised_rates"] != b.ground_truth["realised_rates"]


def test_revenue_is_present_only_on_purchases(sim):
    purchases = sim.events[sim.events["event_type"] == "purchase"]
    others = sim.events[sim.events["event_type"] != "purchase"]
    assert purchases["revenue"].notna().all()
    assert (purchases["revenue"] > 0).all()
    assert others["revenue"].isna().all()


def test_every_event_carries_its_users_variant(sim):
    joined = sim.events.merge(sim.users[["user_id", "variant"]], on="user_id", suffixes=("", "_dim"))
    assert (joined["variant"] == joined["variant_dim"]).all()


def test_partition_dates_fall_inside_the_experiment_window(sim):
    cfg = sim.ground_truth["config"]
    start = pd.Timestamp(cfg["start_date"]).date()
    assert sim.events["dt"].min() >= start


# --- The covariate CUPED will depend on -------------------------------------


def test_pre_period_covariate_predicts_the_outcome(sim):
    """CUPED can only cut variance if the covariate genuinely sees the future.

    Asserted here rather than in the CUPED tests so that a broken *generator*
    reports as a broken generator, instead of masquerading as a broken estimator.
    """
    purchased = sim.events.loc[sim.events["event_type"] == "purchase", ["user_id", "revenue"]]
    users = sim.users.merge(purchased, on="user_id", how="left")
    users["converted"] = users["revenue"].notna().astype(int)

    binary_corr = users["pre_period_revenue"].corr(users["converted"])
    assert binary_corr > 0.05, f"covariate barely predicts conversion (r={binary_corr:.3f})"

    spenders = users[users["converted"] == 1]
    revenue_corr = np.log(spenders["pre_period_revenue"]).corr(np.log(spenders["revenue"]))
    assert revenue_corr > 0.25, f"covariate barely predicts spend (r={revenue_corr:.3f})"


# --- Deliberate breakage, for the SRM check to catch ------------------------


def test_srm_skew_produces_the_requested_imbalance():
    cfg = build_config("tiny", n_users=100_000, srm_skew=0.02, seed=3)
    truth = simulate(cfg).ground_truth
    n_t = truth["allocation"]["treatment"]
    share = n_t / cfg.n_users
    assert abs(share - 0.52) < 4 * binomial_se(0.52, cfg.n_users)


def test_default_allocation_is_balanced():
    cfg = build_config("tiny", n_users=100_000, seed=3)
    truth = simulate(cfg).ground_truth
    share = truth["allocation"]["treatment"] / cfg.n_users
    assert abs(share - 0.5) < 4 * binomial_se(0.5, cfg.n_users)


# --- Configuration validation ------------------------------------------------


def test_a_funnel_that_does_not_nest_is_rejected():
    cfg = ExperimentConfig(
        control_rates={"view": 1.0, "click": 0.10, "signup": 0.30, "purchase": 0.04}
    )
    with pytest.raises(ValueError, match="non-increasing"):
        simulate(cfg)


def test_an_impossible_allocation_is_rejected():
    with pytest.raises(ValueError, match="outside"):
        simulate(ExperimentConfig(n_users=10, srm_skew=0.9))


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError, match="unknown profile"):
        build_config("enormous")
