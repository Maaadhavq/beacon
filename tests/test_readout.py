"""The readout orchestrator, tested end to end against generated ground truth.

This is the closest thing Beacon has to an integration test of the statistics
layer: it runs the real generator, pivots the real events, and checks that the
readout recovers the effect that was injected -- and, just as importantly, that
it refuses to produce one when randomisation is broken.
"""

import json
import math

import pandas as pd
import pytest

from beacon.generate.config import build_config
from beacon.generate.funnel import simulate
from beacon.stats.readout import PRIMARY_METRIC, build_readout, users_from_events


def readout_from_config(**overrides):
    cfg = build_config("tiny", **{"n_users": 60_000, "seed": 5, **overrides})
    sim = simulate(cfg)
    frame = users_from_events(sim.events, sim.users)
    return build_readout(frame, cfg.experiment_id, ground_truth=sim.ground_truth), cfg


@pytest.fixture(scope="module")
def readout():
    return readout_from_config()[0]


# --- The refusal contract ----------------------------------------------------


def test_a_broken_assignment_blocks_the_whole_readout():
    """Not flagged, not annotated -- withheld.

    A caution banner beside a favourable effect size loses to the effect size.
    Withholding the numbers is the only warning that cannot be skimmed past.
    """
    blocked, _ = readout_from_config(srm_skew=0.02, n_users=100_000)

    assert blocked.blocked
    assert blocked.verdict == "BLOCKED_SRM"
    assert blocked.metrics == []
    assert blocked.correction is None
    assert blocked.power is None
    # The diagnostics needed to *fix* it are still present.
    assert blocked.srm.fired
    assert blocked.srm.p_value < 0.001
    assert blocked.srm.observed and blocked.srm.expected


def test_a_healthy_assignment_produces_metrics(readout):
    assert not readout.blocked
    assert readout.srm.verdict == "BALANCED"
    assert readout.verdict in {"SIGNIFICANT", "NOT_SIGNIFICANT"}
    assert len(readout.metrics) >= 5


# --- Recovering the injected truth -------------------------------------------

def test_the_primary_metric_recovers_the_configured_rates(readout):
    cfg = build_config("tiny", n_users=60_000, seed=5)
    primary = readout.metric(PRIMARY_METRIC)

    assert primary.control_value == pytest.approx(cfg.control_rates["purchase"], abs=0.004)
    assert primary.treatment_value == pytest.approx(cfg.treatment_rates["purchase"], abs=0.004)
    assert primary.kind == "proportion"


def test_the_confidence_interval_covers_the_true_effect(readout):
    """The interval is only useful if it actually contains the truth."""
    primary = readout.metric(PRIMARY_METRIC)
    true_effect = readout.ground_truth["configured_absolute_lift"]["purchase"]
    assert primary.ci_low <= true_effect <= primary.ci_high


def test_guardrail_metrics_stay_null(readout):
    """Treatment touched only purchase, so nothing else may be called significant."""
    for name in ("click_rate", "signup_rate"):
        assert not readout.metric(name).significant, f"{name} should be null"


def test_every_metric_carries_an_interval_not_just_a_p_value(readout):
    for result in readout.metrics:
        assert result.ci_low < result.ci_high
        assert result.standard_error > 0
        assert 0 <= result.p_value <= 1


# --- Multiple comparisons ----------------------------------------------------


def test_correction_is_applied_across_the_whole_family(readout):
    assert readout.correction is not None
    assert readout.correction.n_tests == len(readout.metrics)
    for result, q_value in zip(readout.metrics, readout.correction.q_values):
        assert result.q_value == pytest.approx(q_value)
        assert result.q_value >= result.p_value  # correction can only be stricter


def test_the_corrected_verdict_is_the_one_reported(readout):
    for result in readout.metrics:
        assert result.significant == (result.q_value < result.alpha)


# --- CUPED -------------------------------------------------------------------


def test_cuped_reduces_variance_on_revenue_per_user(readout):
    result = readout.cuped["revenue_per_user"]
    assert result.variance_reduction_pct > 0
    assert result.variance_after < result.variance_before


def test_cuped_narrows_the_interval_without_moving_the_estimate(readout):
    """The payoff and the safety check, in one assertion pair."""
    raw = readout.metric("revenue_per_user")
    adjusted = readout.metric("revenue_per_user_cuped")

    raw_width = raw.ci_high - raw.ci_low
    adjusted_width = adjusted.ci_high - adjusted.ci_low
    assert adjusted_width < raw_width
    assert adjusted.absolute_effect == pytest.approx(raw.absolute_effect, abs=0.15)


# --- Power reporting ---------------------------------------------------------


def test_the_mde_is_always_reported(readout):
    """So a null result reads as 'no effect' or 'no power', never ambiguously."""
    assert readout.power is not None
    assert readout.power.absolute_mde > 0
    assert readout.power.relative_mde > 0


def test_at_this_sample_size_the_true_effect_is_below_the_mde(readout):
    """An honest self-assessment: 60k users cannot resolve a 0.2pp lift.

    Detecting it needs ~154k per arm. Reporting the MDE is what stops a null
    readout at demo scale from being misread as evidence of no effect.
    """
    true_effect = readout.ground_truth["configured_absolute_lift"]["purchase"]
    assert readout.power.absolute_mde > true_effect


# --- Interim looks -----------------------------------------------------------


def test_an_interim_readout_carries_the_sequential_boundary():
    frame = users_from_events(*_tiny_sim())
    interim = build_readout(frame, "exp", information_fraction=0.5, looks_taken=7)

    assert interim.verdict == "INTERIM"
    assert interim.peeking is not None
    assert interim.peeking.required_z > 1.96
    assert "50%" in interim.peeking.message


def test_a_complete_readout_carries_no_peeking_warning(readout):
    assert readout.information_fraction == 1.0
    assert readout.peeking is None


def _tiny_sim():
    sim = simulate(build_config("tiny", n_users=5_000, seed=9))
    return sim.events, sim.users


# --- Input contract ----------------------------------------------------------


def test_missing_columns_are_reported_clearly():
    with pytest.raises(ValueError, match="missing columns"):
        build_readout(pd.DataFrame({"user_id": ["u1"], "variant": ["control"]}), "exp")


def test_an_unexpected_variant_is_rejected():
    frame = users_from_events(*_tiny_sim())
    frame.loc[frame.index[0], "variant"] = "holdout"
    with pytest.raises(ValueError, match="unexpected variants"):
        build_readout(frame, "exp")


def test_an_empty_arm_is_rejected():
    frame = users_from_events(*_tiny_sim())
    frame = frame[frame["variant"] == "control"]
    with pytest.raises(ValueError, match="has no users"):
        build_readout(frame, "exp")


def test_pivoting_events_produces_a_nested_funnel():
    events, users = _tiny_sim()
    frame = users_from_events(events, users)

    assert len(frame) == len(users)
    assert not (frame["purchased"] & ~frame["signed_up"]).any()
    assert not (frame["signed_up"] & ~frame["clicked"]).any()
    assert (frame.loc[frame["purchased"], "revenue"] > 0).all()
    assert (frame.loc[~frame["purchased"], "revenue"] == 0).all()


# --- Serialisation -----------------------------------------------------------


def test_the_readout_serialises_to_strict_json(readout):
    """`allow_nan=False` is the whole point of this test.

    Python's default encoder happily emits `NaN` and `Infinity`, which are not
    valid JSON and which strict encoders -- including the one behind FastAPI --
    reject. An earlier version of this test used the permissive default and so
    passed while the HTTP endpoint returned a 500: a z-test carries infinite
    degrees of freedom, and relative effect is NaN when the control rate is zero.
    Serialising the way the server does is the only version of this test worth
    having.
    """
    payload = readout.to_dict()
    encoded = json.dumps(payload, allow_nan=False)  # raises on NaN/Infinity/numpy
    assert json.loads(encoded)["experiment_id"] == readout.experiment_id
    assert payload["srm"]["verdict"] == "BALANCED"
    assert len(payload["metrics"]) == len(readout.metrics)


def test_no_metric_carries_a_non_finite_number(readout):
    for metric in readout.metrics:
        for key, value in metric.to_dict().items():
            if isinstance(value, float):
                assert math.isfinite(value), f"{metric.metric}.{key} is {value}"


def test_a_z_test_reports_no_degrees_of_freedom(readout):
    """None, not infinity -- JSON cannot express the latter."""
    assert readout.metric("purchase_rate").degrees_of_freedom is None
    assert readout.metric("revenue_per_user").degrees_of_freedom > 0


def test_a_blocked_readout_also_serialises():
    blocked, _ = readout_from_config(srm_skew=0.02, n_users=100_000)
    payload = json.loads(json.dumps(blocked.to_dict(), allow_nan=False))
    assert payload["verdict"] == "BLOCKED_SRM"
    assert payload["metrics"] == []


def test_unknown_metric_lookup_is_an_error(readout):
    with pytest.raises(KeyError, match="no metric"):
        readout.metric("bounce_rate")
