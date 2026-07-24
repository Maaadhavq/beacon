"""The readout: every check, in the order that makes the result trustworthy.

The ordering is the design. SRM is evaluated first and, if it fires, **no metrics
are computed at all** -- not computed-and-flagged, not computed-with-a-warning.
The refusal is the feature. A readout that shows numbers alongside a caution
banner will be read as numbers; the banner loses to the effect size every time,
especially when the effect size is one somebody wanted. Withholding them is the
only warning that cannot be skimmed past.

After that gate:

1. Each metric is tested on its own -- two-proportion z for binary, Welch for
   continuous.
2. CUPED runs on the continuous metrics, using the pre-experiment covariate.
3. Benjamini-Hochberg corrects across the whole family, and the corrected verdict
   is what `TestResult.significant` reports from then on.
4. If the experiment is still running, a peeking warning is attached carrying the
   sequential boundary the test would actually have to clear today.
5. The MDE for the primary metric is always reported, so a null result can be
   read as "no effect" or "no power" rather than being left ambiguous.

## Metric definitions, and one deliberate caveat

Binary rates use an **intent-to-treat** denominator: purchases divided by
everyone assigned, not by everyone who reached the checkout page. Conditioning on
having reached a later funnel step conditions on a post-treatment variable, which
reintroduces exactly the selection bias randomisation removed.

`avg_order_value` is the one metric that breaks that rule, because it is only
defined for users who purchased. It is reported as a guardrail and labelled
`conditioned_on_outcome`, because if the treatment changes *who* buys then its
two arms are no longer comparable populations. It answers "did baskets get
smaller?" and must not be read as a causal effect on spend -- `revenue_per_user`
is the metric for that.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from beacon.stats.assignment import SRM_ALPHA, SRMResult, srm_check
from beacon.stats.correction import BHResult, benjamini_hochberg
from beacon.stats.cuped import cuped_adjust
from beacon.stats.inference import TestResult, two_proportion_ztest, welch_ttest
from beacon.stats.power import PowerResult, mde_binary
from beacon.stats.sequential import PeekingWarning, peeking_warning

PRIMARY_METRIC = "purchase_rate"
CONTROL, TREATMENT = "control", "treatment"

# metric name -> boolean column on the user frame
BINARY_METRICS = {
    "purchase_rate": "purchased",
    "signup_rate": "signed_up",
    "click_rate": "clicked",
}

REQUIRED_COLUMNS = {
    "user_id", "variant", "clicked", "signed_up", "purchased",
    "revenue", "pre_period_revenue",
}


@dataclass
class Readout:
    experiment_id: str
    verdict: str
    generated_at: str
    n_users: int
    allocation: dict
    srm: SRMResult
    alpha: float
    primary_metric: str = PRIMARY_METRIC
    metrics: list = field(default_factory=list)
    cuped: dict = field(default_factory=dict)
    correction: BHResult = None
    peeking: PeekingWarning = None
    power: PowerResult = None
    information_fraction: float = 1.0
    ground_truth: dict = None

    @property
    def blocked(self) -> bool:
        return self.verdict == "BLOCKED_SRM"

    def metric(self, name: str) -> TestResult:
        for result in self.metrics:
            if result.metric == name:
                return result
        raise KeyError(f"no metric {name!r} in this readout")

    def to_dict(self) -> dict:
        return {
            "experiment_id": self.experiment_id,
            "verdict": self.verdict,
            "generated_at": self.generated_at,
            "n_users": self.n_users,
            "allocation": self.allocation,
            "alpha": self.alpha,
            "primary_metric": self.primary_metric,
            "information_fraction": self.information_fraction,
            "srm": self.srm.to_dict(),
            "metrics": [m.to_dict() for m in self.metrics],
            "cuped": {k: v.to_dict() for k, v in self.cuped.items()},
            "correction": self.correction.to_dict() if self.correction else None,
            "peeking": self.peeking.to_dict() if self.peeking else None,
            "power": self.power.to_dict() if self.power else None,
            "ground_truth": self.ground_truth,
        }


def _validate(users: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(users.columns)
    if missing:
        raise ValueError(f"user frame is missing columns: {sorted(missing)}")
    unknown = set(users["variant"].unique()) - {CONTROL, TREATMENT}
    if unknown:
        raise ValueError(f"unexpected variants: {sorted(unknown)}")
    for arm in (CONTROL, TREATMENT):
        if not (users["variant"] == arm).any():
            raise ValueError(f"arm {arm!r} has no users")


def build_readout(
    users: pd.DataFrame,
    experiment_id: str,
    alpha: float = 0.05,
    allocation: dict = None,
    information_fraction: float = 1.0,
    looks_taken: int = 1,
    ground_truth: dict = None,
    srm_alpha: float = SRM_ALPHA,
) -> Readout:
    """Compute a full readout from one row per assigned user.

    Args:
        users: one row per assigned user, with columns
            `user_id`, `variant`, `clicked`, `signed_up`, `purchased`,
            `revenue` (0.0 for non-purchasers), `pre_period_revenue`.
        experiment_id: identifier echoed back in the payload.
        alpha: significance level for the metric tests.
        allocation: intended split, e.g. {"control": 0.5, "treatment": 0.5}.
        information_fraction: users so far / users planned. Below 1.0 attaches
            a peeking warning and the sequential boundary that applies today.
        ground_truth: optional simulation truth, echoed for comparison. Present
            only for generated data; a real experiment has none.
    """
    _validate(users)

    control = users[users["variant"] == CONTROL]
    treatment = users[users["variant"] == TREATMENT]
    counts = {CONTROL: len(control), TREATMENT: len(treatment)}

    srm = srm_check(counts, allocation, alpha=srm_alpha)
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")

    # The gate. Nothing downstream runs if randomisation is broken.
    if srm.fired:
        return Readout(
            experiment_id=experiment_id,
            verdict="BLOCKED_SRM",
            generated_at=now,
            n_users=len(users),
            allocation=counts,
            srm=srm,
            alpha=alpha,
            information_fraction=information_fraction,
            ground_truth=ground_truth,
        )

    metrics = []
    for name, column in BINARY_METRICS.items():
        metrics.append(
            two_proportion_ztest(
                control_successes=int(control[column].sum()),
                control_n=len(control),
                treatment_successes=int(treatment[column].sum()),
                treatment_n=len(treatment),
                alpha=alpha,
                metric=name,
            )
        )

    cuped_results = {}

    # Revenue per assigned user: the intent-to-treat continuous metric, zeros
    # included. This is where CUPED earns its keep.
    revenue_c = control["revenue"].fillna(0.0).to_numpy(dtype=float)
    revenue_t = treatment["revenue"].fillna(0.0).to_numpy(dtype=float)
    metrics.append(welch_ttest(revenue_c, revenue_t, alpha=alpha, metric="revenue_per_user"))

    covariate_c = control["pre_period_revenue"].to_numpy(dtype=float)
    covariate_t = treatment["pre_period_revenue"].to_numpy(dtype=float)
    adjusted_c, adjusted_t, cuped_result = cuped_adjust(
        revenue_c, covariate_c, revenue_t, covariate_t
    )
    cuped_results["revenue_per_user"] = cuped_result
    metrics.append(
        welch_ttest(adjusted_c, adjusted_t, alpha=alpha, metric="revenue_per_user_cuped")
    )

    # Average order value: purchasers only. See the module docstring for why this
    # is a guardrail rather than a causal estimate.
    aov_c = control.loc[control["purchased"], "revenue"].to_numpy(dtype=float)
    aov_t = treatment.loc[treatment["purchased"], "revenue"].to_numpy(dtype=float)
    if aov_c.size >= 2 and aov_t.size >= 2:
        metrics.append(welch_ttest(aov_c, aov_t, alpha=alpha, metric="avg_order_value"))

    # Correct across the whole family, then let each result report the corrected
    # verdict rather than its own raw p-value.
    correction = benjamini_hochberg([m.p_value for m in metrics], alpha=alpha)
    for result, q_value in zip(metrics, correction.q_values):
        result.q_value = q_value

    primary = next(m for m in metrics if m.metric == PRIMARY_METRIC)
    power = mde_binary(
        baseline_rate=primary.control_value or 1e-6,
        n_per_arm=max(min(counts.values()), 2),
        alpha=alpha,
    )

    warning = None
    if information_fraction < 1.0:
        warning = peeking_warning(information_fraction, looks_taken, alpha)

    verdict = "SIGNIFICANT" if primary.significant else "NOT_SIGNIFICANT"
    if warning is not None:
        # An interim look cannot claim significance on the fixed-sample rule.
        verdict = "INTERIM"

    return Readout(
        experiment_id=experiment_id,
        verdict=verdict,
        generated_at=now,
        n_users=len(users),
        allocation=counts,
        srm=srm,
        alpha=alpha,
        metrics=metrics,
        cuped=cuped_results,
        correction=correction,
        peeking=warning,
        power=power,
        information_fraction=information_fraction,
        ground_truth=ground_truth,
    )


def users_from_events(events: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    """Pivot an event stream plus a user dimension into the readout's input shape.

    Kept here rather than in the warehouse layer so the readout's contract is
    testable without a database -- Phase 3's repository produces the same frame
    from SQL, and both are checked against this shape.
    """
    purchases = (
        events[events["event_type"] == "purchase"]
        .groupby("user_id", as_index=False)["revenue"]
        .sum()
    )
    reached = {
        step: set(events.loc[events["event_type"] == step, "user_id"])
        for step in ("click", "signup", "purchase")
    }

    frame = users.merge(purchases, on="user_id", how="left")
    frame["revenue"] = frame["revenue"].fillna(0.0)
    frame["clicked"] = frame["user_id"].isin(reached["click"])
    frame["signed_up"] = frame["user_id"].isin(reached["signup"])
    frame["purchased"] = frame["user_id"].isin(reached["purchase"])
    if "pre_period_revenue" not in frame:
        frame["pre_period_revenue"] = np.zeros(len(frame))
    return frame
