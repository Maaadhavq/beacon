"""CUPED: Controlled-experiment Using Pre-Experiment Data.

The idea in one line: most of the variance in a user's behaviour during an
experiment was already predictable *before* the experiment started, and variance
you can predict is variance you can subtract.

    Y_adjusted = Y - theta * (X - mean(X))       theta = Cov(Y, X) / Var(X)

X is a pre-experiment covariate -- what the user spent in the two weeks before
assignment. Subtracting its (centred) linear projection removes the component of
Y that X explains. The estimator stays unbiased, because X was measured before
randomisation and so has the same distribution in both arms; only the noise
around the effect shrinks. The variance falls by roughly corr(Y, X)^2, so a
covariate correlated 0.6 with the outcome buys about a 36% reduction -- which is
the same as running the experiment about 1.6x longer, for free.

## Two things that are easy to get wrong

**theta must be estimated on pooled data.** Fitting it per arm lets theta absorb
part of the treatment effect, which biases the very quantity being measured.
Beacon pools both arms, so theta knows nothing about who was treated.

**X must be strictly pre-experiment.** Any covariate measured after assignment
can itself have been changed by the treatment; conditioning on it reintroduces
exactly the selection bias randomisation was there to remove. `pre_period_revenue`
is measured before assignment by construction -- that is not an incidental
property of the generator, it is the requirement.

## Where CUPED actually pays

On a continuous metric like revenue per user, reductions of 30-50% are routine.
On a binary conversion metric the ceiling is much lower: the variance of a
Bernoulli is fixed by its mean, and a continuous covariate can only explain so
much of it, so single-digit to low-double-digit reductions are typical and
honest. Beacon reports the achieved reduction per metric rather than quoting one
headline number, because quoting the revenue figure next to a conversion metric
would be a quiet lie.
"""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class CupedResult:
    theta: float
    correlation: float
    variance_before: float
    variance_after: float
    variance_reduction_pct: float
    covariate_mean: float

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_theta(outcome: np.ndarray, covariate: np.ndarray) -> float:
    """theta = Cov(Y, X) / Var(X), the OLS slope of Y on X."""
    outcome = np.asarray(outcome, dtype=float)
    covariate = np.asarray(covariate, dtype=float)
    var_x = covariate.var(ddof=1)
    if var_x == 0:
        # A constant covariate explains nothing; theta = 0 makes CUPED a no-op
        # rather than a division by zero.
        return 0.0
    return float(np.cov(outcome, covariate, ddof=1)[0, 1] / var_x)


def cuped_adjust(
    control_outcome: np.ndarray,
    control_covariate: np.ndarray,
    treatment_outcome: np.ndarray,
    treatment_covariate: np.ndarray,
):
    """Apply CUPED to both arms with a single pooled theta.

    Returns:
        (adjusted_control, adjusted_treatment, CupedResult)

    The adjusted series are re-centred on the pooled covariate mean, so they keep
    the same units and roughly the same level as the raw outcome. That matters
    for the readout: an adjusted revenue-per-user of 1.71 is still rupees, and
    still comparable to the unadjusted 1.73 printed beside it.
    """
    y_c = np.asarray(control_outcome, dtype=float)
    x_c = np.asarray(control_covariate, dtype=float)
    y_t = np.asarray(treatment_outcome, dtype=float)
    x_t = np.asarray(treatment_covariate, dtype=float)

    if y_c.size != x_c.size or y_t.size != x_t.size:
        raise ValueError("outcome and covariate must be the same length within an arm")
    if y_c.size < 2 or y_t.size < 2:
        raise ValueError("CUPED needs at least two observations per arm")

    y_pooled = np.concatenate([y_c, y_t])
    x_pooled = np.concatenate([x_c, x_t])

    theta = estimate_theta(y_pooled, x_pooled)
    x_mean = float(x_pooled.mean())

    adjusted_c = y_c - theta * (x_c - x_mean)
    adjusted_t = y_t - theta * (x_t - x_mean)

    var_before = float(y_pooled.var(ddof=1))
    var_after = float(np.concatenate([adjusted_c, adjusted_t]).var(ddof=1))
    reduction = 100.0 * (1 - var_after / var_before) if var_before > 0 else 0.0

    std_x = x_pooled.std(ddof=1)
    std_y = y_pooled.std(ddof=1)
    correlation = (
        float(np.corrcoef(y_pooled, x_pooled)[0, 1]) if std_x > 0 and std_y > 0 else 0.0
    )

    result = CupedResult(
        theta=theta,
        correlation=correlation,
        variance_before=var_before,
        variance_after=var_after,
        variance_reduction_pct=float(reduction),
        covariate_mean=x_mean,
    )
    return adjusted_c, adjusted_t, result
