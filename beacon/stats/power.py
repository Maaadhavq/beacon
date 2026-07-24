"""Minimum detectable effect and sample size for binary metrics.

The single most useful thing this module does is let someone ask, *before*
running an experiment, whether it can possibly answer their question. A team
with 20,000 users a week and a 4% baseline cannot detect a 5% relative lift in a
fortnight -- they would need roughly 154,000 users per arm. Knowing that in
advance turns a wasted month into a different plan: pick a bigger swing, use a
proxy metric, or run for a quarter.

Run *afterwards*, the same calculation is the honest way to read a null result.
"We saw no effect" and "we could not have seen this effect" are very different
statements, and only the MDE distinguishes them. A non-significant readout on an
underpowered test is not evidence of no effect; it is an absence of evidence.
"""

import math
from dataclasses import asdict, dataclass

from scipy.stats import norm


@dataclass
class PowerResult:
    baseline_rate: float
    n_per_arm: int
    alpha: float
    power: float
    absolute_mde: float
    relative_mde: float

    def to_dict(self) -> dict:
        return asdict(self)


def _validate(baseline_rate: float, alpha: float, power: float) -> None:
    if not 0 < baseline_rate < 1:
        raise ValueError(f"baseline_rate must lie in (0, 1), got {baseline_rate}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if not 0 < power < 1:
        raise ValueError(f"power must lie in (0, 1), got {power}")


def required_sample_size(
    baseline_rate: float,
    absolute_effect: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Users per arm needed to detect `absolute_effect` at the given power.

    Uses the unequal-variance form

        n = [ z_(alpha/2) * sqrt(2 * p_bar * q_bar)
              + z_beta * sqrt(p1*q1 + p2*q2) ]^2 / delta^2

    which keeps the two variance regimes straight: the critical value is set
    under the null (where both arms share the pooled rate p_bar), while the power
    term is evaluated under the alternative (where they do not). The commonly
    seen simplification that uses 2*p*(1-p) in both places understates the
    requirement for large effects.
    """
    _validate(baseline_rate, alpha, power)
    if absolute_effect == 0:
        raise ValueError("cannot size an experiment for a zero effect")

    delta = abs(absolute_effect)
    p1 = baseline_rate
    p2 = baseline_rate + absolute_effect
    if not 0 < p2 < 1:
        raise ValueError(f"baseline {p1} plus effect {absolute_effect} leaves (0, 1)")

    p_bar = (p1 + p2) / 2
    z_alpha = norm.isf(alpha / 2)
    z_beta = norm.ppf(power)

    numerator = (
        z_alpha * math.sqrt(2 * p_bar * (1 - p_bar))
        + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2
    return int(math.ceil(numerator / delta**2))


def mde_binary(
    baseline_rate: float,
    n_per_arm: int,
    alpha: float = 0.05,
    power: float = 0.80,
) -> PowerResult:
    """Smallest absolute effect detectable at `power`, given the traffic on hand.

    This inverts `required_sample_size`, which has no closed form: the effect
    appears inside p2 and p_bar as well as in delta. Fixed-point iteration from
    the equal-variance approximation converges in a handful of passes, and the
    result is asserted against `required_sample_size` in the tests -- the two
    functions have to agree or one of them is wrong.
    """
    _validate(baseline_rate, alpha, power)
    if n_per_arm < 2:
        raise ValueError("need at least two users per arm")

    z_alpha = norm.isf(alpha / 2)
    z_beta = norm.ppf(power)
    p1 = baseline_rate

    # Seed with the equal-variance approximation, then refine.
    delta = (z_alpha + z_beta) * math.sqrt(2 * p1 * (1 - p1) / n_per_arm)
    for _ in range(64):
        p2 = min(max(p1 + delta, 1e-12), 1 - 1e-12)
        p_bar = (p1 + p2) / 2
        updated = (
            z_alpha * math.sqrt(2 * p_bar * (1 - p_bar))
            + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
        ) / math.sqrt(n_per_arm)
        if abs(updated - delta) < 1e-12:
            delta = updated
            break
        delta = updated

    return PowerResult(
        baseline_rate=p1,
        n_per_arm=int(n_per_arm),
        alpha=alpha,
        power=power,
        absolute_mde=float(delta),
        relative_mde=float(delta / p1),
    )


def achieved_power(
    baseline_rate: float,
    absolute_effect: float,
    n_per_arm: int,
    alpha: float = 0.05,
) -> float:
    """Probability of detecting `absolute_effect` with the sample actually collected."""
    _validate(baseline_rate, alpha, 0.5)
    if n_per_arm < 2:
        raise ValueError("need at least two users per arm")

    delta = abs(absolute_effect)
    if delta == 0:
        return alpha  # under the null, "detection" happens at exactly the alpha rate

    p1 = baseline_rate
    p2 = baseline_rate + absolute_effect
    if not 0 < p2 < 1:
        raise ValueError(f"baseline {p1} plus effect {absolute_effect} leaves (0, 1)")

    p_bar = (p1 + p2) / 2
    z_alpha = norm.isf(alpha / 2)

    numerator = delta * math.sqrt(n_per_arm) - z_alpha * math.sqrt(2 * p_bar * (1 - p_bar))
    denominator = math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return float(norm.cdf(numerator / denominator))
