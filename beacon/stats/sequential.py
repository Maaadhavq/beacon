"""Sequential testing: why watching a live experiment breaks it, and what to do.

## The problem

A fixed-sample test promises that if there is no effect, it will call one anyway
at most 5% of the time. That promise is about *one* test, on *one* dataset, at
*one* moment. Checking a running experiment every morning for a fortnight is not
one test -- it is fourteen, on nested data, and the guarantee does not survive:
you stop the first morning the line crosses 0.05, and there are fourteen chances
for a random walk to wander across a line it was only ever going to be under 95%
of the time at a single point.

Simulated in `beacon.stats.simulation`, fourteen daily looks at alpha = 0.05 push
the false-positive rate to roughly 15-20% under a true null. Roughly one in six
of the experiments a team "wins" this way won a coin toss. The looks are heavily
correlated -- today's data contains yesterday's -- so the inflation is far below
the 1 - 0.95^14 = 51% an independence assumption predicts, but it is still three
to four times the rate anyone believes they are running at.

## The fix

Spend the error budget across the looks instead of paying it in full at each one.
The Lan-DeMets alpha-spending formulation of the O'Brien-Fleming boundary uses

    alpha*(t) = 2 * (1 - Phi( z_(alpha/2) / sqrt(t) ))

where t is the information fraction (users so far / users planned). This is
deliberately miserly early -- at t = 0.1 it has spent about 1e-6 of the budget,
so an early peek needs overwhelming evidence -- and relaxes to the ordinary
critical value at t = 1. That shape matches how people actually want to behave:
stop early only for something unmissable, otherwise run the experiment as planned.

Beacon converts the *increments* of that spending function into per-look nominal
alphas. Ignoring the correlation between looks makes the procedure conservative,
so the realised false-positive rate comes in at or a little below alpha rather
than exactly on it. That is the right direction to err for a guardrail, and it
is stated here rather than hidden: a boundary that solved the correlated
multivariate-normal integral exactly would recover a little power, at the cost
of machinery that is hard to justify in review.

## The guardrail Beacon actually enforces

`readout.py` attaches a `PeekingWarning` whenever a readout is produced before
the planned sample is in. The warning carries the boundary the test would have
to clear at the current information fraction, so the reader sees both the
uncorrected verdict and what it would take to act on it today.
"""

import math
from dataclasses import asdict, dataclass, field

from scipy.stats import norm


@dataclass
class Look:
    index: int
    information_fraction: float
    cumulative_alpha_spent: float
    incremental_alpha: float
    z_boundary: float
    z_statistic: float = None
    crossed: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PeekingWarning:
    """Attached to any readout produced before the planned sample is complete."""

    information_fraction: float
    looks_taken: int
    naive_alpha: float
    required_z: float
    required_p_value: float
    message: str = field(init=False)

    def __post_init__(self):
        self.message = (
            f"Interim readout at {self.information_fraction:.0%} of planned sample "
            f"(look {self.looks_taken}). Reading a running experiment at the "
            f"uncorrected alpha={self.naive_alpha} inflates the false-positive rate "
            f"well above it. To stop now, the test must clear |z| > "
            f"{self.required_z:.2f} (p < {self.required_p_value:.2e}), not "
            f"p < {self.naive_alpha}."
        )

    def to_dict(self) -> dict:
        return asdict(self)


def obf_alpha_spent(information_fraction: float, alpha: float = 0.05) -> float:
    """Cumulative alpha spent by information fraction t under Lan-DeMets O'Brien-Fleming."""
    if not 0 < information_fraction <= 1:
        raise ValueError(f"information fraction must lie in (0, 1], got {information_fraction}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    z_alpha = norm.isf(alpha / 2)
    return float(2 * norm.sf(z_alpha / math.sqrt(information_fraction)))


def obf_boundaries(information_fractions, alpha: float = 0.05) -> list:
    """Per-look nominal alphas and z boundaries for a planned schedule of looks.

    `information_fractions` must be increasing and end at or before 1.0.
    """
    fractions = list(information_fractions)
    if not fractions:
        raise ValueError("need at least one look")
    if any(b <= a for a, b in zip(fractions, fractions[1:])):
        raise ValueError("information fractions must be strictly increasing")

    looks = []
    previous_spend = 0.0
    for i, t in enumerate(fractions, start=1):
        cumulative = obf_alpha_spent(t, alpha)
        incremental = max(cumulative - previous_spend, 0.0)
        # A zero increment (possible at very small t through floating point)
        # would give an infinite boundary; clamp so the look is simply unusable.
        z_boundary = float(norm.isf(incremental / 2)) if incremental > 0 else float("inf")
        looks.append(
            Look(
                index=i,
                information_fraction=float(t),
                cumulative_alpha_spent=float(cumulative),
                incremental_alpha=float(incremental),
                z_boundary=z_boundary,
            )
        )
        previous_spend = cumulative
    return looks


def sequential_decision(z_statistics, information_fractions, alpha: float = 0.05) -> dict:
    """Evaluate a sequence of interim z statistics against O'Brien-Fleming boundaries.

    Returns the full schedule plus the index of the first look that crossed, if
    any. Stopping is at the *first* crossing: a procedure that keeps looking
    after it has decided is back to the problem this module exists to solve.
    """
    z_statistics = list(z_statistics)
    looks = obf_boundaries(information_fractions, alpha)
    if len(z_statistics) != len(looks):
        raise ValueError("need one z statistic per planned look")

    stopped_at = None
    for look, z in zip(looks, z_statistics):
        look.z_statistic = float(z)
        if stopped_at is None and abs(z) > look.z_boundary:
            look.crossed = True
            stopped_at = look.index

    return {
        "alpha": alpha,
        "looks": [look.to_dict() for look in looks],
        "stopped_at_look": stopped_at,
        "significant": stopped_at is not None,
        "total_alpha_spent": looks[-1].cumulative_alpha_spent,
    }


def peeking_warning(
    information_fraction: float, looks_taken: int, alpha: float = 0.05
) -> PeekingWarning:
    """Build the warning attached to an interim readout."""
    required_z = norm.isf(obf_alpha_spent(information_fraction, alpha) / 2)
    return PeekingWarning(
        information_fraction=float(information_fraction),
        looks_taken=int(looks_taken),
        naive_alpha=alpha,
        required_z=float(required_z),
        required_p_value=float(2 * norm.sf(required_z)),
    )
