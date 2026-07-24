"""Sample ratio mismatch: the check that decides whether a readout is publishable.

## Why this gates everything else

A 50/50 experiment that arrives 50.4/49.6 has not merely lost precision -- it has
lost the one property every other number on the readout depends on. Randomisation
is what licenses the causal claim; without it the two arms differ by an unknown
selection process as well as by the treatment, and no amount of correct
arithmetic downstream repairs that. The p-value is still computable. It is just
no longer about the treatment.

The failure mode is worse than it sounds because SRM is rarely random noise. It
is almost always a bug that is *itself correlated with the outcome*: a treatment
bundle that fails to load on slow connections drops exactly the users least
likely to convert, so the treatment arm looks better precisely because some of
its worst users never made it into the data. The bias points in the direction
that gets the feature shipped.

So `readout.py` refuses to emit metrics when this fires. A missing readout costs
a day. A confidently wrong readout ships a change that does nothing, and buys
the organisation a false belief it will act on for years.

## Why alpha is 0.001, not 0.05

This check runs on every experiment, every day. At alpha = 0.05 one experiment in
twenty gets blocked for nothing, teams learn the alarm is noise, and they route
around it -- at which point the guardrail is worse than useless, because it
provides false assurance. A genuine SRM is a bug, and bugs produce large
deviations: at n = 100k a true 52/48 split lands around chi-square 160, which is
p < 1e-36. The signal is enormous when it is real, so the threshold can be strict
enough that firing means something.
"""

from dataclasses import asdict, dataclass

from scipy.stats import chi2

# Strict by design -- see the module docstring.
SRM_ALPHA = 0.001


@dataclass
class SRMResult:
    observed: dict
    expected: dict
    chi_square: float
    p_value: float
    alpha: float
    fired: bool
    max_deviation_pct: float

    @property
    def verdict(self) -> str:
        return "SRM_DETECTED" if self.fired else "BALANCED"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["verdict"] = self.verdict
        return d


def srm_check(observed: dict, allocation: dict = None, alpha: float = SRM_ALPHA) -> SRMResult:
    """Chi-square goodness-of-fit on assignment counts.

    Args:
        observed: users actually assigned per arm, e.g. {"control": 29893, "treatment": 30107}.
        allocation: intended split, e.g. {"control": 0.5, "treatment": 0.5}.
            Defaults to an equal split across the observed arms.
        alpha: significance threshold. Defaults to 0.001, not 0.05.

    Returns an `SRMResult` whose `fired` flag is True when assignment looks broken.
    """
    if not observed:
        raise ValueError("no arms to check")
    if any(v < 0 for v in observed.values()):
        raise ValueError("assignment counts cannot be negative")

    total = sum(observed.values())
    if total == 0:
        raise ValueError("no users assigned")

    if allocation is None:
        allocation = {arm: 1 / len(observed) for arm in observed}
    if set(allocation) != set(observed):
        raise ValueError(
            f"allocation arms {sorted(allocation)} do not match observed arms {sorted(observed)}"
        )

    weight_total = sum(allocation.values())
    expected = {arm: total * w / weight_total for arm, w in allocation.items()}

    chi_square = sum((observed[a] - expected[a]) ** 2 / expected[a] for a in observed)
    dof = len(observed) - 1
    p_value = float(chi2.sf(chi_square, dof))

    max_deviation_pct = max(
        abs(observed[a] / total - expected[a] / total) * 100 for a in observed
    )

    return SRMResult(
        observed=dict(observed),
        expected={a: round(e, 2) for a, e in expected.items()},
        chi_square=float(chi_square),
        p_value=p_value,
        alpha=alpha,
        fired=p_value < alpha,
        max_deviation_pct=float(max_deviation_pct),
    )
