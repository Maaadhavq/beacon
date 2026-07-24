"""Benjamini-Hochberg correction for evaluating several metrics at once.

A readout that reports five metrics is running five tests. At alpha = 0.05 the
chance that at least one null metric trips is not 5% but about 23%, so a
dashboard with a handful of guardrails will show a spurious "significant" result
roughly one experiment in four -- and whichever one it is will look like a real
finding to the person reading it.

## Why BH rather than Bonferroni

Bonferroni controls the family-wise error rate: the probability of *any* false
positive. That is the right target when a single false positive is
catastrophic -- a drug trial, say. For a product experiment it is far too strict:
dividing alpha by five costs so much power that real effects stop being
detectable, and a guardrail nobody can ever trip is not a guardrail.

Benjamini-Hochberg controls the false discovery rate instead: the expected
*proportion* of flagged metrics that are false. That matches how a readout is
actually used. "Of the metrics I am about to act on, at most 5% are noise" is
the useful guarantee, and it keeps far more power than Bonferroni when several
metrics genuinely moved.

## The procedure

Sort the m p-values ascending. Reject the k largest-ranked hypotheses where
p_(k) <= (k/m) * alpha. The adjusted q-value for each is min over j >= k of
m * p_(j) / j, capped at 1 -- the cumulative minimum from the top enforces
monotonicity, so a metric can never end up with a smaller q-value than one that
had a smaller p-value.

Implemented directly rather than pulled from a library, and cross-checked in the
tests against `scipy.stats.false_discovery_control`. Twenty lines that get an
interviewer a real answer are worth more than an import.
"""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class BHResult:
    p_values: list
    q_values: list
    rejected: list
    alpha: float
    n_tests: int
    n_rejected: int
    critical_p: float  # largest p-value that survived; 0.0 when nothing did

    def to_dict(self) -> dict:
        return asdict(self)


def benjamini_hochberg(p_values, alpha: float = 0.05) -> BHResult:
    """Control the false discovery rate across a family of tests.

    Args:
        p_values: raw two-sided p-values, in the caller's metric order.
        alpha: target false discovery rate.

    Returns a `BHResult` whose `q_values` and `rejected` are in the *input*
    order, so they can be zipped straight back onto the metrics they came from.
    """
    p = np.asarray(list(p_values), dtype=float)
    if p.size == 0:
        raise ValueError("no p-values to correct")
    if np.any((p < 0) | (p > 1)) or np.any(np.isnan(p)):
        raise ValueError("p-values must be real numbers in [0, 1]")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")

    m = p.size
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    ranks = np.arange(1, m + 1)

    # q_(k) = min over j >= k of m * p_(j) / j. The reversed cumulative minimum
    # enforces monotonicity: a more extreme p-value can never get a worse q.
    raw_q = ranked * m / ranks
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)

    # Reject everything up to the largest k satisfying p_(k) <= (k/m) * alpha.
    passing = np.nonzero(ranked <= ranks / m * alpha)[0]
    cutoff = passing[-1] if passing.size else -1
    rejected_sorted = np.zeros(m, dtype=bool)
    if cutoff >= 0:
        rejected_sorted[: cutoff + 1] = True

    q_values = np.empty(m, dtype=float)
    rejected = np.empty(m, dtype=bool)
    q_values[order] = monotone_q
    rejected[order] = rejected_sorted

    return BHResult(
        p_values=[float(v) for v in p],
        q_values=[float(v) for v in q_values],
        rejected=[bool(v) for v in rejected],
        alpha=alpha,
        n_tests=m,
        n_rejected=int(rejected.sum()),
        critical_p=float(ranked[cutoff]) if cutoff >= 0 else 0.0,
    )
