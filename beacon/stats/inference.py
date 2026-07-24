"""Hypothesis tests for the two metric families Beacon reports.

Binary metrics (did the user purchase?) get a two-proportion z-test. Continuous
metrics (how much did they spend?) get Welch's t-test. Both return a confidence
interval, not just a p-value, because a p-value alone cannot answer the question
a product manager is actually asking. "p = 0.03" says an effect probably exists;
"+0.21pp, 95% CI [0.02, 0.40]" says how big it might be, and whether the
plausible range includes effects too small to bother shipping.
"""

import math
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.stats import norm, t as student_t


def _json_float(value):
    """A builtin float, or None when the value has no JSON representation."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


@dataclass
class TestResult:
    """One metric, one comparison, everything needed to act on it."""

    # Stops pytest from trying to collect this as a test class on name alone.
    __test__ = False

    metric: str
    kind: str  # "proportion" | "continuous"
    control_n: int
    treatment_n: int
    control_value: float
    treatment_value: float
    absolute_effect: float
    relative_effect: float
    standard_error: float
    ci_low: float
    ci_high: float
    statistic: float
    p_value: float
    alpha: float
    # None for a z-test, which has no degrees of freedom. Not `inf`: JSON has no
    # way to express infinity, and a readout that cannot be serialised is a
    # readout that cannot be served.
    degrees_of_freedom: float = None
    # Filled in by the Benjamini-Hochberg pass once the full metric set is known.
    q_value: float = None
    significant_raw: bool = field(init=False)

    def __post_init__(self):
        # Normalise every numeric field to a builtin, JSON-expressible float.
        #
        # Two distinct hazards, both of which only bite once a readout is served
        # over HTTP. SciPy returns numpy scalars, which propagate into numpy
        # bools through comparisons and are not JSON-encodable. And several
        # fields are legitimately non-finite -- a z-test has infinite degrees of
        # freedom, and relative effect is NaN when the control rate is zero --
        # which `json.dumps` quietly emits as `Infinity` and `NaN`, tokens that
        # are not valid JSON and that strict encoders such as the one behind
        # FastAPI reject outright. Non-finite becomes null.
        for field_name in (
            "control_value", "treatment_value", "absolute_effect", "relative_effect",
            "standard_error", "ci_low", "ci_high", "statistic", "p_value",
            "degrees_of_freedom",
        ):
            setattr(self, field_name, _json_float(getattr(self, field_name)))
        self.alpha = float(self.alpha)
        self.control_n = int(self.control_n)
        self.treatment_n = int(self.treatment_n)
        self.significant_raw = bool(self.p_value is not None and self.p_value < self.alpha)

    @property
    def significant(self) -> bool:
        """Significance after multiple-comparison correction, when available.

        Deliberately prefers the corrected verdict: with five metrics on the
        dashboard, the uncorrected one is the wrong number to act on.
        """
        if self.q_value is None:
            return self.significant_raw
        return bool(self.q_value < self.alpha)

    @property
    def ci_excludes_zero(self) -> bool:
        return bool(self.ci_low > 0 or self.ci_high < 0)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["significant"] = self.significant
        d["ci_excludes_zero"] = self.ci_excludes_zero
        return d


def two_proportion_ztest(
    control_successes: int,
    control_n: int,
    treatment_successes: int,
    treatment_n: int,
    alpha: float = 0.05,
    metric: str = "conversion_rate",
) -> TestResult:
    """Two-sided z-test on a difference of proportions.

    Note the deliberate asymmetry between the test statistic and the interval:

    * The **statistic uses the pooled proportion**. Under the null the two arms
      share a single true rate, so pooling is the most efficient estimate of the
      standard error *under the hypothesis being tested*.
    * The **interval uses unpooled variances**. A confidence interval describes
      the effect without assuming the null is true, so pooling there would
      quietly assume away the very thing being estimated.

    Using one variance estimate for both is a common shortcut. It makes the
    p-value and the interval mutually inconsistent at the boundary -- you can
    get p < 0.05 with an interval containing zero -- which is exactly the kind
    of thing that destroys trust in a readout.
    """
    if control_n <= 0 or treatment_n <= 0:
        raise ValueError("both arms need at least one user")
    if not 0 <= control_successes <= control_n or not 0 <= treatment_successes <= treatment_n:
        raise ValueError("successes must lie between 0 and n")

    p_c = control_successes / control_n
    p_t = treatment_successes / treatment_n
    diff = p_t - p_c

    p_pool = (control_successes + treatment_successes) / (control_n + treatment_n)
    se_pooled = math.sqrt(p_pool * (1 - p_pool) * (1 / control_n + 1 / treatment_n))
    se_unpooled = math.sqrt(p_c * (1 - p_c) / control_n + p_t * (1 - p_t) / treatment_n)

    if se_pooled == 0:
        # Both arms all-zero or all-one: no variation, so no evidence either way.
        z, p_value = 0.0, 1.0
    else:
        z = diff / se_pooled
        p_value = 2 * norm.sf(abs(z))

    z_crit = norm.isf(alpha / 2)
    return TestResult(
        metric=metric,
        kind="proportion",
        control_n=control_n,
        treatment_n=treatment_n,
        control_value=p_c,
        treatment_value=p_t,
        absolute_effect=diff,
        relative_effect=(diff / p_c) if p_c else float("nan"),
        standard_error=se_unpooled,
        ci_low=diff - z_crit * se_unpooled,
        ci_high=diff + z_crit * se_unpooled,
        statistic=float(z),
        p_value=float(p_value),
        alpha=alpha,
    )


def welch_ttest(
    control: np.ndarray,
    treatment: np.ndarray,
    alpha: float = 0.05,
    metric: str = "continuous_metric",
) -> TestResult:
    """Welch's t-test: unequal variances assumed, which is the honest default.

    Student's pooled t-test assumes both arms share a variance. For revenue that
    assumption is usually false and asymmetrically dangerous: a treatment that
    lifts spend almost always widens its spread too, and pooling then understates
    the standard error and overstates significance. Welch costs a little power
    when variances genuinely are equal and protects the false-positive rate when
    they are not, so it is the right default for a platform that has to be
    trustworthy across metrics it has never seen.

    Degrees of freedom come from the Welch-Satterthwaite approximation.
    """
    control = np.asarray(control, dtype=float)
    treatment = np.asarray(treatment, dtype=float)
    n_c, n_t = control.size, treatment.size
    if n_c < 2 or n_t < 2:
        raise ValueError("Welch's t-test needs at least two observations per arm")

    m_c, m_t = control.mean(), treatment.mean()
    # ddof=1: sample variance. With ddof=0 the standard error is biased low and
    # every p-value comes out slightly too small.
    v_c, v_t = control.var(ddof=1), treatment.var(ddof=1)
    diff = m_t - m_c

    se = math.sqrt(v_c / n_c + v_t / n_t)
    if se == 0:
        t_stat, df, p_value = 0.0, float(n_c + n_t - 2), 1.0
    else:
        t_stat = diff / se
        df = (v_c / n_c + v_t / n_t) ** 2 / (
            (v_c / n_c) ** 2 / (n_c - 1) + (v_t / n_t) ** 2 / (n_t - 1)
        )
        p_value = 2 * student_t.sf(abs(t_stat), df)

    t_crit = student_t.isf(alpha / 2, df)
    return TestResult(
        metric=metric,
        kind="continuous",
        control_n=n_c,
        treatment_n=n_t,
        control_value=float(m_c),
        treatment_value=float(m_t),
        absolute_effect=float(diff),
        relative_effect=float(diff / m_c) if m_c else float("nan"),
        standard_error=se,
        ci_low=float(diff - t_crit * se),
        ci_high=float(diff + t_crit * se),
        statistic=float(t_stat),
        p_value=float(p_value),
        alpha=alpha,
        degrees_of_freedom=float(df),
    )
