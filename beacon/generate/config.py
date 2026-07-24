"""Ground-truth knobs for the synthetic experiment.

Everything the estimators are later asked to recover is *configured here first*.
That is the whole point: because the true effect is known before a single event
is generated, `beacon.stats` has a verifiable correct answer rather than a
plausible-looking one. A statistics layer you cannot check is decoration.

Rates are expressed as **unconditional, per-assigned-user** probabilities, not
as step-to-step conversion rates. `purchase: 0.040` means 4.0% of everyone
assigned to the arm purchases -- not 4.0% of those who signed up. This matches
the intent-to-treat denominator the readout uses (see docs/DECISIONS.md), so
the configured number and the estimated number are the same quantity.
"""

from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

# Ordered widest-to-narrowest. The generator relies on this ordering to keep
# the funnel nested (you cannot purchase without signing up).
FUNNEL_STEPS = ("view", "click", "signup", "purchase")


@dataclass
class ExperimentConfig:
    """One simulated experiment, fully specified.

    The latent-structure parameters (`funnel_loading`, `revenue_loading`,
    `pre_period_corr`) control how much of a user's behaviour is driven by a
    persistent per-user quality term rather than by independent noise. They
    exist so CUPED has something real to work with: a pre-experiment covariate
    only reduces variance if it genuinely predicts the outcome, and here we
    control exactly how much it does.
    """

    experiment_id: str = "exp_checkout_v2"
    experiment_name: str = "One-click checkout"
    hypothesis: str = (
        "Removing the address-confirmation step raises purchase conversion "
        "without depressing average order value."
    )

    # --- Scale and window -------------------------------------------------
    n_users: int = 60_000
    n_days: int = 14
    start_date: date = None  # defaults to n_days ending yesterday
    # Prefixes the generated user ids. Distinct experiments get distinct
    # prefixes so they address separate user populations -- otherwise they would
    # collide in dim_user (user_id is globally unique) and the second experiment
    # loaded would silently inherit the first one's pre-period covariates.
    user_prefix: str = "u"

    # --- The ground truth -------------------------------------------------
    # Stated as explicit rates per arm rather than as a multiplier, so there is
    # no rounding ambiguity about what "a 5% lift" was supposed to mean.
    control_rates: dict = field(
        default_factory=lambda: {"view": 1.0, "click": 0.30, "signup": 0.12, "purchase": 0.040}
    )
    treatment_rates: dict = field(
        default_factory=lambda: {"view": 1.0, "click": 0.30, "signup": 0.12, "purchase": 0.042}
    )

    # --- Assignment -------------------------------------------------------
    # 0.0 is a clean 50/50. Non-zero deliberately breaks randomisation so the
    # SRM check has something to catch -- 0.02 gives a 52/48 split, which is
    # invisible to the naked eye and glaring to a chi-square test.
    srm_skew: float = 0.0

    # --- Latent structure (drives CUPED and realistic heterogeneity) ------
    funnel_loading: float = 0.70      # how much conversion tracks user quality
    revenue_loading: float = 0.75     # how much spend tracks user quality
    pre_period_corr: float = 0.85     # how well the pre-period covariate sees it

    # --- Revenue (lognormal: right-skewed, as real spend is) --------------
    revenue_log_mean: float = 3.60    # exp(3.60) ~ 36.6 median order
    revenue_log_sd: float = 0.55
    pre_revenue_log_mean: float = 3.40
    pre_revenue_log_sd: float = 0.75

    seed: int = 42

    def __post_init__(self):
        if self.start_date is None:
            self.start_date = date.today() - timedelta(days=self.n_days)

    @property
    def dates(self) -> list:
        return [self.start_date + timedelta(days=i) for i in range(self.n_days)]

    def true_absolute_lift(self) -> dict:
        return {
            step: round(self.treatment_rates[step] - self.control_rates[step], 10)
            for step in FUNNEL_STEPS
        }

    def true_relative_lift(self) -> dict:
        return {
            step: round(self.treatment_rates[step] / self.control_rates[step] - 1.0, 10)
            if self.control_rates[step]
            else 0.0
            for step in FUNNEL_STEPS
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        d["start_date"] = self.start_date.isoformat()
        return d


# Three scales, because they serve genuinely different purposes.
#
# `demo` is what gets loaded into Azure SQL -- big enough to be a real pipeline,
# small enough that it costs a rounding error of the free vCore-second grant.
#
# `power` is what the statistical power study consumes. At 4.0% vs 4.2% you need
# roughly 154k users per arm for 80% power, so this profile exists to prove the
# estimator recovers the truth at a realistic sample size. It is deliberately
# local-only and never touches the cloud.
#
# `tiny` keeps the unit tests fast.
PROFILES = {
    "tiny": dict(n_users=2_000, n_days=3),
    "demo": dict(n_users=60_000, n_days=14),
    "power": dict(n_users=310_000, n_days=14),
}


def build_config(profile: str = "demo", **overrides) -> ExperimentConfig:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}")
    params = {**PROFILES[profile], **overrides}
    return ExperimentConfig(**params)
