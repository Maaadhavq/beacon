# Decisions

Each entry: the choice, what it was chosen over, and why. Where a decision was
forced by something measured rather than reasoned, the measurement is given.

---

## 1. A broken readout is withheld, not annotated

**Chosen:** when the sample ratio mismatch check fires, `build_readout` returns a
`BLOCKED_SRM` verdict with **no metrics computed at all**. The HTML page has no
version that renders a metrics table alongside a warning.

**Over:** computing the metrics and showing them behind a red banner, which is
what most dashboards do.

**Why:** SRM means randomisation failed, and randomisation is what licenses the
causal claim. The arithmetic downstream is still correct; it is simply no longer
about the treatment. The failure is also rarely neutral — a variant that fails to
load on slow connections drops exactly the users least likely to convert, so the
broken arm looks *better*, and the bias points in the direction that gets the
feature shipped.

A caveat beside a favourable effect size loses to the effect size. Withholding
the numbers is the only warning that cannot be skimmed past. The diagnostics
needed to fix the experiment are still returned in full.

**Related:** the SRM threshold is **α = 0.001**, not 0.05. This check runs on
every experiment every day; at 0.05 one experiment in twenty is blocked for
nothing, teams learn the alarm is noise, and they route around it — at which
point the guardrail is worse than useless because it provides false assurance. A
real SRM is a bug, and bugs are large: a true 52/48 split at n=100k gives
χ² ≈ 160, p < 1e-36.

---

## 2. Intent-to-treat denominators, and one deliberate exception

**Chosen:** binary rates are computed over *everyone assigned* — purchases ÷ all
assigned users, not ÷ users who reached checkout.

**Over:** per-step conversion rates, which read more naturally on a funnel chart.

**Why:** conditioning on having reached a later funnel step conditions on a
post-treatment variable, which reintroduces precisely the selection bias
randomisation exists to remove. If the treatment changes *who* reaches checkout,
the two arms' checkout populations are no longer comparable.

**The exception is `avg_order_value`**, which is only defined for users who
purchased and therefore cannot be ITT. It is reported as a guardrail and labelled
as conditioned on a post-treatment outcome, explicitly not a causal estimate.

**This is not hypothetical.** In the seeded `exp_banner_copy`, revenue per user
rose **+0.739 (significant)** while average order value *fell* **−2.385
(p = 0.103)**. The treatment pulled in more marginal buyers with smaller baskets,
so AOV moved for reasons that are not a causal effect on spend. Reading AOV as
"the treatment made people spend less" would be exactly backwards.

---

## 3. CUPED is reported per metric, not as one headline number

**Chosen:** the variance reduction is reported separately for each metric it is
applied to, with the correlation that produced it.

**Over:** quoting a single project-level "CUPED reduces variance by X%".

**Why:** the achievable reduction is bounded by corr(Y, X)², and that bound
differs enormously by metric. Measured in this project:

| Setting | Correlation | Reduction |
|---|---|---|
| Simulation, continuous outcome | ρ = 0.60 | **36.0%** |
| Real warehouse, revenue per user | r = 0.385 | **14.8%** |

Both are correct. Revenue per user includes a zero for the ~96% of users who
never purchased, which caps how much a pre-period covariate can explain. Quoting
the 36% next to a conversion metric would be a quiet lie, so the readout reports
what each metric actually achieved.

**Also:** θ is estimated on **pooled** data across both arms. Fitting it per arm
lets θ absorb part of the treatment effect and biases the quantity being
measured.

---

## 4. `pymssql` over `pyodbc`

**Chosen:** `mssql+pymssql` as the Azure SQL driver.

**Over:** `pyodbc`, which is the more common choice and what most Azure
documentation assumes.

**Why:** build simplicity, which on a one-night deploy is worth more than
convention. `pyodbc` requires the Microsoft ODBC Driver 18 — an apt repository,
a signing key, `msodbcsql18`, `unixodbc-dev` and `ACCEPT_EULA` in the Dockerfile,
plus an MSI on the Windows dev machine. That is minutes on every image build and
a signing-key step that breaks whenever Microsoft rotates it. `pymssql` ships
wheels with a statically linked FreeTDS that already speaks TLS: `pip install`
and nothing else, on Windows and `python:3.12-slim` alike.

**The risk, and how it was managed:** `pymssql` is the less-trodden path for
Azure SQL and the failure mode is a hard connection error. So
[`scripts/smoke_azure_sql.py`](../scripts/smoke_azure_sql.py) exists to settle it
in ten seconds, and is run the moment the server finishes provisioning — before
anything is built on top of the assumption.

**If it ever needs reversing**, it is a two-line change plus this Dockerfile
stanza:

```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends curl gnupg unixodbc-dev \
 && curl -fsSL https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor -o /usr/share/keyrings/microsoft.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/microsoft.gpg] https://packages.microsoft.com/debian/12/prod bookworm main" > /etc/apt/sources.list.d/mssql.list \
 && apt-get update && ACCEPT_EULA=Y apt-get install -y msodbcsql18 \
 && rm -rf /var/lib/apt/lists/*
```

with `DATABASE_URL` becoming
`mssql+pyodbc://...?driver=ODBC+Driver+18+for+SQL+Server`.

---

## 5. Docker Hub over Azure Container Registry

**Chosen:** public Docker Hub repository.

**Over:** ACR, the native option that Container Apps integrates with.

**Why:** ACR has no free tier. Basic is roughly **$5/month** — over a year, more
than every other resource in this project combined, on a subscription with a
fixed credit and no card. Container Apps pulls a public Docker Hub image with no
registry credentials configured at all, and the existing
`DOCKERHUB_USERNAME`/`DOCKERHUB_TOKEN` secrets were already in use on a previous
project.

**Trade-off accepted:** the image is public. It contains no secrets — every
credential arrives through Container App secret references at runtime — so the
exposure is source code that is already in a public repository.

---

## 6. Readouts are cached; `/health` never touches them

**Chosen:** an in-process TTL cache in front of readout computation, and a health
check that issues only `SELECT 1`.

**Over:** querying the warehouse on every request, which at this data volume is
fast enough not to need a cache.

**Why:** this is a cost decision wearing a performance decision's clothes. Azure
SQL serverless auto-pause has a **one-hour minimum**: any query wakes the
database and holds it awake for an hour, ≈1,800 vCore-seconds at 0.5 vCore. About
**55 wakes exhausts the 100,000 vCore-second monthly free grant**. An uncached
readout endpoint would let ordinary curiosity — or one uptime monitor — burn a
month of compute in days.

It is also simply the better design. A readout changes when a load runs, which is
daily; recomputing per request was always wasted work.

**Deliberately not distributed.** Container Apps scales to zero and may run
several replicas, so this is a best-effort cost guard, not a correctness
mechanism. A cache miss costs a query, never a wrong answer.

---

## 7. Monte Carlo studies use vectorised count draws, not the event generator

**Chosen:** the simulation harness draws `rng.binomial(n, p, size)` directly
rather than running the event generator per simulated experiment.

**Over:** simulating each experiment end to end, which would exercise more of the
real code path.

**Why:** it is the difference between seconds and never finishing. Validating
80% power needs ~154,000 users per arm; 20,000 simulated experiments at that size
is **six billion simulated users**. But a two-proportion z-test consumes exactly
two numbers per arm — successes and trials — and successes are Binomial(n, p) by
definition. A whole experiment collapses to one draw.

**What makes the shortcut legitimate** is that the generator's realised rates are
verified against its configured rates separately, in `tests/test_generator.py`,
to within four binomial standard errors. The generator establishes that the model
is right; the studies then explore that model at a scale the generator could
never reach. And `test_vectorised_z_matches_the_library_implementation` asserts
the fast path agrees with `two_proportion_ztest` to floating-point tolerance —
otherwise the studies would be validating code no user ever runs.

---

## 8. Sequential boundaries are conservative, and say so

**Chosen:** the Lan-DeMets O'Brien-Fleming spending function, with its
*increments* converted to per-look nominal alphas.

**Over:** solving the correlated multivariate-normal integral to get exact
boundaries.

**Why:** ignoring the correlation between looks makes the procedure conservative
rather than wrong. Measured over 20,000 simulated null experiments with 14 daily
looks:

| Analysis | False-positive rate |
|---|---|
| Fixed sample, tested once | 0.052 |
| **Naive daily peeking** | **0.222** — 4.4× nominal |
| O'Brien-Fleming guardrail | 0.020 |

(Three significant figures on purpose — these are Monte Carlo estimates with a
standard error around 0.0015, and the trailing digit moves with the NumPy
version. See the note in the README; the tests assert tolerance bands, not
values.)

The guardrail lands *below* α rather than on it. For a guardrail that is the
correct direction to err, and it costs some power at the final look — which is
stated in the module docstring and asserted in a test, so the conservatism is a
documented property rather than an accident. Exact boundaries would recover a
little power at the cost of machinery that is hard to justify in review.

---

## 9. Local-first, with Azure as a configuration swap

**Chosen:** every component runs and is tested with no cloud dependency —
filesystem landing zone, SQLite warehouse, plain-Python loader. Azure attaches by
setting three environment variables.

**Over:** building directly against Azure resources, which would have proved the
integration earlier.

**Why:** it decouples the project's completeness from a dependency outside its
control — which turned out to matter. Azure activation was still blocked at the
end of the build (Azure for Students requires an academic email, not a personal
one), and the cost of that was the deployed URL, not the project. The failure
mode was "complete, tested, demoable system without a live link" rather than a
half-wired cloud pipeline.

The same split is what makes the Azure Function a fifteen-line wrapper over
`beacon.ingest.loader.run()`. Logic reachable only by deploying is logic that is
only ever tested in production.

---

## Appendix: bugs that only appeared when the code was run

Recorded because each one is a class of mistake, not a typo.

| Bug | Why tests missed it | Fix |
|---|---|---|
| Readout query took **>120s** | No index on `fct_events.user_key`; tests used 4,000-user fixtures where a scan is invisible | Added `ix_events_user_experiment` → **2.4s** |
| Load crashed on duplicate `event_id` | Dedupe was scoped by partition date; a re-generated experiment put identical ids under different dates | Chunked lookup by batch, which also respects SQL Server's 2100-parameter ceiling |
| API returned **500** on every readout | `json.dumps` permits `NaN`/`Infinity`; the serialisation test used that default while FastAPI's encoder does not | Non-finite → `null`; test now uses `allow_nan=False` |
| Wikipedia load failed at a 2% reject rate | One threshold applied to both self-generated and third-party data | Separate thresholds — suppressed usernames are not a broken producer |

The pattern in all four: **the test was more permissive than production.** Small
fixtures hide index problems, lenient encoders hide encoding problems, and a
single threshold hides that two sources fail differently.
