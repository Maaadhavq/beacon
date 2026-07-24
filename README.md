# Beacon

An Azure-native product experimentation platform. It ingests product event
telemetry, models it into an analytics warehouse, and produces statistically
rigorous A/B test readouts through an API.

The project spans both halves of a data role deliberately: real cloud data
engineering, and real causal inference. Most experimentation side-projects
collapse into one or the other — a pipeline that moves rows without asking
whether the numbers mean anything, or a notebook of statistics with no system
around it.

## The problem it solves

Most A/B testing tooling will happily tell you that a change worked. Far less of
it will tell you when it *cannot* know — and that second answer is where the
value is, because acting on a wrong readout is worse than having no readout at
all. Beacon is built around three questions that get skipped:

1. **Was the experiment even valid?** If assignment was 52/48 instead of 50/50,
   randomisation failed and every downstream number is measuring a bug as well as
   the treatment. Beacon refuses to emit a readout at all.
2. **Could this experiment have detected the effect?** A non-significant result
   on an underpowered test is an absence of evidence, not evidence of absence.
   Beacon reports the minimum detectable effect on every readout so the two
   cannot be confused.
3. **How many times have you already looked?** Checking a running experiment
   daily at α=0.05 does not give a 5% false-positive rate. It gives about 22%.

Everything is validated against a generator that injects a **known ground-truth
lift**, so the estimators have a verifiable correct answer rather than a
plausible-looking one.

---

## Architecture

```mermaid
flowchart TB
    subgraph gen[" "]
        G["event generator<br/><i>known ground-truth lift</i>"]
        W["Wikipedia recentchanges<br/><i>real, unowned input</i>"]
    end

    B["<b>Azure Blob Storage</b><br/>raw Parquet<br/>experiment_id=…/dt=YYYY-MM-DD"]
    F["<b>Azure Function</b><br/>timer trigger, 02:30 UTC<br/>validate → dedupe → conform"]
    Q{{"data-quality gate<br/><i>reject rate > threshold → fail loudly</i>"}}
    R[("dq_rejects<br/>etl_load_audit")]

    subgraph sql["<b>Azure SQL</b> — serverless, auto-pause"]
        S["star schema<br/>fct_events · dim_user<br/>dim_experiment · fct_assignment"]
    end

    subgraph stats["<b>beacon.stats</b> — pure Python, no I/O"]
        SRM{{"SRM check"}}
        M["two-proportion z · Welch's t<br/>CUPED · MDE<br/>O'Brien-Fleming · Benjamini-Hochberg"]
    end

    A["<b>FastAPI</b> on Azure Container Apps<br/>Docker · scale to zero"]
    H["/readout · /readout.html · /mde"]

    G --> B
    W --> B
    B --> F --> Q
    Q -->|rejected| R
    Q -->|clean| S
    S --> SRM
    SRM -->|balanced| M
    SRM -->|<b>fired</b>| X["<b>BLOCKED_SRM</b><br/>no metrics computed"]
    M --> A --> H

    CI["GitHub Actions<br/>test → build → deploy"] -.-> F
    CI -.-> A
    AI["Application Insights"] -.-> A
    AI -.-> F
```

Cross-cutting: GitHub Actions CI/CD, Application Insights for structured logging,
credentials via Container App secret references and GitHub secrets. No connection
string is ever hardcoded, and the defaults are entirely local.

---

## The statistics layer

`beacon.stats` is the part that makes this more than a pipeline. Every component
carries a docstring explaining *why* it exists, not what it does.

| Module | What it does |
|---|---|
| `assignment.py` | Sample ratio mismatch — chi-square on assignment counts, at α=0.001 |
| `inference.py` | Two-proportion z-test and Welch's t-test, **with confidence intervals** |
| `cuped.py` | CUPED variance reduction using a pre-experiment covariate |
| `power.py` | Minimum detectable effect and required sample size |
| `sequential.py` | Lan-DeMets O'Brien-Fleming alpha spending, and the peeking warning |
| `correction.py` | Benjamini-Hochberg, controlling false discovery rate |
| `readout.py` | Orchestrates all of the above, and refuses to emit when SRM fires |

Nothing in `beacon.stats` knows a database exists. The seam is one function,
`repository.user_frame()`.

### Validated, not asserted

Where SciPy has an established implementation, Beacon's is asserted equal to it.
Where it does not, an algebraic identity is used instead:

- Welch's t-test ≡ `scipy.stats.ttest_ind(equal_var=False)`, including degrees of
  freedom and interval bounds
- Benjamini-Hochberg ≡ `scipy.stats.false_discovery_control`
- The two-proportion z-test is anchored to the identity **z² = χ²** on the same
  2×2 table

---

## Measured results

Produced by `python -m beacon.stats.simulation`, not quoted from a textbook.
20,000 simulated experiments per study.

### Calibration and power

| Study | Result |
|---|---|
| False-positive rate under a true null | **0.052** vs nominal 0.050 (within 1.4 Monte Carlo SE) |
| Empirical power at n=154,304/arm | **~80%** vs 80.0% analytic |
| True lift 0.2000 pp | recovered **0.2000 pp** — error **< 0.001 pp** |
| Winner's curse | significant runs overstate the effect by **1.13×** |

`required_sample_size` computed 154,304/arm from a closed form; the Monte Carlo
independently landed on the 80% target. Two separate code paths agreeing is the
point.

> **On precision.** These are Monte Carlo estimates, so the trailing digits are
> noise: at 20,000 simulations the standard error on a 5% rate is ~0.0015. The
> studies are seeded and reproducible on a fixed environment, but NumPy does not
> guarantee identical distribution streams across versions — this repository's CI
> (NumPy 2.5) reports 0.0515 where a local run on NumPy 2.2 reports 0.0521.
>
> That is why the tests assert **tolerance bands derived from the Monte Carlo
> standard error**, never fixed values. A calibration claim that only holds for
> one RNG stream is not a calibration claim. Both environments pass.

### The cost of peeking

14 daily looks at a null experiment, analysed three ways:

| Analysis | False-positive rate |
|---|---|
| Fixed sample, tested once | 0.0515 |
| **Naive daily peeking** | **0.2218** ← 4.4× the nominal rate |
| O'Brien-Fleming guardrail | 0.0204 |

Roughly **one "win" in five** from naive daily peeking is a coin toss. The
boundary tightens from |z| > 7.33 on day 1 to 2.65 on day 14 — stop early only
for something unmissable.

### CUPED

| Setting | Correlation | Variance reduction | Power |
|---|---|---|---|
| Simulation, continuous outcome | ρ = 0.60 | **36.0%** | 70.0% → **87.5%** |
| Real warehouse, revenue per user | r = 0.385 | **14.8%** | — |

Both are correct, and reporting only the first would mislead. Revenue per user
includes a zero for the ~96% of users who never purchased, which caps what a
covariate can explain. The reduction is bounded by r² in both cases.

---

## The readout

Three seeded experiments, chosen so each reaches a different verdict — because a
platform that can only say one thing has not demonstrated anything.

| Experiment | Verdict | Why |
|---|---|---|
| `exp_banner_copy` | **Significant** | +1.144pp (+29.2%), CI [+0.812, +1.476] |
| `exp_checkout_v2` | **No significant effect** | true lift 0.2pp, MDE 0.457pp — correctly underpowered |
| `exp_pricing_page` | **Blocked — SRM** | χ² = 103.2, p = 3.08e-24, **zero metrics rendered** |

<!-- SCREENSHOT: replace with docs/readout.png once captured -->
> **Screenshot:** run `scripts/seed_demo.py`, start the API, and capture
> `/experiments/exp_banner_copy/readout.html`. Save to `docs/readout.png` and
> replace this block.

The blocked page is worth looking at. It contains no metrics table at all — not a
red banner above one. A test enforces that.

**One finding the demo data produced by itself:** in `exp_banner_copy`, revenue
per user rose (+0.739, significant) while average order value *fell* (−2.385,
p = 0.103). The treatment attracted more marginal buyers with smaller baskets. AOV
conditions on having purchased — a post-treatment outcome — so it moves for
reasons that are not a causal effect on spend. That is exactly why it is labelled
a guardrail and not an effect. See [DECISIONS.md](docs/DECISIONS.md#2).

---

## Run it locally

No Azure account, no credentials, no Docker required.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate elsewhere
pip install -r requirements.txt
pytest -q -m "not slow and not network"
```

Generate, land, load, and serve:

```bash
python scripts/seed_demo.py --reset
uvicorn beacon.api.main:app --reload --port 8002
```

Then open <http://localhost:8002>.

| Command | What it does |
|---|---|
| `python -m beacon.generate.emit --profile demo` | Generate 60k users → partitioned Parquet |
| `python -m beacon.ingest.loader --all` | Load every partition into the star schema |
| `python -m beacon.ingest.wikipedia --limit 500` | Pull the live Wikipedia feed |
| `python -m beacon.stats.simulation` | Run the full validation study |
| `pytest -m slow -s` | The full-scale simulation studies |
| `pytest -m network` | Hit the live Wikipedia endpoint |

Or with Docker:

```bash
docker compose up --build      # http://localhost:8002
```

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Experiment index with verdicts |
| `GET` | `/experiments` | JSON list |
| `GET` | `/experiments/{id}/readout` | Full statistical readout |
| `GET` | `/experiments/{id}/readout.html` | The dashboard |
| `GET` | `/experiments/{id}/mde` | Power calculator |
| `GET` | `/ops/quality` | Load audit, reject counts, warehouse row counts |
| `GET` | `/health` | Liveness + database round trip |
| `GET` | `/docs` | Swagger UI |

A readout blocked by SRM returns **200, not 4xx** — the request was valid and the
answer is a considered refusal carrying diagnostics. A 4xx would push clients
into their error path, which is where those diagnostics get dropped.

---

## Deploying to Azure

```bash
./scripts/provision.sh        # prints expected costs, asks before creating
python scripts/smoke_azure_sql.py   # settle the driver question in 10 seconds
./scripts/teardown.sh         # deletes the entire resource group
```

Read [docs/COSTS.md](docs/COSTS.md) first. Two things bite Azure for Students
subscriptions specifically: a **region deny policy** limiting you to ~5 regions
that vary per account, and the **SQL free offer being incompatible with the
Students *Starter* tier**. Both are checked by the provisioning script.

The one non-obvious cost: Azure SQL serverless auto-pause has a **one-hour
minimum**, so every query holds the database awake for ~1,800 vCore-seconds.
About 55 wakes exhausts the monthly free grant. Readouts are therefore cached and
`/health` never touches them. **Do not point an uptime monitor at this API.**

---

## Project status

| | |
|---|---|
| Tests | **214 passing** (+ 4 full-scale simulation studies) |
| Pipeline | Generator → Blob → Function → Azure SQL → FastAPI, running end to end locally |
| Deployed URL | **Not yet** — Azure for Students requires an academic email; activation pending |

The build was local-first by design, so the missing piece is the link, not the
system. `provision.sh` plus a push is roughly 45 minutes against a finished
codebase.

---

## What I'd do with more time

**Statistics**

- **Exact sequential boundaries.** The current O'Brien-Fleming implementation
  converts spending-function increments to per-look alphas without solving the
  between-look correlation, so it is conservative (0.0204 against a 0.05 target).
  Solving the multivariate-normal integral recursively would recover the power
  given up at the final look.
- **Variance-weighted CUPED across multiple covariates**, rather than the single
  pre-period metric used now.
- **Heterogeneous treatment effects.** The generator already has a latent user
  quality term, so the ground truth for a CATE estimator is available for free.
- **Ratio metrics with the delta method.** Anything per-session rather than
  per-user needs it, and getting the variance wrong there is a common error.

**Engineering**

- **Staging table plus anti-join** for deduplication. The chunked `IN` lookup is
  correct and bounded by batch size, but at tens of millions of events the right
  move is one set operation in the database rather than N round trips.
- **dbt for the transformation layer**, so the star schema is versioned and
  tested as models rather than as loader code.
- **Great Expectations** in place of the hand-rolled rule engine, once the rule
  set outgrows one file.
- **OIDC federated credentials** for the GitHub Actions deploy instead of a
  service-principal secret.
- **Backfill orchestration.** `--all` is fine for 15 partitions and wrong for
  1,500; this wants Durable Functions or Data Factory.

**Product**

- A **sequential monitoring view** — the daily cumulative z-statistic plotted
  against the O'Brien-Fleming boundary is the single most useful chart an
  experimentation platform can show, and the data for it is already in
  `daily_counts()`.
- **Experiment registration**, so metrics and sample size are declared before the
  experiment runs rather than chosen after seeing the data.

---

## Documentation

- [docs/DECISIONS.md](docs/DECISIONS.md) — 9 decisions with alternatives and
  reasoning, plus an appendix of bugs that only appeared when the code was run
- [docs/COSTS.md](docs/COSTS.md) — resource-by-resource costs and the auto-pause
  trap
