# Costs

Beacon runs on an Azure for Students subscription with a fixed credit and no card
attached. Every resource is free-tier or serverless-with-auto-pause, and the
design is arranged so that exceeding the free grant is *structurally* difficult
rather than merely unlikely.

## The table

| Resource | SKU / configuration | Free allowance | Expected |
|---|---|---|---|
| Storage account | StorageV2, LRS, Hot | — | **< ₹5/mo** at ~100 MB |
| Azure SQL Database | General Purpose serverless, 0.5–1 vCore, auto-pause 60 min, free offer | 100,000 vCore-sec + 32 GB + 32 GB backup, per month, forever | **₹0** |
| Azure Function | Consumption (Y1), Linux | 1M executions + 400,000 GB-s | **₹0** |
| Container App | Consumption, `min-replicas 0` | 180,000 vCPU-s, 360,000 GiB-s, 2M requests | **₹0** |
| Log Analytics + App Insights | Pay-as-you-go | 5 GB/month ingestion | **₹0** |
| Container registry | Docker Hub, public | — | **₹0** |
| **Total** | | | **~₹0–20/month** |

Two rows deserve their reasoning stated.

**Container registry is Docker Hub, not ACR.** Azure Container Registry has no
free tier — Basic is roughly $5/month, which over a year is more than everything
else here combined and more than a student project should cost. Container Apps
pulls a public Docker Hub image with no registry credentials at all.

**Azure SQL uses the free offer, with exhaustion set to auto-pause.** The offer
gives 100,000 vCore-seconds a month, permanently, and it renews. Critically, the
"free limit reached behavior" is set to **Auto-pause until next month** rather
than "continue with charges". With that setting the database becomes temporarily
unavailable if the grant runs out. It cannot silently start billing, which is the
only guarantee that actually matters without a card on file.

> The free offer is documented as incompatible with the **Azure for Students
> *Starter*** tier. `scripts/provision.sh` attempts it and falls back to plain
> serverless — still auto-pausing, billed against the student credit — if the
> subscription is not eligible.

## The non-obvious trap, and what the code does about it

**Azure SQL serverless auto-pause has a one-hour minimum.** Any query wakes a
paused database and keeps it awake for at least an hour afterwards. At 0.5 vCore
that is roughly **1,800 vCore-seconds per wake**, so about **55 wakes exhausts
the entire monthly free grant** — regardless of how trivial the queries were.

This is easy to blunder into. A readout endpoint that queried on every request
would let a handful of curious visitors burn a month of compute in an afternoon,
and a single uptime monitor polling `/readout` every five minutes would do it in
under a week.

Three deliberate mitigations, all of them in the code rather than in a runbook:

1. **Readouts are computed at load time and cached in-process**
   ([`beacon/api/service.py`](../beacon/api/service.py)). A readout only changes
   when a load runs, which is daily; recomputing per request was always wasted
   work, and the auto-pause economics make the waste expensive enough to fix.
2. **`/health` never touches the readout path** — it issues `SELECT 1` and
   nothing more.
3. **The Function closes its session in a `finally` block**
   ([`functions/function_app.py`](../functions/function_app.py)). A serverless
   database cannot auto-pause while a connection is open, so a leaked connection
   is not a leak, it is a bill.

**Do not point an uptime monitor at this API.** If you want liveness checks, hit
`/health` at most hourly, and understand that even that keeps the database warm.

## What can actually cost money

In descending order of plausibility:

1. **Azure SQL, if the free offer is unavailable *and* you exhaust the credit.**
   Bounded by the student credit, which cannot overdraw.
2. **Log Analytics beyond 5 GB/month.** Beacon logs kilobytes per day. Reaching
   this would take a log loop.
3. **Blob egress.** The demo lake is ~15 MB. Negligible.
4. **Leaving a `--profile power` run in Azure.** The 310,000-user profile exists
   for the local statistical power study and is deliberately never loaded to the
   cloud; the `demo` profile (~90k events) is what lands there.

## Guardrails to set before provisioning

```
Portal → Cost Management → Budgets → Add
  Amount:  ₹100
  Alerts:  80% actual, 100% forecast
```

Set this **before** running `provision.sh`. A budget alert cannot stop a charge,
but it turns a surprise at the end of the month into an email on the day.

## Tearing it all down

Everything lives in one resource group so that deleting it is one command:

```bash
./scripts/teardown.sh
```

It lists what will be destroyed and requires you to type the resource group name
— not a `y/N`, because this deletes the database and its backups irreversibly and
the friction should match the consequence, not the frequency.

Verify afterwards:

```bash
az group exists --name rg-beacon     # false
```

Then check **Cost Management → Cost analysis** a day later, since billing data
lags by up to 24 hours.
