# Beacon

An Azure-native product experimentation platform: it ingests product event
telemetry, models it into an analytics warehouse, and produces statistically
rigorous A/B test readouts through an API.

> **Status:** under construction. This README is filled in at Phase 5 with the
> architecture diagram, a readout screenshot, and the measured simulation
> numbers.

## Run locally (no Azure account required)

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

Beacon is deliberately local-first: with no `.env` and no cloud credentials it
still generates events, lands partitioned Parquet, loads a star schema into
SQLite, and serves readouts. Azure attaches by setting three environment
variables, not by changing code.
