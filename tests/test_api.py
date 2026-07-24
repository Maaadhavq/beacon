"""API tests against a real warehouse built in a temp SQLite file.

The app's dependency on `get_db` is overridden rather than mocked, so these
exercise the genuine path: SQL -> repository -> readout -> JSON/HTML. A mocked
database would assert that the mock was called and prove nothing about whether
the readout renders.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from beacon.api import service
from beacon.api.main import app
from beacon.generate.config import build_config
from beacon.generate.emit import run as emit_run
from beacon.ingest.loader import run as load_run
from beacon.landing.sinks import LocalLandingZone
from beacon.warehouse.database import Base, get_db

HEALTHY = "exp_demo_ok"
BROKEN = "exp_demo_srm"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """One warehouse holding a healthy experiment and an SRM-broken one."""
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)

    zone = LocalLandingZone(tmp_path_factory.mktemp("lake"))
    db = Session()
    try:
        for spec in (
            dict(experiment_id=HEALTHY, user_prefix="k", seed=5, n_users=20_000,
                 treatment_rates={"view": 1.0, "click": 0.30, "signup": 0.12, "purchase": 0.055}),
            dict(experiment_id=BROKEN, user_prefix="s", seed=6, n_users=20_000, srm_skew=0.03),
        ):
            cfg = build_config("tiny", n_days=2, **spec)
            emit_run(cfg, zone)
            load_run(db, zone, experiment_id=cfg.experiment_id, load_all=True)
    finally:
        db.close()

    def override():
        session = Session()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override
    service.cache_clear()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    service.cache_clear()


# --- Ops ---------------------------------------------------------------------


def test_health_reports_the_database(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"] == "up"
    assert payload["app"] == "Beacon"


def test_quality_endpoint_exposes_the_audit_trail(client):
    payload = client.get("/ops/quality").json()
    assert payload["warehouse"]["fct_events"] > 0
    assert payload["warehouse"]["dim_user"] == 40_000
    assert payload["data_quality"]["total"] == 0
    assert any(row["status"] == "success" for row in payload["recent_loads"])


def test_openapi_docs_are_served(client):
    assert client.get("/docs").status_code == 200
    assert "Beacon" in client.get("/openapi.json").json()["info"]["title"]


# --- Listing -----------------------------------------------------------------


def test_experiments_are_listed_with_their_verdicts(client):
    experiments = client.get("/experiments").json()["experiments"]
    verdicts = {e["experiment_id"]: e["verdict"] for e in experiments}
    assert verdicts[HEALTHY] == "SIGNIFICANT"
    assert verdicts[BROKEN] == "BLOCKED_SRM"


def test_the_index_page_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Beacon" in response.text
    assert HEALTHY in response.text


# --- The JSON readout --------------------------------------------------------


def test_readout_recovers_the_injected_effect(client):
    payload = client.get(f"/experiments/{HEALTHY}/readout").json()

    assert payload["verdict"] == "SIGNIFICANT"
    assert payload["srm"]["verdict"] == "BALANCED"

    primary = next(m for m in payload["metrics"] if m["metric"] == "purchase_rate")
    assert primary["control_value"] == pytest.approx(0.040, abs=0.006)
    assert primary["treatment_value"] == pytest.approx(0.055, abs=0.006)
    assert primary["significant"] is True
    assert primary["ci_low"] < primary["absolute_effect"] < primary["ci_high"]


def test_every_metric_carries_a_corrected_q_value(client):
    payload = client.get(f"/experiments/{HEALTHY}/readout").json()
    for metric in payload["metrics"]:
        assert metric["q_value"] is not None
        assert metric["q_value"] >= metric["p_value"]
        assert metric["significant"] == (metric["q_value"] < metric["alpha"])


def test_the_readout_reports_power_and_cuped(client):
    payload = client.get(f"/experiments/{HEALTHY}/readout").json()
    assert payload["power"]["absolute_mde"] > 0
    assert payload["cuped"]["revenue_per_user"]["variance_reduction_pct"] > 0


def test_an_unknown_experiment_is_a_404(client):
    response = client.get("/experiments/exp_nope/readout")
    assert response.status_code == 404
    assert "exp_nope" in response.json()["detail"]


# --- The refusal contract, over HTTP ----------------------------------------


def test_a_blocked_readout_returns_200_not_an_error_status(client):
    """The request was valid; the answer is a considered refusal.

    A 4xx would push clients into their error path, which is precisely where the
    diagnostics needed to fix the experiment get dropped on the floor.
    """
    response = client.get(f"/experiments/{BROKEN}/readout")

    assert response.status_code == 200
    payload = response.json()
    assert payload["verdict"] == "BLOCKED_SRM"
    assert payload["metrics"] == []
    assert payload["correction"] is None
    # The diagnosis survives.
    assert payload["srm"]["fired"] is True
    assert payload["srm"]["p_value"] < 0.001
    assert payload["srm"]["observed"] and payload["srm"]["expected"]


def test_the_blocked_page_shows_no_effect_sizes(client):
    """Not a red banner above a metrics table -- the table is absent entirely."""
    html = client.get(f"/experiments/{BROKEN}/readout.html").text

    assert "No readout was produced" in html
    assert "sample ratio mismatch" in html.lower()
    assert "<table" not in html
    for label in ("Purchase rate", "Revenue per user", "Average order value"):
        assert label not in html


def test_mde_refuses_to_guess_a_baseline_for_a_blocked_experiment(client):
    response = client.get(f"/experiments/{BROKEN}/mde")
    assert response.status_code == 400
    assert "SRM-blocked" in response.json()["detail"]

    # ...but works when the caller supplies one explicitly.
    ok = client.get(f"/experiments/{BROKEN}/mde", params={"baseline_rate": 0.04})
    assert ok.status_code == 200


# --- The HTML readout --------------------------------------------------------


def test_the_html_readout_renders_the_metric_table(client):
    response = client.get(f"/experiments/{HEALTHY}/readout.html")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    html = response.text
    assert "Purchase rate" in html
    assert "Benjamini-Hochberg" in html
    assert "<table" in html


def test_the_page_is_self_contained(client):
    """No CDN, no external fonts, no scripts.

    The deployed Container App must render with zero egress -- an external
    request is both a cost and a dependency that can fail after deploy.
    """
    html = client.get(f"/experiments/{HEALTHY}/readout.html").text
    for marker in ("http://", "https://", "<script", "cdn."):
        assert marker not in html, f"page reaches out via {marker!r}"


def test_the_page_styles_both_colour_schemes(client):
    html = client.get(f"/experiments/{HEALTHY}/readout.html").text
    assert "prefers-color-scheme: dark" in html


# --- Power calculator --------------------------------------------------------


def test_mde_defaults_to_the_experiments_own_traffic(client):
    payload = client.get(f"/experiments/{HEALTHY}/mde").json()
    assert payload["n_per_arm"] > 0
    assert payload["absolute_mde"] > 0
    assert payload["relative_mde"] > 0


def test_mde_reports_the_sample_size_a_target_effect_needs(client):
    payload = client.get(f"/experiments/{HEALTHY}/mde").json()
    sizes = payload["sample_size_for"]
    assert set(sizes) == {"1%_relative", "2%_relative", "5%_relative",
                          "10%_relative", "20%_relative"}
    # Smaller effects need more users -- monotone, always.
    ordered = [sizes[k] for k in ("20%_relative", "10%_relative", "5%_relative",
                                  "2%_relative", "1%_relative")]
    assert ordered == sorted(ordered)


def test_mde_honours_explicit_parameters(client):
    strict = client.get(
        f"/experiments/{HEALTHY}/mde",
        params={"baseline_rate": 0.04, "n_per_arm": 20_000, "alpha": 0.01, "power": 0.9},
    ).json()
    lenient = client.get(
        f"/experiments/{HEALTHY}/mde",
        params={"baseline_rate": 0.04, "n_per_arm": 20_000, "alpha": 0.05, "power": 0.8},
    ).json()
    assert strict["absolute_mde"] > lenient["absolute_mde"]


def test_invalid_parameters_are_rejected(client):
    assert client.get(f"/experiments/{HEALTHY}/mde", params={"alpha": 1.5}).status_code == 422
    assert client.get(f"/experiments/{HEALTHY}/mde", params={"n_per_arm": 0}).status_code == 422


# --- Caching -----------------------------------------------------------------


def test_readouts_are_cached_between_requests(client):
    """Not a speed optimisation -- an Azure SQL auto-pause cost guard.

    Every query wakes a paused serverless database for a minimum of an hour, so
    an uncached readout endpoint lets ordinary traffic burn the monthly free
    vCore grant. See docs/COSTS.md.
    """
    service.cache_clear()
    assert service.cache_stats()["entries"] == 0

    client.get(f"/experiments/{HEALTHY}/readout")
    stats = service.cache_stats()
    assert HEALTHY in stats["keys"]

    client.get(f"/experiments/{HEALTHY}/readout")
    assert service.cache_stats()["entries"] == stats["entries"]


def test_cached_and_fresh_readouts_agree(client):
    service.cache_clear()
    first = client.get(f"/experiments/{HEALTHY}/readout").json()
    cached = client.get(f"/experiments/{HEALTHY}/readout").json()
    assert first["metrics"] == cached["metrics"]
