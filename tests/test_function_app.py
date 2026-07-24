"""What the Azure Function is allowed to import, and how thin it stays.

`azure-functions` is not a dependency of the API, so `function_app.py` itself
cannot be imported here. What *can* be checked -- and matters more -- is the
import surface it pulls in, because on a Consumption plan every megabyte of
dependency is cold-start latency paid on every scheduled run.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FUNCTIONS = REPO_ROOT / "functions"


def test_the_function_app_exists_with_its_config():
    assert (FUNCTIONS / "function_app.py").exists()
    assert (FUNCTIONS / "host.json").exists()
    assert (FUNCTIONS / "requirements.txt").exists()


def test_the_loader_does_not_drag_in_the_api_or_scipy():
    """The Function imports the loader; it must not pull the whole project.

    Asserted by importing in a clean subprocess and inspecting sys.modules,
    rather than by reading the import statements -- a transitive import three
    modules deep would be invisible to inspection and very visible in cold-start
    time.
    """
    probe = (
        "import sys;"
        "import beacon.ingest.loader, beacon.ingest.wikipedia, beacon.landing.sinks;"
        "heavy = [m for m in ('scipy', 'fastapi', 'uvicorn', 'starlette', 'httpx')"
        " if m in sys.modules];"
        "print(','.join(heavy))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    leaked = result.stdout.strip()
    assert leaked == "", (
        f"the Function's import path pulls in {leaked}, which is dead weight in "
        "its deployment package and cold start"
    )


def test_function_requirements_exclude_the_api_stack():
    text = (FUNCTIONS / "requirements.txt").read_text(encoding="utf-8").lower()
    installed = [
        line.split(">=")[0].split("==")[0].strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    for unwanted in ("fastapi", "uvicorn", "scipy"):
        assert unwanted not in installed, f"{unwanted} does not belong in the Function"
    for needed in ("azure-functions", "sqlalchemy", "pymssql", "pyarrow"):
        assert needed in installed, f"the Function needs {needed}"


def test_the_trigger_stays_a_thin_wrapper():
    """Logic reachable only by deploying is logic only tested in production.

    A soft ceiling, not a style rule: if this file grows past a couple of
    hundred lines, something that belongs in `beacon.ingest` -- where pytest can
    reach it -- has drifted into the trigger.
    """
    source = (FUNCTIONS / "function_app.py").read_text(encoding="utf-8")
    code_lines = [
        line for line in source.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(code_lines) < 200

    # It must delegate rather than reimplement.
    assert "from beacon.ingest.loader import run" in source
    assert "app.timer_trigger" in source


def test_the_timer_does_not_fire_on_startup():
    """`run_on_startup=True` re-fires on every scale-out and every deployment,
    which on a Consumption plan is a surprising amount of load against a
    database that is trying to stay auto-paused."""
    source = (FUNCTIONS / "function_app.py").read_text(encoding="utf-8")
    assert "run_on_startup=False" in source
    assert "run_on_startup=True" not in source


def test_the_connection_is_closed_explicitly():
    """An Azure SQL serverless database cannot auto-pause while a connection is
    open, so a leaked connection is a bill rather than a leak."""
    source = (FUNCTIONS / "function_app.py").read_text(encoding="utf-8")
    assert source.count("db.close()") >= 2
    assert source.count("finally:") >= 2


@pytest.mark.parametrize("workflow", ["ci.yml"])
def test_the_workflow_gates_deploys_on_secrets_existing(workflow):
    """CI must be green before any Azure resource exists.

    A pipeline that fails red until infrastructure catches up trains you to
    ignore it, and an ignored pipeline is worse than none.
    """
    text = (REPO_ROOT / ".github" / "workflows" / workflow).read_text(encoding="utf-8")
    assert "has_azure" in text and "has_dockerhub" in text
    assert "needs.config.outputs.has_azure == 'true'" in text
    assert 'pytest -q -m "not slow and not network"' in text


def test_the_workflow_stages_the_beacon_package_for_the_function():
    """The Function App root must contain what it imports."""
    text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "cp -r beacon functions/beacon" in text
    # ...and that copy must not be committed, or there would be two loaders.
    assert not (FUNCTIONS / "beacon").exists()
