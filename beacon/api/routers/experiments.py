"""Experiment endpoints: the readout as JSON, as HTML, and the power calculator."""

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from beacon.api import service
from beacon.api.templates.readout import render_index, render_readout
from beacon.stats.power import mde_binary, required_sample_size
from beacon.warehouse.database import get_db

router = APIRouter()


@router.get("/experiments", tags=["experiments"])
def list_experiments(db: Session = Depends(get_db)):
    """Every experiment in the warehouse, with its current verdict."""
    return {"experiments": service.list_experiments(db)}


@router.get("/experiments/{experiment_id}/readout", tags=["experiments"])
def readout(experiment_id: str, db: Session = Depends(get_db)):
    """The full statistical readout.

    Note the status code when SRM fires: **200, not 4xx**. The request was
    perfectly valid and the answer is a considered refusal carrying the
    diagnostics needed to fix the experiment. Returning an error status would
    push clients into their error path, which is exactly where those diagnostics
    get dropped. `verdict == "BLOCKED_SRM"` is the machine-readable signal, and
    `metrics` is empty because there is nothing trustworthy to report.
    """
    result = service.get_readout(db, experiment_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"no experiment {experiment_id!r}")
    return result.to_dict()


@router.get("/experiments/{experiment_id}/readout.html", response_class=HTMLResponse,
            tags=["experiments"])
def readout_html(experiment_id: str, db: Session = Depends(get_db)):
    """The same readout, rendered for a human."""
    result = service.get_readout(db, experiment_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"no experiment {experiment_id!r}")
    return HTMLResponse(render_readout(result))


@router.get("/experiments/{experiment_id}/mde", tags=["experiments"])
def mde(
    experiment_id: str,
    n_per_arm: int = Query(None, ge=2, description="Defaults to the smaller arm as loaded"),
    baseline_rate: float = Query(None, gt=0, lt=1, description="Defaults to the control rate"),
    alpha: float = Query(0.05, gt=0, lt=1),
    power: float = Query(0.80, gt=0, lt=1),
    db: Session = Depends(get_db),
):
    """Minimum detectable effect, and the sample size a target effect would need.

    Answers both directions of the planning question: what can this experiment
    see with the traffic it has, and what traffic would it need to see the effect
    somebody is hoping for.
    """
    result = service.get_readout(db, experiment_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"no experiment {experiment_id!r}")

    if baseline_rate is None:
        if result.blocked:
            raise HTTPException(
                status_code=400,
                detail="this experiment is SRM-blocked, so its control rate cannot be "
                       "trusted as a baseline; pass baseline_rate explicitly",
            )
        baseline_rate = result.metric(result.primary_metric).control_value
    if n_per_arm is None:
        n_per_arm = max(min(result.allocation.values()), 2)

    detectable = mde_binary(baseline_rate, n_per_arm, alpha=alpha, power=power)
    return {
        "experiment_id": experiment_id,
        **detectable.to_dict(),
        "sample_size_for": {
            f"{pct:g}%_relative": required_sample_size(
                baseline_rate, baseline_rate * pct / 100, alpha=alpha, power=power
            )
            for pct in (1, 2, 5, 10, 20)
        },
    }


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def index(db: Session = Depends(get_db)):
    return HTMLResponse(render_index(service.list_experiments(db)))
