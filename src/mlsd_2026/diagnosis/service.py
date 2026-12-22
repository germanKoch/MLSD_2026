import asyncio
import hashlib
import time
from pathlib import Path
from uuid import uuid4

from .. import storage
from ..llm import client
from .models import BaselineIncident, Method, ModelIncident, Report

SCHEMAS = {"B1": BaselineIncident, "B2": ModelIncident, "agent": ModelIncident}


def baseline(case: BaselineIncident) -> dict:
    found = case.b1_fault is not None and bool(case.metrics)
    return {
        "status": "ok" if found else "abstain",
        "service": case.ranking[0] if found else None,
        "alternatives": case.ranking[1:3] if found else [],
        "fault": case.b1_fault if found else None,
        "evidence": [case.metrics[0]["id"]] if found else [],
        "tool_trace": [],
    }


def diagnose(
    path: Path,
    method: Method,
    expected_id: str | None = None,
    *,
    run: str | None = None,
) -> Report:
    start = time.monotonic()
    raw = path.read_bytes()
    case = SCHEMAS[method].model_validate_json(raw)
    if expected_id is not None and case.id != expected_id:
        raise ValueError("Mismatched incident ID")

    run = run or uuid4().hex
    if isinstance(case, ModelIncident):
        from .agent import run_model

        deadline = start + client.DEADLINE
        prediction, calls = asyncio.run(run_model(case, method, run, deadline))
        records = [
            row
            for step in prediction["tool_trace"]
            if step["tool"] != "search_runbooks"
            for row in step["observation"].get("records", [])
        ]
    else:
        prediction, calls = baseline(case), []
        records = case.metrics[:1]

    elapsed = time.monotonic() - start
    if elapsed > client.DEADLINE:
        prediction["status"] = "over_limit"
    report = Report(
        id=case.id,
        run=run,
        method=method,
        model=None if method == "B1" else client.MODEL,
        window=case.window,
        input_sha256=hashlib.sha256(raw).hexdigest(),
        prediction=prediction,
        observations={r["id"]: r for r in records if r["id"] in prediction["evidence"]},
        elapsed_s=round(elapsed, 4),
        cost_usd=sum(c["cost_usd"] or 0 for c in calls),
        unconfirmed_usd=sum(c["reserved_usd"] for c in calls if c["cost_usd"] is None),
        tokens_in=sum(c["tokens_in"] or 0 for c in calls),
        tokens_out=sum(c["tokens_out"] or 0 for c in calls),
    )
    log = report.model_dump(exclude_computed_fields=True)
    log.update(prediction=prediction, calls=calls)
    storage.atomic_json(storage.report_path(run), log)
    return report
