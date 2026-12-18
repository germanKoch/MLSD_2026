"""HTTP access to one prepared, read-only incident window at a time."""

import asyncio
import os
import sqlite3
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.routing import Route

from .diagnosis_experiment import infer

CASES = Path(os.getenv("DIAGNOSIS_CASES", "runs/prepared/cases"))
LOCAL = asyncio.Semaphore(8)
MODEL = asyncio.Semaphore(4)


class DiagnosisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    incident_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    method: Literal["B1", "B2", "agent"]


def is_window(path):
    return not path.is_symlink() and path.is_file()


def public_report(report):
    """Keep the raw model output and the full tool transcript in the local log."""
    prediction = report["prediction"]
    prediction.pop("tool_trace")
    prediction.pop("raw_report", None)
    report.pop("calls")
    evidence = report["observations"]
    status = prediction["status"]
    title = f"### {report['id']} · {report['method']} · {status}"
    lines = [title]
    if status == "ok":
        lines.append(f"**{prediction['service']}** / {prediction['fault']}")
        if prediction.get("explanation"):
            lines.append(prediction["explanation"])
        if prediction.get("alternatives"):
            lines.append("Другие кандидаты - " + ", ".join(prediction["alternatives"]))
        if evidence:
            lines.append("Наблюдения - " + ", ".join(evidence))
        lines.extend(f"- {check}" for check in prediction.get("checks", []))
    report["markdown"] = "\n\n".join(lines)
    return report


async def diagnose(request):
    media_type = request.headers.get("content-type", "").partition(";")[0]
    if media_type.strip().lower() != "application/json":
        return JSONResponse({"error": "expected_json"}, 415)
    try:
        query = DiagnosisRequest.model_validate_json(await request.body())
    except ValidationError:
        return JSONResponse({"error": "invalid_request"}, 422)

    path = CASES / f"{query.incident_id}.json"
    if not is_window(path):
        return JSONResponse({"error": "unknown_incident"}, 404)
    slots = LOCAL if query.method == "B1" else MODEL
    if slots.locked():
        return JSONResponse({"error": "busy"}, 429, headers={"Retry-After": "1"})
    async with slots:
        try:
            _, report = await run_in_threadpool(
                infer, path, query.method, query.incident_id
            )
        except (ValueError, LookupError, TypeError, OSError, sqlite3.Error):
            return JSONResponse({"error": "unavailable_window_or_storage"}, 503)
    status = report["prediction"]["status"]
    code = {"error": 502, "over_limit": 504}.get(status, 200)
    return JSONResponse(public_report(report), code)


async def health(request):
    ready = any(is_window(path) for path in CASES.glob("*.json"))
    return JSONResponse({"ready": ready}, 200 if ready else 503)


app = Starlette(
    routes=[Route("/health", health), Route("/v1/diagnose", diagnose, methods=["POST"])]
)
