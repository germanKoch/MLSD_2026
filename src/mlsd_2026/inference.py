import asyncio
import os
import sqlite3
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .diagnosis.models import Method, Report
from .diagnosis.service import diagnose

app = FastAPI(title="Incident diagnosis")
CASES = Path(os.getenv("DIAGNOSIS_CASES", "runs/prepared/cases"))
LOCAL = asyncio.Semaphore(8)
MODEL = asyncio.Semaphore(4)


class DiagnosisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    incident_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    method: Method


def is_window(path: Path) -> bool:
    return not path.is_symlink() and path.is_file()


@app.middleware("http")
async def require_json(request: Request, call_next):
    path = request.url.path.removeprefix(request.scope.get("root_path", ""))
    if request.method == "POST" and path == "/v1/diagnose":
        media_type = request.headers.get("content-type", "").partition(";")[0]
        if media_type.strip().lower() != "application/json":
            return JSONResponse({"error": "expected_json"}, 415)
    return await call_next(request)


@app.exception_handler(400)
@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse({"error": "invalid_request"}, 422)


@app.head("/health", include_in_schema=False)
@app.get("/health", responses={503: {"model": dict[str, bool]}})
def health(response: Response) -> dict[str, bool]:
    ready = any(is_window(path) for path in CASES.glob("*.json"))
    if not ready:
        response.status_code = 503
    return {"ready": ready}


class ErrorResponse(BaseModel):
    error: str


@app.post(
    "/v1/diagnose",
    response_model=Report,
    response_model_exclude_unset=True,
    responses={
        **{code: {"model": ErrorResponse} for code in (404, 415, 422, 429, 503)},
        502: {"model": Report},
        504: {"model": Report},
    },
)
async def infer(query: DiagnosisRequest, response: Response) -> Report | JSONResponse:
    path = CASES / f"{query.incident_id}.json"
    if not is_window(path):
        return JSONResponse({"error": "unknown_incident"}, 404)

    slots = LOCAL if query.method == "B1" else MODEL
    if slots.locked():
        return JSONResponse({"error": "busy"}, 429, headers={"Retry-After": "1"})
    async with slots:
        try:
            report = await run_in_threadpool(
                diagnose, path, query.method, query.incident_id
            )
        except (ValueError, LookupError, TypeError, OSError, sqlite3.Error):
            return JSONResponse({"error": "unavailable_window_or_storage"}, 503)
    response.status_code = {"error": 502, "over_limit": 504}.get(
        report.prediction.status, 200
    )
    return report
