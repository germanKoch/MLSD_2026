import sqlite3
from pathlib import Path
from stat import S_ISREG
from threading import Lock
from uuid import UUID
from weakref import WeakValueDictionary

from .. import storage
from ..llm import ledger
from ..messaging import repository
from .models import DiagnosisRequest, DiagnosisResponse, PreparedIncident, Report
from .service import diagnose


def is_window(path: Path) -> bool:
    try:
        return S_ISREG(path.lstat().st_mode)
    except FileNotFoundError:
        # A missing mount must not turn every request into a permanent miss.
        path.parent.stat()
        return False


def has_valid_window(cases: Path) -> bool:
    for path in cases.glob("*.json"):
        try:
            if not is_window(path):
                continue
            case = PreparedIncident.model_validate_json(path.read_bytes())
            if case.id == path.stem:
                return True
        except (OSError, ValueError):
            continue
    return False


def parse_key(key: bytes | None) -> UUID | None:
    try:
        return UUID((key or b"").decode())
    except ValueError:
        return None


class DiagnosisFacade:
    def __init__(self, cases: Path):
        self.cases = cases
        self.locks = WeakValueDictionary()
        self.guard = Lock()
        repository.initialize()

    def handle(self, key: bytes | None, payload: bytes | None) -> DiagnosisResponse:
        request_id = parse_key(key)
        try:
            request = DiagnosisRequest.model_validate_json(payload or b"")
            if request_id != request.request_id:
                raise ValueError("Mismatched request ID")
        except ValueError:
            return DiagnosisResponse(
                request_id=request_id, status="failed", error="invalid_request"
            )

        with self.guard:
            lock = self.locks.setdefault(request_id, Lock())
        with lock:
            row, created = repository.register(request)
            if (row["incident_id"], row["method"]) != (
                request.incident_id,
                request.method,
            ):
                return DiagnosisResponse(
                    request_id=request_id, status="failed", error="request_conflict"
                )
            if row["response"]:
                return DiagnosisResponse.model_validate_json(row["response"])

            response = self._run(request, row["run"], created)
            if response.error != "unavailable_window_or_storage":
                repository.save(response)
            return response

    def _run(
        self, request: DiagnosisRequest, run: str, created: bool
    ) -> DiagnosisResponse:
        def failed(error: str):
            return DiagnosisResponse(
                request_id=request.request_id, status="failed", error=error
            )

        path = self.cases / f"{request.incident_id}.json"
        saved = storage.report_path(run)
        try:
            if not created and saved.exists():
                report = Report.model_validate_json(saved.read_bytes())
                if (report.run, report.id, report.method) != (
                    run,
                    request.incident_id,
                    request.method,
                ):
                    return failed("invalid_report")
            else:
                if not created and request.method != "B1":
                    ledger.initialize()
                    if ledger.calls(run):
                        return failed("interrupted")
                if not is_window(path):
                    return failed("unknown_incident")
                report = diagnose(path, request.method, request.incident_id, run=run)
        except (ValueError, LookupError, TypeError, OSError, sqlite3.Error):
            return failed("unavailable_window_or_storage")

        status = report.prediction.status
        if status in {"error", "over_limit"}:
            return DiagnosisResponse(
                request_id=request.request_id,
                status="failed",
                error="model_error" if status == "error" else status,
                result=report,
            )
        return DiagnosisResponse(
            request_id=request.request_id, status="completed", result=report
        )
