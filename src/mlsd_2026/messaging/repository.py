import sqlite3
from contextlib import closing, contextmanager
from uuid import uuid4

from .. import storage
from ..diagnosis.models import DiagnosisRequest, DiagnosisResponse


@contextmanager
def database():
    with closing(sqlite3.connect(storage.WORK / "requests.sqlite")) as db, db:
        db.row_factory = sqlite3.Row
        yield db


def initialize():
    storage.WORK.mkdir(parents=True, exist_ok=True)
    with database() as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("""
            CREATE TABLE IF NOT EXISTS requests (
                request_id TEXT PRIMARY KEY, incident_id TEXT NOT NULL,
                method TEXT NOT NULL, run TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'processing', response TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)


def ready() -> bool:
    try:
        with database() as db:
            db.execute("SELECT request_id FROM requests LIMIT 1")
        return True
    except sqlite3.Error:
        return False


def register(request: DiagnosisRequest) -> tuple[sqlite3.Row, bool]:
    key = str(request.request_id)
    with database() as db:
        created = db.execute(
            """INSERT INTO requests(request_id, incident_id, method, run)
               VALUES (?, ?, ?, ?) ON CONFLICT(request_id) DO NOTHING""",
            (key, request.incident_id, request.method, uuid4().hex),
        ).rowcount
        row = db.execute("SELECT * FROM requests WHERE request_id=?", (key,)).fetchone()
        return row, bool(created)


def save(response: DiagnosisResponse):
    with database() as db:
        db.execute(
            """UPDATE requests SET status=?, response=?, updated_at=CURRENT_TIMESTAMP
               WHERE request_id=? AND status='processing'""",
            (response.status, response.payload(), str(response.request_id)),
        )


def published(responses: list[DiagnosisResponse]):
    with database() as db:
        db.executemany(
            """UPDATE requests SET status='published', updated_at=CURRENT_TIMESTAMP
               WHERE request_id=? AND response=?""",
            [(str(r.request_id), r.payload()) for r in responses],
        )
