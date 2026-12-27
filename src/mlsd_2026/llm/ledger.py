"""Atomic reservations and an audit log shared by all diagnosis runs."""

import json
import sqlite3
from contextlib import closing, contextmanager
from decimal import ROUND_CEILING, Decimal

from .. import storage

NANO = 10**9
PROJECT_CAP = 10 * NANO
CASE_CAP = NANO // 10
# Published cost ledgers: 0.937171240 + 7.357691512 USD.
ARCHIVED_SPEND = 8_294_862_752


class BudgetError(RuntimeError):
    pass


class SpendingLimit(BudgetError):
    """A new reservation would exceed the project or per-incident limit."""


def nanos(value) -> int:
    cost = Decimal(str(value))
    if not cost.is_finite() or cost < 0:
        raise ValueError("Invalid USD amount")
    return int((cost * NANO).to_integral_value(rounding=ROUND_CEILING))


@contextmanager
def database():
    with closing(sqlite3.connect(storage.WORK / "cost.sqlite")) as db, db:
        db.row_factory = sqlite3.Row
        yield db


def initialize():
    storage.WORK.mkdir(parents=True, exist_ok=True)
    with database() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, run TEXT, reserved INTEGER, actual INTEGER,
                status TEXT, request TEXT, response TEXT, elapsed REAL
            );
            CREATE TABLE IF NOT EXISTS budget (id INTEGER PRIMARY KEY, prior INTEGER);
        """)


def reconcile(usage: int):
    """Count charges outside this database without counting local calls twice."""
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        billed = db.execute("SELECT coalesce(sum(actual), 0) FROM calls").fetchone()[0]
        db.execute(
            """INSERT INTO budget VALUES(1, ?)
               ON CONFLICT(id) DO UPDATE SET prior = max(prior, excluded.prior)""",
            (max(ARCHIVED_SPEND, usage - billed),),
        )


def reserve(run: str, bound: int, request: bytes) -> int:
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        spent, current, disputed = db.execute(
            """SELECT coalesce(sum(coalesce(actual, reserved)), 0),
                      coalesce(sum(coalesce(actual, reserved)) FILTER (WHERE run = :run), 0),
                      count(*) FILTER (WHERE status = 'billing_mismatch'
                                      OR (run = :run AND actual IS NULL))
               FROM calls""",
            {"run": run},
        ).fetchone()
        prior = db.execute("SELECT prior FROM budget WHERE id = 1").fetchone()[0]
        if disputed:
            raise BudgetError("Unresolved charge")
        if prior + spent + bound > PROJECT_CAP or current + bound > CASE_CAP:
            raise SpendingLimit("Project or incident spending limit")
        return db.execute(
            "INSERT INTO calls(run,reserved,status,request) VALUES(?,?,'reserved',?)",
            (run, bound, request.decode()),
        ).lastrowid


def settle(call: int, actual: int | None, status: str, body, elapsed: float):
    with database() as db:
        db.execute(
            "UPDATE calls SET actual=?,status=?,response=?,elapsed=? WHERE id=?",
            (actual, status, json.dumps(body), elapsed, call),
        )


def calls(run: str) -> list[dict]:
    with database() as db:
        rows = db.execute(
            """SELECT id, status, actual / 1e9 AS cost_usd,
                      reserved / 1e9 AS reserved_usd, elapsed AS elapsed_s,
                      json_extract(response, '$.usage.prompt_tokens') AS tokens_in,
                      json_extract(response, '$.usage.completion_tokens') AS tokens_out
               FROM calls WHERE run=? ORDER BY id""",
            (run,),
        )
        return [dict(row) for row in rows]
