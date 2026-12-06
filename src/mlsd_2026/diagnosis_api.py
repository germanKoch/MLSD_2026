"""OpenRouter client for the published Online Boutique model, with a shared USD cap."""

import json
import os
import sqlite3
import time
import urllib.request
from contextlib import closing, contextmanager
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

WORK = Path(__file__).resolve().parents[2] / "runs" / "incident_diagnosis"
MODEL = "openai/gpt-4.1-mini"
NANO = 10**9
PROJECT_CAP = 10 * NANO
CASE_CAP = NANO // 10
# Published cost ledgers: 0.937171240 + 7.357691512 USD.
ARCHIVED_SPEND = 8_294_862_752
# Per-token price ceilings from the frozen Online Boutique configuration, in nano-USD.
INPUT_RATE, OUTPUT_RATE, MAX_OUTPUT = 400, 1600, 720


class BudgetError(RuntimeError):
    pass


def nanos(value):
    cost = Decimal(str(value))
    if not cost.is_finite() or cost < 0:
        raise ValueError("Invalid USD amount")
    return int((cost * NANO).to_integral_value(rounding=ROUND_CEILING))


def api_key():
    env = {}
    path = Path(".env")
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line:
                name, value = line.split("=", 1)
                env[name.strip()] = value.strip().strip('"').strip("'")
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_KEY"):
        if key := os.environ.get(name) or env.get(name):
            return key
    raise RuntimeError("Missing OpenRouter key")


def request(path, payload=None, timeout=25):
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1" + path,
        data=payload,
        headers={
            "Authorization": "Bearer " + api_key(),
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


@contextmanager
def database():
    with closing(sqlite3.connect(WORK / "cost.sqlite")) as db, db:
        db.row_factory = sqlite3.Row
        yield db


class Chat:
    def __init__(self, run):
        self.run = run
        self.start = time.monotonic()
        WORK.mkdir(parents=True, exist_ok=True)
        with database() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS calls (
                    id INTEGER PRIMARY KEY, run TEXT, reserved INTEGER, actual INTEGER,
                    status TEXT, request TEXT, response TEXT, elapsed REAL
                );
                CREATE TABLE IF NOT EXISTS budget (id INTEGER PRIMARY KEY, prior INTEGER);
            """)
        usage = nanos(request("/key")["data"]["usage"])
        with database() as db:
            db.execute("BEGIN IMMEDIATE")
            billed = db.execute(
                "SELECT coalesce(sum(actual), 0) FROM calls"
            ).fetchone()[0]
            db.execute(
                "INSERT INTO budget VALUES(1,?) ON CONFLICT(id) DO UPDATE SET prior=max(prior,excluded.prior)",
                (max(ARCHIVED_SPEND, usage - billed),),
            )

    def __call__(self, messages, tools=None):
        if any(
            m.get("content") is not None and not isinstance(m["content"], str)
            for m in messages
        ):
            raise ValueError("Only text observations are supported")
        if any(t.get("type") != "function" for t in tools or []):
            raise ValueError("Only local function tools are supported")
        payload = {
            "model": MODEL,
            "messages": messages,
            "temperature": 0,
            "max_tokens": MAX_OUTPUT,
            "provider": {
                "only": ["openai"],
                "allow_fallbacks": False,
                "require_parameters": True,
                "max_price": {
                    "prompt": INPUT_RATE / 1000,
                    "completion": OUTPUT_RATE / 1000,
                    "request": 0,
                },
            },
        }
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        # UTF-8 bytes conservatively bound text tokens; allow for provider framing.
        prompt_bound = len(raw) + 1024 + 96 * (len(messages) + len(tools or []))
        reserve = prompt_bound * INPUT_RATE + (MAX_OUTPUT + 32) * OUTPUT_RATE
        with database() as db:
            db.execute("BEGIN IMMEDIATE")
            spent, case, disputed = db.execute(
                """SELECT coalesce(sum(coalesce(actual,reserved)),0),
                coalesce(sum(CASE WHEN run=? THEN coalesce(actual,reserved) END),0),
                count(CASE WHEN status='billing_mismatch' OR (run=? AND actual IS NULL) THEN 1 END) FROM calls""",
                (self.run, self.run),
            ).fetchone()
            prior = db.execute("SELECT prior FROM budget WHERE id=1").fetchone()[0]
            if (
                disputed
                or prior + spent + reserve > PROJECT_CAP
                or case + reserve > CASE_CAP
            ):
                raise BudgetError("Project or incident spending limit")
            remain = 120 - (time.monotonic() - self.start)
            if remain < 1:
                raise TimeoutError("Incident deadline")
            call = db.execute(
                "INSERT INTO calls(run,reserved,status,request) VALUES(?,?,'reserved',?)",
                (self.run, reserve, raw.decode()),
            ).lastrowid

        started = time.monotonic()
        response = None
        try:
            response = request("/chat/completions", raw, timeout=min(60, remain))
            actual = nanos(response["usage"]["cost"])
        except Exception as exc:
            with database() as db:
                db.execute(
                    "UPDATE calls SET status=?,response=?,elapsed=? WHERE id=?",
                    (
                        type(exc).__name__,
                        json.dumps(response),
                        time.monotonic() - started,
                        call,
                    ),
                )
            raise
        mismatch = actual > reserve or response.get("provider") != "OpenAI"
        with database() as db:
            db.execute(
                "UPDATE calls SET actual=?,status=?,response=?,elapsed=? WHERE id=?",
                (
                    actual,
                    "billing_mismatch" if mismatch else "charged",
                    json.dumps(response),
                    time.monotonic() - started,
                    call,
                ),
            )
        if mismatch:
            raise BudgetError("Charge or provider outside the verified bound")
        return response["choices"][0]["message"]

    def calls(self):
        with database() as db:
            rows = db.execute(
                """SELECT id, status, actual / 1e9 AS cost_usd,
                   reserved / 1e9 AS reserved_usd, elapsed AS elapsed_s,
                   json_extract(response, '$.usage.prompt_tokens') AS tokens_in,
                   json_extract(response, '$.usage.completion_tokens') AS tokens_out
                   FROM calls WHERE run=? ORDER BY id""",
                (self.run,),
            )
            return [dict(row) for row in rows]
