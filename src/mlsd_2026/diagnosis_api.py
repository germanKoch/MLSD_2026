"""One OpenAI SDK client and spending ledger per Online Boutique run."""

import asyncio
import json
import os
import sqlite3
import time
from contextlib import closing, contextmanager
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

import httpx2 as httpx
from openai import AsyncOpenAI

WORK = Path(__file__).resolve().parents[2] / "runs" / "incident_diagnosis"
BASE = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-4.1-mini"
NANO = 10**9
PROJECT_CAP = 10 * NANO
CASE_CAP = NANO // 10
# Published cost ledgers: 0.937171240 + 7.357691512 USD.
ARCHIVED_SPEND = 8_294_862_752
INPUT_RATE, OUTPUT_RATE, MAX_OUTPUT = 400, 1600, 720
PROVIDER = {
    "only": ["openai"],
    "allow_fallbacks": False,
    "require_parameters": True,
    "max_price": {
        "prompt": INPUT_RATE / 1000,
        "completion": OUTPUT_RATE / 1000,
        "request": 0,
    },
}


class BudgetError(RuntimeError):
    pass


def nanos(value):
    cost = Decimal(str(value))
    if not cost.is_finite() or cost < 0:
        raise ValueError("Invalid USD amount")
    return int((cost * NANO).to_integral_value(rounding=ROUND_CEILING))


def text_only(content):
    if content is None or isinstance(content, str):
        return True
    return isinstance(content, list) and all(
        part.get("type") == "text" for part in content
    )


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


@contextmanager
def database():
    with closing(sqlite3.connect(WORK / "cost.sqlite")) as db, db:
        db.row_factory = sqlite3.Row
        yield db


class Chat(httpx.AsyncClient):
    """Meter the exact HTTP exchange made by either SDK before it reaches OpenRouter."""

    def __init__(self, run, *, transport=None):
        super().__init__(transport=transport or httpx.AsyncHTTPTransport(), timeout=60)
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

    async def __aenter__(self):
        await super().__aenter__()
        try:
            self.client = AsyncOpenAI(
                api_key=api_key(), base_url=BASE, http_client=self, max_retries=0
            )
            key = await self.client.get("/key", cast_to=dict, options={"timeout": 25})
            usage = nanos(key["data"]["usage"])
            with database() as db:
                db.execute("BEGIN IMMEDIATE")
                billed = db.execute(
                    "SELECT coalesce(sum(actual),0) FROM calls"
                ).fetchone()[0]
                db.execute(
                    "INSERT INTO budget VALUES(1,?) ON CONFLICT(id) DO UPDATE SET prior=max(prior,excluded.prior)",
                    (max(ARCHIVED_SPEND, usage - billed),),
                )
        except BaseException:
            await self.aclose()
            raise
        return self

    def reserve(self, raw):
        payload = json.loads(raw)
        output = payload.get("max_completion_tokens", payload.get("max_tokens"))
        if (
            payload.get("model") != MODEL
            or payload.get("provider") != PROVIDER
            or output != MAX_OUTPUT
            or payload.get("n", 1) != 1
            or payload.get("stream")
        ):
            raise BudgetError(
                "Request outside the pinned model, provider or token limits"
            )
        messages = payload["messages"]
        if not all(text_only(message.get("content")) for message in messages):
            raise ValueError("Only text observations are supported")
        tools = payload.get("tools") or []
        if any(tool.get("type") != "function" for tool in tools):
            raise ValueError("Only local function tools are supported")
        # UTF-8 bytes conservatively bound text tokens; allow for provider framing.
        prompt = len(raw) + 1024 + 96 * (len(messages) + len(tools))
        bound = prompt * INPUT_RATE + (output + 32) * OUTPUT_RATE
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
                or prior + spent + bound > PROJECT_CAP
                or case + bound > CASE_CAP
            ):
                raise BudgetError("Project or incident spending limit")
            call = db.execute(
                "INSERT INTO calls(run,reserved,status,request) VALUES(?,?,'reserved',?)",
                (self.run, bound, raw.decode()),
            ).lastrowid
        return call, bound

    async def send(self, request, **kwargs):
        kwargs["follow_redirects"] = False
        if request.method == "GET" and str(request.url) == BASE + "/key":
            return await super().send(request, **kwargs)
        if request.method != "POST" or str(request.url) != BASE + "/chat/completions":
            raise ValueError("Unsupported OpenRouter endpoint")
        started = time.monotonic()
        remaining = self.start + 120 - started
        if remaining <= 0:
            raise TimeoutError("Incident deadline")
        call, bound = self.reserve(request.content)
        body, actual = None, None
        try:
            async with asyncio.timeout(min(60, remaining)):
                response = await super().send(request, **kwargs)
                await response.aread()
            body = response.text
            body = json.loads(body)
            if response.is_error and (
                not isinstance(body, dict) or "cost" not in (body.get("usage") or {})
            ):
                status = f"HTTP {response.status_code}"
                return response
            actual = nanos(body["usage"]["cost"])
            if actual > bound or body.get("provider") != "OpenAI":
                raise BudgetError("Charge or provider outside the verified bound")
            status = "charged"
            return response
        except BaseException as exc:
            status = (
                "billing_mismatch"
                if isinstance(exc, BudgetError)
                else type(exc).__name__
            )
            raise
        finally:
            with database() as db:
                db.execute(
                    "UPDATE calls SET actual=?,status=?,response=?,elapsed=? WHERE id=?",
                    (
                        actual,
                        status,
                        json.dumps(body),
                        time.monotonic() - started,
                        call,
                    ),
                )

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
