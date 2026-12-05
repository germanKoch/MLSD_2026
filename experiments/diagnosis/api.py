"""Metered text-only OpenRouter calls, with a durable request/response journal."""

import hashlib
import json
import sqlite3
import time
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from urllib.error import HTTPError

from mlsd_2026.diagnosis_api import json_bytes, request

ROOT = Path("runs/diagnosis")
OLD_DB = Path("runs/initial_diagnosis/cost.sqlite")
NANO = 10**9
CAP = 10 * NANO
TRIAL_CAP = NANO // 10
PRIOR_FLOOR = 937_171_240


class BudgetError(RuntimeError):
    pass


def nanos(value):
    value = Decimal(str(value))
    if not value.is_finite() or value < 0:
        raise ValueError("Invalid price or cost")
    return int((value * NANO).to_integral_value(rounding=ROUND_CEILING))


def instant():
    return datetime.now(UTC).isoformat()


@contextmanager
def database():
    with closing(sqlite3.connect(ROOT / "api.sqlite", timeout=20)) as db, db:
        db.row_factory = sqlite3.Row
        yield db


def snapshot(model, catalog):
    # Only a first-party standard OpenAI text endpoint. Its output cap includes
    # reasoning. No web, hosted tools, BYOK, image or explicit cache writes.
    if (
        not model.startswith("openai/")
        or "/api/v1/chat/completions" not in catalog["endpoints"]
    ):
        raise ValueError(f"Unverified endpoint billing for {model}")
    endpoint_list = request(f"/models/{model}/endpoints")["data"]["endpoints"]
    e = next(e for e in endpoint_list if e["tag"] == "openai" and e["status"] == 0)
    price = e["pricing"]
    allowed = {
        "prompt",
        "completion",
        "request",
        "discount",
        "input_cache_read",
        "input_cache_write",
        "overrides",
        "web_search",
    }
    if set(price) - allowed or nanos(price.get("request", 0)):
        raise ValueError(f"Unsupported endpoint pricing for {model}")
    rate = {k: nanos(price[k]) for k in ("prompt", "completion")}
    if (
        not all(rate.values())
        or nanos(price.get("input_cache_read", 0)) > rate["prompt"]
    ):
        raise ValueError(f"Unverified token tariff for {model}")
    params = e["supported_parameters"]
    if not {"tools", "max_tokens"} <= set(params):
        raise ValueError(f"Endpoint does not support required parameters: {model}")
    # Reject inputs where a context tier can take effect. Price automatic
    # cache writes at the more expensive of the two input rates.
    limits = [int(tier["min_prompt_tokens"]) - 1 for tier in price.get("overrides", [])]
    return {
        "model": model,
        "canonical": catalog["canonical_slug"],
        "route": e["tag"],
        "provider": e["provider_name"],
        "rates_nano": rate,
        "parameters": params,
        "reasoning": catalog.get("reasoning") or {},
        "price": price,
        "context": min([e["context_length"], *limits]),
        "input_bound_nano": max(
            rate["prompt"], nanos(price.get("input_cache_write", 0))
        ),
        "output_limit": e["max_completion_tokens"],
    }


def setup(models):
    """Verify prices and reconcile already incurred costs before starting a panel."""
    account = request("/key")["data"]
    if (
        account.get("limit_remaining") is not None
        and float(account["limit_remaining"]) <= 0
    ):
        raise BudgetError("OpenRouter key exhausted")
    account_used = nanos(account["usage"])
    legacy = PRIOR_FLOOR
    if OLD_DB.exists():
        with closing(sqlite3.connect(OLD_DB)) as db:
            legacy = max(
                legacy, sum(nanos(r[0]) for r in db.execute("SELECT amount FROM calls"))
            )
    catalog = {m["id"]: m for m in request("/models")["data"]}
    rates = {m: snapshot(m, catalog[m]) for m in dict.fromkeys(models)}
    ROOT.mkdir(parents=True, exist_ok=True)
    with database() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS budget (id INTEGER PRIMARY KEY, prior INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS setups (time TEXT, account_usage INTEGER, snapshots TEXT);
            CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, run TEXT, step INTEGER, model TEXT, time TEXT,
                hash TEXT, payload TEXT, reserved INTEGER, actual INTEGER,
                status TEXT, elapsed REAL, response TEXT, error TEXT,
                input_tokens INTEGER, output_tokens INTEGER, reasoning_tokens INTEGER,
                UNIQUE(run, step));
        """)
        db.execute("BEGIN IMMEDIATE")
        billed = db.execute("SELECT coalesce(sum(actual),0) FROM calls").fetchone()[0]
        prior = max(legacy, account_used - billed)
        db.execute(
            "INSERT INTO budget VALUES(1,?) ON CONFLICT(id) DO UPDATE SET prior=max(prior,excluded.prior)",
            (prior,),
        )
        db.execute(
            "INSERT INTO setups VALUES(?,?,?)",
            (instant(), account_used, json.dumps(rates)),
        )
    return rates


def totals():
    with database() as db:
        prior = db.execute("SELECT prior FROM budget WHERE id=1").fetchone()[0]
        actual, unresolved, unknown = db.execute("""
            SELECT coalesce(sum(actual),0),
            coalesce(sum(CASE WHEN actual IS NULL THEN reserved END),0),
            count(*)-count(actual) FROM calls
        """).fetchone()
    bound = prior + actual + unresolved
    return {
        "prior": prior / NANO,
        "actual": actual / NANO,
        "reserved": unresolved / NANO,
        "total_bound": bound / NANO,
        "remaining": (CAP - bound) / NANO,
        "unknown": unknown,
    }


class Chat:
    def __init__(self, run_id, model_id, snapshot, effort=None, max_tokens=1200):
        if snapshot["model"] != model_id:
            raise ValueError("Model differs from price snapshot")
        if (
            type(max_tokens) is not int
            or not 0 < max_tokens <= snapshot["output_limit"]
        ):
            raise ValueError("Invalid output token cap")
        level = snapshot["reasoning"].get("supported_efforts")
        if effort and (
            "reasoning" not in snapshot["parameters"] or (level and effort not in level)
        ):
            raise ValueError(f"Unsupported effort {effort} for {model_id}")
        self.run = run_id
        self.model = model_id
        self.spec = snapshot
        self.effort = effort
        self.max_tokens = max_tokens
        self.start = time.monotonic()
        self.step = 0

    def __call__(self, messages, tools=None, response_format=None):
        if any(
            m.get("content") is not None and not isinstance(m["content"], str)
            for m in messages
        ):
            raise ValueError("Only text observations are allowed")
        if tools and any(t.get("type") != "function" for t in tools):
            raise ValueError("Only local function tools are allowed")
        price = self.spec["rates_nano"]
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "provider": {
                "only": [self.spec["route"]],
                "allow_fallbacks": False,
                "require_parameters": True,
                "max_price": {
                    "prompt": price["prompt"] / 1000,
                    "completion": price["completion"] / 1000,
                    "request": 0,
                },
            },
        }
        if self.effort:
            payload["reasoning"] = {"effort": self.effort, "exclude": True}
        elif "temperature" in self.spec["parameters"]:
            payload["temperature"] = 0
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        if response_format:
            payload["response_format"] = response_format
        encoded = json_bytes(payload)
        # Byte length conservatively bounds BPE tokens in these UTF-8 text
        # messages; include provider-side framing and function-schema overhead.
        prompt_bound = len(encoded) + 1024 + 96 * (len(messages) + len(tools or []))
        if prompt_bound + self.max_tokens > self.spec["context"]:
            raise BudgetError("Request exceeds verified context")
        reserve = (
            prompt_bound * self.spec["input_bound_nano"]
            + (self.max_tokens + 32) * price["completion"]
        )
        digest = hashlib.sha256(encoded).hexdigest()
        self.step += 1
        with database() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                "SELECT * FROM calls WHERE run=? AND step=?", (self.run, self.step)
            ).fetchone()
            if previous:
                if previous["status"] != "charged" or previous["hash"] != digest:
                    raise BudgetError(
                        "Previous attempt unresolved or payload changed; refusing duplicate charge"
                    )
                return json.loads(previous["response"])["choices"][0]["message"]
            total, trial, unknown_trial, fault = db.execute(
                """
                SELECT coalesce(sum(coalesce(actual,reserved)),0),
                coalesce(sum(CASE WHEN run=? THEN coalesce(actual,reserved) END),0),
                count(CASE WHEN run=? AND actual IS NULL THEN 1 END),
                count(CASE WHEN status='billing_mismatch' THEN 1 END)
                FROM calls""",
                (self.run, self.run),
            ).fetchone()
            prior = db.execute("SELECT prior FROM budget WHERE id=1").fetchone()[0]
            if (
                fault
                or unknown_trial
                or prior + total + reserve > CAP
                or trial + reserve > TRIAL_CAP
            ):
                raise BudgetError(
                    "Shared or trial spending limit, or unresolved billing"
                )
            remain = 120 - (time.monotonic() - self.start)
            if remain < 1:
                raise TimeoutError("Trial deadline")
            call_id = db.execute(
                "INSERT INTO calls(run,step,model,time,hash,payload,reserved,status) VALUES(?,?,?,?,?,?,?,'reserved')",
                (
                    self.run,
                    self.step,
                    self.model,
                    instant(),
                    digest,
                    encoded.decode(),
                    reserve,
                ),
            ).lastrowid
        start = time.monotonic()
        response = None
        try:
            response = request("/chat/completions", payload, timeout=remain)
            # Reasoning content is explicitly excluded in the request. Keep
            # usage counts, tool calls and the visible answer if a route adds it.
            for choice in response.get("choices", []):
                for field in ("reasoning", "reasoning_content", "reasoning_details"):
                    choice.get("message", {}).pop(field, None)
            usage = response["usage"]
            cost = nanos(usage["cost"])
            incoming, outgoing = (
                int(usage["prompt_tokens"]),
                int(usage["completion_tokens"]),
            )
            thinking = int(
                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                or 0
            )
            mismatch = (
                cost > reserve
                or response.get("provider") != self.spec["provider"]
                or usage.get("is_byok")
            )
            status = "billing_mismatch" if mismatch else "charged"
            with database() as db:
                db.execute(
                    "UPDATE calls SET actual=?,status=?,elapsed=?,response=?,input_tokens=?,output_tokens=?,reasoning_tokens=? WHERE id=?",
                    (
                        cost,
                        status,
                        time.monotonic() - start,
                        json.dumps(response),
                        incoming,
                        outgoing,
                        thinking,
                        call_id,
                    ),
                )
            if mismatch:
                raise BudgetError(
                    "Provider or charge outside verified bound; new calls disabled"
                )
            return response["choices"][0]["message"]
        except Exception as exc:
            error = type(exc).__name__
            if isinstance(exc, HTTPError):
                error = f"HTTP {exc.code}"
                # Only retain the public provider error code/message, not its
                # raw headers or echoed provider metadata.
                try:
                    body = json.loads(exc.read())
                    message = body["error"]
                    response = {
                        "error": {
                            "code": message.get("code"),
                            "message": message.get("message"),
                        }
                    }
                except (ValueError, KeyError, TypeError):
                    pass
            with database() as db:
                db.execute(
                    """
                    UPDATE calls SET status='unknown', elapsed=?,response=?,error=?
                    WHERE id=? AND actual IS NULL""",
                    (time.monotonic() - start, json.dumps(response), error, call_id),
                )
            raise

    def summary(self):
        with database() as db:
            rows = db.execute(
                "SELECT * FROM calls WHERE run=? ORDER BY step", (self.run,)
            ).fetchall()
        return {
            "cost": sum(r["actual"] or 0 for r in rows) / NANO,
            "reserved": sum(r["reserved"] for r in rows if r["actual"] is None) / NANO,
            "unknown": sum(r["actual"] is None for r in rows),
            "requests": len(rows),
            "input_tokens": sum(r["input_tokens"] or 0 for r in rows),
            "output_tokens": sum(r["output_tokens"] or 0 for r in rows),
            "reasoning_tokens": sum(r["reasoning_tokens"] or 0 for r in rows),
            "elapsed_s": round(time.monotonic() - self.start, 4),
            "call_ids": [r["id"] for r in rows],
        }
