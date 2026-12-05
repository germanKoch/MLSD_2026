"""Metered OpenRouter client. One SQLite ledger is shared by all repetitions."""

import hashlib
import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://openrouter.ai/api/v1"
WORK = Path("runs/initial_diagnosis")
LIMITS = {"dev": 10, "validation": 20, "test": 15, "retry": 5}
MAX_OUTPUT = 720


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


def json_bytes(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()


def request(path, payload=None, timeout=25):
    body = None if payload is None else json_bytes(payload)
    req = urllib.request.Request(
        BASE + path,
        data=body,
        headers={
            "Authorization": "Bearer " + api_key(),
            "Content-Type": "application/json",
            "X-Title": "MLSD offline diagnosis",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def tariffs(models):
    catalog = {m["id"]: m for m in request("/models")["data"]}
    prices = {}
    for model in models:
        item = catalog[model]
        if "tools" not in item["supported_parameters"]:
            raise ValueError(f"No tool support: {model}")
        prices[model] = {k: float(item["pricing"][k]) for k in ("prompt", "completion")}
    return prices


def database():
    db = sqlite3.connect(WORK / "cost.sqlite", timeout=30)
    return db


def initialize():
    WORK.mkdir(parents=True, exist_ok=True)
    with database() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS calls
         (id INTEGER PRIMARY KEY, run TEXT, stage TEXT, amount REAL, actual REAL,
          input_tokens INTEGER, output_tokens INTEGER, generation TEXT, provider TEXT,
          digest TEXT, status TEXT)""")


class BudgetError(RuntimeError):
    pass


class Chat:
    def __init__(self, run, stage, model, price):
        self.run, self.stage, self.model, self.price = run, stage, model, price
        self.start = time.monotonic()
        self.calls = []

    def __call__(self, messages, tools=None):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": MAX_OUTPUT,
            "provider": {
                "require_parameters": True,
                "max_price": {
                    "prompt": self.price["prompt"] * 1e6,
                    "completion": self.price["completion"] * 1e6,
                },
            },
        }
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        # UTF-8 byte length and a framing allowance upper-bound token estimates.
        bound = (len(json_bytes(payload)) + 256) * self.price[
            "prompt"
        ] + MAX_OUTPUT * self.price["completion"]
        digest = hashlib.sha256(json_bytes(payload)).hexdigest()
        remain = 120 - (time.monotonic() - self.start)
        if remain < 1:
            raise TimeoutError("incident deadline")
        with database() as db:
            db.execute("BEGIN IMMEDIATE")
            global_spend, stage_spend, case_spend = db.execute(
                """SELECT coalesce(sum(amount),0), coalesce(sum(CASE WHEN stage=? THEN amount END),0),
                coalesce(sum(CASE WHEN run=? THEN amount END),0) FROM calls""",
                (self.stage, self.run),
            ).fetchone()
            if (
                global_spend + bound > 50
                or stage_spend + bound > LIMITS[self.stage]
                or case_spend + bound > 0.10
            ):
                raise BudgetError("pre-call budget limit")
            call_id = db.execute(
                "INSERT INTO calls(run,stage,amount,digest,status) VALUES(?,?,?,?,?)",
                (self.run, self.stage, bound, digest, "reserved"),
            ).lastrowid
        try:
            res = request("/chat/completions", payload, timeout=min(60, remain))
            if res.get("error"):
                raise RuntimeError(
                    "OpenRouter response error: " + str(res["error"].get("code"))
                )
            usage = res["usage"]
            cost = float(usage["cost"])  # Never interpret unreported usage as zero.
            if cost < 0:
                raise ValueError("Invalid cost")
            meta = {
                "cost": cost,
                "tokens_in": usage["prompt_tokens"],
                "tokens_out": usage["completion_tokens"],
                "provider": res.get("provider"),
                "generation": res["id"],
                "request_hash": digest,
                "finish": res["choices"][0]["finish_reason"],
            }
            self.calls.append(meta)
            with database() as db:
                db.execute(
                    "UPDATE calls SET amount=?,actual=?,input_tokens=?,output_tokens=?,generation=?,provider=?,status='charged' WHERE id=?",
                    (
                        cost,
                        cost,
                        meta["tokens_in"],
                        meta["tokens_out"],
                        meta["generation"],
                        meta["provider"],
                        call_id,
                    ),
                )
            return res["choices"][0]["message"]
        except Exception as err:
            with database() as db:
                db.execute(
                    "UPDATE calls SET status=? WHERE id=?",
                    (type(err).__name__, call_id),
                )
            raise
