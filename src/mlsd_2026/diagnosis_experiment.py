"""Diagnose one prepared Online Boutique incident and save the complete run."""

import argparse
import asyncio
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from uuid import uuid4

from . import atomic_json
from . import diagnosis_api as api


async def diagnose_with_model(case, method, chat):
    from .diagnosis_agent import run

    async with chat:
        return await run(case, method, chat)


def infer(path, method, expected_id=None):
    raw = path.read_bytes()
    case = json.loads(raw)
    case_id = case["id"]
    if expected_id is not None and case_id != expected_id:
        raise ValueError("Mismatched incident ID")
    run_id = uuid4().hex
    start = time.monotonic()
    chat = None
    if method == "B1":
        ranking = case["ranking"]
        records = case["metrics"][:1] if case["b1_fault"] else []
        prediction = {
            "status": "ok" if case["b1_fault"] else "abstain",
            "service": ranking[0] if case["b1_fault"] else None,
            "alternatives": ranking[1:3] if case["b1_fault"] else [],
            "fault": case["b1_fault"],
            "evidence": [row["id"] for row in records],
            "tool_trace": [],
        }
    else:
        try:
            chat = api.Chat(run_id)
            prediction = asyncio.run(diagnose_with_model(case, method, chat))
        except sqlite3.Error:
            raise
        except Exception as exc:
            prediction = {
                "status": "error",
                "error": type(exc).__name__,
                "tool_trace": [],
            }
        records = [
            row
            for step in prediction["tool_trace"]
            if step["tool"] != "search_runbooks"
            for row in step["observation"].get("records", [])
            if row["id"] in prediction.get("evidence", [])
        ]
    elapsed = time.monotonic() - start
    if elapsed > 120:
        prediction["status"] = "over_limit"
    calls = chat.calls() if chat else []
    report = {
        "id": case_id,
        "window": case["window"],
        "run": run_id,
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "method": method,
        "model": None if method == "B1" else api.MODEL,
        "prediction": prediction,
        "observations": {row["id"]: row for row in records},
        "elapsed_s": round(elapsed, 4),
        "calls": calls,
        "cost_usd": sum(c["cost_usd"] or 0 for c in calls),
        "unconfirmed_usd": sum(
            c["reserved_usd"] for c in calls if c["cost_usd"] is None
        ),
        "tokens_in": sum(c["tokens_in"] or 0 for c in calls),
        "tokens_out": sum(c["tokens_out"] or 0 for c in calls),
    }
    target = api.WORK / f"{run_id}.json"
    atomic_json(target, report)
    return target, report


def diagnose(path, method):
    target, report = infer(path, method)
    return target, report["prediction"]["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--method", required=True, choices=["B1", "B2", "agent"])
    args = parser.parse_args()
    target, status = diagnose(args.case, args.method)
    print(target)
    return int(status in {"error", "over_limit"})


if __name__ == "__main__":
    raise SystemExit(main())
