"""Diagnose one prepared Online Boutique incident and save the complete run."""

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path
from uuid import uuid4

from . import diagnosis_api as api
from .diagnosis_data import atomic_json


async def diagnose_with_model(case, method, chat):
    from .diagnosis_agent import run

    async with chat:
        return await run(case, method, chat)


def diagnose(path, method):
    raw = path.read_bytes()
    case = json.loads(raw)
    case_id = case["id"]
    run_id = uuid4().hex
    start = time.monotonic()
    chat = None
    if method == "B1":
        ranking = case["ranking"]
        prediction = {
            "status": "ok",
            "service": ranking[0],
            "alternatives": ranking[1:3],
            "fault": case["b1_fault"],
            "tool_trace": [],
        }
    else:
        try:
            chat = api.Chat(run_id)
            prediction = asyncio.run(diagnose_with_model(case, method, chat))
        except Exception as exc:
            prediction = {
                "status": "error",
                "error": type(exc).__name__,
                "tool_trace": [],
            }
    elapsed = time.monotonic() - start
    if elapsed > 120:
        prediction["status"] = "over_limit"
    calls = chat.calls() if chat else []
    report = {
        "id": case_id,
        "run": run_id,
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "method": method,
        "model": None if method == "B1" else api.MODEL,
        "prediction": prediction,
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
    return target, prediction["status"]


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
