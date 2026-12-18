"""Measure closed-loop HTTP latency and throughput for prepared incidents."""

import argparse
import asyncio
import csv
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import httpx2 as httpx

COMPLETED = {"ok", "partial", "abstain"}


async def request(client, url, method, incident):
    payload = {"incident_id": incident, "method": method}
    try:
        response = await client.post(url, json=payload)
    except httpx.HTTPError as error:
        return 0, type(error).__name__, {}
    code = response.status_code
    try:
        report = response.json()
        status = report["prediction"]["status"]
        if (
            report["id"] == incident
            and report["method"] == method
            and report["run"]
            and (code != 200 or status in COMPLETED)
        ):
            return code, status, report
    except (ValueError, KeyError, TypeError):
        pass
    return code, "invalid_response" if code == 200 else "http_error", {}


async def run(args, cases):
    queue = iter(range(args.requests))
    counts = Counter()
    latencies = []
    cost = duration = 0

    async def worker():
        nonlocal cost, duration
        for index in queue:
            incident = cases[index % len(cases)]
            start = perf_counter() - origin
            code, status, report = await request(
                client, args.url, args.method, incident
            )
            duration = perf_counter() - origin
            ms = round(1000 * (duration - start), 4)
            counts[code, status] += 1
            if code == 200 and status in COMPLETED:
                latencies.append(ms)
            cost += report.get("cost_usd", 0)
            writer.writerow(
                [
                    args.method,
                    args.concurrency,
                    incident,
                    report.get("run"),
                    round(start, 6),
                    round(duration, 6),
                    ms,
                    code,
                    status,
                    report.get("cost_usd"),
                    report.get("unconfirmed_usd"),
                ]
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    limits = httpx.Limits(max_connections=args.concurrency)
    async with httpx.AsyncClient(timeout=130, limits=limits, trust_env=False) as client:
        with args.out.open("x", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(
                "method concurrency id run start_s finish_s latency_ms http status cost_usd unconfirmed_usd".split()
            )
            origin = perf_counter()
            await asyncio.gather(*(worker() for _ in range(args.concurrency)))

    print(dict(counts))
    print(f"{duration:.6f} s, {len(latencies) / duration:.3f} completed/s, ${cost:.9f}")
    latencies.sort()
    if latencies:
        for p in (50, 95, 99):
            rank = math.ceil(p * len(latencies) / 100)
            print(f"p{p} = {latencies[rank - 1]:.4f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/diagnose")
    parser.add_argument("--method", choices=["B1", "B2", "agent"], default="B1")
    parser.add_argument("--cases", type=Path, default=Path("runs/prepared/cases"))
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True, help="New CSV file")
    args = parser.parse_args()
    cases = sorted(path.stem for path in args.cases.glob("*.json"))
    if not cases:
        parser.error(f"No prepared cases in {args.cases}")
    if not 1 <= args.concurrency <= args.requests:
        parser.error("Expected 1 <= concurrency <= requests")
    asyncio.run(run(args, cases))
