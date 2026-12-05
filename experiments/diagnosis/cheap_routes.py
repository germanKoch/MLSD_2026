"""Pinned, text-only low-cost routes sharing the original spending ledger."""

import json
import threading
import time

from experiments.diagnosis import api

FREE = "baidu/ernie-5.5-flash-preview:free"
SOLAR = "upstage/solar-mini-4-5"
ROUTES = {FREE: "baidu", SOLAR: "upstage/zdr"}
_free_lock = threading.Lock()
_next_free = 0.0


def paced(chat):
    def call(*args, **kwargs):
        global _next_free
        with _free_lock:
            delay = max(0, _next_free - time.monotonic())
            time.sleep(delay)
            _next_free = time.monotonic() + 3.2
        return chat(*args, **kwargs)

    return call


def setup(models):
    models = sorted(set(models))
    specs = api.setup([m for m in models if m not in ROUTES])
    external = [m for m in models if m in ROUTES]
    if not external:
        return specs
    catalog = {m["id"]: m for m in api.request("/models")["data"]}
    for m in external:
        endpoints = api.request(f"/models/{m}/endpoints")["data"]["endpoints"]
        e = next(r for r in endpoints if r["tag"] == ROUTES[m] and r["status"] == 0)
        p = e["pricing"]
        if set(p) - {"prompt", "completion", "discount", "input_cache_read"} or not {
            "response_format",
            "max_tokens",
            "structured_outputs",
            "tools",
        } <= set(e["supported_parameters"]):
            raise ValueError("Route parameters or pricing changed: " + m)
        rate = {k: api.nanos(p[k]) for k in ("prompt", "completion")}
        if (m == FREE and any(rate.values())) or api.nanos(
            p.get("input_cache_read", 0)
        ) > rate["prompt"]:
            raise ValueError("Cannot verify route price")
        specs[m] = {
            "model": m,
            "canonical": catalog[m]["canonical_slug"],
            "route": e["tag"],
            "provider": e["provider_name"],
            "rates_nano": rate,
            "parameters": e["supported_parameters"],
            "reasoning": catalog[m].get("reasoning") or {},
            "price": p,
            "context": e["context_length"],
            "input_bound_nano": rate["prompt"],
            "output_limit": e["max_completion_tokens"],
        }
    with api.database() as db:
        usage = db.execute(
            "SELECT account_usage FROM setups ORDER BY rowid DESC LIMIT 1"
        ).fetchone()[0]
        db.execute(
            "INSERT INTO setups VALUES(?,?,?)",
            (api.instant(), usage, json.dumps(specs)),
        )
    return specs
