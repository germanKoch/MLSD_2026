"""Paired local pilot with the frozen seeded agent and B2. No paid transport."""

import argparse
import csv
import json
import math
import platform
import random
import subprocess
import time
from collections import Counter
from datetime import UTC, datetime
from statistics import mean
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from experiments.diagnosis.frontier import fixed
from experiments.diagnosis.run import (
    HERE,
    ROOT,
    config,
    diagnose,
    fingerprint,
    read,
    sha,
)
from mlsd_2026.diagnosis_experiment import save, score
from mlsd_2026.source_versions import source_digest

MODEL = "qwen2.5:3b"
LOCAL = ROOT / "local"
ENDPOINT = "http://127.0.0.1:11434/api/"
OPTIONS = {"temperature": 0.0, "seed": 407, "num_ctx": 8192, "num_predict": 1200}
HTTP = build_opener(ProxyHandler({}))


def timestamp():
    return datetime.now(UTC).isoformat()


def http(path, body=None, timeout=15):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    request = Request(
        ENDPOINT + path, data=data, headers={"Content-Type": "application/json"}
    )
    with HTTP.open(request, timeout=timeout) as reply:
        return json.load(reply)


def lock():
    seed = config(MODEL, "seeded", normalize=True, max_tokens=OPTIONS["num_predict"])
    tags = http("tags")["models"]
    model = next((m for m in tags if m["name"] == MODEL), None)
    if model is None:
        raise RuntimeError(f"Run ollama pull {MODEL} before locking the pilot")
    schema_sources = [
        "seeded.py",
        "grounded.py",
        "economy.py",
        "formatting.py",
        "run.py",
        "local_ollama.py",
    ]
    manifest = {
        "provider": "Ollama loopback native chat",
        "model_metadata": model,
        "environment": {
            "platform": platform.machine(),
            "macos": platform.mac_ver()[0],
            "python": platform.python_version(),
            "ollama": http("version")["version"],
            "cpu": subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip(),
            "ram_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        },
        "arms": {"seeded": seed, "B2": fixed(seed)},
        "options": OPTIONS,
        "dev_ids": read(ROOT / "panels/models-plan.json")["ids"],
        "validation_ids": sorted(p.stem for p in (ROOT / "validation").glob("*.json")),
        "sources": fingerprint()
        | {name: source_digest(HERE / name) for name in schema_sources},
        "repeats": 1,
        "workers": 1,
        "order_seed": 407,
        "deadline_s": 120,
        "format": "Forward the original response_format.json_schema.schema to Ollama format without edits.",
        "gate": {
            "dev_ac1_min": 0.85,
            "dev_joint_min": 0.40,
            "dev_wall_p95_max_s": 120,
            "p95": "nearest rank",
            "validation_quality": "AC@1 and joint within 1/18 of terra_anchor validation; compare matched B2 and B1.",
        },
        "cost": "Provider charges zero. Hardware and electricity are not priced.",
    }
    path = LOCAL / "protocol.json"
    if path.exists():
        saved = read(path)
        if manifest != saved["manifest"]:
            raise RuntimeError("Local protocol, model digest or code changed")
    else:
        saved = {"locked_at": timestamp(), "manifest": manifest}
        save(path, saved)
    return manifest


class LocalChat:
    def __init__(self, dest):
        self.dest = dest
        self.start = time.monotonic()
        self.calls = []

    def __call__(self, messages, tools=None, response_format=None):
        if tools or response_format is None:
            raise ValueError("Pilot arms require a schema-constrained response")
        path = self.dest / f"call-{len(self.calls) + 1}.json"
        remaining = 120 - (time.monotonic() - self.start)
        if remaining <= 0:
            raise TimeoutError("Incident deadline")
        body = {
            "model": MODEL,
            "messages": messages,
            "stream": False,
            "format": response_format["json_schema"]["schema"],
            "options": OPTIONS,
            "keep_alive": "15m",
        }
        record = {"requested_at": timestamp(), "request": body}
        self.calls.append(record)
        save(path, record)
        try:
            reply = http("chat", body, remaining)
            record["response"] = reply
            return reply["message"]
        except HTTPError as e:
            record["error"] = {
                "type": type(e).__name__,
                "status": e.code,
                "body": e.read().decode(errors="replace"),
            }
            raise
        except (ValueError, OSError) as e:
            record["error"] = {"type": type(e).__name__, "detail": str(e)}
            raise
        finally:
            record["ended_at"] = timestamp()
            save(path, record)

    def summary(self):
        replies = [r.get("response", {}) for r in self.calls]
        return {
            "elapsed_s": time.monotonic() - self.start,
            "requests": len(self.calls),
            "cost": 0.0,
            "reserved": 0.0,
            "prompt_tokens": sum(r.get("prompt_eval_count", 0) for r in replies),
            "output_tokens": sum(r.get("eval_count", 0) for r in replies),
        }


def panel(split, spec):
    ids = spec[split + "_ids"]
    jobs = [(case_id, arm) for case_id in ids for arm in spec["arms"]]
    random.Random(spec["order_seed"]).shuffle(jobs)
    for i, (case_id, arm) in enumerate(jobs, 1):
        folder = LOCAL / split / case_id / arm
        if (folder / "prediction.json").is_file():
            continue
        if (folder / "call-1.json").exists():
            raise RuntimeError(f"Incomplete local trajectory: {folder}")
        raw = (ROOT / split / (case_id + ".json")).read_bytes()
        chat = LocalChat(folder)
        prediction, usage = diagnose(json.loads(raw), spec["arms"][arm], chat)
        save(
            folder / "prediction.json",
            {
                "id": case_id,
                "arm": arm,
                "input_sha256": sha(raw),
                "config": spec["arms"][arm],
                "prediction": prediction,
                "usage": usage,
            },
        )
        print(
            f"{split} {i}/{len(jobs)} {arm} {case_id} {usage['elapsed_s']:.1f}s {prediction['status']}",
            flush=True,
        )
    # Only the evaluator loads labels after all model outputs have been saved.
    truth = {r["id"]: r for r in read(ROOT / "labels" / (split + ".json"))}
    rows = []
    for case_id, arm in jobs:
        trial = read(LOCAL / split / case_id / arm / "prediction.json")
        p = trial["prediction"]
        rows.append(
            {
                "id": case_id,
                "arm": arm,
                **score(truth[case_id], p),
                **trial["usage"],
                "status": p["status"],
                "tool_calls": p["tool_calls"],
                "invalid_evidence": len(p["invalid_evidence"]),
                "b1_ac1": int(
                    read(ROOT / split / (case_id + ".json"))["ranking"][0]
                    == truth[case_id]["service"]
                ),
            }
        )
    with (LOCAL / f"{split}-scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for arm in spec["arms"]:
        sub = [r for r in rows if r["arm"] == arm]
        elapsed = sorted(r["elapsed_s"] for r in sub)
        summary[arm] = {
            k: mean(r[k] for r in sub)
            for k in (
                "ac1",
                "ac3",
                "joint",
                "b1_ac1",
                "requests",
                "prompt_tokens",
                "output_tokens",
            )
        }
        summary[arm].update(
            cases=len(sub),
            p95_s=elapsed[math.ceil(0.95 * len(sub)) - 1],
            status=dict(Counter(r["status"] for r in sub)),
            bad_links=sum(r["invalid_evidence"] for r in sub),
            billed_usd=0.0,
        )
    save(LOCAL / (split + "-summary.json"), summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-only", action="store_true")
    args = parser.parse_args()
    spec = lock()
    if args.lock_only:
        return
    dev = panel("dev", spec)
    agent = dev["seeded"]
    passed = agent["ac1"] >= 0.85 and agent["joint"] >= 0.40 and agent["p95_s"] <= 120
    decision = {"dev_gate_passed": passed, "opened_validation": passed}
    if passed:
        val = panel("validation", spec)
        refs = read(ROOT / "panels/cheap_validation.json")["terra_anchor"]
        trials = [read(ROOT / "trials/validation" / (r + ".json")) for r in refs]
        ref = {k: mean(t["score"][k] for t in trials) for k in ("ac1", "joint")}
        decision["strong_reference"] = ref
        decision["matched_quality_within_one_case"] = all(
            val["seeded"][k] >= ref[k] - 1 / 18 - 1e-9 for k in ref
        )
    save(LOCAL / "decision.json", decision)
    print(json.dumps({"dev": dev, "decision": decision}), flush=True)


if __name__ == "__main__":
    main()
