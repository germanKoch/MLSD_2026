"""Run the initial diagnosis experiments and resume completed trials from disk."""

import argparse
import concurrent.futures
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

from mlsd_2026.diagnosis_api import (
    WORK,
    Chat,
    database,
    initialize,
    json_bytes,
    tariffs,
)
from mlsd_2026.source_versions import recorded_digest
from mlsd_2026.study_stage import study_stage

MODELS = ["google/gemini-2.5-flash-lite", "openai/gpt-4.1-mini"]
VARIANTS = ["balanced", "metrics_first", "verify"]
REPEATS = 3


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def version():
    here = Path(__file__).parent
    files = sorted(
        p
        for p in here.rglob("*")
        if p.suffix in {".py", ".md", ".json"} and p.name != "__init__.py"
    )
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()
    return recorded_digest("initial-package", digest)


def score(row, prediction):
    valid = prediction.get("status") == "ok"
    first = prediction.get("service")
    ranking = [first] + (prediction.get("alternatives") or [])[:2]
    return {
        "ac1": int(valid and first == row["service"]),
        "ac3": int(valid and row["service"] in ranking),
        "joint": int(
            valid
            and first == row["service"]
            and prediction.get("fault") == row["fault"]
        ),
    }


def run_trial(row, config, rep, stage, price, code):
    from mlsd_2026.diagnosis_agent import run

    method, model, variant = config
    case_file = WORK / "cases" / (row["id"] + ".json")
    case_bytes = case_file.read_bytes()
    signature = [
        stage,
        config,
        row["id"],
        rep,
        code,
        hashlib.sha256(case_bytes).hexdigest(),
        price,
    ]
    key = hashlib.sha256(json_bytes(signature)).hexdigest()
    target = WORK / "trials" / stage / f"{key}.json"
    if target.exists():
        return json.loads(target.read_text())
    case = json.loads(case_bytes)
    chat = Chat(key, stage, model, price)
    try:
        prediction = run(case, method, chat, variant=variant)
    except Exception as error:
        prediction = {"status": "error", "error": type(error).__name__, "service": None}
    elapsed = time.monotonic() - chat.start
    with database() as db:
        cost, bound, requests, unknown = db.execute(
            "SELECT coalesce(sum(actual),0),coalesce(sum(amount),0),count(*),count(*)-count(actual) FROM calls WHERE run=?",
            (key,),
        ).fetchone()
    if elapsed > 120 or bound > 0.10 or prediction.get("tool_calls", 0) > 12:
        prediction["status"] = "over_limit"
    trial = {
        "run": key,
        "id": row["id"],
        "stage": stage,
        "method": method,
        "model": model,
        "variant": variant,
        "rep": rep,
        "version": code,
        "prediction": prediction,
        "score": score(row, prediction),
        "elapsed": round(elapsed, 4),
        "cost": cost,
        "cost_bound": bound,
        "requests": requests,
        "unknown_charges": unknown,
        "calls": chat.calls,
    }
    save(target, trial)
    return trial


def panel(stage, rows, configs, workers, prices, code):
    jobs = [
        (row, c, rep) for row in rows for c in configs for rep in range(1, REPEATS + 1)
    ]
    random.Random(777).shuffle(jobs)
    print(f"{stage}: {len(rows)} cases, {len(jobs)} trials", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(run_trial, row, c, rep, stage, prices[c[1]], code)
            for row, c, rep in jobs
        ]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            if len(results) % 12 == 0 or len(results) == len(jobs):
                print(
                    stage,
                    len(results),
                    "/",
                    len(jobs),
                    Counter(t["prediction"]["status"] for t in results),
                    "USD",
                    round(sum(t["cost"] for t in results), 3),
                    flush=True,
                )
    return results


def policy(trials):
    # Reject fabricated citations and resource violations before ranking.
    bad = any(
        t["prediction"].get("invalid_evidence")
        or t["prediction"].get("status") == "over_limit"
        or t["elapsed"] > 120
        or t["cost_bound"] > 0.1
        for t in trials
    )
    return [
        int(not bad),
        statistics.mean(t["score"]["ac1"] for t in trials),
        statistics.mean(t["score"]["joint"] for t in trials),
        -statistics.mean(t["cost_bound"] for t in trials),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--stage", choices=["development", "validation", "test"], default="development"
    )
    args = parser.parse_args()
    with study_stage(WORK, args.stage):
        _run_stage(args)


def _run_stage(args):
    code = version()
    freeze_path = WORK / "frozen.json"
    if args.stage == "test":
        frozen = json.loads(freeze_path.read_text())
        if frozen["version"] != code:
            raise RuntimeError("Code differs from frozen validation configuration")
        # Also marks an interrupted first test before the first result is saved.
        (WORK / "trials/test").mkdir(parents=True, exist_ok=True)
    initialize()
    manifest = json.loads((WORK / "manifest.json").read_text())
    rows = [r for r in manifest if r["split"] == args.stage]
    config_path = WORK / "selected_model.json"
    if args.stage == "development":
        # One random repeat per fault, fixed before any model output.
        rng = random.Random(2026)
        sample = [
            rng.choice(
                sorted((r for r in rows if r["fault"] == fault), key=lambda r: r["id"])
            )
            for fault in sorted({r["fault"] for r in rows})
        ]
        prices = tariffs(MODELS)
        candidates = [("agent", m, "balanced") for m in MODELS]
        trials = panel("dev", sample, candidates, args.workers, prices, code)
        if not any(t["prediction"]["status"] == "ok" for t in trials):
            raise RuntimeError(
                "No usable development runs; inspect transport and tool traces"
            )
        scores = {m: policy([t for t in trials if t["model"] == m]) for m in MODELS}
        model = max(scores, key=scores.get)
        save(
            config_path,
            {
                "model": model,
                "version": code,
                "dev_ids": [r["id"] for r in sample],
                "model_selection": scores,
                "prices": prices,
            },
        )
        # Compare alternative tool policies and removal of each information source on development.
        panel(
            "dev",
            sample,
            [
                ("agent", model, v)
                for v in [*VARIANTS[1:], "no_logs", "no_traces", "no_runbooks"]
            ],
            args.workers,
            prices,
            code,
        )
    elif args.stage == "validation":
        chosen = json.loads(config_path.read_text())
        if chosen["version"] != code:
            raise RuntimeError(
                "Source changed since model selection; rerun development"
            )
        model = chosen["model"]
        prices = tariffs([model])
        configs = [("B2", model, "fixed")] + [("agent", model, v) for v in VARIANTS]
        trials = panel("validation", rows, configs, args.workers, prices, code)
        scores = {
            v: policy(
                [t for t in trials if t["method"] == "agent" and t["variant"] == v]
            )
            for v in VARIANTS
        }
        variant = max(scores, key=scores.get)
        save(
            freeze_path,
            {
                "model": model,
                "variant": variant,
                "version": code,
                "validation_selection": scores,
                "temperature": 0,
                "repetitions": REPEATS,
                "prices": prices,
                "eligible": bool(scores[variant][0]),
            },
        )
    else:
        model = frozen["model"]
        panel(
            "test",
            rows,
            [("agent", model, frozen["variant"]), ("B2", model, "fixed")],
            args.workers,
            tariffs([model]),
            code,
        )


if __name__ == "__main__":
    main()
