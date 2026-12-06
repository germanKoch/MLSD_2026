"""Screen diagnosis hypotheses, select on validation, then run a locked holdout."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

from experiments.diagnosis import agent, api
from mlsd_2026.diagnosis_api import json_bytes
from mlsd_2026.diagnosis_experiment import save, score
from mlsd_2026.source_versions import source_digest
from mlsd_2026.study_stage import study_stage

ROOT = Path("runs/diagnosis")
HERE = Path(__file__).parent
LEGACY = "openai/gpt-4.1-mini"
REASONERS = ["openai/gpt-5-mini", "openai/gpt-5.4-mini", "openai/gpt-6.1-terra"]
REPEATS = 3
MAX_TOKENS = 1800


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def config(model, method, effort=None, **flags):
    return {"model": model, "method": method, "effort": effort, **flags}


def fingerprint():
    return {
        name: source_digest(HERE / name)
        for name in ["data.py", "agent.py", "api.py", "knowledge.json"]
    } | {
        "parser": source_digest(Path("src/mlsd_2026/diagnosis_agent.py")),
        "telemetry": source_digest(Path("src/mlsd_2026/diagnosis_data.py")),
    }


def sample(rows):
    rng = random.Random(407)
    selected = []
    for fault in sorted({r["fault"] for r in rows}):
        groups = defaultdict(list)
        for r in rows:
            if r["fault"] == fault:
                groups[r["group"]].append(r)
        for group in rng.sample(sorted(groups), k=2):
            selected.append(rng.choice(sorted(groups[group], key=lambda r: r["id"])))
    return selected


def diagnose(case, cfg, chat, sidecar=None):
    """Diagnose one sanitized window without its ID, label or split."""
    # The wrapper handles truth separately. Only within-window evidence and
    # opaque aliases enter the diagnosis function.
    case = dict(case)
    for key_ in ["id", "b1_fault"]:
        case.pop(key_, None)
    if cfg.get("exclusive"):
        # Interleave inclusive and exclusive measurements so both are reachable
        # through the same trace query, also for services with many operations.
        from itertools import zip_longest

        case["traces"] = [
            r
            for pair in zip_longest(sidecar["records"], case["traces"])
            for r in pair
            if r is not None
        ]
    target = agent.run
    if cfg["method"] == "hybrid":
        from experiments.diagnosis.hybrid import run as target
    elif cfg["method"] == "economy":
        from experiments.diagnosis.economy import run as target
    elif cfg["method"] == "cascade":
        from experiments.diagnosis.cascade import run as target
    elif cfg["method"] == "seeded":
        from experiments.diagnosis.seeded import run as target
    transport = chat
    if cfg["model"].endswith(":free"):
        from experiments.diagnosis.cheap_routes import paced

        transport = paced(transport)
    if cfg.get("normalize"):
        from experiments.diagnosis.formatting import normalized_chat

        transport = normalized_chat(transport)
    if cfg.get("grounded"):
        from experiments.diagnosis.grounded import wrap_chat

        transport = wrap_chat(case, transport)
    prediction = target(case, cfg, transport)
    usage = chat.summary()
    if (
        usage["elapsed_s"] > 120
        or usage["cost"] + usage["reserved"] > 0.1
        or prediction["tool_calls"] > 12
    ):
        prediction["status"] = "over_limit"
    return prediction, usage


def resolve(case, cfg):
    if cfg["method"] not in ("mix", "mix_fixed"):
        return cfg, None
    from experiments.diagnosis.routing import choose

    route = "cheap" if choose(case, cfg["rule"]) else "strong"
    return cfg[route], route


def model_ids(arms):
    return sorted(
        {
            component["model"]
            for cfg in arms.values()
            for component in (
                [cfg["cheap"], cfg["strong"]]
                if cfg["method"] in ("mix", "mix_fixed")
                else [cfg]
            )
        }
    )


def run_trial(split, row, cfg, rep, specs, sources):
    directory = ROOT / split
    if split == "transfer":
        directory = directory / "cases"
    case_file = directory / (row["id"] + ".json")
    raw = case_file.read_bytes()
    case = json.loads(raw)
    effective, route = resolve(case, cfg)
    spec = specs[effective["model"]]
    signature = {
        "split": split,
        "id": row["id"],
        "rep": rep,
        "config": cfg,
        "sources": sources,
        "input": sha(raw),
        "prices": spec["price"],
        "provider": spec["route"],
        "max_tokens": effective.get("max_tokens", MAX_TOKENS),
    }
    extra_files = []
    if route:
        signature.update(effective_model=effective["model"], routing_model=route)
        extra_files.append("routing.py")
    cfg = effective
    if cfg["method"] == "seeded":
        extra_files += ["seeded.py", "economy.py", "grounded.py"]
    if cfg["method"] == "economy":
        extra_files += ["economy.py", "grounded.py"]
    if cfg["method"] == "cascade":
        extra_files += ["cascade.py", "economy.py", "grounded.py"]
    if cfg.get("normalize"):
        extra_files.append("formatting.py")
    if cfg["method"] == "hybrid":
        extra_files.append("hybrid.py")
    if cfg.get("grounded"):
        extra_files.append("grounded.py")
    if cfg.get("exclusive"):
        extra_files.append("exclusive.py")
        side = ROOT / "exclusive" / split / (row["id"] + ".json")
        signature["sidecar"] = sha(side.read_bytes())
    if extra_files:
        signature["extra_sources"] = {f: source_digest(HERE / f) for f in extra_files}
    key = sha(json_bytes(signature))
    folder = ROOT / "trials" / split
    path = folder / (key + ".json")
    if path.exists():
        return read(path)
    chat = api.Chat(key, cfg["model"], spec, cfg["effort"], signature["max_tokens"])
    sidecar = read(side) if cfg.get("exclusive") else None
    prediction, usage = diagnose(case, cfg, chat, sidecar)
    result = {
        "run": key,
        **signature,
        "prediction": prediction,
        "usage": usage,
        "score": score(row, prediction),
    }
    save(path, result)
    return result


def panel(name, split, rows, arms, specs, workers, repeats, sources):
    labels = {}
    for label, cfg in arms.items():
        labels.setdefault(json_bytes(cfg), label)
    jobs = [
        (label, row, cfg, rep)
        for label, cfg in arms.items()
        if labels[json_bytes(cfg)] == label
        for row in rows
        for rep in range(1, repeats + 1)
    ]
    random.Random(407).shuffle(jobs)
    root = ROOT / "panels"
    parameters = {
        "split": split,
        "arms": arms,
        "ids": [r["id"] for r in rows],
        "repeats": repeats,
        "sources": sources,
        "tariffs": {m: s["price"] for m, s in specs.items()},
    }
    plan = root / (name + "-plan.json")
    if plan.exists():
        if read(plan) != parameters:
            raise RuntimeError(f"Existing {name} panel has different parameters")
    else:
        save(plan, parameters)
    out = defaultdict(list)
    print(f"{name}: {len(jobs)} trials, {len(rows)} cases", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(run_trial, split, row, cfg, rep, specs, sources): label
            for label, row, cfg, rep in jobs
        }
        for i, future in enumerate(as_completed(futures), 1):
            out[futures[future]].append(future.result())
            if i % 20 == 0 or i == len(jobs):
                print(f"{name} {i}/{len(jobs)}; {api.totals()}", flush=True)
    for label, cfg in arms.items():
        out[label] = out[labels[json_bytes(cfg)]]
    save(
        root / (name + ".json"),
        {k: sorted(r["run"] for r in rs) for k, rs in out.items()},
    )
    for label in arms:
        print(
            label,
            ranking(out[label]),
            Counter(t["prediction"]["status"] for t in out[label]),
            flush=True,
        )
    return out


def ranking(trials):
    eligible = all(
        not r["prediction"].get("invalid_evidence")
        and r["prediction"]["status"] != "over_limit"
        and not r["usage"]["unknown"]
        for r in trials
    ) and any(r["prediction"]["status"] == "ok" for r in trials)
    return (
        int(eligible),
        mean(r["score"]["ac1"] for r in trials),
        mean(r["score"]["joint"] for r in trials),
        -mean(r["usage"]["cost"] + r["usage"]["reserved"] for r in trials),
    )


def verify_sources(obj, sources):
    if obj["sources"] != sources:
        raise ValueError("Implementation differs from previous selection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "models",
            "ideas",
            "hybrid",
            "extras",
            "confirm",
            "validation",
            "holdout",
        ],
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with study_stage(ROOT, args.stage):
        _run_stage(args)


def _run_stage(args):
    stage = args.stage
    sources = fingerprint()
    if stage in ("models", "ideas", "hybrid", "extras", "confirm"):
        rows = sample(read(ROOT / "labels/dev.json"))
    model_file = ROOT / "model-selection.json"
    finalists_file = ROOT / "finalists.json"
    frozen_file = ROOT / "frozen.json"
    if stage == "models":
        arms = {
            m: config(m, "fixed", None if m == LEGACY else "low", rag=True)
            for m in [LEGACY, *REASONERS]
        }
        specs = api.setup(list(arms))
        trials = panel(stage, "dev", rows, arms, specs, args.workers, 1, sources)
        preferred = max(REASONERS, key=lambda m: ranking(trials[m]))
        if not ranking(trials[preferred])[0]:
            raise RuntimeError("No eligible reasoning model")
        save(
            model_file,
            {
                "sources": sources,
                "model": preferred,
                "metrics": {k: ranking(v) for k, v in trials.items()},
            },
        )
        return
    chosen = read(model_file)
    verify_sources(chosen, sources)
    model = chosen["model"]
    if stage == "ideas":
        base = config(model, "agent", "low", overview=True)
        time = {**base, "temporal": True}
        arms = {
            "self": {**base, "overview": False},
            "overview": base,
            "time": time,
            "contrast": {**time, "challenge": True},
            "rag": {**time, "rag": True},
            "fusion": {**time, "consensus": True},
            "combined": {**time, "consensus": True, "rag": True, "challenge": True},
            "medium_agent": {
                **time,
                "consensus": True,
                "rag": True,
                "challenge": True,
                "effort": "medium",
            },
            "medium_fixed": config(model, "fixed", "medium", rag=True),
        }
        specs = api.setup([model])
        trials = panel(stage, "dev", rows, arms, specs, args.workers, 1, sources)
        labels = sorted(
            [
                k
                for k, c in arms.items()
                if c["method"] == "agent" and ranking(trials[k])[0]
            ],
            key=lambda k: ranking(trials[k]),
            reverse=True,
        )[:3]
        if not labels:
            raise RuntimeError("No eligible development agents")
        save(
            finalists_file,
            {
                "sources": sources,
                "agents": {k: arms[k] for k in labels},
                "metrics": {k: ranking(v) for k, v in trials.items()},
            },
        )
    elif stage in ("hybrid", "extras"):
        time = config(model, "agent", "low", overview=True, temporal=True)
        if stage == "hybrid":
            arms = {"hybrid": {**time, "method": "hybrid", "consensus": True}}
        else:
            arms = {
                "exclusive": {**time, "exclusive": True},
                "grounded_fusion": {**time, "consensus": True, "grounded": True},
                "joint_tools": {
                    **time,
                    "exclusive": True,
                    "consensus": True,
                    "grounded": True,
                },
            }
        panel(stage, "dev", rows, arms, api.setup([model]), args.workers, 1, sources)
    elif stage == "confirm":
        # Use the remaining development cases to break ties from the small
        # screening panel. Validation and holdout are still untouched.
        proposals = {}
        screening = {}
        for name in ("ideas", "hybrid", "extras"):
            plan = read(ROOT / "panels" / (name + "-plan.json"))
            for k, ids in read(ROOT / "panels" / (name + ".json")).items():
                cfg = plan["arms"][k]
                if cfg["method"] != "fixed":
                    proposals[k] = cfg
                    screening[k] = [
                        read(ROOT / "trials/dev" / (i + ".json")) for i in ids
                    ]
        original = read(ROOT / "panels/ideas-plan.json")["arms"]

        def best(names, n):
            return sorted(
                [k for k in names if ranking(screening[k])[0]],
                key=lambda k: ranking(screening[k]),
                reverse=True,
            )[:n]

        selected = best([k for k in proposals if k in original], 2) + best(
            [k for k in proposals if k not in original], 2
        )
        if not selected:
            raise RuntimeError("No eligible agents in screening")
        skip = {r["id"] for r in rows}
        rest = [r for r in read(ROOT / "labels/dev.json") if r["id"] not in skip]
        arms = {k: proposals[k] for k in selected}
        trials = panel(
            stage, "dev", rest, arms, api.setup([model]), args.workers, 1, sources
        )
        metrics = {k: ranking(screening[k] + trials[k]) for k in selected}
        order = sorted(
            [k for k in selected if metrics[k][0]], key=metrics.get, reverse=True
        )[:3]
        if not order:
            raise RuntimeError("No eligible agents on complete development")
        save(
            finalists_file,
            {
                "sources": sources,
                "agents": {k: arms[k] for k in order},
                "metrics": metrics,
            },
        )
    elif stage == "validation":
        obj = read(finalists_file)
        verify_sources(obj, sources)
        arms = dict(obj["agents"])
        for cfg in obj["agents"].values():
            label = "B2_" + cfg["effort"] + ("_schema" if cfg.get("grounded") else "")
            arms[label] = config(model, "fixed", cfg["effort"], rag=True)
            if cfg.get("grounded"):
                arms[label]["grounded"] = True
        rows = read(ROOT / "labels/validation.json")
        specs = api.setup([model])
        trials = panel(stage, stage, rows, arms, specs, args.workers, REPEATS, sources)
        name = max(obj["agents"], key=lambda k: ranking(trials[k]))
        cfg = arms[name]
        controls = {
            "B2": config(model, "fixed", cfg["effort"], rag=True),
            "fixed_overview": {**cfg, "method": "fixed_overview", "rag": True},
            "legacy_B2": config(LEGACY, "fixed", rag=True),
        }
        if cfg.get("grounded"):
            controls["B2"]["grounded"] = True
        extensions = ["hybrid.py", "exclusive.py", "grounded.py", "run.py"]
        save(
            frozen_file,
            {
                "sources": sources,
                "winner": name,
                "agent": cfg,
                "controls": controls,
                "eligible": bool(ranking(trials[name])[0]),
                "metrics": {k: ranking(v) for k, v in trials.items()},
                "holdout_panel": sha((ROOT / "panel.json").read_bytes()),
                "repeats": REPEATS,
                "max_tokens": MAX_TOKENS,
                "extended_sources": {
                    f: source_digest(HERE / f)
                    for f in extensions
                    if (HERE / f).exists()
                },
                "tariffs": specs[model]["price"],
            },
        )
    else:
        frozen = read(frozen_file)
        verify_sources(frozen, sources)
        if frozen["holdout_panel"] != sha((ROOT / "panel.json").read_bytes()):
            raise RuntimeError("Holdout membership differs from the frozen panel")
        for f, digest in frozen["extended_sources"].items():
            if source_digest(HERE / f) != digest:
                raise RuntimeError("Method changed after freeze: " + f)
        rows = read(ROOT / "labels/holdout.json")
        arms = {"agent": frozen["agent"], **frozen["controls"]}
        specs = api.setup([c["model"] for c in arms.values()])
        if specs[frozen["agent"]["model"]]["price"] != frozen["tariffs"]:
            raise RuntimeError("Price changed after freeze")
        panel(stage, stage, rows, arms, specs, args.workers, REPEATS, sources)


if __name__ == "__main__":
    main()
