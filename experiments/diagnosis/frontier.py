"""Test intermediate price points and pre-call routing after cheap-only validation."""

import argparse
import csv

from experiments.diagnosis import cheap_routes as routes
from experiments.diagnosis.cheap import fresh_cost, prior
from experiments.diagnosis.routing import choose
from experiments.diagnosis.run import (
    HERE,
    LEGACY,
    REPEATS,
    ROOT,
    config,
    fingerprint,
    model_ids,
    panel,
    ranking,
    read,
    save,
    sha,
)
from mlsd_2026.source_versions import source_digest

SOLAR = routes.SOLAR
TERRA = "openai/gpt-6.1-terra"


def fixed(c):
    return config(
        c["model"],
        "fixed",
        c["effort"],
        rag=True,
        grounded=True,
        normalize=c.get("normalize", False),
        max_tokens=c.get("max_tokens", 1800),
    )


def mixed(cheap, strong, rule, method="mix"):
    return config(
        cheap["model"], method, cheap["effort"], cheap=cheap, strong=strong, rule=rule
    )


def execute(name, split, rows, arms, workers, reps):
    return panel(
        name,
        split,
        rows,
        arms,
        routes.setup(model_ids(arms)),
        workers,
        reps,
        fingerprint(),
    )


def policies(work=ROOT):
    first, old = prior("cheap_validation")
    arms, trials = prior("bridge_validation")
    strong = first["terra_anchor"]
    strong_trials = old["terra_anchor"]
    strong_b2 = trials["strong_B2"]
    parts = {
        k: (c, trials[k], trials["B2@" + k])
        for k, c in arms.items()
        if k != "strong_B2" and not k.startswith("B2@")
    }
    for k, c in first.items():
        if k not in ("terra_anchor",) and not k.startswith("B2@"):
            parts[k] = (c, old[k], old["B2@" + k])
    out = {}
    val = read(work / "labels/validation.json")
    cheap_ids = {
        rule: {
            r["id"]
            for r in val
            if choose(read(work / "validation" / (r["id"] + ".json")), rule)
        }
        for rule in ["resource", "agreement"]
    }
    for k, (c, a, b) in parts.items():
        if not ranking(a)[0]:
            continue
        out[k] = (c, a, b)
        for rule, allowed in cheap_ids.items():

            def compose(light, heavy):
                return [t for t in light if t["id"] in allowed] + [
                    t for t in heavy if t["id"] not in allowed
                ]

            out[k + "_" + rule] = (
                mixed(c, strong, rule),
                compose(a, strong_trials),
                compose(b, strong_b2),
            )
    return out, strong, strong_trials, val


def freeze(test_repeats=REPEATS):
    options, strong, ref, val = policies()
    b1 = sum(
        read(ROOT / "validation" / (r["id"] + ".json"))["ranking"][0] == r["service"]
        for r in val
    ) / len(val)
    margin = 1 / len(val)
    rows = []
    for name, (cfg, rs, bs) in options.items():
        ok, ac, joint, _ = ranking(rs)
        if len(rs) != len(val) * REPEATS or len(
            {(r["rep"], r["id"]) for r in rs}
        ) != len(rs):
            raise ValueError("Incomplete routed replay")
        gate = bool(
            ok
            and ac >= ranking(ref)[1] - margin - 1e-9
            and joint >= ranking(ref)[2] - margin - 1e-9
            and fresh_cost(rs) < fresh_cost(ref)
        )
        good = gate and ac >= max(b1, ranking(bs)[1]) - 1e-9
        rows.append(
            {
                "policy": name,
                "passed_quality": gate,
                "also_matches_baselines": good,
                "ac1": ac,
                "joint": joint,
                "b2_ac1": ranking(bs)[1],
                "mean_usd_list": fresh_cost(rs),
                "paid_trial_ids": " ".join(t["run"] for t in rs),
                "paired_B2_ids": " ".join(t["run"] for t in bs),
            }
        )
    with (ROOT / "routing_scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    accepted = [r for r in rows if r["also_matches_baselines"]] or [
        r for r in rows if r["passed_quality"]
    ]
    if accepted:
        winner = min(
            accepted,
            key=lambda r: (r["mean_usd_list"], -r["ac1"], -r["joint"], r["policy"]),
        )
    else:
        winner = max(
            (r for r in rows if ranking(options[r["policy"]][1])[0]),
            key=lambda r: (r["ac1"], r["joint"], -r["mean_usd_list"]),
        )
    name = winner["policy"]
    cfg = options[name][0]
    if cfg["method"] == "mix":
        b2 = mixed(fixed(cfg["cheap"]), fixed(cfg["strong"]), cfg["rule"], "mix_fixed")
        plus = mixed(
            {**fixed(cfg["cheap"]), "method": "fixed_overview", "consensus": True},
            {**fixed(cfg["strong"]), "method": "fixed_overview", "consensus": True},
            cfg["rule"],
            "mix_fixed",
        )
    else:
        b2 = fixed(cfg)
        plus = {**b2, "method": "fixed_overview", "consensus": True}
    controls = {
        "B2": b2,
        "fixed_overview": plus,
        "strong": strong,
        "strong_B2": fixed(strong),
        "legacy_B2": config(LEGACY, "fixed", rag=True),
    }
    if cfg["method"] == "mix":
        # Measure the cost of removing escalation on the same cheap model.
        controls["cheap_only"] = cfg["cheap"]
        controls["cheap_only_B2"] = fixed(cfg["cheap"])
    if cfg.get("one_shot"):
        adaptive = max(
            (
                r
                for r in rows
                if not options[r["policy"]][0].get("one_shot") and r["passed_quality"]
            ),
            key=lambda r: (r["ac1"], r["joint"], -r["mean_usd_list"]),
            default=None,
        )
        if adaptive and options[adaptive["policy"]][0]["method"] != "mix":
            controls["adaptive"] = options[adaptive["policy"]][0]
            controls["adaptive_B2"] = fixed(controls["adaptive"])
    src_files = [
        "run.py",
        "cheap.py",
        "frontier.py",
        "api.py",
        "cheap_routes.py",
        "seeded.py",
        "grounded.py",
        "cascade.py",
        "economy.py",
        "agent.py",
        "knowledge.json",
        "data.py",
        "routing.py",
        "diagnose.py",
        "formatting.py",
        "hybrid.py",
        "exclusive.py",
    ]
    specs = routes.setup(model_ids({"agent": cfg, **controls}))
    decision = {
        "winner": name,
        "agent": cfg,
        "controls": controls,
        "sources": fingerprint(),
        "eligible": True,
        "repeats": test_repeats,
        "holdout_panel": sha((ROOT / "panel.json").read_bytes()),
        "secondary_panel": sha((ROOT / "transfer/panel.json").read_bytes()),
        "code": {f: source_digest(HERE / f) for f in src_files},
        "prices": {m: s["price"] for m, s in specs.items()},
        "within_quality_margin": winner["passed_quality"],
        "at_least_validation_baselines": winner["also_matches_baselines"],
        "strong_name": "grounded_fusion",
        "metrics": {
            r["policy"]: [
                int(r["passed_quality"]),
                r["ac1"],
                r["joint"],
                -r["mean_usd_list"],
            ]
            for r in rows
        },
        "validation": {k: v for k, v in winner.items() if not k.endswith("ids")},
    }
    save(ROOT / "cost-selection.json", decision)
    save(ROOT / "frozen.json", decision)
    print("Freeze", name, decision["validation"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["bridge_dev", "bridge_validation", "freeze", "holdout"]
    )
    p.add_argument("--workers", type=int, default=12)
    p.add_argument(
        "--test-repeats", type=int, choices=range(1, REPEATS + 1), default=REPEATS
    )
    args = p.parse_args()
    stage = args.stage
    if stage == "bridge_dev":
        models = {
            "solar": (SOLAR, None),
            "luna": ("openai/gpt-6-luna", "low"),
            "mini": (LEGACY, None),
            "nano54": ("openai/gpt-5.4-nano", "low"),
            "mid": ("openai/gpt-5.4-mini", "low"),
            "g5": ("openai/gpt-5-mini", "low"),
            "terra": (TERRA, "low"),
        }
        arms = {
            k + "_seed": config(m, "seeded", e, normalize=True, max_tokens=1200)
            for k, (m, e) in models.items()
        }
        strong = read(ROOT / "finalists.json")["agents"]["grounded_fusion"]
        for k in ["luna", "mini", "mid"]:
            m, e = models[k]
            arms[k + "_rich"] = {**strong, "model": m, "effort": e, "normalize": True}
        execute(stage, "dev", read(ROOT / "labels/dev.json"), arms, args.workers, 1)
    elif stage == "bridge_validation":
        arms, rs = prior("bridge_dev")
        strong = read(ROOT / "finalists.json")["agents"]["grounded_fusion"]
        # Keep a representative from each model family. A small dev cost
        # difference should not eliminate all stronger models before validation.
        chosen = {}
        for m in sorted({c["model"] for c in arms.values()}):
            pool = [k for k, c in arms.items() if c["model"] == m and ranking(rs[k])[0]]
            if pool:
                k = max(pool, key=lambda k: ranking(rs[k]))
                chosen[k] = arms[k]
        for k, c in list(chosen.items()):
            chosen["B2@" + k] = fixed(c)
        chosen["strong_B2"] = fixed(strong)
        execute(
            stage,
            "validation",
            read(ROOT / "labels/validation.json"),
            chosen,
            args.workers,
            REPEATS,
        )
        freeze()
    elif stage == "freeze":
        if (ROOT / "panels/holdout-plan.json").exists():
            raise RuntimeError("Holdout already started")
        freeze(args.test_repeats)
    else:
        frozen = read(ROOT / "frozen.json")
        if any(source_digest(HERE / f) != h for f, h in frozen["code"].items()):
            raise RuntimeError("Frozen code differs")
        if sha((ROOT / "panel.json").read_bytes()) != frozen["holdout_panel"]:
            raise RuntimeError("Changed TT panel")
        arms = {"agent": frozen["agent"], **frozen["controls"]}
        specs = routes.setup(model_ids(arms))
        if {m: s["price"] for m, s in specs.items()} != frozen["prices"]:
            raise RuntimeError("Price changed after selection")
        panel(
            "holdout",
            "holdout",
            read(ROOT / "labels/holdout.json"),
            arms,
            specs,
            args.workers,
            frozen["repeats"],
            fingerprint(),
        )


if __name__ == "__main__":
    main()
