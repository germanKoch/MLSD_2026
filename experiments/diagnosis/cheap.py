"""Choose a lower-cost agent, then evaluate its frozen configuration once."""

import argparse
from statistics import mean

from experiments.diagnosis import cheap_routes as routes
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
    sample,
    save,
    sha,
    verify_sources,
)
from mlsd_2026.source_versions import source_digest
from mlsd_2026.study_stage import study_stage

MODELS = {
    "nano": ("openai/gpt-5-nano", "minimal"),
    "luna": ("openai/gpt-6-luna", "low"),
    "nano54": ("openai/gpt-5.4-nano", "low"),
    "solar": (routes.SOLAR, None),
    "free": (routes.FREE, None),
    "mini": (LEGACY, None),
}
STAGES = [
    "cheap_screen",
    "cheap_format",
    "cheap_arch",
    "cheap_confirm",
    "cheap_expand",
    "cheap_validation",
    "holdout",
]


def prior(name):
    plan = read(ROOT / "panels" / (name + "-plan.json"))
    verify_sources(plan, fingerprint())
    ids = read(ROOT / "panels" / (name + ".json"))
    return plan["arms"], {
        k: [read(ROOT / "trials" / plan["split"] / (i + ".json")) for i in v]
        for k, v in ids.items()
    }


def fresh_cost(trials):
    return mean(
        t["usage"]["input_tokens"] * float(t["prices"]["prompt"])
        + t["usage"]["output_tokens"] * float(t["prices"]["completion"])
        for t in trials
    )


def select(arms, results, slack, limit, reference=None):
    eligible = [k for k in arms if ranking(results[k])[0]]
    if not eligible:
        raise RuntimeError("No eligible low-cost agent")
    anchor = (
        reference
        if reference is not None
        else max((results[k] for k in eligible), key=ranking)
    )
    ac1, joint = ranking(anchor)[1:3]
    near = [
        k
        for k in eligible
        if ranking(results[k])[1] >= ac1 - slack - 1e-9
        and ranking(results[k])[2] >= joint - slack - 1e-9
    ]
    near.sort(
        key=lambda k: (
            fresh_cost(results[k]),
            -ranking(results[k])[1],
            -ranking(results[k])[2],
        )
    )
    rest = sorted(
        [k for k in eligible if k not in near],
        key=lambda k: ranking(results[k]),
        reverse=True,
    )
    return (near + rest)[:limit], bool(near)


def execute(name, split, rows, arms, workers, reps=1):
    specs = routes.setup([c["model"] for c in arms.values()])
    return panel(name, split, rows, arms, specs, workers, reps, fingerprint())


def strong_finalist():
    finalists = read(ROOT / "finalists.json")
    verify_sources(finalists, fingerprint())
    eligible = [name for name in finalists["agents"] if finalists["metrics"][name][0]]
    if not eligible:
        raise ValueError("No eligible strong development finalist")
    name = max(eligible, key=finalists["metrics"].__getitem__)
    return name, finalists["agents"][name]


def expanded_arms(architecture):
    # cheap_arch promotes exactly one screened model to the full tool policy.
    winners = [k for k in architecture if k.endswith("_full")]
    if len(winners) != 1:
        raise ValueError("Expected one full-tool finalist in cheap_arch")
    full = winners[0]
    rich = architecture[full]
    label = full.removesuffix("_full").removesuffix("_clean")
    candidate = config(
        rich["model"],
        "cascade",
        rich["effort"],
        normalize=rich.get("normalize", False),
        max_tokens=1000,
    )
    arms = {
        label + "_rich": rich,
        label + "_selective": {**candidate, "early_exit": True},
        label + "_unresolved": {
            **candidate,
            "early_exit": True,
            "always_full_on_unresolved": True,
        },
        label + "_model_only": candidate,
        label + "_verify": {**rich, "method": "hybrid"},
    }
    arms.setdefault(
        "luna_selective",
        {**candidate, "model": MODELS["luna"][0], "effort": "low", "early_exit": True},
    )
    return arms


def cost_holdout(workers, require_routes=False):
    frozen = read(ROOT / "frozen.json")
    if frozen != read(ROOT / "cost-selection.json"):
        raise RuntimeError("Cost selection and frozen decision differ")
    if require_routes or "routing_scores_sha256" in frozen:
        scores = sha((ROOT / "routing_scores.csv").read_bytes())
        if scores != frozen.get("routing_scores_sha256"):
            raise RuntimeError("Routing validation differs from the frozen decision")
    if (
        fingerprint() != frozen["sources"]
        or sha((ROOT / "panel.json").read_bytes()) != frozen["holdout_panel"]
    ):
        raise RuntimeError("Holdout or inference source changed")
    for f, h in frozen["code"].items():
        if source_digest(HERE / f) != h:
            raise RuntimeError("Changed since freeze: " + f)
    arms = {"agent": frozen["agent"], **frozen["controls"]}
    specs = routes.setup(model_ids(arms))
    if any(spec["price"] != frozen["prices"].get(m) for m, spec in specs.items()):
        raise RuntimeError("Frozen route tariff changed")
    panel(
        "holdout",
        "holdout",
        read(ROOT / "labels/holdout.json"),
        arms,
        specs,
        workers,
        frozen["repeats"],
        fingerprint(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    with study_stage(ROOT, a.stage):
        _run_stage(a)


def _run_stage(a):
    stage = a.stage
    if stage == "holdout":
        cost_holdout(a.workers)
        return
    dev = read(ROOT / "labels/dev.json")
    first = sample(dev)
    summary_path = ROOT / "cost-selection.json"
    if stage == "cheap_screen":
        arms = {
            k: config(m, "economy", e, max_tokens=1000) for k, (m, e) in MODELS.items()
        }
        # One matched price/quality reference with exactly the same evidence and policy.
        arms["terra_economy"] = config(
            read(ROOT / "model-selection.json")["model"],
            "economy",
            "low",
            max_tokens=1000,
        )
        execute(stage, "dev", first, arms, a.workers)
        return
    screen, tested = prior("cheap_screen")
    candidates = {k: c for k, c in screen.items() if k != "terra_economy"}
    if stage == "cheap_format":
        arms = {
            k + "_clean": {**c, "normalize": True}
            for k, c in candidates.items()
            if k != "free"
        }
        execute(stage, "dev", first, arms, a.workers)
        return
    cleaned, cleaned_trials = prior("cheap_format")
    candidates.update(cleaned)
    tested.update(cleaned_trials)
    if stage == "cheap_arch":
        names, _ = select(candidates, tested, 1 / 12, 3)
        # Include the best eligible paid option even if a free model is best.
        paid = {
            k: c
            for k, c in candidates.items()
            if ranking(tested[k])[0] and fresh_cost(tested[k]) > 0
        }
        if paid:
            names = list(dict.fromkeys(names + select(paid, tested, 1 / 12, 1)[0]))
        arms = {}
        for k in names:
            cfg = candidates[k]
            arms[k + "_one"] = {**cfg, "one_shot": True}
            arms[k + "_route"] = {**cfg, "early_exit": True}
        best = names[0]
        _, costly = strong_finalist()
        arms[best + "_full"] = {
            **costly,
            "model": candidates[best]["model"],
            "effort": candidates[best]["effort"],
            "normalize": candidates[best].get("normalize", False),
        }
        execute(stage, "dev", first, arms, a.workers)
        return
    architecture, architecture_trials = prior("cheap_arch")
    candidates.update(architecture)
    tested.update(architecture_trials)
    if stage == "cheap_confirm":
        # Compare cheap and accurate candidates on the remaining 42 windows.
        names, _ = select(candidates, tested, 1 / 12, 4)
        eligible = [k for k in candidates if ranking(tested[k])[0]]
        accurate = max(eligible, key=lambda k: ranking(tested[k]))
        names = list(dict.fromkeys(names + [accurate]))
        # A paid deployment comparator matters if a free preview passes the screen.
        paid = {k: candidates[k] for k in eligible if fresh_cost(tested[k]) > 0}
        if paid:
            names = list(dict.fromkeys(names + select(paid, tested, 1 / 12, 1)[0]))
        ids = {r["id"] for r in first}
        rest = [r for r in dev if r["id"] not in ids]
        execute(stage, "dev", rest, {k: candidates[k] for k in names}, a.workers)
        return
    confirmed, extra = prior("cheap_confirm")
    full = {k: tested[k] + extra[k] for k in confirmed}
    if stage == "cheap_expand":
        execute(stage, "dev", dev, expanded_arms(architecture), a.workers)
        return
    expanded, measured = prior("cheap_expand")
    confirmed.update(expanded)
    full.update(measured)
    if stage == "cheap_validation":
        name, anchor = strong_finalist()
        names, _ = select(confirmed, full, 1 / 54, 3)
        paid = {
            k: c
            for k, c in confirmed.items()
            if fresh_cost(full[k]) > 0 and ranking(full[k])[0]
        }
        if paid:
            names = list(dict.fromkeys(names + select(paid, full, 1 / 54, 1)[0]))
        # Keep an economical operating point and one genuinely adaptive method
        # even if the most accurate finalists from this split are all similar.
        cheap_eligible = [
            k for k in confirmed if ranking(full[k])[0] and ranking(full[k])[1] >= 0.85
        ]
        if cheap_eligible:
            names.append(min(cheap_eligible, key=lambda k: fresh_cost(full[k])))
        adaptive = [
            k
            for k in confirmed
            if ranking(full[k])[0] and not confirmed[k].get("one_shot")
        ]
        if adaptive:
            names.append(max(adaptive, key=lambda k: ranking(full[k])))
        names = list(dict.fromkeys(names))
        valid = read(ROOT / "labels/validation.json")
        arms = {k: confirmed[k] for k in names}
        arms["terra_anchor"] = anchor
        for k in names:
            c = arms[k]
            arms["B2@" + k] = config(
                c["model"],
                "fixed",
                c["effort"],
                rag=True,
                grounded=True,
                normalize=c.get("normalize", False),
                max_tokens=c.get("max_tokens", 1800),
            )
        results = execute(stage, "validation", valid, arms, a.workers, REPEATS)
        b1_ac1 = mean(
            read(ROOT / "validation" / (row["id"] + ".json"))["ranking"][0]
            == row["service"]
            for row in valid
        )
        competitive = [
            k
            for k in names
            if ranking(results[k])[0]
            and ranking(results[k])[1]
            >= max(b1_ac1, ranking(results["B2@" + k])[1]) - 1e-9
            and ranking(results[k])[1]
            >= ranking(results["terra_anchor"])[1] - 1 / 18 - 1e-9
            and ranking(results[k])[2]
            >= ranking(results["terra_anchor"])[2] - 1 / 18 - 1e-9
        ]
        winner, within = select(
            {k: arms[k] for k in (competitive or names)},
            results,
            1 / 18,
            1,
            results["terra_anchor"],
        )
        k = winner[0]
        cfg = arms[k]
        controls = {
            "B2": arms["B2@" + k],
            "strong": anchor,
            "fixed_overview": {
                **arms["B2@" + k],
                "method": "fixed_overview",
                "overview": True,
                "consensus": True,
            },
            "legacy_B2": config(LEGACY, "fixed", rag=True),
            "strong_B2": config(
                anchor["model"],
                "fixed",
                anchor["effort"],
                rag=True,
                grounded=anchor.get("grounded", False),
            ),
        }
        if cfg.get("one_shot"):
            optional = {
                x: arms[x]
                for x in names
                if not arms[x].get("one_shot") and ranking(results[x])[0]
            }
            if optional:
                alt = select(optional, results, 1 / 18, 1, results["terra_anchor"])[0][
                    0
                ]
                controls["adaptive"] = arms[alt]
                controls["adaptive_B2"] = arms["B2@" + alt]
        compare = [
            x
            for x in names
            if x != k and fresh_cost(results[x]) > 0 and ranking(results[x])[0]
        ]
        if fresh_cost(results[k]) == 0 and compare:
            paid_names, _ = select(
                {x: arms[x] for x in compare},
                results,
                1 / 18,
                1,
                results["terra_anchor"],
            )
            controls["paid_backup"] = arms[paid_names[0]]
        freeze = {
            "sources": fingerprint(),
            "winner": k,
            "agent": cfg,
            "controls": controls,
            "eligible": bool(ranking(results[k])[0]),
            "holdout_panel": sha((ROOT / "panel.json").read_bytes()),
            "repeats": REPEATS,
            "strong_name": name,
            "within_quality_margin": within,
            "at_least_validation_baselines": bool(competitive),
            "metrics": {key: ranking(rs) for key, rs in results.items()},
            "prices": read(ROOT / "panels/cheap_validation-plan.json")["tariffs"],
            "code": {
                f: source_digest(HERE / f)
                for f in (
                    "data.py",
                    "exclusive.py",
                    "agent.py",
                    "api.py",
                    "knowledge.json",
                    "hybrid.py",
                    "grounded.py",
                    "economy.py",
                    "formatting.py",
                    "cascade.py",
                    "cheap_routes.py",
                    "cheap.py",
                    "run.py",
                    "diagnose.py",
                )
            },
        }
        freeze["prices"].setdefault(
            LEGACY, read(ROOT / "panels/models-plan.json")["tariffs"][LEGACY]
        )
        save(summary_path, freeze)
        save(ROOT / "frozen.json", freeze)
        return


if __name__ == "__main__":
    main()
