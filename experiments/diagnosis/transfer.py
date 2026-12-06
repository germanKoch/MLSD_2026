"""Apply the already evaluated TT configuration to the separate SS application."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiments.diagnosis import cheap_routes as routes
from experiments.diagnosis.agent import consensus
from experiments.diagnosis.run import (
    HERE,
    ROOT,
    fingerprint,
    model_ids,
    panel,
    read,
    sha,
)
from mlsd_2026.source_versions import source_digest, verify_published
from mlsd_2026.study_stage import study_stage

MEMBERSHIP = "25b8576d68d042d1d33ee3ec6626c695048a7f54c83faea4e1d66ec64f879f8a"


def verify(work, *, published=False):
    if not (work / "panels/holdout.json").is_file():
        raise ValueError("Primary TT evaluation has not finished")
    frozen = read(work / "frozen.json")
    if sha((work / "transfer/panel.json").read_bytes()) != MEMBERSHIP:
        raise ValueError("SS membership differs from preregistration")
    if published:
        verify_published(work, "final")
    elif frozen["sources"] != fingerprint() or any(
        source_digest(HERE / f) != h for f, h in frozen["code"].items()
    ):
        raise ValueError("Method changed since freeze")
    return frozen


def collect(work, split, selected):
    folder = work / "transfer" if split == "transfer" else work
    labels = read(
        folder / "labels.json" if split == "transfer" else work / "labels/holdout.json"
    )
    cases = {row["id"]: row for row in labels}
    source = folder / "cases" if split == "transfer" else work / "holdout"
    results = []
    ids = read(work / "panels" / (split + ".json"))
    for name in selected:
        for key in ids[name]:
            trial = read(work / "trials" / split / (key + ".json"))
            obs = trial["id"]
            truth = cases[obs]
            if sha((source / (obs + ".json")).read_bytes()) != trial["input"]:
                raise ValueError("Input mismatch")
            from mlsd_2026.diagnosis_experiment import score

            metrics = score(truth, trial["prediction"])
            if metrics != trial["score"]:
                raise ValueError("Score mismatch")
            results.append(
                {
                    "split": split,
                    "arm": name,
                    "id": obs,
                    "rep": trial["rep"],
                    "service": trial["prediction"]["service"],
                    "fault": trial["prediction"]["fault"],
                    "true_service": truth["service"],
                    "true_fault": truth["fault"],
                    **metrics,
                    "cost": trial["usage"]["cost"],
                    "status": trial["prediction"]["status"],
                    "run": key,
                }
            )
    for obs, truth in cases.items():
        case = read(source / (obs + ".json"))
        for name, rank, fault in [
            ("B1", case["ranking"], case["b1_fault"]),
            ("B3", [x["service"] for x in consensus(case)], None),
        ]:
            service = rank[0] if rank else None
            results.append(
                {
                    "split": split,
                    "arm": name,
                    "id": obs,
                    "rep": 1,
                    "service": service,
                    "fault": fault,
                    "true_service": truth["service"],
                    "true_fault": truth["fault"],
                    "ac1": int(service == truth["service"]),
                    "ac3": int(truth["service"] in rank[:3]),
                    "joint": None
                    if name == "B3"
                    else int((service, fault) == (truth["service"], truth["fault"])),
                    "cost": 0,
                    "status": "ok" if rank else "abstain",
                    "run": "",
                }
            )
    return results


def publish(work, out, *, published=False):
    frozen = verify(work, published=published)
    plan = read(work / "panels/transfer-plan.json")
    controls = {"agent": frozen["agent"], **frozen["controls"]}
    if any(cfg != controls[k] for k, cfg in plan["arms"].items()):
        raise ValueError("Unfrozen arm")
    rows = collect(work, "holdout", plan["arms"]) + collect(
        work, "transfer", plan["arms"]
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "transfer.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["arm"], r["split"])].append(r)

    def percent(x):
        return f"{100 * x:.1f}%".replace(".", ",")

    cfg = frozen["agent"]
    models = cfg["model"]
    if cfg["method"] == "mix":
        models = f"{cfg['cheap']['model']} и {cfg['strong']['model']}"
    lines = [
        "# Перенос между приложениями",
        "",
        "Основной тест проведён на Train Ticket (TT), дополнительный - на Sock Shop (SS). В каждом приложении по 30 заранее выбранных инцидентов, по одному на сочетание сервиса и типа сбоя. Конфигурация и тарифы зафиксированы до первого теста. В SS доступны метрики и логи. Данные о трассах отсутствуют.",
        "",
        f"Проверяемая конфигурация - `{frozen['winner']}` ({models}). Число прогонов каждой конфигурации на случай - {frozen['repeats']}. Ошибки ответа входят в знаменатель. Средняя AC@1 даёт двум приложениям равный вес.",
        "",
        "| Метод | TT, AC@1 | SS, AC@1 | Средняя AC@1 | SS, AC@3 | SS, сервис и тип | SS, USD / 1 000 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ["B1", "B3", *plan["arms"]]:
        t = groups[(name, "holdout")]
        s = groups[(name, "transfer")]
        for g in [t, s]:
            expected = 30 if name in ("B1", "B3") else 30 * frozen["repeats"]
            if len(g) != expected or len({r["id"] for r in g}) != 30:
                raise ValueError("Incomplete evaluation")
        tt, ss = (mean(r["ac1"] for r in g) for g in [t, s])
        joint = percent(mean(r["joint"] for r in s)) if name != "B3" else "-"
        lines.append(
            f"| {name} | {percent(tt)} | {percent(ss)} | {percent((tt + ss) / 2)} | {percent(mean(r['ac3'] for r in s))} | {joint} | {1000 * mean(r['cost'] for r in s):.4f} |"
        )
    lines.extend(
        [
            "",
            "B1 и B3 считают оценки локально. B3 выдаёт только рейтинг сервисов. Повторы одного инцидента зависимы; результаты относятся к этим двум стендам. [Ответы по случаям](transfer.csv)",
        ]
    )
    (out / "transfer.md").write_text("\n".join(lines) + "\n")


def run_transfer(work, workers):
    frozen = verify(work)
    if work != ROOT:
        raise ValueError("Paid runs use the shared budget directory")
    arms = {
        "agent": frozen["agent"],
        **{
            k: c
            for k, c in frozen["controls"].items()
            if k
            in (
                "B2",
                "strong",
                "strong_B2",
                "adaptive",
                "adaptive_B2",
                "cheap_only",
                "cheap_only_B2",
            )
        },
    }
    freeze_arms = {"agent": frozen["agent"], **frozen["controls"]}
    plan = read(work / "panels/holdout-plan.json")
    if freeze_arms != plan["arms"] or frozen["repeats"] != plan["repeats"]:
        raise ValueError("Frozen configuration differs from the completed primary test")
    specs = routes.setup(model_ids(arms))
    if any(s["price"] != plan["tariffs"][m] for m, s in specs.items()):
        raise ValueError("Prices changed")
    panel(
        "transfer",
        "transfer",
        read(ROOT / "transfer/labels.json"),
        arms,
        specs,
        workers,
        frozen["repeats"],
        fingerprint(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report-only", action="store_true")
    p.add_argument(
        "--published",
        action="store_true",
        help="Verify and replay the published archive",
    )
    p.add_argument("--work", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("docs/incident-diagnosis/agent_v2"))
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    if args.published and not args.report_only:
        p.error("--published requires --report-only")
    if not args.report_only:
        with study_stage(args.work, "transfer"):
            run_transfer(args.work, args.workers)
    publish(args.work, args.out, published=args.published)
