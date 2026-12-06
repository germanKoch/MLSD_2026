"""Recompute the diagnosis comparison from completed panels and the local API ledger."""

import argparse
import hashlib
import json
import random
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.diagnosis.agent import consensus
from experiments.diagnosis.run import HERE, fingerprint
from mlsd_2026.diagnosis_api import json_bytes
from mlsd_2026.diagnosis_experiment import score
from mlsd_2026.source_versions import source_digest, verify_published

STAGES = ["dev", "validation", "holdout"]
LEGACY = "openai/gpt-4.1-mini"


def read(path):
    return json.loads(path.read_bytes())


def ledger(work):
    path = (work / "api.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(path, uri=True)) as db:
        db.row_factory = sqlite3.Row
        calls = {
            r["id"]: dict(r)
            for r in db.execute("""
            SELECT id, run, model, status, actual, reserved, input_tokens, output_tokens, reasoning_tokens
            FROM calls
        """)
        }
        prior = db.execute("SELECT prior FROM budget WHERE id=1").fetchone()[0] / 1e9
    return calls, prior


def form_row(t, label, case, calls):
    p, usage = t["prediction"], t["usage"]
    trace = p["tool_trace"]
    refs = p.get("evidence", [])
    seen = {i for step in trace if step["tool"] != "library" for i in step["ids"]}
    broken = [i for i in refs if i not in seen]
    if score(label, p) != t["score"] or broken != p.get("invalid_evidence", []):
        raise ValueError(f"Unexpected scoring/evidence for {t['run']}")
    if hashlib.sha256(case.read_bytes()).hexdigest() != t["input"]:
        raise ValueError(f"Evidence snapshot differs for {t['run']}")
    requests = [calls[i] for i in usage["call_ids"]]
    effective_model = t.get("effective_model", t["config"]["model"])
    if any(c["run"] != t["run"] or c["model"] != effective_model for c in requests):
        raise ValueError(f"Billing references another trial: {t['run']}")
    cost = sum(c["actual"] or 0 for c in requests) / 1e9
    reserve = sum(c["reserved"] for c in requests if c["actual"] is None) / 1e9
    tokens = {
        k: sum(c[k] or 0 for c in requests)
        for k in ("input_tokens", "output_tokens", "reasoning_tokens")
    }
    if any(tokens[k] != usage[k] for k in tokens) or len(requests) != usage["requests"]:
        raise ValueError(f"Token usage differs from the journal for {t['run']}")
    if abs(cost - usage["cost"]) > 1e-8 or abs(reserve - usage["reserved"]) > 1e-8:
        raise ValueError(f"Billing and trial disagree for {t['run']}")
    rag = [x for x in trace if x["tool"] == "library"]
    notes = [x["observation"].get("notes", []) for x in rag]
    temporal = [x for x in trace if x["tool"] == "temporal"]
    error = p.get("error_detail") or p.get("error", "")
    malformed = p.get("error") in {"ValueError", "JSONDecodeError", "TypeError"}
    return {
        "run": t["run"],
        "split": t["split"],
        "id": t["id"],
        "group": label["group"],
        "rep": t["rep"],
        "true_service": label["service"],
        "true_fault": label["fault"],
        "model": t["config"]["model"],
        "effective_model": effective_model,
        "routing_model": t.get("routing_model", p.get("routing_model", "")),
        "method": t["config"]["method"],
        "effort": t["config"]["effort"] or "",
        "config": json.dumps(t["config"], sort_keys=True, separators=(",", ":")),
        "status": p["status"],
        "route": p.get("local_route", ""),
        "error": error,
        "malformed": int(malformed),
        "service": p.get("service"),
        "fault": p.get("fault"),
        "alternatives": " ".join(p.get("alternatives", [])),
        "valid_refs": " ".join(i for i in refs if i in seen),
        "invalid_refs": " ".join(broken),
        "n_refs": len(refs),
        "bad_refs": len(broken),
        **t["score"],
        "elapsed_s": usage["elapsed_s"],
        "cost_usd": cost,
        "uncached_usd": (
            float(t["prices"]["prompt"]) * tokens["input_tokens"]
            + float(t["prices"]["completion"]) * tokens["output_tokens"]
            if not reserve
            else None
        ),
        "reserved_usd": reserve,
        "unknown": usage["unknown"],
        "api_calls": len(requests),
        "tool_calls": len(trace),
        **tokens,
        "reasoning_usd_est": float(t["prices"]["completion"])
        * usage["reasoning_tokens"],
        "rag_calls": len(rag),
        "rag_nonempty": sum(bool(n) for n in notes),
        "rag_queries": json.dumps(
            [x["arguments"].get("query", "") for x in rag], ensure_ascii=False
        ),
        "rag_docs": json.dumps([[d["id"] for d in ns] for ns in notes]),
        "temporal_calls": len(temporal),
        "temporal_nonempty": sum(bool(x["ids"]) for x in temporal),
    }


def baseline_rows(split, rows, work):
    result = []
    for x in rows:
        case = read(work / split / (x["id"] + ".json"))
        for name, ranking, fault in [
            ("B1", case["ranking"], case["b1_fault"]),
            ("B3", [r["service"] for r in consensus(case)], None),
        ]:
            p = {
                "service": next(iter(ranking), None),
                "fault": fault,
                "alternatives": ranking[1:3],
                "status": "ok" if ranking else "abstain",
            }
            scores = score(x, p)
            if name == "B3":
                scores["joint"] = None
            result.append(
                {
                    "run": f"{split}-{name}-{x['id']}",
                    "split": split,
                    "panel": "control",
                    "arm": name,
                    "method": name,
                    "model": "",
                    "effective_model": "",
                    "routing_model": "",
                    "effort": "",
                    "rep": 1,
                    "id": x["id"],
                    "group": x["group"],
                    "true_service": x["service"],
                    "true_fault": x["fault"],
                    "service": p["service"],
                    "fault": fault,
                    "alternatives": " ".join(p["alternatives"]),
                    "status": p["status"],
                    **scores,
                    "cost_usd": 0.0,
                    "uncached_usd": 0.0,
                    "reserved_usd": 0.0,
                    "unknown": 0,
                    "api_calls": 0,
                    "rag_calls": 0,
                    "rag_nonempty": 0,
                    "temporal_calls": 0,
                    "temporal_nonempty": 0,
                    "malformed": 0,
                    "bad_refs": 0,
                    "n_refs": 0,
                    "tool_calls": 0,
                }
            )
    return result


def collect(work, stage, *, published=False):
    if published:
        verify_published(work, "final")
    allowed = STAGES[: STAGES.index(stage) + 1]
    frozen = None
    if stage == "holdout":
        if (
            not (work / "frozen.json").is_file()
            or not (work / "panels/holdout.json").is_file()
        ):
            raise ValueError(
                "Holdout cannot be examined before freeze and completed evaluation"
            )
        frozen = read(work / "frozen.json")
        if (
            hashlib.sha256((work / "panel.json").read_bytes()).hexdigest()
            != frozen["holdout_panel"]
        ):
            raise ValueError("Holdout membership has changed")
        if not published and (
            frozen["sources"] != fingerprint()
            or any(
                source_digest(HERE / name) != recorded
                for name, recorded in frozen["code"].items()
            )
        ):
            raise ValueError("Current diagnosis sources differ from the frozen study")
    calls, prior = ledger(work)
    labels, cases_seen, panel_rows = {}, defaultdict(set), []
    for split in allowed:
        labels[split] = {r["id"]: r for r in read(work / f"labels/{split}.json")}
    for path in sorted((work / "panels").glob("*-plan.json")):
        plan = read(path)
        split = plan["split"]
        panel = path.name.removesuffix("-plan.json")
        index = path.with_name(panel + ".json")
        if split not in allowed or not index.exists():
            continue
        refs = read(index)
        expected = {(i, n) for i in plan["ids"] for n in range(1, plan["repeats"] + 1)}
        if set(refs) != set(plan["arms"]):
            raise ValueError(f"Missing arm in {panel}")
        for arm, ids in sorted(refs.items()):
            pairs = set()
            for key in ids:
                t = read(work / "trials" / split / (key + ".json"))
                signature = {
                    k: v
                    for k, v in t.items()
                    if k not in {"run", "usage", "score", "prediction"}
                }
                if hashlib.sha256(json_bytes(signature)).hexdigest() != key:
                    raise ValueError(f"Wrong trial signature for {key}")
                if (
                    t.get("sidecar")
                    and t["sidecar"]
                    != hashlib.sha256(
                        (work / "exclusive" / split / (t["id"] + ".json")).read_bytes()
                    ).hexdigest()
                ):
                    raise ValueError(f"Wrong trace sidecar for {key}")
                if (
                    t["config"] != plan["arms"][arm]
                    or t["sources"] != plan["sources"]
                    or t["run"] != key
                ):
                    raise ValueError(f"Wrong arm or version for {panel}/{key}")
                item = form_row(
                    t, labels[split][t["id"]], work / split / (t["id"] + ".json"), calls
                )
                item.update(panel=panel, arm=arm)
                panel_rows.append(item)
                pairs.add((t["id"], t["rep"]))
                cases_seen[split].add(t["id"])
            if pairs != expected or len(ids) != len(expected):
                raise ValueError(f"Incomplete {panel}/{arm}")
    if set(cases_seen) != set(allowed):
        raise ValueError("Missing completed panel for requested stage")
    for split in allowed:
        rows = [labels[split][i] for i in sorted(labels[split])]
        panel_rows.extend(baseline_rows(split, rows, work))
    frame = pd.DataFrame(panel_rows).sort_values(["panel", "arm", "id", "rep"])
    if frozen:
        h = frame[(frame.panel == "holdout") & (frame.arm == "agent")]
        if len(h) != len(labels["holdout"]) * frozen["repeats"] or not all(
            json.loads(c) == frozen["agent"] for c in h.config
        ):
            raise ValueError("Holdout differs from freeze")
        hold = frame[frame.panel == "holdout"]
        for name, expected in frozen["controls"].items():
            part = hold[hold.arm == name]
            if len(part) != len(h) or not all(
                json.loads(c) == expected for c in part.config
            ):
                raise ValueError(f"Control {name} differs from freeze")
    return frame, calls, prior, frozen


def fmt(value, digits=1):
    return "-" if pd.isna(value) else f"{value:.{digits}f}".replace(".", ",")


def pct(value):
    return fmt(100 * value)


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(str(x) for x in line) + " |" for line in lines)


def quality_table(frame):
    rows = []
    for (panel, arm), g in frame.groupby(["panel", "arm"], sort=True):
        elapsed = g.elapsed_s.dropna()
        price = ("≤" if g.unknown.sum() else "") + fmt(
            (g.cost_usd + g.reserved_usd).mean(), 6
        )
        rows.append(
            [
                arm.removeprefix("openai/"),
                g.id.nunique(),
                len(g),
                pct(g.ac1.mean()),
                pct(g.ac3.mean()),
                pct(g.joint.mean()),
                f"{(g.status != 'ok').sum()} / {g.malformed.sum()} / {g.bad_refs.sum()}",
                fmt(elapsed.median()),
                price,
            ]
        )
    return table(
        [
            "Конфигурация",
            "Случаи",
            "Прогоны",
            "AC@1, %",
            "AC@3, %",
            "Пара, %",
            "Сбои / формат / битые ID",
            "Медиана, с",
            "$/прогон",
        ],
        rows,
    )


def pair(a, b):
    keys = ["id"] if b.iloc[0].arm in ["B1", "B3"] else ["id", "rep"]
    paired = a.merge(
        b,
        on=keys,
        suffixes=("_a", "_b"),
        validate="many_to_one" if len(keys) == 1 else "one_to_one",
    )
    if len(paired) != len(a):
        raise ValueError("Paired arms cover different incidents")
    return paired


def delta_line(a, b):
    p = pair(a, b)
    return [
        int(((p.ac1_a == 1) & (p.ac1_b == 0)).sum()),
        int(((p.ac1_a == 0) & (p.ac1_b == 1)).sum()),
        pct((p.ac1_a - p.ac1_b).mean()),
        pct((p.joint_a - p.joint_b).mean()),
    ]


def hypotheses(frame, selected):
    rows = []

    def add(h, g, baseline):
        if not len(g) or not len(baseline):
            return
        rows.append(
            [
                h,
                g.iloc[0].arm.removeprefix("openai/"),
                baseline.iloc[0].arm.removeprefix("openai/"),
                *delta_line(g, baseline),
            ]
        )

    def arm(name):
        return frame[frame.arm == name]

    original = arm(LEGACY)
    for m in sorted(set(frame.loc[frame.panel == "models", "arm"]) - {LEGACY}):
        add("H1", arm(m), original)
    for h, candidate, control in [
        ("H2", "overview", "self"),
        ("H3", "time", "overview"),
        ("H4", "contrast", "time"),
        ("H5, фиксированный", "medium_fixed", selected),
        ("H5, агент", "medium_agent", "combined"),
        ("H6", "rag", "time"),
        ("H7", "fusion", "time"),
        ("H8", "hybrid", "fusion"),
        ("H9", "exclusive", "time"),
        ("H10", "grounded_fusion", "fusion"),
        ("H9 при H10", "joint_tools", "grounded_fusion"),
    ]:
        add(h, arm(candidate), arm(control))
    return table(
        [
            "Гипотеза",
            "Вариант",
            "Контроль",
            "Только вариант",
            "Только контроль",
            "Δ AC@1, п.п.",
            "Δ пары, п.п.",
        ],
        rows,
    )


def tool_use(dev):
    rows = []
    for (panel, arm), g in dev[dev.model != ""].groupby(["panel", "arm"]):
        if not (
            g.rag_calls.sum()
            or g.temporal_calls.sum()
            or arm in ["time", "rag", "self"]
        ):
            continue
        seen = Counter(
            d for text in g.rag_docs for ids in json.loads(text) for d in ids
        )
        rows.append(
            [
                arm.removeprefix("openai/"),
                len(g),
                int((g.rag_calls > 0).sum()),
                f"{g.rag_nonempty.sum()}/{g.rag_calls.sum()}",
                ", ".join(f"{k}×{v}" for k, v in sorted(seen.items())) or "-",
                int((g.temporal_calls > 0).sum()),
                f"{g.temporal_nonempty.sum()}/{g.temporal_calls.sum()}",
            ]
        )
    return table(
        [
            "Вариант",
            "Прогоны",
            "С поиском",
            "Выдачи с документами / запросы",
            "Документы в выдачах",
            "С временным рядом",
            "Непустые ряды / запросы",
        ],
        rows,
    )


def boot(paired, metrics):
    # Reuse the same group draws for every outcome. The repetitions of an
    # incident always enter together, including parse failures and timeouts.
    delta = (
        pd.DataFrame({m: paired[m + "_a"] - paired[m + "_b"] for m in metrics})
        .groupby(paired.group_a)
        .mean()
    )
    rng = random.Random(407)
    draws = np.asarray(
        [rng.choices(range(len(delta)), k=len(delta)) for _ in range(10000)]
    )
    samples = delta.to_numpy()[draws].mean(axis=1)
    bounds = np.quantile(samples, [0.025, 0.975], axis=0)
    return {m: (delta[m].mean(), *bounds[:, i]) for i, m in enumerate(metrics)}


def estimate_ci(values):
    estimate, lo, hi = values
    return "-" if pd.isna(estimate) else f"{pct(estimate)} [{pct(lo)}; {pct(hi)}]"


def paired_examples(agent, baseline, work):
    pairs = pair(agent, baseline).sort_values(["id", "rep"])
    rows = []
    for desired in (1, -1):
        dif = pairs[pairs.ac1_a - pairs.ac1_b == desired]
        if dif.empty:
            continue
        r = dif.iloc[0]
        example = []
        for suffix in ("a", "b"):
            key = r["run_" + suffix]
            p = read(work / "trials/holdout" / (key + ".json"))["prediction"]
            if p["status"] == "ok":
                refs = ", ".join(p["evidence"][:3])
                example.append(f"{p['service']} / {p['fault']} ({refs})")
            else:
                example.append(p.get("error_detail") or p.get("error") or p["status"])
        rows.append([r.id, r.rep, r.true_service_a + " / " + r.true_fault_a, *example])
    return (
        table(["Случай", "Повтор", "Эталон", "Агент", "B2"], rows)
        if rows
        else "На всех парных разборах исход AC@1 совпал."
    )


def adaptive_comparisons(hold):
    rows = []
    for method, match in [
        ("strong", "strong_B2"),
        ("adaptive", "adaptive_B2"),
        ("cheap_only", "cheap_only_B2"),
    ]:
        if match not in set(hold.arm):
            continue
        g = hold[hold.arm == method]
        for control in ["B1", match]:
            b = hold[hold.arm == control]
            if control != "B1" and g.model.iloc[0] != b.model.iloc[0]:
                raise ValueError(
                    "Adaptive method must use the same model as its fixed control"
                )
            gains = delta_line(g, b)
            estimates = boot(pair(g, b), ["ac1", "joint"])
            rows.append(
                [
                    method,
                    control,
                    *gains[:2],
                    estimate_ci(estimates["ac1"]),
                    estimate_ci(estimates["joint"]),
                ]
            )
    return table(
        [
            "Конфигурация",
            "Контроль",
            "Только агент",
            "Только контроль",
            "Δ AC@1 [95%], п.п.",
            "Δ пары [95%], п.п.",
        ],
        rows,
    )


def routed_validation(work, valid, frozen):
    policies = pd.read_csv(work / "routing_scores.csv")
    trials = valid[valid.model != ""].drop_duplicates("run").set_index("run")
    rows = []
    for p in policies.itertuples():
        actual = trials.loc[p.paid_trial_ids.split()]
        fixed = trials.loc[p.paired_B2_ids.split()]
        keys = ["id", "rep"]
        paired = actual.merge(
            fixed, on=keys, suffixes=("_a", "_b"), validate="one_to_one"
        )
        if (
            len(actual) != 3 * valid.id.nunique()
            or len(paired) != len(actual)
            or not (paired.effective_model_a == paired.effective_model_b).all()
            or not np.allclose(
                [actual.ac1.mean(), actual.joint.mean(), fixed.ac1.mean()],
                [p.ac1, p.joint, p.b2_ac1],
            )
        ):
            raise ValueError(
                f"Validation replay disagrees with source trials for {p.policy}"
            )
        rows.append(
            [
                p.policy,
                p.passed_quality,
                p.also_matches_baselines,
                p.ac1,
                p.joint,
                p.b2_ac1,
                p.mean_usd_list,
            ]
        )
    # Show three cheapest passing options and the selected policy. The full
    # decision table with original trial IDs is included in the archive.
    rows.sort(key=lambda r: (-r[2], -r[1], r[-1], r[0]))
    selected = frozen and frozen["winner"]
    shown = [r for i, r in enumerate(rows) if i < 3 or r[0] == selected]
    return [
        f"Число конфигураций для сравнения на сохранённых ответах валидации - {len(rows)}. Часть из них выбирает модель до первого запроса. Допуск по двум метрикам сильного агента и обоим бейзлайнам прошли {sum(r[2] for r in rows)}. "
        "В таблице приведены три первых варианта по прохождению критериев и цене без скидки за кеш. Все исходные пары ID доступны в routing_scores.csv в архиве.",
        table(
            [
                "Вариант",
                "Допуск сильного агента",
                "AC@1 ≥ B1 и B2 и допуск",
                "AC@1, %",
                "Пара, %",
                "B2 AC@1, %",
                "Цена без кеша, $",
            ],
            [
                [
                    n,
                    "да" if q else "нет",
                    "да" if passed else "нет",
                    pct(ac),
                    pct(joint),
                    pct(b2),
                    fmt(cost, 6),
                ]
                for n, q, passed, ac, joint, b2, cost in shown
            ],
        ),
    ]


def report(frame, calls, prior, frozen, work, *, published=False):
    dev = frame[frame.split == "dev"]
    screen_ids = set(dev.loc[dev.panel == "models", "id"])
    initial_panels = ["models", "ideas", "hybrid", "extras", "control"]
    screen = dev[dev.id.isin(screen_ids) & dev.panel.isin(initial_panels)]
    selected = read(work / "model-selection.json")["model"]
    sections = [
        "# Проверка гипотез диагностики",
        "## Разработка, RE2-OB",
        "AC@1 - доля разборов с правильным первым сервисом. Для AC@3 учитываем две альтернативы. "
        "Точность пары требует совпадения первого сервиса и типа сбоя. В столбце с ошибками приведены неуспешные прогоны, ошибки формата и число ссылок на ненаблюдавшиеся ID.",
        "Модель выбирали на 12 случаях (по два на тип сбоя) с одинаковыми входами. Три более новые модели получили low effort. "
        f"Среди них выбрана `{selected}`. Для настройки весов разметка не использовалась.",
        quality_table(screen),
        "### Сравнения на тех же инцидентах",
        "В двух средних столбцах указано число пар, в которых верно ответил только один вариант. "
        "Ошибка формата, отказ и превышение лимита дают ноль. Для H5 на фиксированном входе меняется только effort.",
        hypotheses(screen, selected),
        "### Использование инструментов",
        "Непустая выдача означает, что поиск вернул документ. "
        "Для отдельных запросов нет эталона релевантности. В режимах с RAG один поиск выполнялся автоматически, дополнительные обращения выбирал агент. "
        "Временные ряды здесь учитываются только по прямым вызовам инструмента temporal. Сводка consensus дополнительно использует время внутри своих вычислений.",
        tool_use(screen),
    ]
    if not frozen:
        sections.insert(
            1,
            "Промежуточный отчёт по завершённым панелям. Итоговое сравнение на независимом стенде появится после заморозки и полного прогона.",
        )
    rag = screen[screen.arm == "rag"]
    if not rag.empty:
        ref = screen[screen.arm == "time"]
        sections.append(
            f"В отдельной проверке RAG дополнительные инструкции дали {int(rag.ac1.sum())}/{len(rag)} правильных первых сервисов "
            f"и {int(rag.joint.sum())}/{len(rag)} верных пар. Без поиска - {int(ref.ac1.sum())}/{len(ref)} и {int(ref.joint.sum())}/{len(ref)}. "
            f"Средняя цена составила ${fmt(rag.cost_usd.mean(), 5)} и ${fmt(ref.cost_usd.mean(), 5)} соответственно."
        )
    confirm = dev[dev.panel == "confirm"]
    if not confirm.empty:
        full = pd.concat(
            [
                dev[
                    dev.arm.isin(confirm.arm.unique())
                    & dev.panel.isin([*initial_panels, "confirm"])
                ],
                dev[dev.panel == "control"],
            ]
        ).copy()
        if not all(
            g.id.nunique() == 54 and len(g) == 54 for _, g in full.groupby("arm")
        ):
            raise ValueError(
                "Confirmation does not cover the 54 distinct development cases"
            )
        full["panel"] = "full"
        sections += [
            "### Подтверждение на оставшихся случаях разработки",
            "После первичного сравнения кандидаты получили ещё 42 случая. В таблице объединены оба непересекающихся набора, по одному прогону на каждый из 54 случаев. "
            "B1 ранжирует сервисы по максимальному нормированному сдвигу метрики. B3 ранжирует по нескольким семействам измерений с учётом устойчивости и времени сдвига.",
            quality_table(full),
        ]
        if {"rag", "time"} <= set(full.arm):
            additional = delta_line(
                confirm[confirm.arm == "rag"], confirm[confirm.arm == "time"]
            )
            all_cases = delta_line(full[full.arm == "rag"], full[full.arm == "time"])
            sections += [
                "Для H6 на дополнительных 42 случаях разница RAG минус time составила "
                f"{additional[2]} п.п. по AC@1 и {additional[3]} п.п. по точности пары. "
                f"На всех 54 разница составила {all_cases[2]} и {all_cases[3]} п.п. соответственно."
            ]
    cheap = dev[dev.panel.str.startswith("cheap")]
    if not cheap.empty:
        sections.append("### Экономичные конфигурации")
        mapping = (
            cheap[cheap.panel == "cheap_screen"]
            .drop_duplicates("arm")
            .sort_values("arm")
        )
        sections.append(
            "В таблицах метки моделей расшифровываются так - "
            + ", ".join(f"{r.arm} - `{r.model}`" for r in mapping.itertuples())
            + ". Суффикс clean обозначает удаление повторов в списке альтернатив. Вариант one ограничен одним запросом, вариант route допускает локальный ответ до обращения к LLM."
        )
        preferred = ["cheap_screen", "cheap_format", "cheap_arch", "cheap_confirm"]
        for panel in dict.fromkeys([*preferred, *sorted(cheap.panel.unique())]):
            part = cheap[cheap.panel == panel]
            if part.empty:
                continue
            sections.extend([f"Панель `{panel}`.", quality_table(part)])
    bridge = dev[dev.panel == "bridge_dev"]
    if not bridge.empty:
        sections += [
            "### Сравнение промежуточных моделей",
            "В компактном варианте агент сразу видит рейтинги B1 и B3, выбранные по ним метрики и признаки временного профиля. "
            "После этого он может запросить ещё одно измерение. B2 получает до 12 метрик по величине сдвига, "
            "наблюдения для лидера B1 и инструкции. Набор входных данных и порядок запросов у этих методов различаются.",
            quality_table(bridge),
        ]
    if "validation" in set(frame.split):
        valid = frame[frame.split == "validation"]
        sections += ["## Валидация, RE2-OB"]
        for panel, part in valid.groupby("panel"):
            sections.extend([f"Панель `{panel}`.", quality_table(part)])
        if (work / "routing_scores.csv").is_file() and "bridge_validation" in set(
            valid.panel
        ):
            sections.extend(routed_validation(work, valid, frozen))
        if frozen:
            cfg = frozen["agent"]
            model_label = (
                f"{cfg['cheap']['model']} и {cfg['strong']['model']}, правило {cfg['rule']}"
                if cfg["method"] == "mix"
                else f"{cfg['model']}, effort {cfg['effort'] or 'по умолчанию'}"
            )
            sections.append(
                f"До просмотра TT выбран `{frozen['winner']}` ({model_label}). "
                f"Критерий сопоставимости со сильным агентом на валидации по AC@1 и точности пары {'выполнен' if frozen.get('within_quality_margin') else 'не выполнен'}. "
                f"Допуск по обоим бейзлайнам на валидации при соблюдении этого критерия - {'да' if frozen.get('at_least_validation_baselines') else 'нет'}."
            )
    if frozen:
        hold = frame[frame.split == "holdout"]
        a = hold[hold.arm == "agent"]
        controls = ["B1", "B2", "B3", "fixed_overview", "legacy_B2"]
        controls.extend(k for k in frozen["controls"] if k not in controls)
        rows = []
        ac1_effects = {}
        target_metrics = ["ac1", "ac3", "joint"]
        for c in controls:
            b = hold[hold.arm == c]
            paired = pair(a, b)
            if (
                c == "B2"
                and not (paired.effective_model_a == paired.effective_model_b).all()
            ):
                raise ValueError(
                    "Matched B2 must use the same effective model on each incident"
                )
            wins = ((paired.ac1_a == 1) & (paired.ac1_b == 0)).sum()
            losses = ((paired.ac1_a == 0) & (paired.ac1_b == 1)).sum()
            estimates = boot(paired, target_metrics)
            ac1_effects[c] = estimates["ac1"]
            rows.append(
                [c, wins, losses, *(estimate_ci(estimates[m]) for m in target_metrics)]
            )
        sections += [
            "## Независимая проверка переноса, RE2-TT",
            f"Заморожен вариант `{frozen['winner']}` ({model_label}). "
            "B2 получает фиксированные измерения, fixed_overview также получает общий обзор, legacy_B2 использует GPT-4.1-mini. "
            "Вариант strong сохраняет сильную конфигурацию, выбранную на разработке. "
            "На каждую группу «сервис, тип» приходится один инцидент. "
            f"Число прогонов каждой конфигурации LLM на один инцидент - {frozen['repeats']}. Для B1 и B3 прогноз рассчитан один раз. B3 выдаёт рейтинг сервисов, тип сбоя не определяет.",
            quality_table(hold),
            "### Парная разница выбранного варианта с контролями",
            table(
                [
                    "Контроль",
                    "Только выбранный вариант",
                    "Только контроль",
                    "Δ AC@1 [95%], п.п.",
                    "Δ AC@3 [95%], п.п.",
                    "Δ пары [95%], п.п.",
                ],
                rows,
            ),
            "Процентильный бутстреп (10 000 выборок, seed 407) переотбирает 30 групп целиком вместе с их повторами. "
            "Оценка описывает перенос на один стенд. Интервал, включающий ноль, совместим и с отсутствием выигрыша.",
            "### Запросы и reasoning на тесте",
            table(
                [
                    "Вариант",
                    "API-запросы",
                    "Выходные токены",
                    "Из них reasoning",
                    "Оценка цены reasoning, $",
                ],
                [
                    [
                        name,
                        int(g.api_calls.sum()),
                        int(g.output_tokens.sum()),
                        int(g.reasoning_tokens.sum()),
                        fmt(g.reasoning_usd_est.sum(), 5),
                    ]
                    for name, g in hold[hold.model != ""].groupby("arm")
                ],
            ),
            "### Дополнительные конфигурации и их собственные бейзлайны",
            "Для каждого варианта сравниваем его с B1 и фиксированной последовательностью B2 на той же модели и с тем же effort.",
            adaptive_comparisons(hold),
            "### Два парных разбора",
            "Для каждого наблюдаемого направления расхождения взят первый по обезличенному ID случай и номеру повтора. В скобках указаны процитированные наблюдения.",
            paired_examples(a, hold[hold.arm == "B2"], work),
        ]
        means = hold.groupby("arm").ac1.mean()
        beat = means.agent > max(means.B1, means.B2)
        gap = means.agent - means.B2
        counts = Counter(a.status)
        b2 = hold[hold.arm == "B2"]
        failures = a[a.status != "ok"]
        invalid = int(a.bad_refs.sum())
        over = int((a.status == "over_limit").sum())
        nickname = (
            "Одношаговый пайплайн" if frozen["agent"].get("one_shot") else "Агент"
        )
        text = (
            nickname + " опередил B1 и B2 на независимой выборке."
            if beat
            else nickname
            + " не выполнил критерий превосходства над B1 и B2 на независимой выборке."
        )
        sections.insert(
            1,
            f"**{text}** На RE2-TT правильный сервис указан в {int(a.ac1.sum())}/{len(a)} разборов ({pct(means.agent)}%). "
            f"AC@1 статистического B1 - {pct(means.B1)}%, фиксированного B2 на той же модели - {pct(means.B2)}%. "
            f"Сервис и тип сбоя одновременно угаданы в {pct(a.joint.mean())}% разборов агента и {pct(b2.joint.mean())}% у B2. "
            f"Дополнительный статистический локализатор B3 дал {pct(means.B3)}% по сервису, тип сбоя он не определяет.",
        )
        details = [
            f"Разница с B2 по AC@1 - {pct(gap)} п.п. Это сравнение двух способов диагностики целиком. "
            f"Принятых отчётов у выбранного варианта - {counts['ok']} из {len(a)}. Остальные {len(failures)} включены в знаменатель. "
            f"В его ответах {invalid} битых ссылок, {over} превышений лимитов и {int(a.unknown.sum())} запросов с неподтверждённым расходом."
        ]
        delta, low, high = ac1_effects["fixed_overview"]
        details.append(
            "Фиксированный контроль `fixed_overview` получает обзор сервисов и рейтинг B3 за один вызов модели. "
            f"Он дал {pct(means.fixed_overview)}% AC@1. Разница с ним - {pct(delta)} п.п. "
            f"(95%-й парный интервал от {pct(low)} до {pct(high)} п.п.). "
            "Отдельный вклад дополнительного запроса этот эксперимент не оценивал."
        )
        if "strong" in means.index:
            ref = hold[hold.arm == "strong"]
            strong_model = frozen["controls"]["strong"]["model"]
            matched_ref = (
                f" Парный фиксированный strong_B2 дал {pct(means['strong_B2'])}% AC@1."
                if "strong_B2" in means.index
                else ""
            )

            def price(g):
                return fmt(1000 * g.uncached_usd.mean(skipna=False), 2)

            sections.insert(
                2,
                f"По измеренным токенам 1000 таких разборов без скидки за кеш стоят ${price(a)} у выбранного варианта и ${price(ref)} у сильного агента (`{strong_model}`). "
                "[Себестоимость](costs.md) · [Перенос на Sock Shop](transfer.md)",
            )
            details.append(
                f"Сильный агент (`{strong_model}`) достиг {pct(means.strong)}% AC@1 и {pct(ref.joint.mean())}% по паре. "
                f"{matched_ref.strip()} "
                f"Средний API-расход на один тестовый разбор составил ${fmt(ref.cost_usd.mean(), 6)} у сильного агента и "
                f"${fmt(a.cost_usd.mean(), 6)} у выбранного варианта. [Разбор себестоимости](costs.md)",
            )
        if frozen["agent"]["method"] == "mix":
            route_config = frozen["agent"]
            parts = [
                f"{r} (`{route_config[r]['model']}`) - {len(g)} из {len(a)} разборов"
                for r, g in a.groupby("routing_model")
                if r in {"cheap", "strong"}
            ]
            details.append(
                f"Правило `{route_config['rule']}` выбирает модель до первого запроса. "
                + ", ".join(parts)
                + ". В парном B2 правило маршрутизации то же.",
            )
            light = a[a.routing_model == "cheap"]
            if route_config["cheap"]["method"] == "seeded" and len(light):
                details.append(
                    f"На компактном маршруте один вызов API потребовался в "
                    f"{int(light.api_calls.eq(1).sum())} из {len(light)} разборов. "
                    f"Запросов дополнительного измерения в успешно завершённых разборах - "
                    f"{int((light.route.eq('seeded_read') & light.status.eq('ok')).sum())}."
                )
        if frozen["agent"]["method"] == "economy":
            routes = Counter(a.route)
            details.append(
                f"В выбранном режиме локальное правило вернуло диагноз в {routes['local_agreement']}/{len(a)} разборов. "
                f"Дополнительное наблюдение по выбору LLM было запрошено в {routes['llm_read']}/{len(a)} разборов.",
            )
        if frozen["agent"]["method"] == "cascade":
            routes = Counter(a.route)
            details.append(
                f"В тесте локальный ответ выдан в {routes['local_agreement']}/{len(a)} разборов, "
                f"одна фиксированная сводка передана модели в {routes['compact_one']}/{len(a)}. "
                f"Полное интерактивное исследование окна запущено в {routes['full_fusion']}/{len(a)}.",
            )
        start = sections.index("## Независимая проверка переноса, RE2-TT") + 1
        sections[start:start] = details
    unique = frame.drop_duplicates("run")
    attempts = unique[unique.model != ""]
    paid = attempts[attempts.api_calls > 0]
    all_cost = sum(r["actual"] or 0 for r in calls.values()) / 1e9
    reserved = sum(r["reserved"] for r in calls.values() if r["actual"] is None) / 1e9
    covered = ", ".join(split for split in STAGES if split in set(frame.split))
    sections += [
        "## Расходы и ошибки",
        f"В панелях {covered} число уникальных прогонов моделей - {len(attempts)}. Из них {len(paid)} использовали API, "
        f"{len(attempts) - len(paid)} завершились локально. Всего {int(paid.api_calls.sum())} запросов на ${fmt(paid.cost_usd.sum(), 5)}. "
        f"Из {int(paid.output_tokens.sum())} выходных токенов {int(paid.reasoning_tokens.sum())} отнесены провайдером к reasoning. "
        f"По тарифу токена вывода их стоимость оценивается в ${fmt(paid.reasoning_usd_est.sum(), 5)} и уже входит в сумму запросов.",
        f"До этой серии было потрачено ${fmt(prior, 8)}. В журнале новой серии подтверждено ${fmt(all_cost, 5)}, "
        f"сумма неразрешённых резервов - ${fmt(reserved, 5)}. Вместе с ними общая верхняя оценка - ${fmt(prior + all_cost + reserved, 5)} из $10. "
        "Один разбор ограничен $0,10, 120 секундами и 12 инструментами.",
        "Единица в [trials.csv](trials.csv) - уникальный прогон. Детерминированные методы представлены отдельной строкой на случай. "
        "Колонка panels перечисляет все сравнения, где использован этот ответ. "
        "Сохранены прогнозы, статусы, ID цитат, поисковые запросы и документы, токены, время и цена. [Протокол](protocol.md)",
    ]
    errors = (
        attempts[attempts.status != "ok"]
        .groupby(["split", "status", "error"], dropna=False)
        .size()
    )
    if len(errors):
        sections.append(
            table(
                ["Выборка", "Статус", "Причина", "Прогоны"],
                [[*k, v] for k, v in errors.items()],
            )
        )
    if published:
        sections.insert(
            3,
            "Здесь оценены сохранённые ответы на исходной телеметрии. Исправление границ span "
            "изменило входы 18 из 30 инцидентов Train Ticket. Качество на новых входах отдельно не измерялось. "
            "[Аудит трасс](../trace-boundaries.md)",
        )
    return "\n\n".join(sections) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--published",
        action="store_true",
        help="Verify and replay the published archive",
    )
    p.add_argument("--stage", choices=STAGES, default="holdout")
    p.add_argument("--work", type=Path, default=Path("runs/diagnosis"))
    p.add_argument("--out", type=Path, default=Path("docs/incident-diagnosis/agent_v2"))
    args = p.parse_args()
    frame, calls, prior, frozen = collect(
        args.work, args.stage, published=args.published
    )
    text = report(frame, calls, prior, frozen, args.work, published=args.published)
    # One prediction can be read from cache for several comparisons.
    members = frame.groupby("run").apply(
        lambda g: " ".join(g.panel + "/" + g.arm), include_groups=False
    )
    unique = frame.drop_duplicates("run").copy()
    unique["panels"] = unique.run.map(members)
    args.out.mkdir(parents=True, exist_ok=True)
    unique.to_csv(args.out / "trials.csv", index=False, float_format="%.9g")
    (args.out / "results.md").write_text(text)
    print(f"Exported {len(unique)} unique trials and baseline records")


if __name__ == "__main__":
    main()
