"""Build the initial diagnosis report from one frozen experiment, without calling an API."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from mlsd_2026.diagnosis_api import json_bytes
from mlsd_2026.diagnosis_data import fit_b0
from mlsd_2026.diagnosis_experiment import REPEATS, VARIANTS, score
from mlsd_2026.diagnosis_experiment import version as source_version
from mlsd_2026.diagnosis_tools import search_runbooks
from mlsd_2026.source_versions import verify_published

STAGES = ["dev", "validation", "test"]
METRICS = ["ac1", "ac3", "joint"]
FAULTS = ["cpu", "mem", "disk", "delay", "loss", "socket"]
GROUP = ["stage", "method", "model", "variant"]


def read(path):
    return json.loads(path.read_text())


def load_trials(work, stages, version):
    trials = []
    for stage in stages:
        for path in sorted((work / "trials" / stage).glob("*.json")):
            row = read(path)
            if row["version"] == version and row["stage"] == stage:
                trials.append(row)
    return trials


def observed_ids(prediction):
    return {
        record_id
        for step in prediction.get("tool_trace", [])
        if step["tool"] != "search_runbooks"
        for record_id in step["ids"]
    }


def flat_trial(trial, truth):
    prediction = trial["prediction"]
    calls = trial["calls"]
    observed = observed_ids(prediction)
    refs = prediction.get("evidence", [])
    good = [ref for ref in refs if ref in observed]
    bad = [ref for ref in refs if ref not in observed]
    scores = score(truth, prediction)
    if scores != trial["score"] or bad != prediction.get("invalid_evidence", []):
        raise ValueError(f"Inconsistent score or evidence check for {trial['run']}")
    return {
        **{k: trial[k] for k in [*GROUP, "id", "rep", "version", "run"]},
        "true_service": truth["service"],
        "true_fault": truth["fault"],
        "service": prediction.get("service"),
        "fault": prediction.get("fault"),
        "alternatives": " ".join(prediction.get("alternatives", [])),
        "status": prediction["status"],
        "error": prediction.get("error", ""),
        **scores,
        "valid_ids": " ".join(good),
        "invalid_ids": " ".join(bad),
        "n_valid": len(good),
        "n_invalid": len(bad),
        "elapsed_s": trial["elapsed"],
        "cost_usd": trial["cost"],
        "bound_usd": trial["cost_bound"],
        "unknown_charges": trial["unknown_charges"],
        "requests": trial["requests"],
        "tool_calls": prediction.get("tool_calls", 0),
        "tokens_in": sum(c["tokens_in"] for c in calls),
        "tokens_out": sum(c["tokens_out"] for c in calls),
        "providers": " ".join(sorted({c["provider"] for c in calls if c["provider"]})),
    }


def baseline(truth, rank, fault, method, stage, version):
    prediction = {
        "service": rank[0],
        "alternatives": rank[1:3],
        "fault": fault,
        "status": "ok",
    }
    trial = {
        "stage": stage,
        "method": method,
        "model": "",
        "variant": "",
        "id": truth["id"],
        "rep": 1,
        "version": version,
        "run": "",
        "prediction": prediction,
        "score": score(truth, prediction),
        "calls": [],
        "elapsed": None,
        "cost": 0,
        "cost_bound": 0,
        "unknown_charges": 0,
        "requests": 0,
    }
    return flat_trial(trial, truth)


def collect(work, final_stage, *, published=False):
    expected_version = (
        verify_published(work, "initial")["version"] if published else source_version()
    )
    chosen = read(work / "selected_model.json")
    frozen = read(work / "frozen.json") if final_stage != "dev" else {}
    version = chosen["version"]
    if version != expected_version:
        raise ValueError("Use the source revision that produced the selected runs")
    if frozen and (frozen["version"] != version or frozen["model"] != chosen["model"]):
        raise ValueError("Validation and development configurations differ")
    stages = STAGES[: STAGES.index(final_stage) + 1]
    manifest = read(work / "manifest.json")
    truth = {r["id"]: r for r in manifest}
    stage_ids = {
        stage: sorted(
            chosen["dev_ids"]
            if stage == "dev"
            else (r["id"] for r in manifest if r["split"] == stage)
        )
        for stage in stages
    }
    trials = load_trials(work, stages, version)
    digest = {
        incident: hashlib.sha256(
            (work / "cases" / (incident + ".json")).read_bytes()
        ).hexdigest()
        for ids in stage_ids.values()
        for incident in ids
    }
    for t in trials:
        configs = chosen if t["stage"] == "dev" else frozen
        key = [
            t["stage"],
            [t["method"], t["model"], t["variant"]],
            t["id"],
            t["rep"],
            version,
            digest[t["id"]],
            configs["prices"][t["model"]],
        ]
        if hashlib.sha256(json_bytes(key)).hexdigest() != t["run"]:
            raise ValueError(f"Window or price mismatch for {t['run']}")
    result = pd.DataFrame(flat_trial(t, truth[t["id"]]) for t in trials)
    available = set(result["stage"]) if len(result) else set()
    if available != set(stages):
        raise ValueError(f"Missing completed stages for version {version[:12]}")
    for (stage, method, model, variant), group in result.groupby(GROUP):
        expected = {(i, r) for i in stage_ids[stage] for r in range(1, REPEATS + 1)}
        if (
            group[["id", "rep"]].duplicated().any()
            or set(zip(group["id"], group["rep"], strict=True)) != expected
        ):
            raise ValueError(
                f"Incomplete or duplicate trials for {stage}/{method}/{model}/{variant}"
            )
    for stage in stages:
        model = chosen["model"]
        if stage == "dev":
            expected = {("agent", m, "balanced") for m in chosen["model_selection"]}
            expected.update(
                ("agent", model, v)
                for v in [*VARIANTS[1:], "no_logs", "no_traces", "no_runbooks"]
            )
        else:
            variants = VARIANTS if stage == "validation" else [frozen["variant"]]
            expected = {
                ("B2", model, "fixed"),
                *(("agent", model, v) for v in variants),
            }
        part = result[result.stage == stage]
        actual = set(
            part[["method", "model", "variant"]].itertuples(index=False, name=None)
        )
        if actual != expected:
            raise ValueError(f"Unexpected configuration set in {stage}")
    b0_rank, b0_fault = fit_b0(manifest)
    baselines = []
    stage_ids["development_all"] = sorted(
        r["id"] for r in manifest if r["split"] == "development"
    )
    for stage, ids in stage_ids.items():
        for incident in ids:
            case = read(work / "cases" / f"{incident}.json")
            for method, rank, fault in [
                ("B0", b0_rank, b0_fault),
                ("B1", case["ranking"], case["b1_fault"]),
            ]:
                baselines.append(
                    baseline(truth[incident], rank, fault, method, stage, version)
                )
    result = pd.concat([pd.DataFrame(baselines), result], ignore_index=True)
    result["stage"] = pd.Categorical(
        result.stage, ["development_all", *STAGES], ordered=True
    )
    result = result.sort_values([*GROUP, "id", "rep"]).reset_index(drop=True)
    return result, chosen, frozen


def table(headers, rows):
    rows = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def decimal(n, digits=1):
    return f"{n:.{digits}f}".replace(".", ",")


def pct(value):
    return decimal(100 * value)


def quality(part, metric):
    by_rep = part.groupby("rep")[metric].mean()
    if len(by_rep) == 1:
        return pct(by_rep.iloc[0])
    return f"{pct(by_rep.mean())} [{pct(by_rep.min())}-{pct(by_rep.max())}]"


def summary(series, digits):
    return " / ".join(
        decimal(x, digits)
        for x in [
            series.median(),
            series.quantile(0.95),
            series.max(),
        ]
    )


def runbook_recall(work):
    """Apply the fixed pipeline's actual search string on all development cases."""
    hits = Counter()
    totals = Counter()
    for r in read(work / "manifest.json"):
        if r["split"] == "development":
            case = read(work / "cases" / (r["id"] + ".json"))
            query = " ".join(m["metric"] for m in case["metrics"][:4])
            top = search_runbooks(query.strip() or "resource latency")[:3]
            totals[r["fault"]] += 1
            hits[r["fault"]] += any(d["id"] == "KB-" + r["fault"] for d in top)
    details = ", ".join(f"{f} {hits[f]}/{totals[f]}" for f in sorted(totals))
    return (
        f"На всех {totals.total()} случаях разработки искали инструкции по четырём "
        "первым названиям метрик из выдачи B1. BM25 вернул инструкцию по истинному "
        f"типу в первой тройке в {hits.total()}/{totals.total()} случаев "
        f"({pct(hits.total() / totals.total())}%). Результаты по типам: {details}."
    )


def evidence_threshold(frame, model):
    sample = frame[(frame.model == model) & (frame.variant == "balanced")]
    counts = sample.valid_ids.map(lambda refs: len(set(refs.split())))
    rows = []
    for k in (1, 2, 3):
        accepted = (sample.status == "ok") & (counts >= k)
        correct = int(sample.loc[accepted, "ac1"].sum())
        covered = int(accepted.sum())
        rows.append(
            [
                k,
                f"{covered}/{len(sample)}",
                pct(covered / len(sample)),
                pct(correct / len(sample)),
                pct(correct / covered) if covered else "-",
            ]
        )
    return (
        "У исходного агента для диагноза требуется хотя бы одна ссылка на полученное измерение. "
        "Это правило задано в формате ответа до эксперимента. Таблица показывает, как изменились "
        "бы покрытие и точность, если бы ответы balanced с меньшим числом разных ссылок "
        "заменили отказом. В общей AC@1 отказ считается ошибкой.\n\n"
        + table(
            [
                "Мин. наблюдений",
                "Выдано / всего",
                "Покрытие, %",
                "AC@1, %",
                "AC@1 среди выданных, %",
            ],
            rows,
        )
    )


def quality_table(frame):
    rows = []
    for (stage, method, model, variant), g in frame.groupby(GROUP, observed=True):
        name = method if not variant else f"{method} {variant}"
        if model and stage == "dev":
            name += f" ({model.split('/')[-1]})"
        abstain = (g.status == "abstain").sum()
        partial = (g.status == "partial").sum()
        errors = (~g.status.isin(["ok", "abstain", "partial"])).sum()
        rows.append(
            [
                name,
                f"{g.id.nunique()} / {len(g)}",
                *[quality(g, m) for m in METRICS],
                f"{abstain} / {partial} / {errors}",
                f"{g.n_valid.sum()} / {g.n_invalid.sum()}" if model else "-",
            ]
        )
    return table(
        [
            "Конфигурация",
            "Случаи / прогоны",
            "AC@1, %",
            "AC@3, %",
            "Пара, %",
            "Отказы / неполные / ошибки",
            "Ссылки верные / битые",
        ],
        rows,
    )


def pairing(stage):
    b2 = stage[stage.method == "B2"]
    rows = []
    for (_, method, _, variant), g in stage.groupby(GROUP, observed=True):
        if method == "B2":
            continue
        low = method in {"B0", "B1"}
        pairs = g.merge(
            b2,
            on=["id"] if low else ["id", "rep"],
            suffixes=("_a", "_b"),
            validate="one_to_many" if low else "one_to_one",
        )
        a, b = pairs.ac1_a, pairs.ac1_b
        rows.append(
            [
                method,
                variant or "-",
                int((a & b).sum()),
                int((a > b).sum()),
                int((b > a).sum()),
                int(((a == 0) & (b == 0)).sum()),
                pct(a.mean() - b.mean()),
            ]
        )
    return table(
        [
            "Метод",
            "Политика",
            "Оба верны",
            "Только метод",
            "Только B2",
            "Оба ошиблись",
            "Разница AC@1, п.п.",
        ],
        rows,
    )


def resources(llm):
    spend, usage = [], []
    for (stage, method, model, variant), g in llm.groupby(GROUP, observed=True):
        known = g[g.unknown_charges == 0]
        cost = summary(known.cost_usd, 5) if len(known) else "-"
        name = f"{method} {variant}"
        if stage == "dev":
            name += f" ({model.split('/')[-1]})"
        spend.append(
            [
                stage,
                name,
                summary(g.elapsed_s, 1),
                cost,
                decimal(g.cost_usd.sum(), 4),
                int(g.unknown_charges.sum()),
            ]
        )
        usage.append(
            [
                stage,
                name,
                summary(g.requests, 1),
                summary(g.tool_calls, 1),
                summary(known.tokens_in, 0) if len(known) else "-",
                summary(known.tokens_out, 0) if len(known) else "-",
            ]
        )
    return (
        table(
            [
                "Выборка",
                "Конфигурация",
                "Время, с",
                "USD за прогон",
                "USD учтено",
                "Вызовы без счёта",
            ],
            spend,
        )
        + "\n\n<details>\n<summary>Вызовы и токены на один прогон</summary>\n\n"
        + table(
            [
                "Выборка",
                "Конфигурация",
                "Вызовы API",
                "Инструменты",
                "Вход, токены",
                "Выход, токены",
            ],
            usage,
        )
        + "\n\n</details>"
    )


def group_analysis(finalists):
    rows = []
    for (service, fault), part in finalists.groupby(["true_service", "true_fault"]):
        scores = []
        for method in ["B0", "B1", "B2", "agent"]:
            g = part[part.method == method]
            scores.append(f"{g.ac1.sum()} / {len(g)}")
        rows.append([service, fault, *scores])
    return table(["Сервис", "Тип", "B0", "B1", "B2", "Агент"], rows)


def confusion(methods):
    rows = []
    failures = []
    for method, part in methods.groupby("method", sort=True):
        for fault, g in part.groupby("true_fault", sort=True):
            counts = Counter(g.loc[g.status == "ok", "fault"])
            rows.append(
                [
                    method,
                    fault,
                    *[counts[f] for f in FAULTS],
                    int((g.status != "ok").sum()),
                ]
            )
        wrong = part[(part.status == "ok") & (part.true_service != part.service)]
        misses = Counter(zip(wrong.true_service, wrong.service, strict=True))
        if misses:
            (target, pred), n = sorted(misses.items(), key=lambda x: (-x[1], x[0]))[0]
            failures.append(
                f"У {method} самая частая ошибка локализации - {target} → {pred} ({n} из {len(wrong)} ошибок сервиса)."
            )
        errors = Counter(part.loc[part.status != "ok", "error"].dropna())
        if "" in errors:
            del errors[""]
        if errors:
            failures.append(
                f"Ошибки {method}: "
                + ", ".join(f"{k} ({v})" for k, v in sorted(errors.items()))
                + "."
            )
    return (
        table(["Метод", "Истинный тип", *FAULTS, "Без ответа"], rows)
        + "\n\n"
        + " ".join(failures)
    )


def latency_example(work, rows):
    examples = rows[
        (rows.true_fault == "loss") & (rows.fault == "delay") & (rows.ac1 == 1)
    ]
    for row in examples.sort_values(["id", "rep"]).itertuples():
        case = read(work / "cases" / (row.id + ".json"))
        refs = row.valid_ids.split()
        metrics = [
            m
            for m in case["metrics"]
            if m["id"] in refs
            and m["service"] == row.service
            and m["metric"].startswith("latency")
            and m["before"] is not None
            and m["after"] is not None
            and m["after"] > m["before"]
        ]
        logs = [
            m
            for m in case["logs"]
            if m["id"] in refs
            and m["service"] == row.service
            and m["template"] == "timeout"
            and m["after"] > m["before"]
        ]
        if metrics and logs:
            m, log = metrics[0], logs[0]
            return (
                f"В случае `{row.id}` (повтор {row.rep}) агент верно нашёл {row.service} и принял "
                f"loss за delay. В процитированной записи {m['id']} показатель {m['metric']} вырос с "
                f"{decimal(m['before'], 4)} до {decimal(m['after'], 4)}, в {log['id']} число тайм-аутов выросло "
                f"с {log['before']} до {log['after']}. Эти признаки встречаются и при потере пакетов."
            )
    return ""


def decision(part, frozen):
    agent = part[(part.method == "agent") & (part.variant == frozen["variant"])]
    b2 = part[part.method == "B2"]
    b1 = part[part.method == "B1"]
    delta = agent.ac1.mean() - b2.ac1.mean()

    def eligible(g):
        return bool(
            (g.n_invalid == 0).all()
            and (g.elapsed_s <= 120).all()
            and (g.bound_usd <= 0.1).all()
            and (g.tool_calls <= 12).all()
            and (g.status != "over_limit").all()
            and (g.status == "ok").any()
        )

    if frozen["eligible"] and eligible(agent) and delta >= 0.1 - 1e-12:
        winner = "Агент выполнил критерий перехода в пилот."
    elif eligible(b2):
        winner = "Для проверки пользы отчёта дежурному в пилоте выбран B2."
    else:
        winner = "Пилот отложен: ни один метод не выполнил все критерии допуска."
    paid = [g.loc[g.unknown_charges == 0, "cost_usd"].mean() for g in (agent, b2)]
    cost = (
        f"Средняя учтённая цена прогона агента - ${decimal(paid[0], 5)}, B2 - ${decimal(paid[1], 5)}."
        if all(pd.notna(p) for p in paid)
        else "Для сравнения средней цены недостаточно данных."
    )
    typed = agent[(agent.ac1 == 1) & (agent.joint == 0)]
    faults = Counter(zip(typed.true_fault, typed.fault, strict=True))
    difficulty = ""
    if faults:
        (actual, prediction), count = faults.most_common(1)[0]
        difficulty = (
            f"Среди {agent.ac1.sum()} верных локализаций агент ошибся в типе сбоя {len(typed)} раз. "
            f"Чаще всего принимал {actual} за {prediction} ({count} прогонов)."
        )
    return (
        f"**{winner}** На тесте AC@1 агента составила {pct(agent.ac1.mean())}%, B2 - "
        f"{pct(b2.ac1.mean())}%. Разница {pct(delta)} п.п. при пороге 10 п.п. "
        + cost
        + "\n\n"
        + f"B1 без API локализовал сервис в {b1.ac1.sum()}/{len(b1)} случаев "
        f"({pct(b1.ac1.mean())}%). Точность пары «сервис, тип» - {pct(b1.joint.mean())}% "
        f"у B1 и {pct(b2.joint.mean())}% у B2. " + difficulty
    ).strip()


def paired_bootstrap(part, variant):
    selected = part[
        (part.method == "B2") | ((part.method == "agent") & (part.variant == variant))
    ]
    paired = selected.pivot(
        index=["true_service", "true_fault", "id", "rep"],
        columns="method",
        values="ac1",
    )
    groups = (
        (paired.agent - paired.B2)
        .groupby(["true_service", "true_fault"])
        .mean()
        .tolist()
    )
    rng = random.Random(2026)
    draws = pd.Series(
        sum(rng.choices(groups, k=len(groups))) / len(groups) for _ in range(10_000)
    )
    lower, upper = draws.quantile([0.025, 0.975])
    return (
        f"Для разницы агент минус B2 по AC@1 исследовательский 95%-й интервал составил "
        f"от {pct(lower)} до {pct(upper)} п.п. В каждом из 10 000 бутстреп-повторов "
        f"переотбирали с возвратом {len(groups)} пар «сервис, тип сбоя» целиком, "
        "со всеми случаями и повторами LLM (seed 2026). При шести группах интервал чувствителен к составу теста."
    )


def report(df, chosen, frozen, work, *, published=False):
    llm = df[df.model != ""]
    parts = [
        "# Диагностика инцидентов на RCAEval RE2-OB",
        "Сравниваем предсказания на одних и тех же окнах от пяти минут до сигнала до пяти минут после него. "
        "Разбиение по парам «сервис, тип сбоя» даёт 54 случая для разработки, 18 для выбора конфигурации и 18 для теста. "
        "B0 использует частоты на всех 54 случаях разработки. B1 ранжирует сервисы по максимальному стандартизованному сдвигу метрики. "
        "Веса LLM фиксированы. На разработке выбирали модель и сравнивали политики сбора наблюдений.",
        "AC@1 и AC@3 показывают, как часто истинный сервис занимает первое место или входит в первую тройку. "
        "«Пара» требует одновременно верного первого сервиса и типа сбоя. В знаменателе все случаи, включая неполные окна, "
        "отказы и ошибки. Для LLM приведены среднее по трём повторам и [минимум-максимум] между ними. "
        "Для B0 и B1 достаточно одного расчёта. Ссылку считаем верной, если инструмент вернул указанный ID в этом прогоне. "
        "Смысл объяснения требует отдельной проверки.",
    ]
    if published:
        parts.insert(
            1,
            "Метрики получены по архивным входам. После исправления границ span изменилась телеметрия "
            "55 из 90 случаев первой серии. Повторных вызовов модели на этих входах не было. "
            "[Проверка по исходным трассам](trace-boundaries.md)",
        )
    if "test" in set(df.stage):
        parts.insert(1, decision(df[df.stage == "test"], frozen))
    full = df[df.stage == "development_all"]
    parts.extend(
        [
            "## Детерминированные методы на всей разработке",
            "B0 оценён на тех же данных, по которым рассчитаны частоты. На следующих этапах используем эти частоты без пересчёта.",
            quality_table(full),
        ]
    )
    for stage, g in df[df.stage != "development_all"].groupby("stage", observed=True):
        title = {
            "dev": "Разработка и абляции",
            "validation": "Выбор на валидации",
            "test": "Замороженный тест",
        }[stage]
        parts.append("## " + title)
        if stage == "dev":
            parts.append(
                f"Для запросов к API заранее взяли {g.id.nunique()} случаев, по одному на тип сбоя. "
                f"Выбрана модель `{chosen['model']}`. Сравнение политик и отключение источников проведены на тех же случаях. "
                "Вариант no_traces отключает и трассы, и построенный по ним граф."
            )
        elif stage == "validation":
            parts.append(
                f"Выбран агент `{frozen['model']}`, политика `{frozen['variant']}`. "
                + (
                    "Он прошёл проверку допуска."
                    if frozen["eligible"]
                    else "Ни одна политика агента не прошла проверку допуска. Лучшая по рангу сохранена для контрольного сравнения."
                )
                + " Сначала проверяли лимиты и ссылки, затем AC@1, точность пары и стоимость."
            )
        else:
            parts.append(
                "Состав выборки и конфигурацию зафиксировали до предсказаний. Для каждого из 18 случаев выполнено три повтора с temperature 0."
            )
        parts.append(quality_table(g))
        if stage == "dev":
            parts.extend(
                [
                    "### Чувствительность к числу ссылок",
                    evidence_threshold(g, chosen["model"]),
                    "### Поиск инструкции",
                    runbook_recall(work),
                ]
            )
        if stage != "dev":
            parts.extend(
                [
                    "### Парное сравнение с B2",
                    "Для каждого случая и номера повтора сравниваем первые гипотезы. Один и тот же ответ B0 и B1 сопоставляем с каждым из трёх ответов B2.",
                    pairing(g),
                ]
            )
            if stage == "test":
                parts.append(paired_bootstrap(g, frozen["variant"]))
            finalists = g[(g.method != "agent") | (g.variant == frozen["variant"])]
            parts.extend(
                [
                    "### Верный первый сервис по группам",
                    group_analysis(finalists),
                    "### Тип сбоя и ошибки локализации",
                    "В строке указан истинный тип, в столбце - предсказанный при любом ответе со статусом ok. "
                    "Повторы одного случая зависимы. В итоговом тесте всего шесть пар «сервис, тип».",
                    confusion(finalists[finalists.method.isin(["B2", "agent"])]),
                ]
            )
            if example := latency_example(work, finalists[finalists.method == "agent"]):
                parts.append(example)
    parts.extend(
        [
            "## Расходы и время",
            "Тройки чисел - медиана / p95 / максимум на один прогон. Время включает запросы к OpenRouter и локальные инструменты "
            "при параллельном офлайн-запуске. Загрузка данных, ожидание телеметрии, работа дежурного и время восстановления в замер не входят. "
            "Статистика токенов и цены построена по прогонам с полным биллингом. В сумме USD учтены все подтверждённые списания. "
            "B0 и B1 выполняются локально без API, их время отдельно не измеряли.",
            resources(llm),
            f"Подтверждённый расход перечисленных прогонов - ${decimal(llm.cost_usd.sum(), 4)}. "
            f"Верхняя оценка с резервами для запросов без счёта - ${decimal(llm.bound_usd.sum(), 4)}.",
            f"Версия кода и корпуса `{chosen['version']}`. Предсказания, разметка, расходы и номера повторов доступны в [trials.csv](trials.csv). "
            "Для B0 и B1 все случаи разработки в CSV имеют метку development_all. Таблица для подвыборки API использует те же строки.",
        ]
    )
    if "test" in set(df.stage):
        parts.append(
            "[Воспроизведение](README.md) · [Слепая оценка объяснений](explanations.md)"
        )
    return "\n\n".join(parts).strip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--published",
        action="store_true",
        help="Verify and replay the published archive",
    )
    parser.add_argument("--work", type=Path, default=Path("runs/initial_diagnosis"))
    parser.add_argument("--out", type=Path, default=Path("docs/incident-diagnosis"))
    parser.add_argument("--stage", choices=STAGES, default="test")
    args = parser.parse_args()
    data, chosen, frozen = collect(args.work, args.stage, published=args.published)
    content = report(data, chosen, frozen, args.work, published=args.published)
    args.out.mkdir(exist_ok=True, parents=True)
    in_full_development = (data.stage == "dev") & data.method.isin(["B0", "B1"])
    unique = data[~in_full_development]
    unique.to_csv(args.out / "trials.csv", index=False, float_format="%.9g")
    (args.out / "results.md").write_text(content)
    print(f"Exported {len(unique)} rows to {args.out}")


if __name__ == "__main__":
    main()
