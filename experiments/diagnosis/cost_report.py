"""Compare costs on completed diagnosis panels; no network or model calls."""

import argparse
import json
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

import pandas as pd

from experiments.diagnosis.report import (
    baseline_rows,
    collect,
    fmt,
    form_row,
    pct,
    read,
    table,
)


def transfer_rows(work, ledger, frozen):
    labels = {r["id"]: r for r in read(work / "transfer/labels.json")}
    plan = read(work / "panels/transfer-plan.json")
    members = read(work / "panels/transfer.json")
    configs = {"agent": frozen["agent"], **frozen["controls"]}
    if set(members) != set(plan["arms"]) or set(plan["ids"]) != set(labels):
        raise ValueError("Incomplete transfer panel")
    expected = {(i, r) for i in labels for r in range(1, plan["repeats"] + 1)}
    result = baseline_rows("cases", labels.values(), work / "transfer")
    for name, keys in members.items():
        pairs = []
        for key in keys:
            trial = read(work / "trials/transfer" / (key + ".json"))
            if trial["config"] != configs[name]:
                raise ValueError("Transfer configuration differs from freeze")
            i = trial["id"]
            item = form_row(
                trial, labels[i], work / "transfer/cases" / (i + ".json"), ledger
            )
            result.append(dict(item, arm=name, panel="transfer"))
            pairs.append((i, trial["rep"]))
        if len(pairs) != len(expected) or set(pairs) != expected:
            raise ValueError("Incomplete transfer arm")
    return pd.DataFrame(result).assign(split="transfer")


def charges(work, frame):
    """Reprice observed token counts using each trial's captured uncached tariff."""
    out = {}
    uri = (work / "api.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for t in frame.drop_duplicates("run").itertuples():
            if t.panel == "control":
                out[t.run] = (0.0, 0, 0, True, "локально", False)
                continue
            trial = read(work / "trials" / t.split / (t.run + ".json"))
            tariff = trial["prices"]
            choice = trial.get("effective_model", trial["config"]["model"])
            if isinstance(choice, dict):
                choice = choice["model"]
            usd = Decimal(0)
            cached = written = 0
            complete = True
            for model, actual, reserved, raw in db.execute(
                "SELECT model,actual,reserved,response FROM calls WHERE run=? ORDER BY step",
                (t.run,),
            ):
                if model != choice:
                    raise ValueError(
                        "Model selected by router differs from billed model"
                    )
                if actual is None:
                    # A zero-price route can lose its invoice with no financial exposure.
                    if reserved or any(
                        Decimal(tariff[k]) for k in ("prompt", "completion")
                    ):
                        complete = False
                    continue
                usage = json.loads(raw)["usage"]
                if abs(float(usage["cost"]) - actual / 1e9) > 1.01e-9:
                    raise ValueError("Invoice differs from the journal")
                prompt = int(usage["prompt_tokens"])
                if any(
                    prompt >= tier["min_prompt_tokens"]
                    for tier in tariff.get("overrides", [])
                ):
                    raise ValueError("Unexpected context-dependent price tier")
                usd += prompt * Decimal(tariff["prompt"])
                usd += int(usage["completion_tokens"]) * Decimal(tariff["completion"])
                details = usage.get("prompt_tokens_details") or {}
                cached += int(details.get("cached_tokens") or 0)
                written += int(details.get("cache_write_tokens") or 0)
            out[t.run] = (
                float(usd),
                cached,
                written,
                complete,
                choice,
                "effective_model" in trial,
            )
    frame = frame.copy()
    frame[
        [
            "list_usd",
            "cached_tokens",
            "cache_write_tokens",
            "complete",
            "chosen_model",
            "mixture",
        ]
    ] = [out[k] for k in frame.run]
    return frame


def pareto(rows):
    def dominates(a, b):
        return (
            a["ac1"] >= b["ac1"]
            and a["joint"] >= b["joint"]
            and a["price"] <= b["price"]
            and (
                a["ac1"] > b["ac1"]
                or a["joint"] > b["joint"]
                or a["price"] < b["price"]
            )
        )

    valid = [r for r in rows if pd.notna(r["joint"]) and pd.notna(r["price"])]
    return [r["arm"] for r in valid if not any(dominates(x, r) for x in valid)]


def summarize(name, g):
    billed = float(g.cost_usd.sum())
    complete = g.complete.all()
    success = g.ac1.sum()
    joint = g.joint.sum(min_count=1)
    return {
        "arm": name,
        "model": " + ".join(
            sorted(m.removeprefix("openai/") for m in g.chosen_model.unique())
        ),
        "n": len(g),
        "ac1": g.ac1.mean(),
        "joint": g.joint.mean(),
        "price": billed / len(g) if complete else None,
        "billed": billed,
        "list": g.list_usd.mean() if complete else None,
        "p50": g.cost_usd.median() if complete else None,
        "p95": g.cost_usd.quantile(0.95) if complete else None,
        "per_service": billed / success if success and complete else None,
        "per_pair": billed / joint if joint and complete else None,
        "api": g.api_calls.mean(),
        "shares": [(g.api_calls == i).mean() for i in range(4)]
        + [(g.api_calls > 3).mean()],
        "tokens": [
            int(g[c].fillna(0).sum())
            for c in [
                "input_tokens",
                "cached_tokens",
                "cache_write_tokens",
                "output_tokens",
                "reasoning_tokens",
            ]
        ],
        "unknown": int(g.unknown.sum()),
    }


def ratio(x, y):
    if pd.isna(x) or pd.isna(y) or not y:
        return "-"
    return fmt(x / y, 4)


def matched(a, b):
    def by_case(g):
        # A deterministic decision appears once; LLM repeats stay within one case.
        return g.groupby("id")[["ac1", "joint", "cost_usd"]].mean()

    aa, bb = by_case(a).align(by_case(b), join="inner", axis=0)
    if not len(aa):
        return None
    sa, sb = aa.mean(), bb.mean()
    price_ok = a.complete.all() and b.complete.all()
    return [
        len(aa),
        fmt(100 * (sa.ac1 - sb.ac1)),
        fmt(100 * (sa.joint - sb.joint)),
        ratio(sa.cost_usd, sb.cost_usd) if price_ok else "-",
        fmt(1000 * (sa.cost_usd - sb.cost_usd), 3) if price_ok else "-",
    ]


def controls(frame, g):
    part = frame[frame.split == g.split.iloc[0]]
    ids = set(g.id)
    b1 = part[(part.panel == "control") & (part.arm == "B1") & part.id.isin(ids)]
    return b1


def structure(cfg, exclude):
    return json.dumps(
        {k: v for k, v in cfg.items() if k not in exclude}, sort_keys=True
    )


def cost_table(headers, rows):
    test = [r for r in rows if r[0] in ("holdout", "transfer")]
    earlier = [r for r in rows if r[0] not in ("holdout", "transfer")]
    if not test or not earlier:
        return table(headers, rows)
    return (
        table(headers, test)
        + "\n\n<details><summary>Разработка и валидация</summary>\n\n"
        + table(headers, earlier)
        + "\n\n</details>"
    )


def headline(selected, frozen, frame):
    hold = selected[selected.panel == "holdout"]
    if hold.empty:
        return ""
    a = summarize("agent", hold[hold.arm == "agent"])
    sentence = (
        f"На {hold.id.nunique()} новых инцидентах замороженный {a['model']} "
        f"({frozen['winner']}) дал {pct(a['ac1'])}% AC@1 и {pct(a['joint'])}% по паре "
        f"«сервис, тип». Средняя цена по API - ${fmt(a['price'], 6)} за разбор, "
        f"при тех же условиях - ${fmt(1000 * a['price'] if a['price'] is not None else None, 3)} за 1000."
    )
    for name in ["B1", "B2", "cheap_only", "strong"]:
        part = controls(frame, hold) if name == "B1" else hold[hold.arm == name]
        if not part.empty:
            b = summarize(name, part)
            label = {
                "B1": "B1 без API",
                "B2": "B2 на том же маршруте",
                "cheap_only": "агента только на " + b["model"],
                "strong": b["model"],
            }[name]
            sentence += (
                f" У {label} показатели составили {pct(b['ac1'])}%, "
                f"{pct(b['joint'])}% и ${fmt(1000 * b['price'] if b['price'] is not None else None, 3)} за 1000."
            )
    return sentence


def two_applications(frame):
    rows = []
    for arm in [
        "B1",
        "B3",
        "agent",
        "B2",
        "cheap_only",
        "cheap_only_B2",
        "strong",
        "strong_B2",
    ]:
        sample = frame[(frame.arm == arm) & frame.split.isin(["holdout", "transfer"])]
        if arm in ("B1", "B3"):
            sample = sample[sample.panel == "control"]
        else:
            sample = sample[sample.panel.isin(["holdout", "transfer"])]
        if sample.split.nunique() != 2:
            continue
        cols = ["ac1", "joint", "cost_usd", "list_usd"]
        by_case = sample.groupby(["split", "id"])[cols].mean()
        avg = by_case.groupby("split").mean().mean()
        costs = [
            fmt(1000 * avg[k], 3) if sample.complete.all() else "-" for k in cols[-2:]
        ]
        rows.append(
            [arm, len(by_case), len(sample), pct(avg.ac1), pct(avg.joint), *costs]
        )
    return table(
        [
            "Метод",
            "Инцидентов",
            "Разборов",
            "AC@1, %",
            "Пара, %",
            "Счёт, $/1000",
            "Без кеша, $/1000",
        ],
        rows,
    )


def comparisons(selected, frame, frozen):
    lines = []

    def compare(panel, a_name, a, b_name, b, reason):
        pair = matched(a, b)
        if pair:
            lines.append([panel, reason, a_name, b_name, *pair])

    for panel, g in selected.groupby("panel", sort=False):
        groups = {n: x for n, x in g.groupby("arm")}
        candidates = [
            n
            for n in groups
            if not n.startswith(("B2", "terra_"))
            and not n.endswith("_B2")
            and n not in {"strong", "fixed_overview", "legacy_B2", "paid_backup"}
        ]
        ranked = sorted(
            candidates or groups,
            key=lambda n: (
                -groups[n].ac1.mean(),
                -groups[n].joint.mean(),
                groups[n].cost_usd.mean(),
                n,
            ),
        )
        target = "agent" if "agent" in groups else ranked[0]
        if panel.endswith("validation") and frozen and frozen["winner"] in groups:
            target = frozen["winner"]
        a = groups[target]
        compare(panel, target, a, "B1", controls(frame, a), "контроль")
        for control in [
            "B2",
            "B2@" + target,
            "cheap_only",
            "cheap_only_B2",
            "legacy_B2",
        ]:
            if control in groups and control != target:
                compare(panel, target, a, control, groups[control], "контроль")
        if panel == "replay_validation" and frozen["agent"].get("method") == "mix":
            plain = frozen["agent"]["cheap"]
            for (p, n), arm in frame[frame.split == "validation"].groupby(
                ["panel", "arm"]
            ):
                if (
                    p != "control"
                    and json.loads(arm.config.iloc[0]) == plain
                    and set(a.id) == set(arm.id)
                ):
                    compare(panel, target, a, p + "/" + n, arm, "маршрутизация")
                    break
        # Exact prompt/architecture comparisons. Only the named factor changes.
        for factor, exclude in [("модель", {"model"}), ("схема", set())]:
            buckets = {}
            for name, part in groups.items():
                cfg = json.loads(part.config.iloc[0])
                key = (
                    structure(cfg, exclude)
                    if factor == "модель"
                    else tuple(
                        sorted(zip(part.id, part.rep, part.chosen_model, strict=True))
                    )
                    + (cfg.get("effort"), cfg.get("rule"))
                )
                buckets.setdefault(key, []).append(name)
            for names in buckets.values():
                if len(names) < 2:
                    continue
                ordered = sorted(names, key=lambda n: (groups[n].cost_usd.mean(), n))
                first, last = ordered[0], ordered[-1]
                if groups[first].config.iloc[0] == groups[last].config.iloc[0]:
                    continue
                compare(panel, first, groups[first], last, groups[last], factor)
        if not a.chosen_model.str.endswith("terra").all():
            pool = frame[frame.split == a.split.iloc[0]]
            possible = []
            for (p, n), arm in pool.groupby(["panel", "arm"]):
                if (
                    not arm.mixture.any()
                    and arm.chosen_model.str.endswith("terra").all()
                    and set(a.id) <= set(arm.id)
                ):
                    # Prefer exactly the same pipeline, then fixed B2 and identical case panel.
                    a_cfg = json.loads(a.config.iloc[0])
                    b_cfg = json.loads(arm.config.iloc[0])
                    same = structure(a_cfg, {"model"}) == structure(b_cfg, {"model"})
                    possible.append(
                        (
                            (
                                not same,
                                n not in ("strong", "terra_anchor", "grounded_fusion"),
                                p != panel,
                                b_cfg["method"] != "fixed",
                                len(set(arm.id) - set(a.id)),
                                p,
                                n,
                            ),
                            arm,
                        )
                    )
            if possible:
                order, b = min(possible, key=lambda x: x[0])
                compare(
                    panel,
                    target,
                    a,
                    order[-2] + "/" + order[-1],
                    b,
                    "Terra, схема совпала" if not order[0] else "Terra, другая схема",
                )
    return cost_table(
        [
            "Панель",
            "Фактор",
            "A",
            "B",
            "Общих ID",
            "ΔAC@1, п.п.",
            "Δ пары, п.п.",
            "Цена A/B",
            "Δ $/1000",
        ],
        lines,
    )


def build(work, stage, *, published=False):
    frame, ledger, prior, frozen = collect(work, stage, published=published)
    if stage == "validation" and (work / "frozen.json").exists():
        frozen = read(work / "frozen.json")
    if stage == "holdout" and (work / "panels/transfer.json").is_file():
        frame = pd.concat(
            [frame, transfer_rows(work, ledger, frozen)], ignore_index=True
        )
    mask = frame.panel.str.startswith(("cheap", "bridge_")) | frame.panel.isin(
        ["holdout", "transfer"]
    )
    selected = frame[mask]
    if selected.empty:
        raise ValueError("No completed cheap or final panels")
    frame = charges(work, frame)
    selected = frame[mask]
    saved = work / "routing_scores.csv"
    if frozen and saved.is_file():
        winner = frozen["winner"]
        options = pd.read_csv(saved).set_index("policy")
        if winner not in options.index:
            raise ValueError("Frozen policy missing from validation selection")
        sources = (
            frame[frame.split == "validation"]
            .drop_duplicates("run")
            .set_index("run", drop=False)
        )
        replay = []
        for arm, column in [("agent", "paid_trial_ids"), ("B2", "paired_B2_ids")]:
            part = sources.loc[options.at[winner, column].split()].copy()
            part["panel"] = "replay_validation"
            part["arm"] = arm
            part["config"] = json.dumps(
                frozen["agent"] if arm == "agent" else frozen["controls"]["B2"]
            )
            part["mixture"] = "rule" in frozen["agent"]
            replay.append(part.sort_values(["id", "rep"]))
        if list(zip(replay[0].id, replay[0].rep, replay[0].chosen_model)) != list(
            zip(replay[1].id, replay[1].rep, replay[1].chosen_model)
        ):
            raise ValueError(
                "Different incidents or model routing in validation replay"
            )
        selected = pd.concat([selected, *replay], ignore_index=True)
    quality, usage, fronts, routes, choices = [], [], [], [], []
    for panel, g in selected.groupby("panel", sort=False):
        groups = [summarize(n, part) for n, part in g.groupby("arm")]
        for arm, group in g.groupby("arm"):
            if not group.mixture.any() and group.chosen_model.nunique() < 2:
                continue
            for model, part in group.groupby("chosen_model"):
                bill = summarize(arm, part)
                choices.append(
                    [
                        panel,
                        arm,
                        model,
                        len(part),
                        pct(len(part) / len(group)),
                        int((part.api_calls > 0).sum()),
                        pct(bill["ac1"]),
                        pct(bill["joint"]),
                        fmt(bill["billed"], 5),
                        fmt(bill["price"], 6),
                        fmt(1000 * part.cost_usd.sum() / len(group), 3)
                        if part.complete.all()
                        else "-",
                    ]
                )

        for (arm, route), part in g[g.route.fillna("").ne("")].groupby(
            ["arm", "route"]
        ):
            bill = summarize(arm, part)
            routes.append(
                [
                    panel,
                    arm,
                    route,
                    len(part),
                    pct(len(part) / sum(g.arm == arm)),
                    pct(bill["ac1"]),
                    pct(bill["joint"]),
                    fmt(bill["price"], 6),
                    fmt(bill["api"], 2),
                ]
            )
        groups.append(summarize("B1", controls(frame, g)))
        for s in groups:
            cost = s["price"]
            quality.append(
                [
                    panel,
                    s["arm"],
                    s["model"],
                    s["n"],
                    pct(s["ac1"]),
                    pct(s["joint"]),
                    fmt(s["billed"], 5),
                    fmt(cost, 6),
                    fmt(s["p50"], 6),
                    fmt(s["p95"], 6),
                    fmt(s["list"], 6),
                    fmt(1000 * cost if cost is not None else None, 3),
                    fmt(s["per_service"], 6),
                    fmt(s["per_pair"], 6),
                ]
            )
            usage.append(
                [
                    panel,
                    s["arm"],
                    fmt(s["api"], 2),
                    *[pct(v) for v in s["shares"]],
                    *s["tokens"],
                    s["unknown"],
                ]
            )
        fronts.append("- " + panel + " - " + ", ".join(pareto(groups)))
    actual = sum(r["actual"] or 0 for r in ledger.values()) / 1e9
    reserved = sum(r["reserved"] for r in ledger.values() if r["actual"] is None) / 1e9
    accounts = (
        f"Ограничитель бюджета учитывает ${fmt(prior, 8)} за прошлую серию. В ответах OpenRouter за новую серию "
        f"подтверждено ${fmt(actual, 9)}. Отношение к расходам предыдущей серии - {ratio(actual, prior)}. Число запросов в новой серии - {len(ledger)}. "
        f"Итого по журналу ${fmt(prior + actual, 9)}, дополнительный резерв ${fmt(reserved, 8)}, "
        f"лимит двух серий - $10. В пределах каждой панели методы сравниваются на одних и тех же инцидентах."
    )
    receipt = work / "provenance/final_billing.json"
    if stage == "holdout" and receipt.is_file():
        final = read(receipt)
        bound = prior + actual + reserved
        if abs(bound - final["ledger"]["total_bound"]) > 1e-9:
            raise ValueError("Final billing snapshot differs from journal")
        account = final["account_usage_usd"]
        accounts += (
            f" После завершения запросов OpenRouter показал по ключу ${fmt(account, 9)}. "
            f"Журнал сохраняет консервативную начальную сумму, поэтому его оценка выше на ${fmt(bound - account, 9)}."
        )
    return (
        "\n\n".join(
            [
                "# Стоимость диагностики",
                *([headline(selected, frozen, frame)] if stage == "holdout" else []),
                accounts,
                *(
                    [
                        "## Два приложения",
                        "Train Ticket и Sock Shop получают по 50% веса. Сначала усредняем повторы одного инцидента, затем инциденты одного приложения. Для B1 и B3 достаточно одного локального вычисления на случай. B3 выдаёт рейтинг сервисов, поэтому у него нет оценки пары. Отдельные показатели каждого приложения приведены в [результатах переноса](transfer.md).",
                        two_applications(frame),
                    ]
                    if (frame.panel == "transfer").any()
                    else []
                ),
                "## Стоимость одного разбора",
                "Все суммы в USD. Для каждого метода считаем среднюю цену по всем попыткам, включая ошибки и локальные решения без API. "
                "В графе «Счёт» стоят суммы из ответов OpenRouter. Цена без кеша рассчитана по входным и выходным токенам и тарифу, записанному в каждом прогоне. "
                "Чтение из кеша снижает фактическую цену, а отдельная плата за запись может её повысить. Reasoning-токены уже входят в выходные.",
                cost_table(
                    [
                        "Панель",
                        "Метод",
                        "Модель",
                        "N",
                        "AC@1, %",
                        "Пара, %",
                        "Счёт, $",
                        "Средняя, $",
                        "p50, $",
                        "p95, $",
                        "Без кеша, $/разбор",
                        "$/1000",
                        "$/верный сервис",
                        "$/верную пару",
                    ],
                    quality,
                ),
                "Цена верного ответа равна сумме расходов, делённой на число верных ответов. Прочерк означает нулевой знаменатель или неполный платный счёт. Для бесплатного маршрута с нулевым резервом отсутствие ответа не меняет стоимость. "
                "Прогноз на 1000 разборов предполагает такое же распределение запросов и кеширования. Повторы и результаты, общие нескольким панелям, сравниваются в каждой панели. Складывать их счета между панелями нельзя.",
                "## Парные сравнения",
                "Δ считается как A минус B. Цена A/B меньше единицы означает экономию. Для B1 с нулевой ценой API показываем абсолютную разницу. "
                "Сначала усредняем повторы каждого ID, затем сравниваем на общих инцидентах. Для анализа схемы берём самую дешёвую и самую дорогую реализацию с одинаковыми моделью и effort, для анализа модели - с одинаковой конфигурацией остальных параметров. "
                "На разработке для сравнений с B1 и Terra показан дешёвый кандидат с наибольшими AC@1 и затем точностью пары, при равенстве выбран вариант с меньшей ценой. Для итоговой выборки используем заранее замороженный вариант. Различия схем у Terra помечены отдельно.",
                comparisons(selected, frame, frozen),
                *(
                    [
                        "## Выбор модели до первого запроса",
                        "Доля считаётся по всем разборам. Число разборов с API исключает локальные ответы. Последний столбец показывает вклад маршрута в цену 1000 разборов всей смеси при наблюдаемой частоте выбора.",
                        cost_table(
                            [
                                "Панель",
                                "Метод",
                                "Выбрана модель",
                                "N",
                                "Доля, %",
                                "С API",
                                "AC@1, %",
                                "Пара, %",
                                "Счёт, $",
                                "$/разбор маршрута",
                                "Вклад, $/1000 смеси",
                            ],
                            choices,
                        ),
                    ]
                    if choices
                    else []
                ),
                "## Граница Парето",
                "В каждой панели перечислены методы, у которых нет конкурента с такой же или меньшей ценой и как минимум теми же AC@1 и точностью пары при строгом выигрыше хотя бы по одному показателю.",
                "\n".join(fronts),
                *(
                    [
                        "## Маршруты каскада",
                        "Одна строка соответствует решениям, фактически отправленным по указанному маршруту. Доля взята внутри данной конфигурации. Состав случаев у маршрутов различается.",
                        cost_table(
                            [
                                "Панель",
                                "Метод",
                                "Маршрут",
                                "N",
                                "Доля, %",
                                "AC@1, %",
                                "Пара, %",
                                "Средняя, $",
                                "Вызовов/разбор",
                            ],
                            routes,
                        ),
                    ]
                    if routes
                    else []
                ),
                "## Вызовы и токены",
                "Доли показывают фактическое число запросов API на один разбор. Суммы токенов включают все завершённые ответы провайдера. Прочие попытки учтены в столбце «Без счёта».",
                cost_table(
                    [
                        "Панель",
                        "Метод",
                        "Вызовов/разбор",
                        "0, %",
                        "1, %",
                        "2, %",
                        "3, %",
                        "4 и более, %",
                        "Вход",
                        "Из кеша",
                        "В кеш",
                        "Выход",
                        "Reasoning",
                        "Без счёта",
                    ],
                    usage,
                ),
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--published",
        action="store_true",
        help="Verify and replay the published archive",
    )
    parser.add_argument(
        "--stage", choices=["dev", "validation", "holdout"], default="holdout"
    )
    parser.add_argument("--work", type=Path, default=Path("runs/diagnosis"))
    parser.add_argument(
        "--out", type=Path, default=Path("docs/incident-diagnosis/agent_v2/costs.md")
    )
    args = parser.parse_args()
    body = build(args.work, args.stage, published=args.published)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(body)
    print(args.out)
