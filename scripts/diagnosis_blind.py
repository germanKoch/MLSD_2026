"""Generate a blind test packet for an independent reader.

Run from the repository root. Give the reader only runs/initial_diagnosis/blind_packets.json.
The reader supplies a JSON file with packet_sha256, evaluator, and scores mapping
each packet letter to grade and reason. Export it with --scores <ratings.json>.
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

RUN = Path("runs/initial_diagnosis")
GRADES = ("подтверждено", "частично", "не подтверждено", "нет отчёта")
METHODS = ("B2", "agent")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packet(prediction):
    # Use only the records the model really saw. A runbook cannot verify a diagnosis.
    seen = {
        row["id"]: row
        for step in prediction.get("tool_trace", [])
        if step["tool"] != "search_runbooks"
        for row in step["observation"].get("records", [])
    }
    return {
        "service": prediction.get("service"),
        "fault": prediction.get("fault"),
        "explanation": prediction.get("explanation", ""),
        "checks": prediction.get("checks", []),
        "observations": [
            seen.get(ref, {"id": ref, "missing": True})
            for ref in sorted(set(prediction.get("evidence", [])))
        ],
    }


def build_packets(work):
    frozen = read(work / "frozen.json")
    by_group = {}
    for row in sorted(read(work / "manifest.json"), key=lambda row: row["id"]):
        if row["split"] == "test":
            by_group.setdefault((row["service"], row["fault"]), row["id"])
    selected = set(by_group.values())
    trials = {}
    for path in sorted((work / "trials/test").glob("*.json")):
        row = read(path)
        method = row["method"]
        variant = frozen["variant"] if method == "agent" else "fixed"
        if (
            row["id"] in selected
            and row["rep"] == 1
            and row["stage"] == "test"
            and row["model"] == frozen["model"]
            and row["version"] == frozen["version"]
            and method in METHODS
            and row["variant"] == variant
        ):
            key = row["id"], method
            if key in trials:
                raise ValueError(f"Ambiguous frozen test trial for {key}")
            trials[key] = row
    if len(selected) != 6 or len(trials) != 12:
        raise ValueError(f"Waiting for 12 frozen reports, found {len(trials)}")
    keys = sorted(trials)
    random.Random(731).shuffle(keys)
    packets, key = {}, {}
    for letter, (case, method) in zip("ABCDEFGHIJKL", keys, strict=True):
        row = trials[case, method]
        report = packet(row["prediction"])
        # In free text models may occasionally name an implementation detail.
        for field in ("explanation", "checks"):
            parts = [report[field]] if field == "explanation" else report[field]
            parts = [
                re.sub(
                    r"\b(B[012]|agent|query_metrics|search_logs|get_traces|get_service_graph|search_runbooks|ob-\d{3})\b",
                    "[hidden]",
                    part,
                    flags=re.IGNORECASE,
                )
                for part in parts
            ]
            report[field] = parts[0] if field == "explanation" else parts
        packets[letter] = report
        key[letter] = {
            "case": case,
            "method": method,
            "run": row["run"],
            "joint": row["score"]["joint"],
        }
    return packets, key


def prepare(work):
    packets, key = build_packets(work)
    path = work / "blind_packets.json"
    save(path, packets)
    save(work / "blind_key.json", key)
    print(path, digest(path))


def format_observation(row):
    ref = row["id"]
    if row.get("missing"):
        return f"- `{ref}` - запись с таким ID отсутствует."
    service = row["service"]
    if "operation" in row:
        detail = f"{row['operation']}, p95 {row['before_ms']} → {row['after_ms']} мс, после сигнала {row['n_after']} span, ошибок {row['errors_after']}, статус неизвестен у {row['unknown_after']}"
    elif "metric" in row:
        unit = " с" if row["metric"].startswith("latency-") else ""
        detail = f"{row['metric']}, медиана {row['before']} → {row['after']}{unit}"
    elif "template" in row:
        detail = f"{row['template']}, сообщений {row['before']} → {row['after']}"
    else:
        detail = f"вызовов к {row['peer']}, {row['before']} → {row['after']}"
    return f"- `{ref}` - {service}, {detail}."


def export(work, scores_path, output, *, human=False):
    path = work / "blind_packets.json"
    packets, result = read(path), read(scores_path)
    rebuilt, key = build_packets(work)
    if rebuilt != packets:
        raise ValueError("Recorded blind packets differ from the saved predictions")
    packet_hash = digest(path)
    scores = result["scores"]
    if not human and "reviewed_blind_by_human" in result:
        raise ValueError("Use --human-scores to keep human ratings separate")
    if human and result.get("reviewed_blind_by_human") is not True:
        raise ValueError("The reviewer must confirm an independent blind human review")
    if result["packet_sha256"] != packet_hash or set(scores) != set(packets):
        raise ValueError("Ratings must cover every packet in this exact blind set")
    if not result["evaluator"].strip() or any(
        s["grade"] not in GRADES or not s["reason"].strip() for s in scores.values()
    ):
        raise ValueError("Expected evaluator, rating and reason for each packet")
    lines = [
        "# Ручная оценка объяснений" if human else "# Оценка объяснений ИИ на тесте",
        "",
        "Для каждой из шести тестовых групп «сервис и тип сбоя» взят случай с наименьшим обезличенным ID и первый запуск каждого метода. "
        "Оценщик получил 12 перемешанных отчётов. В каждом были диагноз, обоснование, следующие проверки и только процитированные строки телеметрии. "
        "Названия методов, вызовы инструментов и правильные ответы были скрыты до выставления оценок.",
        "",
        f"Оценки выставил {result['evaluator']}. SHA-256 набора отчётов - `{packet_hash}`.",
        "",
        "«Подтверждено» означает, что наблюдения поддерживают выбор сервиса и типа сбоя. "
        "«Частично» означает, что подтверждается симптом или сервис, но остаётся существенное неподтверждённое утверждение. "
        "«Не подтверждено» означает, что ключевой вывод противоречит наблюдениям либо для него нет свидетельств. "
        "«Нет отчёта» означает отсутствие диагностического объяснения. "
        "Совпадение с эталоном проверено отдельно после раскрытия методов.",
        "",
        "| Метод | Подтверждено | Частично | Не подтверждено | Нет отчёта |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    if not human:
        lines[2:2] = [
            "Здесь приведены оценки ИИ. Для независимой ручной проверки подготовлены "
            "[слепые отчёты и бланк](human-review/README.md). Результат человека публикуется отдельно.",
            "",
        ]
    for method in METHODS:
        counts = Counter(
            s["grade"] for i, s in scores.items() if key[i]["method"] == method
        )
        lines.append(
            f"| {method} | " + " | ".join(str(counts[g]) for g in GRADES) + " |"
        )
    supported = [i for i in scores if scores[i]["grade"] == "подтверждено"]
    if supported:
        matches = sum(key[i]["joint"] for i in supported)
        lines += [
            "",
            f"Из отчётов с оценкой «подтверждено» правильные сервис и тип сбоя указаны в {matches} из {len(supported)}. "
            "По симптомам можно обосновать гипотезу, даже если источник сбоя находится в другом сервисе.",
        ]
    lines += [
        "",
        "| Пакет | Метод | Инцидент | Пара верна | Оценка | Обоснование оценки |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for i, item in key.items():
        reason = " ".join(scores[i]["reason"].split()).replace("|", r"\|")
        reason = reason.replace("—", "-").replace("–", "-").replace(" %", "%")
        correct = "да" if item["joint"] else "нет"
        lines.append(
            f"| {i} | {item['method']} | {item['case']} | {correct} | {scores[i]['grade']} | {reason} |"
        )
    # Show a stronger and a weaker report from different incidents, ties by packet ID.
    ordered = sorted(packets, key=lambda i: (GRADES.index(scores[i]["grade"]), i))
    examples = [
        ordered[0],
        next(i for i in reversed(ordered) if key[i]["case"] != key[ordered[0]]["case"]),
    ]
    lines += [
        "",
        "## Два отчёта для инженера",
        "",
        "Для примеров выбраны отчёты с наиболее высокой и наиболее низкой доступной оценкой из разных инцидентов. Текст модели сохранён на языке ответа.",
    ]
    for i in examples:
        p = packets[i]
        lines += [
            "",
            f"### Пакет {i} ({key[i]['method']})",
            "",
            f"Гипотеза - `{p['service']}`, `{p['fault']}`."
            if p["service"]
            else "Диагноз отсутствует.",
            "",
            p["explanation"] or "Объяснение отсутствует.",
            "",
        ]
        lines.extend(format_observation(row) for row in p["observations"])
        if p["checks"]:
            lines += [
                "",
                "Следующие проверки",
                "",
                *[f"- {check}" for check in p["checks"]],
            ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--scores", type=Path, help="Export the original AI evaluation")
    group.add_argument(
        "--human-scores", type=Path, help="Export independent human ratings"
    )
    parser.add_argument("--work", type=Path, default=RUN)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.human_scores or args.scores:
        docs = Path("docs/incident-diagnosis")
        filename = "human-explanations.md" if args.human_scores else "explanations.md"
        out = args.out or docs / filename
        if args.human_scores and out.resolve() == (docs / "explanations.md").resolve():
            parser.error("Choose a separate output for human ratings")
        export(
            args.work,
            args.human_scores or args.scores,
            out,
            human=bool(args.human_scores),
        )
    else:
        prepare(args.work)
