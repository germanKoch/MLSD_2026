"""Rebuild the local Ollama comparison from recorded responses without an LLM."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from experiments.diagnosis.formatting import normalize
from mlsd_2026.diagnosis_agent import _report
from mlsd_2026.diagnosis_experiment import score
from mlsd_2026.source_versions import verify_published


def read(path):
    return json.loads(path.read_bytes())


def report(work, out, *, published=False):
    if published:
        verify_published(work, "final")
    local = work / "local"
    spec = read(local / "protocol.json")["manifest"]
    decision = read(local / "decision.json")
    model = spec["model_metadata"]
    env = spec["environment"]
    sections = [
        "# Проверка локальной модели",
        f"{model['name']} ({model['details']['quantization_level']}) работала через Ollama {env['ollama']} на {env['cpu']} с {env['ram_bytes'] // 2**30} GiB памяти. У обеих конфигураций температура 0 и одинаковый формат ответа. B2 читает заранее выбранную телеметрию. Агент получает начальную сводку и может запросить ещё одно измерение.",
        "Каждая конфигурация разбирала один инцидент за раз. Время включает загрузку модели при первом запросе. Списания за API равны нулю. Стоимость электричества и оборудования в расчёт не входит.",
        "| Выборка | Метод | Сервис | Сервис и тип | Сервис в топ-3 | Запросы к LLM | p95, с |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    context = []
    for split in ("dev", "validation") if decision["opened_validation"] else ("dev",):
        ids = spec[f"{split}_ids"]
        truth = {x["id"]: x for x in read(work / "labels" / (split + ".json"))}
        for arm in spec["arms"]:
            rows, wall, calls = [], [], 0
            for incident in ids:
                folder = local / split / incident / arm
                trial = read(folder / "prediction.json")
                raw = (work / split / (incident + ".json")).read_bytes()
                if hashlib.sha256(raw).hexdigest() != trial["input_sha256"]:
                    raise ValueError("Local model input digest differs")
                pred = trial["prediction"]
                seen = {i for step in pred["tool_trace"] for i in step["ids"]}
                if sorted(set(pred["evidence"]) - seen) != pred["invalid_evidence"]:
                    raise ValueError("Evidence references differ")
                attempts = sorted(folder.glob("call-*.json"))
                if len(attempts) != trial["usage"]["requests"]:
                    raise ValueError("Missing local call log")
                for path in attempts:
                    call = read(path)
                    if (
                        call["request"]["model"] != model["name"]
                        or call["request"]["options"] != spec["options"]
                    ):
                        raise ValueError("Local model or generation options changed")
                    if not ("response" in call or "error" in call):
                        raise ValueError("Incomplete local response")
                if pred["status"] in ("ok", "abstain"):
                    raw_text = read(attempts[-1])["response"]["message"]["content"]
                    body = normalize(json.loads(raw_text))
                    reply = _report(
                        json.dumps(body.get("decision", body)),
                        json.loads(raw)["services"],
                        seen,
                    )
                    if any(reply[k] != pred[k] for k in reply):
                        raise ValueError(
                            "Saved diagnosis differs from raw local response"
                        )
                calls += len(attempts)
                wall.append(trial["usage"]["elapsed_s"])
                rows.append(score(truth[incident], trial["prediction"]))
            n = len(ids)
            s = {k: sum(r[k] for r in rows) for k in ("ac1", "ac3", "joint")}
            p95 = sorted(wall)[math.ceil(0.95 * n) - 1]
            recorded = read(local / (split + "-summary.json"))[arm]
            if (
                any(not math.isclose(s[k] / n, recorded[k]) for k in s)
                or p95 != recorded["p95_s"]
            ):
                raise ValueError("Recalculated local metrics differ")
            sections.append(
                f"| {split} | {arm} | {s['ac1']}/{n} | {s['joint']}/{n} | {s['ac3']}/{n} | {calls} | {p95:.1f} |"
            )
        b1_hits = sum(
            read(work / split / (i + ".json"))["ranking"][0] == truth[i]["service"]
            for i in ids
        )
        where = "на разработке" if split == "dev" else "на валидации"
        context.append(f"{b1_hits}/{len(ids)} {where}")
    sections.append("")
    sections.append(
        "Статистический B1 верно определил сервис в " + " и ".join(context) + "."
    )
    sections.append("")
    if decision["dev_gate_passed"]:
        verdict = (
            "прошёл" if decision["matched_quality_within_one_case"] else "не прошёл"
        )
        strong = decision["strong_reference"]
        ac_pct, joint_pct = (
            f"{strong[k]:.1%}".replace(".", ",") for k in ("ac1", "joint")
        )
        sections.append(
            f"На 18 случаях валидации агент {verdict} допуск относительно Terra. Сильный агент определил сервис в {ac_pct} прогонов, сервис вместе с типом - в {joint_pct}. Допустимое отставание по каждому показателю составляет один случай из 18. Локальную модель проверяли один раз на каждом инциденте, сильный агент - три раза."
        )
        val = read(local / "validation-summary.json")
        baseline_gate = val["seeded"]["ac1"] >= max(
            val["B2"]["ac1"], val["seeded"]["b1_ac1"]
        )
        sections.append("")
        if decision["matched_quality_within_one_case"] and baseline_gate:
            sections.append(
                "По точности сервиса агент также достиг обоих контрольных результатов, B1 и B2. Локальный вариант прошёл критерии валидации."
            )
        else:
            sections.append(
                "Для следующей проверки требовались как минимум 16 верных сервисов и 10 верных пар на 18 случаях, а также AC@1 на уровне обоих контрольных методов. Локальный вариант не прошёл этот отбор."
            )
    else:
        sections.append(
            "До начала пилота для перехода к валидации зафиксировали пороги AC@1 от 85%, точности пары от 40% и p95 до 120 секунд. Агент не прошёл отбор. Проверка локальной модели завершилась на выборке разработки."
        )
    sections.append(
        f"Манифест Ollama имеет SHA-256 `{model['digest']}`. Исходные запросы и ответы лежат в `local/<выборка>/<инцидент>/<метод>/call-*.json` архива. Протокол хранится в `local/protocol.json`, хеш весов - в `local/pull-proof.json`."
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    text = (
        "\n\n".join(sections[:3])
        + "\n\n"
        + "\n".join(sections[3:-1])
        + "\n\n"
        + sections[-1]
        + "\n"
    )
    out.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--published",
        action="store_true",
        help="Verify and replay the published archive",
    )
    parser.add_argument("--work", type=Path, default=Path("runs/diagnosis"))
    parser.add_argument(
        "--out", type=Path, default=Path("docs/incident-diagnosis/agent_v2/local.md")
    )
    args = parser.parse_args()
    report(args.work, args.out, published=args.published)
