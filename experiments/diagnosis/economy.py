"""Cost-aware diagnosis with a compact evidence panel and at most one follow-up."""

import json
import time

from mlsd_2026.diagnosis_agent import _empty, _report

from .agent import SYSTEM, consensus, encode, table
from .grounded import wrap_chat

RESOURCE = {"cpu": "cpu", "mem": "mem", "diskio": "disk", "socket": "socket"}


def compact(x):
    return float(f"{x:.4g}") if isinstance(x, float) else x


def snapshot(case):
    fusion = consensus(case)
    b1 = case["ranking"]
    ranks = [r["service"] for r in fusion]
    candidates = list(dict.fromkeys(b1[:1] + ranks[:2] + b1[1:3]))[:3]
    metrics = {r["id"]: r for r in case["metrics"]}
    profiles = {r["metric_id"]: r for r in case.get("temporal", [])}
    rows = []
    for s in candidates:
        series = [r for r in metrics.values() if r["service"] == s]
        channels = next((r["channels"] for r in fusion if r["service"] == s), [])
        best = [r["id"] for r in series[:1]] + [r["id"] for r in channels[:2]]
        for ref in dict.fromkeys(best):
            record, profile = metrics[ref], profiles.get(ref, {})
            row = {
                k: compact(record[k])
                for k in (
                    "id",
                    "service",
                    "metric",
                    "before",
                    "after",
                    "n_before",
                    "n_after",
                )
            }
            counts = profile.get("counts", [])
            mid = len(counts) // 2
            row.update(
                onset_s=profile.get("onset_s"),
                persistence=compact(profile.get("persistence")),
                pre_bins=sum(n > 0 for n in counts[:mid]),
                post_bins=sum(n > 0 for n in counts[mid:]),
            )
            rows.append(row)
    view = table(rows)
    view.update(
        rank_by_shift=b1[:3],
        rank_by_peer_change=ranks[:3],
        bins_per_period=10,
        source_records={
            s: len(case.get(s, [])) for s in ("metrics", "logs", "traces", "graph")
        },
    )
    return view, rows, fusion


def local_diagnosis(rows, fusion, b1):
    if not fusion or not b1 or fusion[0]["service"] != b1[0] or not rows:
        return None
    # Both localizers must select the same service. Among the displayed changes,
    # exactly one resource must have an early, sustained increase with good coverage.
    supported = [
        r
        for r in rows
        if r["service"] == b1[0]
        and r["metric"] in RESOURCE
        and r["before"] is not None
        and r["after"] is not None
        and r["after"] > r["before"]
        and min(r["pre_bins"], r["post_bins"]) >= 8
        and r["onset_s"] is not None
        and 0 <= r["onset_s"] <= 60
        and r["persistence"] is not None
        and r["persistence"] >= 0.8
    ]
    if len(supported) != 1:
        return None
    primary = supported[0]
    fault = RESOURCE[primary["metric"]]
    alternatives = list(dict.fromkeys([r["service"] for r in fusion[1:3]] + b1[1:3]))
    return {
        "service": b1[0],
        "fault": fault,
        "alternatives": [s for s in alternatives if s != b1[0]][:2],
        "evidence": [primary["id"]],
        "explanation": (
            f"{primary['metric']} rose from {primary['before']} to {primary['after']} "
            f"at {b1[0]}; the change persisted across post-signal bins. "
            "Its contribution to the incident still needs confirmation."
        ),
        "checks": [
            f"Inspect capacity, saturation and errors for {primary['metric']} at {b1[0]}."
        ],
    }


def run(case, config, chat):
    started = time.monotonic()
    seed, rows, fusion = snapshot(case)
    services = list(case["services"])
    sources = ["metrics", "temporal", "logs", "traces", "graph"]
    if any(r["id"].startswith("X") for r in case["traces"]):
        sources.append("exclusive")
    trace, seen, decisions = [], set(), []
    messages = [{"role": "system", "content": SYSTEM}]

    def present(source, arguments, observation, ids):
        seen.update(ids)
        trace.append(
            {
                "tool": source,
                "arguments": arguments,
                "ids": ids,
                "observation": observation,
            }
        )
        messages.append(
            {"role": "user", "content": encode({"source": source, "data": observation})}
        )

    present("overview", {}, seed, [r["id"] for r in rows])
    n = 0
    route = "llm_one_shot" if config.get("one_shot") else "llm_first"
    raw = None

    def ask(allow_read):
        nonlocal n
        if time.monotonic() - started >= 120:
            raise TimeoutError("Incident deadline")
        n += 1

        def send(msgs, tools=None, response_format=None):
            if allow_read:
                report = response_format["json_schema"]["schema"]
                query = {
                    "type": "object",
                    "properties": {
                        "read": {"type": "string", "enum": sources},
                        "service": {"type": "string", "enum": services},
                    },
                    "required": ["read", "service"],
                    "additionalProperties": False,
                }
                fmt = {
                    "type": "object",
                    "properties": {"decision": {"anyOf": [report, query]}},
                    "required": ["decision"],
                    "additionalProperties": False,
                }
                response_format = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "diagnosis_or_read",
                        "strict": True,
                        "schema": fmt,
                    },
                }
            return chat(msgs, tools=tools, response_format=response_format)

        reply = wrap_chat(case, send)(messages)
        content = reply.get("content")
        body = json.loads(content)
        return (body["decision"] if allow_read else body), content

    try:
        local = (
            local_diagnosis(rows, fusion, case["ranking"])
            if config.get("early_exit")
            else None
        )
        if local:
            route = "local_agreement"
            decisions.append(
                {
                    "local_evidence": local["evidence"],
                    "rule": "agreement_supported_by_resource_change",
                }
            )
            result = _report(encode(local), services, seen)
        else:
            allow_read = not config.get("one_shot")
            messages.append(
                {
                    "role": "user",
                    "content": encode(
                        {
                            "services": services,
                            "task": (
                                "Return the diagnosis or select one further reading."
                                if allow_read
                                else "Return the diagnosis."
                            ),
                        }
                    ),
                }
            )
            decision, raw = ask(allow_read)
            if allow_read and "read" in decision:
                source, service = decision["read"], decision["service"]
                if source not in sources or service not in services:
                    raise ValueError("Unknown source or service")
                route = "llm_read"
                decisions.append({"read": source, "service": service})
                selected = case["traces"] if source == "exclusive" else case[source]
                selected = [
                    r for r in selected if service in (r.get("service"), r.get("peer"))
                ]
                if source in ("traces", "exclusive"):
                    selected = [
                        r
                        for r in selected
                        if r["id"].startswith("X") == (source == "exclusive")
                    ]
                keep = selected[: 2 if source == "temporal" else 5]
                messages.append({"role": "assistant", "content": raw})
                present(
                    source,
                    {"service": service},
                    table(keep) | {"total": len(selected)},
                    [r["id"] for r in keep],
                )
                messages.append({"role": "user", "content": "Return the diagnosis."})
                decision, raw = ask(False)
            decisions.append({"decision": "report"})
            result = _report(encode(decision), services, seen)
    except Exception as e:
        result = _empty("error")
        result["error"] = type(e).__name__
        if type(e) is ValueError:
            result["error_detail"] = str(e)[:180]
    if time.monotonic() - started > 120:
        result["status"] = "over_limit"
    result.update(
        local_route=route,
        decisions=decisions,
        tool_trace=trace,
        tool_calls=len(trace),
        model_calls=n,
        raw_report=raw,
    )
    return result
