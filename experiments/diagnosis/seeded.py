"""One adaptive read on top of an already populated telemetry panel."""

import json
import time

from mlsd_2026.diagnosis_agent import _empty, _report

from .agent import SYSTEM, consensus, encode, retrieve, table
from .economy import compact
from .grounded import wrap_chat


def run(case, config, chat):
    start = time.monotonic()
    services = case["services"]
    first = case["ranking"]
    fusion = consensus(case)
    metrics = {r["id"]: r for r in case["metrics"]}
    times = {r["metric_id"]: r for r in case["temporal"]}
    sources = ["metrics", "temporal", "logs", "traces", "graph"]
    if any(r["id"].startswith("X") for r in case["traces"]):
        sources.append("exclusive")
    seen, trace, decisions = set(), [], []
    messages = [{"role": "system", "content": SYSTEM}]
    raw, calls, route = None, 0, "seeded_first"

    def supply(source, args, records, **metadata):
        data = table(records) | metadata
        ids = [r["id"] for r in records] if source != "library" else []
        seen.update(ids)
        trace.append(
            {"tool": source, "arguments": args, "ids": ids, "observation": data}
        )
        messages.append(
            {"role": "user", "content": encode({"source": source, "data": data})}
        )

    def read_rows(source, service, metric=None, limit=4):
        raw_rows = case["traces"] if source == "exclusive" else case[source]
        subset = [r for r in raw_rows if service in (r.get("service"), r.get("peer"))]
        if source in ("traces", "exclusive"):
            subset = [
                r for r in subset if r["id"].startswith("X") == (source == "exclusive")
            ]
        if metric and source in ("metrics", "temporal"):
            subset = [r for r in subset if r["metric"] == metric]
        return [{k: compact(v) for k, v in r.items()} for r in subset[:limit]], len(
            subset
        )

    def ask(allow_read):
        nonlocal calls
        if time.monotonic() - start >= 120:
            raise TimeoutError("Incident deadline")
        calls += 1

        def send(msgs, tools=None, response_format=None):
            report = response_format["json_schema"]["schema"]
            props = report["properties"]
            props["service"]["description"] = (
                "Most likely origin service, or null to abstain."
            )
            props["fault"]["description"] = (
                "Most likely fault at that service, or null to abstain."
            )
            props["alternatives"]["description"] = (
                "Other plausible services, distinct from the primary service and each other."
            )
            props["evidence"]["description"] = (
                "Observed telemetry record IDs supporting the diagnosis."
            )
            props["checks"]["description"] = (
                "Specific future read-only measurements to verify the hypothesis."
            )
            if allow_read:
                request = {
                    "type": "object",
                    "properties": {
                        "read": {"type": "string", "enum": sources},
                        "service": {"type": "string", "enum": services},
                        "metric": {
                            "type": ["string", "null"],
                            "description": "Optional metric name for metrics or temporal.",
                        },
                    },
                    "required": ["read", "service", "metric"],
                    "additionalProperties": False,
                }
                branch = {
                    "type": "object",
                    "properties": {"decision": {"anyOf": [report, request]}},
                    "required": ["decision"],
                    "additionalProperties": False,
                }
                response_format = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "report_or_measure",
                        "strict": True,
                        "schema": branch,
                    },
                }
            return chat(msgs, tools=tools, response_format=response_format)

        content = wrap_chat(case, send)(messages).get("content")
        parsed = json.loads(content)
        return (parsed["decision"] if allow_read else parsed), content

    try:
        strong = [c["id"] for r in fusion[:3] for c in r["channels"][:2]]
        metric_ids = list(
            dict.fromkeys([r["id"] for r in case["metrics"][:8]] + strong)
        )
        fields = (
            "id",
            "service",
            "metric",
            "before",
            "after",
            "score",
            "n_before",
            "n_after",
        )
        measured = [{k: compact(metrics[i][k]) for k in fields} for i in metric_ids]
        supply(
            "metrics",
            {"order": "shift_and_peer_change"},
            measured,
            by_shift=first[:5],
            by_peer_change=[r["service"] for r in fusion[:3]],
        )
        if first:
            for source, limit in (("logs", 3), ("traces", 3), ("graph", 3)):
                rows, total = read_rows(source, first[0], limit=limit)
                supply(source, {"service": first[0], "limit": limit}, rows, total=total)
            if "exclusive" in sources:
                rows, total = read_rows("exclusive", first[0], limit=2)
                supply(
                    "exclusive", {"service": first[0], "limit": 2}, rows, total=total
                )
        profiles = []
        for r in fusion[:2]:
            i = r["channels"][0]["id"]
            if i not in times:
                continue
            profile = times[i]
            counts = profile["counts"]
            n = len(counts) // 2
            profiles.append(
                {
                    k: profile[k]
                    for k in (
                        "id",
                        "metric_id",
                        "service",
                        "metric",
                        "onset_s",
                        "persistence",
                    )
                }
                | {
                    "covered_pre_bins": sum(c > 0 for c in counts[:n]),
                    "covered_post_bins": sum(c > 0 for c in counts[n:]),
                    "bins_per_period": n,
                    "bin_s": profile["bin_s"],
                }
            )
        supply(
            "temporal",
            {"order": "leading_peer_change_per_service", "limit": 2},
            profiles,
        )
        if config.get("rag"):
            query = " ".join(r["metric"] for r in measured[:4])
            notes = retrieve(query, 2)
            data = {"notes": notes}
            trace.append(
                {
                    "tool": "library",
                    "arguments": {"query": query},
                    "ids": [],
                    "observation": data,
                }
            )
            messages.append(
                {"role": "user", "content": encode({"source": "library", "data": data})}
            )
        allow_read = not config.get("one_shot")
        messages.append(
            {
                "role": "user",
                "content": encode(
                    {
                        "services": services,
                        "task": "Return a diagnosis, or request one more reading."
                        if allow_read
                        else "Return a diagnosis.",
                    }
                ),
            }
        )
        choice, raw = ask(allow_read)
        if allow_read and "read" in choice:
            source, service, metric = (
                choice["read"],
                choice["service"],
                choice["metric"],
            )
            if (
                source not in sources
                or service not in services
                or (metric is not None and not isinstance(metric, str))
            ):
                raise ValueError("Unknown measurement")
            route = "seeded_read"
            args = {"service": service, "metric": metric}
            decisions.append({"read": source, **args})
            rows, total = read_rows(
                source, service, metric, 2 if source == "temporal" else 6
            )
            messages.append({"role": "assistant", "content": raw})
            supply(source, args, rows, total=total)
            messages.append({"role": "user", "content": "Return the diagnosis."})
            choice, raw = ask(False)
        decisions.append({"decision": "report"})
        result = _report(encode(choice), services, seen)
    except Exception as exc:
        result = _empty("error")
        result["error"] = type(exc).__name__
        if type(exc) is ValueError:
            result["error_detail"] = str(exc)[:180]
    if time.monotonic() - start > 120:
        result["status"] = "over_limit"
    result.update(
        local_route=route,
        decisions=decisions,
        model_calls=calls,
        tool_calls=len(trace),
        tool_trace=trace,
        raw_report=raw,
    )
    return result
