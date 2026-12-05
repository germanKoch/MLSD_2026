"""Five read-only tools bound to one incident, served over MCP stdio."""

import argparse
import json
import math
import re
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryFile

PROTOCOL = "2025-06-18"
MAX_TOOLS = 12

# Generic diagnostic notes, frozen for all cases. No case IDs or gold annotations.
RUNBOOKS = {
    "cpu": "CPU saturation: inspect the largest sustained CPU increase at a service. Check whether memory, disk I/O and sockets stayed stable; latency increases alone are nonspecific.",
    "mem": "Memory pressure: compare resident memory before and after, and check CPU, garbage collection and downstream latency. Confirm the shift persists across the observation window.",
    "disk": "Disk I/O contention: compare diskio with baseline, including a transition from zero activity. CPU and memory can rise as a consequence. Missing disk measurements leave the diagnosis uncertain.",
    "delay": "Network delay: RPC latency rises with relatively stable resources and few failures. Use client and server operations and graph direction to locate the affected endpoint.",
    "loss": "Network packet loss: timeouts, failures, retries and reduced request throughput can accompany increased tail latency. Compare immediate callers and callees before naming the root service.",
    "socket": "Socket exhaustion: inspect socket count versus baseline alongside connection errors or timeouts. Check file descriptor usage and connection churn independently of CPU and memory.",
}
SOURCES = {
    "query_metrics": "metrics",
    "search_logs": "logs",
    "get_traces": "traces",
    "get_service_graph": "graph",
    "search_runbooks": "runbooks",
}
DESCRIPTIONS = {
    "query_metrics": "Compare metric medians before/after. Empty service gives a cross-service overview and the five largest B1 candidates.",
    "search_logs": "Read counts of sanitized log templates before/after. Query optionally filters template text.",
    "get_traces": "Compare p95 durations (ms), status and sample counts by service and RPC operation.",
    "get_service_graph": "List observed caller-to-callee edges and counts before/after. Coverage can be incomplete.",
    "search_runbooks": "Search generic diagnostic instructions using English symptoms or metric names (BM25).",
}
ABLATIONS = {
    "no_logs": {"search_logs"},
    "no_traces": {"get_traces", "get_service_graph"},
    "no_runbooks": {"search_runbooks"},
}


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def search_runbooks(query):
    docs = {name: Counter(tokens(name + " " + body)) for name, body in RUNBOOKS.items()}
    avg_length = sum(d.total() for d in docs.values()) / len(docs)
    result = []
    for name, counts in docs.items():
        score = 0
        for term in sorted(set(tokens(query))):
            df = sum(term in d for d in docs.values())
            idf = math.log1p((len(docs) - df + 0.5) / (df + 0.5))
            norm = 1.2 * (0.25 + 0.75 * counts.total() / avg_length)
            score += idf * counts[term] * 2.2 / (counts[term] + norm)
        if score:
            result.append((score, {"id": "KB-" + name, "text": RUNBOOKS[name]}))
    return [record for _, record in sorted(result, key=lambda item: -item[0])]


def tool_definitions(services, variant):
    definitions = []
    for name in SOURCES:
        if name in ABLATIONS.get(variant, set()):
            continue
        properties = {"limit": {"type": "integer", "minimum": 1, "maximum": 12}}
        if name != "search_runbooks":
            properties["service"] = {
                "type": "string",
                "enum": ["", *services],
                "description": "Optional service filter; empty searches across services.",
            }
        if name in {"search_runbooks", "search_logs"}:
            properties["query"] = {"type": "string", "maxLength": 160}
        schema = {
            "type": "object",
            "properties": properties,
            "additionalProperties": False,
        }
        if name == "search_runbooks":
            schema["required"] = ["query"]
        definitions.append(
            {
                "name": name,
                "description": DESCRIPTIONS[name],
                "inputSchema": schema,
                "annotations": {"readOnlyHint": True},
            }
        )
    return definitions


def get_observations(case, name, args, definitions):
    schema = next((t["inputSchema"] for t in definitions if t["name"] == name), None)
    if (
        not schema
        or not isinstance(args, dict)
        or set(args) - schema["properties"].keys()
    ):
        raise ValueError("Unknown tool or argument")
    service, query, limit = (
        args.get("service", ""),
        args.get("query", ""),
        args.get("limit", 6),
    )
    if type(limit) is not int or not 1 <= limit <= 12:
        raise ValueError("limit must be 1..12")
    if service != "" and service not in case["services"]:
        raise ValueError("Unknown service")
    if (
        not isinstance(query, str)
        or len(query) > 160
        or (name == "search_runbooks" and not query.strip())
    ):
        raise ValueError("Expected a short search query")
    source = SOURCES[name]
    records = search_runbooks(query) if source == "runbooks" else case[source]
    if service:
        records = [r for r in records if service in (r.get("service"), r.get("peer"))]
    if name == "search_logs" and query:
        records = [r for r in records if query.lower() in r["template"].lower()]
    result = {
        "records": records[:limit],
        "truncated": len(records) > limit,
        "available": len(records),
    }
    if name == "query_metrics" and not service:
        result["b1_candidates"] = case["ranking"][:5]
    return result


def serve(case, variant):
    """JSON-RPC 2.0, MCP 2025-06-18 initialize / tools/list / tools/call."""
    definitions = tool_definitions(case["services"], variant)
    calls = 0
    initialized = False
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        response = {"jsonrpc": "2.0", "id": request["id"]}
        method, params = request.get("method"), request.get("params", {})
        if method == "initialize":
            initialized = True
            response["result"] = {
                "protocolVersion": PROTOCOL,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "incident-tools", "version": "1.0"},
            }
        elif method == "ping":
            response["result"] = {}
        elif initialized and method == "tools/list":
            response["result"] = {"tools": definitions}
        elif initialized and method == "tools/call":
            calls += 1
            try:
                if calls > MAX_TOOLS:
                    raise ValueError("Tool call limit reached")
                observation = get_observations(
                    case, params.get("name"), params.get("arguments", {}), definitions
                )
            except ValueError as exc:
                observation = {"error": str(exc)}
            response["result"] = {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(observation, separators=(",", ":")),
                    }
                ],
                "isError": "error" in observation,
            }
        else:
            response["error"] = {"code": -32601, "message": "Unsupported method"}
        print(json.dumps(response), flush=True)


@contextmanager
def session(case, variant):
    """The child receives only this case, via a private anonymous descriptor."""
    with TemporaryFile(mode="w+") as snapshot:
        json.dump(case, snapshot)
        snapshot.seek(0)
        args = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--fd",
            str(snapshot.fileno()),
            "--variant",
            variant,
        ]
        with subprocess.Popen(
            args,
            pass_fds=(snapshot.fileno(),),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env={"PYTHONUTF8": "1"},
        ) as server:
            seq = 0

            def request(method, params):
                nonlocal seq
                seq += 1
                message = {"jsonrpc": "2.0", "method": method, "params": params}
                notification = method.startswith("notifications/")
                if not notification:
                    message["id"] = seq
                server.stdin.write(json.dumps(message) + "\n")
                server.stdin.flush()
                if not notification:
                    response = json.loads(server.stdout.readline())
                    return response["result"]

            try:
                request(
                    "initialize",
                    {
                        "protocolVersion": PROTOCOL,
                        "clientInfo": {"name": "diagnosis", "version": "1.0"},
                        "capabilities": {},
                    },
                )
                request("notifications/initialized", {})
                yield request
            finally:
                server.stdin.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--variant", default="balanced")
    opts = parser.parse_args()
    with open(opts.fd) as stream:
        serve(json.load(stream), opts.variant)
