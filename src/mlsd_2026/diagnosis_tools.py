"""Five read-only tools bound to one incident, served over MCP stdio."""

import asyncio
import json
import math
import re
import sys
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from agents.mcp import MCPServerStdio
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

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


def tool_definitions(services):
    definitions = []
    for name in SOURCES:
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


def tool_result(body):
    return types.CallToolResult(
        content=[types.TextContent(text=json.dumps(body, separators=(",", ":")))],
        isError="error" in body,
    )


async def serve(case):
    definitions = tool_definitions(case["services"])
    calls = 0

    async def list_tools(_context, _params):
        return types.ListToolsResult(tools=definitions)

    async def call_tool(_context, params):
        nonlocal calls
        if calls >= MAX_TOOLS:
            return tool_result({"error": "Tool budget spent"})
        calls += 1
        try:
            body = get_observations(case, params.name, params.arguments, definitions)
        except ValueError as exc:
            body = {"error": str(exc)}
        return tool_result(body)

    server = Server("incident-tools", on_list_tools=list_tools, on_call_tool=call_tool)
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


class IncidentTools(MCPServerStdio):
    def __init__(self, path):
        super().__init__(
            params={
                "command": sys.executable,
                "args": ["-I", str(Path(__file__).resolve()), str(path)],
                "cwd": str(path.parent),
            },
            name="incident-tools",
            cache_tools_list=True,
        )
        self.trace = []

    async def call_tool(self, tool_name, arguments, meta=None):
        # Multiple calls from one model turn can start before any of them returns.
        if len(self.trace) >= MAX_TOOLS:
            return tool_result({"error": "Tool budget spent"})
        step = {"tool": tool_name, "arguments": arguments, "ids": [], "observation": {}}
        self.trace.append(step)
        try:
            result = await super().call_tool(tool_name, arguments, meta)
            body = json.loads(result.content[0].text)
            step.update(
                observation=body, ids=[row["id"] for row in body.get("records", [])]
            )
            return result
        except (Exception, asyncio.CancelledError) as exc:
            step["observation"] = {"error": type(exc).__name__}
            raise

    async def observe(self, name, args):
        result = await self.call_tool(name, args)
        return json.loads(result.content[0].text)


@asynccontextmanager
async def session(case):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "window.json"
        keys = ("services", "ranking", "metrics", "logs", "traces", "graph")
        path.write_text(json.dumps({key: case[key] for key in keys}), encoding="utf-8")
        async with IncidentTools(path) as server:
            yield server


if __name__ == "__main__":
    with open(sys.argv[1]) as snapshot:
        case = json.load(snapshot)
    asyncio.run(serve(case))
