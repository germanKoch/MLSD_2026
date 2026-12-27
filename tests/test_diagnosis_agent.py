"""Run the CLI, SDK and local MCP server against scripted OpenRouter responses."""

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx2 as httpx

from mlsd_2026 import storage
from mlsd_2026.diagnosis.models import ModelIncident
from mlsd_2026.diagnosis.service import diagnose
from mlsd_2026.diagnosis.tools import session
from mlsd_2026.llm import client as api
from mlsd_2026.llm import ledger

CASE = {
    "id": "private-case-name",
    "services": ["cart", "checkout"],
    "ranking": ["checkout", "cart"],
    "b1_fault": "cpu",
    "window": {},
    "metrics": [{"id": "M01", "service": "checkout", "metric": "cpu"}],
    "logs": [{"id": "L01", "service": "cart", "template": "timeout", "after": 5}],
    "traces": [],
    "graph": [],
}


def call(name, args, index=0):
    return {
        "type": "function",
        "id": f"call{index}",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def report(service=None, fault=None, evidence=()):
    body = {
        "service": service,
        "fault": fault,
        "alternatives": [],
        "explanation": "Cart timeouts increased." if service else "Insufficient data.",
        "evidence": list(evidence),
        "checks": ["Compare retry counts."],
    }
    return {"content": json.dumps(body)}


class DiagnosticAgentTest(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.case = folder / "case.json"
        self.case.write_text(json.dumps(CASE))
        self.enterContext(patch.object(storage, "WORK", folder / "runs"))

    def diagnose(self, method, *answers):
        self.requests = []

        def provider(request):
            if request.url.path == "/api/v1/key":
                return httpx.Response(200, json={"data": {"usage": 0}})
            self.assertEqual(request.url.path, "/api/v1/chat/completions")
            payload = json.loads(request.content)
            self.requests.append(payload)
            self.assertEqual(payload["model"], api.MODEL)
            self.assertEqual(payload["provider"], api.PROVIDER)
            self.assertEqual(payload["temperature"], 0)
            self.assertEqual(
                payload.get("max_tokens") or payload.get("max_completion_tokens"),
                api.MAX_OUTPUT,
            )
            self.assertNotIn(CASE["id"], json.dumps(payload))
            message = answers[len(self.requests) - 1]
            if isinstance(message, int):
                return httpx.Response(
                    message, json={"error": {"message": "Test failure"}}
                )
            stop = "tool_calls" if "tool_calls" in message else "stop"
            choice = {
                "index": 0,
                "message": {"role": "assistant", **message},
                "finish_reason": stop,
            }
            body = {
                "id": f"mock-{len(self.requests)}",
                "created": 1,
                "object": "chat.completion",
                "model": api.MODEL,
                "provider": "OpenAI",
                "choices": [choice],
                "usage": {
                    "cost": 0.00015,
                    "prompt_tokens": 125,
                    "completion_tokens": 20,
                    "total_tokens": 145,
                },
            }
            return httpx.Response(200, json=body)

        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "offline"}),
            patch.object(
                api.httpx,
                "AsyncHTTPTransport",
                return_value=httpx.MockTransport(provider),
            ) as network,
        ):
            report = diagnose(self.case, method)
            if method == "B1":
                network.assert_not_called()
        result = json.loads(storage.report_path(report.run).read_text())
        self.assertEqual(report.prediction.status, result["prediction"]["status"])
        self.assertEqual(len(self.requests), len(answers))
        self.assertEqual(len(result["calls"]), len(answers))
        return result

    def last_observation(self, turn):
        message = self.requests[turn]["messages"][-1]
        self.assertEqual(message["role"], "tool")
        content = message["content"]
        return json.loads(content if isinstance(content, str) else content[0]["text"])

    def test_b1_runs_locally_and_saves_each_run(self):
        first, second = self.diagnose("B1"), self.diagnose("B1")
        self.assertNotEqual(first["run"], second["run"])
        self.assertEqual(first["prediction"]["service"], "checkout")
        self.assertEqual((first["tokens_in"], first["cost_usd"]), (0, 0))

    def test_unknown_method_cannot_start_a_model_call(self):
        with patch.object(api, "Chat") as chat, self.assertRaises(KeyError):
            diagnose(self.case, "B3")
        chat.assert_not_called()

    def test_fixed_baseline(self):
        result = self.diagnose("B2", report("checkout", "cpu", ["M01"]))
        self.assertFalse(self.requests[0].get("tools"))
        prediction = result["prediction"]
        self.assertEqual((prediction["status"], prediction["model_calls"]), ("ok", 1))
        self.assertEqual(
            [step["tool"] for step in prediction["tool_trace"]],
            [
                "query_metrics",
                "search_logs",
                "get_traces",
                "get_service_graph",
                "search_runbooks",
            ],
        )
        self.assertEqual(prediction["tool_trace"][1]["ids"], [])
        self.assertEqual((result["tokens_in"], result["tokens_out"]), (125, 20))
        self.assertEqual((result["cost_usd"], result["unconfirmed_usd"]), (0.00015, 0))
        self.assertGreater(result["elapsed_s"], 0)

    def test_complete_json_without_closing_markdown_fence(self):
        answer = report("checkout", "cpu", ["M01"])
        answer["content"] = "```json\n" + answer["content"]
        result = self.diagnose("B2", answer)
        self.assertEqual(result["prediction"]["status"], "ok")

    def test_adaptive_queries_across_rounds(self):
        result = self.diagnose(
            "agent",
            {"tool_calls": [call("query_metrics", {})]},
            {
                "tool_calls": [
                    call("search_logs", {"service": "cart", "query": "timeout"}, 1)
                ]
            },
            report("cart", "loss", ["L01"]),
        )
        self.assertEqual(
            self.last_observation(1)["b1_candidates"], ["checkout", "cart"]
        )
        self.assertEqual(self.last_observation(2)["records"][0]["id"], "L01")
        prediction = result["prediction"]
        self.assertEqual((prediction["status"], prediction["service"]), ("ok", "cart"))
        self.assertEqual((prediction["tool_calls"], prediction["model_calls"]), (2, 3))
        self.assertEqual(prediction["evidence"], ["L01"])
        self.assertEqual((result["tokens_in"], result["tokens_out"]), (375, 60))

    def test_unseen_evidence_and_runbooks_are_flagged(self):
        result = self.diagnose(
            "agent",
            {
                "tool_calls": [
                    call("search_runbooks", {"query": "socket exhaustion", "limit": 1})
                ]
            },
            report("cart", "socket", ["KB-socket", "L01"]),
        )
        prediction = result["prediction"]
        self.assertEqual(self.last_observation(1)["records"][0]["id"], "KB-socket")
        self.assertEqual(prediction["status"], "partial")
        self.assertEqual(prediction["invalid_evidence"], ["KB-socket", "L01"])

    def test_both_limits_force_a_final_answer(self):
        for batches, dispatched in [([14], 12), ([1, 1, 1], 3)]:
            with self.subTest(batches=batches):
                turns = [
                    {
                        "tool_calls": [
                            call("get_traces", {}, turn * 20 + i) for i in range(size)
                        ]
                    }
                    for turn, size in enumerate(batches)
                ]
                result = self.diagnose("agent", *turns, report())
                last = self.requests[-1]
                self.assertTrue(
                    not last.get("tools") or last.get("tool_choice") == "none"
                )
                self.assertEqual(
                    sum(m["role"] == "tool" for m in last["messages"]), sum(batches)
                )
                prediction = result["prediction"]
                self.assertEqual(prediction["status"], "abstain")
                self.assertEqual(
                    (prediction["tool_calls"], prediction["model_calls"]),
                    (dispatched, len(turns) + 1),
                )

    def test_spending_limit_stops_before_sending_a_paid_request(self):
        with patch.object(ledger, "PROJECT_CAP", ledger.ARCHIVED_SPEND):
            for method in ("B2", "agent"):
                with self.subTest(method=method):
                    result = self.diagnose(method)
                    prediction = result["prediction"]
                    self.assertEqual(prediction["status"], "over_limit")
                    self.assertEqual(prediction["error"], "SpendingLimit")
                    self.assertEqual(result["cost_usd"], 0)
                    self.assertEqual(prediction["model_calls"], 0)

    def test_interrupted_execution_retains_trace_and_pending_cost(self):
        result = self.diagnose("agent", {"tool_calls": [call("get_traces", {})]}, 503)
        prediction = result["prediction"]
        self.assertEqual(prediction["status"], "error")
        self.assertEqual(prediction["invalid_evidence"], [])
        self.assertIsNone(prediction["service"])
        self.assertEqual(prediction["tool_trace"][0]["observation"]["records"], [])
        self.assertGreater(result["unconfirmed_usd"], 0)

    def test_tools_are_read_only_and_bound_to_one_incident(self):
        async def check():
            async with session(ModelIncident.model_validate(CASE)) as server:
                tools = await server.list_tools()
                self.assertTrue(all(tool.annotations.read_only_hint for tool in tools))
                for name, args in [
                    ("other_tool", {}),
                    ("query_metrics", {"service": "unknown"}),
                    ("search_logs", {"path": "other-case"}),
                    ("query_metrics", {"start": -30000}),
                ]:
                    self.assertTrue((await server.call_tool(name, args)).is_error)

        asyncio.run(check())
