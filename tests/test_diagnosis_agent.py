"""Check real stdio tools with a scripted model, without an API key."""

import json
import unittest

from mlsd_2026.diagnosis_agent import run
from mlsd_2026.diagnosis_tools import session

CASE = {
    "id": "private-case-name",
    "services": ["cart", "checkout"],
    "ranking": ["checkout", "cart"],
    "window": {"periods_s": {"before": "[-300,0)", "after": "[0,300)"}},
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


def report(service=None, fault=None, evidence=None):
    return {
        "content": json.dumps(
            {
                "service": service,
                "fault": fault,
                "alternatives": [],
                "explanation": "Cart timeouts increased."
                if service
                else "Insufficient data.",
                "evidence": evidence or [],
                "checks": ["Compare retry counts."],
            }
        )
    }


class DiagnosticAgentTest(unittest.TestCase):
    def test_fixed_baseline(self):
        def chat(messages, tools=None):
            self.assertIsNone(tools)
            self.assertNotIn(CASE["id"], json.dumps(messages))
            return report("checkout", "cpu", ["M01"])

        result = run(CASE, "B2", chat, variant="fixed")
        self.assertEqual((result["status"], result["model_calls"]), ("ok", 1))
        self.assertEqual(
            [step["tool"] for step in result["tool_trace"]],
            [
                "query_metrics",
                "search_logs",
                "get_traces",
                "get_service_graph",
                "search_runbooks",
            ],
        )
        self.assertEqual(result["tool_trace"][1]["ids"], [])

    def test_adaptive_queries_across_rounds(self):
        def chat(messages, tools=None):
            if messages[-1]["role"] == "user":
                return {"tool_calls": [call("query_metrics", {})]}
            observation = json.loads(messages[-1]["content"])
            if "b1_candidates" in observation:
                self.assertEqual(observation["b1_candidates"][1], "cart")
                return {
                    "tool_calls": [
                        call("search_logs", {"service": "cart", "query": "timeout"}, 1)
                    ]
                }
            self.assertEqual(observation["records"][0]["id"], "L01")
            return report("cart", "loss", ["L01"])

        result = run(CASE, "agent", chat)
        self.assertEqual(
            (result["status"], result["tool_calls"], result["model_calls"]),
            ("ok", 2, 3),
        )
        self.assertEqual(result["service"], "cart")

    def test_unseen_evidence_and_runbooks_are_flagged(self):
        def chat(messages, tools=None):
            if messages[-1]["role"] == "user":
                return {
                    "tool_calls": [
                        call(
                            "search_runbooks",
                            {"query": "socket exhaustion", "limit": 1},
                        )
                    ]
                }
            self.assertEqual(
                json.loads(messages[-1]["content"])["records"][0]["id"], "KB-socket"
            )
            return report("cart", "socket", ["KB-socket", "L01"])

        result = run(CASE, "agent", chat)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["invalid_evidence"], ["KB-socket", "L01"])

    def test_cap_counts_dispatched_tools_and_closes_transcript(self):
        def chat(messages, tools=None):
            if tools:
                return {"tool_calls": [call("get_traces", {}, i) for i in range(14)]}
            self.assertEqual(sum(m["role"] == "tool" for m in messages), 14)
            return report()

        result = run(CASE, "agent", chat)
        self.assertEqual((result["status"], result["tool_calls"]), ("abstain", 12))

    def test_ablations_forbid_tools_and_cross_incident_arguments(self):
        with session(CASE, "no_traces") as request:
            tools = request("tools/list", {})["tools"]
            self.assertEqual(
                {t["name"] for t in tools},
                {"query_metrics", "search_logs", "search_runbooks"},
            )
            for tool, args in [
                ("get_traces", {}),
                ("query_metrics", {"service": "unknown"}),
                ("search_logs", {"path": "other-case"}),
                ("query_metrics", {"start": -30000}),
            ]:
                result = request("tools/call", {"name": tool, "arguments": args})
                self.assertTrue(result["isError"])

    def test_interrupted_execution_retains_trace(self):
        def chat(messages, tools=None):
            if messages[-1]["role"] == "tool":
                raise TimeoutError("simulate interrupted API")
            return {"tool_calls": [call("get_traces", {})]}

        result = run(CASE, "agent", chat)
        self.assertEqual((result["status"], result["error"]), ("error", "TimeoutError"))
        self.assertIsNone(result["service"])
        self.assertEqual(result["tool_trace"][0]["observation"]["records"], [])
