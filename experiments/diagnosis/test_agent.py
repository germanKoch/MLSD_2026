import json
import unittest

from experiments.diagnosis.agent import consensus, retrieve, run


def metric(i, s, channel, before, after):
    return {
        "id": i,
        "service": s,
        "metric": channel,
        "before": before,
        "after": after,
        "score": None,
        "n_before": 10,
        "n_after": 10,
    }


CASE = {
    "id": "private-source-name",
    "services": ["S01", "S02", "S03"],
    "b1_fault": "PRIVATE_LABEL",
    "ranking": ["S01", "S02", "S03"],
    "metrics": [
        metric("M01", "S01", "cpu", 1, 20),
        metric("M02", "S02", "cpu", 1, 1),
        metric("M03", "S03", "cpu", 1, 1),
    ],
    "logs": [],
    "traces": [],
    "graph": [],
    "temporal": [
        {
            "id": "V01",
            "metric_id": "M01",
            "service": "S01",
            "metric": "cpu",
            "onset_s": 0,
            "persistence": 1,
        }
    ],
}


def output(ref):
    return {
        "content": json.dumps(
            {
                "service": "S01",
                "fault": "cpu",
                "evidence": [ref],
                "alternatives": [],
                "explanation": "Measured change.",
                "checks": ["Inspect the time series."],
            }
        )
    }


class AgentTest(unittest.TestCase):
    def test_fixed_context_and_observed_evidence(self):
        def chat(messages, tools=None):
            self.assertIsNone(tools)
            text = json.dumps(messages)
            self.assertNotIn(CASE["b1_fault"], text)
            self.assertNotIn(CASE["id"], text)
            self.assertNotIn("peer_log_shift", text)
            return output("M01")

        p = run(CASE, {"method": "fixed", "rag": True}, chat)
        self.assertEqual("ok", p["status"])
        self.assertEqual(1, p["model_calls"])
        self.assertEqual(
            ["metrics", "logs", "traces", "graph", "library"],
            [x["tool"] for x in p["tool_trace"]],
        )

    def test_false_citations_and_witheld_features(self):
        calls = []

        def chat(messages, tools=None):
            if not tools:
                return output("K01")
            allowed = tools[0]["function"]["parameters"]["properties"]["source"]["enum"]
            self.assertNotIn("temporal", allowed)
            self.assertNotIn("library", allowed)
            calls.append(messages[-1]["content"])
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "q",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": json.dumps({"source": "temporal"}),
                        },
                    }
                ],
            }

        p = run(CASE, {"method": "agent", "challenge": True}, chat)
        self.assertEqual("partial", p["status"])
        self.assertEqual(["K01"], p["invalid_evidence"])
        self.assertEqual(2, len(calls))
        self.assertIn("two candidate services", calls[-1])
        self.assertTrue(all("error" in x["observation"] for x in p["tool_trace"]))

    def test_ranking_and_corpus_are_label_free(self):
        ranking = consensus(CASE)
        self.assertEqual("S01", ranking[0]["service"])
        self.assertEqual("M01", ranking[0]["channels"][0]["id"])
        self.assertEqual([], retrieve("zzzz"))
        self.assertEqual("K02", retrieve("memory allocation")[0]["id"])


if __name__ == "__main__":
    unittest.main()
