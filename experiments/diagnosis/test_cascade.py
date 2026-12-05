import json
import unittest
from copy import deepcopy

from experiments.diagnosis.cascade import run
from experiments.diagnosis.test_agent import output
from experiments.diagnosis.test_economy import CASE_WITH_PROFILE


class CascadeTest(unittest.TestCase):
    def test_routes_and_real_evidence(self):
        def chat(messages, tools=None, response_format=None):
            self.assertNotIn(CASE_WITH_PROFILE["b1_fault"], json.dumps(messages))
            if tools:
                self.assertIsNone(response_format)
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "r",
                            "function": {
                                "name": "read",
                                "arguments": '{"source":"metrics"}',
                            },
                        }
                    ],
                }
            self.assertIn(
                "M01",
                response_format["json_schema"]["schema"]["properties"]["evidence"][
                    "items"
                ]["enum"],
            )
            return output("M01")

        for config, agree, covered, route, calls in [
            ({}, True, True, "compact_one", 1),
            ({"early_exit": True}, True, True, "local_agreement", 0),
            ({"early_exit": True}, True, False, "compact_one", 1),
            ({"always_full_on_unresolved": True}, True, False, "full_fusion", 3),
            ({"early_exit": True}, False, True, "full_fusion", 3),
        ]:
            with self.subTest(config=config, agree=agree, covered=covered):
                case = deepcopy(CASE_WITH_PROFILE)
                case["metrics"][0]["score"] = 8
                if not agree:
                    case["ranking"] = ["S02", "S01", "S03"]
                if not covered:
                    case["temporal"][0]["counts"] = [0] * 20
                p = run(case, config, chat)
                self.assertEqual(
                    (p["status"], p["local_route"], p["model_calls"]),
                    ("ok", route, calls),
                )
                self.assertEqual(len(p["tool_trace"]), p["tool_calls"])
                self.assertEqual(
                    bool(p["decisions"][0]["routing_check"]["agree"]), agree
                )
                if route == "full_fusion":
                    self.assertTrue(p["tool_trace"][0]["local_only"])
                    self.assertFalse(p["tool_trace"][0]["ids"])


if __name__ == "__main__":
    unittest.main()
