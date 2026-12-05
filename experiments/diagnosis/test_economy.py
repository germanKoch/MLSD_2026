import json
import unittest
from copy import deepcopy

from experiments.diagnosis.economy import run
from experiments.diagnosis.test_agent import CASE, output

CASE_WITH_PROFILE = {**CASE, "temporal": [{**CASE["temporal"][0], "counts": [10] * 20}]}


class EconomyTest(unittest.TestCase):
    def test_local_exit_returns_grounded_report_without_api(self):
        report = run(CASE_WITH_PROFILE, {"early_exit": True}, None)
        self.assertEqual(
            (report["status"], report["service"], report["fault"]), ("ok", "S01", "cpu")
        )
        self.assertEqual(
            (report["model_calls"], report["local_route"]), (0, "local_agreement")
        )
        self.assertEqual(report["evidence"], ["M01"])
        self.assertIn("M01", report["tool_trace"][0]["ids"])

    def test_missing_coverage_or_disagreement_uses_api(self):
        inputs = [deepcopy(CASE_WITH_PROFILE) for _ in range(2)]
        inputs[0]["temporal"][0]["counts"] = [0] * 20
        inputs[1]["ranking"] = ["S02", "S01", "S03"]

        def chat(messages, tools=None, response_format=None):
            self.assertNotIn(CASE["id"], json.dumps(messages))
            self.assertNotIn(CASE["b1_fault"], json.dumps(messages))
            self.assertEqual(
                response_format["json_schema"]["name"], "diagnosis_or_read"
            )
            return {
                "content": json.dumps(
                    {"decision": json.loads(output("M01")["content"])}
                )
            }

        for case in inputs:
            result = run(case, {"early_exit": True}, chat)
            self.assertEqual(
                (result["status"], result["model_calls"], result["local_route"]),
                ("ok", 1, "llm_first"),
            )

    def test_reads_exactly_one_table_and_presents_new_ids(self):
        case = {
            **CASE_WITH_PROFILE,
            "traces": [{"id": "X001", "service": "S01", "delta_p95_ms": 8}],
        }
        schemas = []

        def chat(messages, tools=None, response_format=None):
            schemas.append(response_format["json_schema"]["schema"])
            if len(schemas) == 1:
                return {
                    "content": json.dumps(
                        {"decision": {"read": "exclusive", "service": "S01"}}
                    )
                }
            self.assertIn(
                "X001", schemas[-1]["properties"]["evidence"]["items"]["enum"]
            )
            return output("X001")

        result = run(case, {}, chat)
        self.assertNotIn("X001", json.dumps(schemas[0]))
        self.assertEqual(
            (result["status"], result["model_calls"], result["local_route"]),
            ("ok", 2, "llm_read"),
        )
        self.assertEqual(result["tool_trace"][1]["ids"], ["X001"])

    def test_one_shot_has_no_read_action_and_checks_returned_citations(self):
        def chat(messages, tools=None, response_format=None):
            props = response_format["json_schema"]["schema"]["properties"]
            self.assertNotIn("decision", props)
            self.assertNotIn("X404", props["evidence"]["items"]["enum"])
            return output("X404")

        result = run(CASE_WITH_PROFILE, {"one_shot": True}, chat)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["invalid_evidence"], ["X404"])
        self.assertEqual(result["model_calls"], 1)


if __name__ == "__main__":
    unittest.main()
