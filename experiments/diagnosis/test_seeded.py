import json
import unittest
from copy import deepcopy

from experiments.diagnosis.seeded import run
from experiments.diagnosis.test_agent import output
from experiments.diagnosis.test_economy import CASE_WITH_PROFILE


class SeededTest(unittest.TestCase):
    def test_grounded_initial_report_and_one_filtered_read(self):
        for followup in [False, True]:
            with self.subTest(followup=followup):
                case = deepcopy(CASE_WITH_PROFILE)
                case["temporal"][0]["bin_s"] = 30
                case["logs"] = [
                    {
                        "service": "S02",
                        "id": "L04",
                        "template": "timeout",
                        "before": 0,
                        "after": 4,
                    }
                ]
                schemas = []

                def chat(messages, tools=None, response_format=None):
                    self.assertNotIn(case["id"], json.dumps(messages))
                    self.assertNotIn(case["b1_fault"], json.dumps(messages))
                    obj = response_format["json_schema"]["schema"]["properties"]
                    schemas.append(obj)
                    if "decision" in obj:
                        props = obj["decision"]["anyOf"][0]["properties"]
                        ids = props["evidence"]["items"]["enum"]
                        self.assertIn("M01", ids)
                        self.assertIn("V01", ids)
                        self.assertNotIn("L04", ids)
                        self.assertFalse(any(i.startswith("K") for i in ids))
                        answer = (
                            {"read": "logs", "service": "S02", "metric": None}
                            if followup
                            else json.loads(output("M01")["content"])
                        )
                        return {"content": json.dumps({"decision": answer})}
                    self.assertIn("L04", obj["evidence"]["items"]["enum"])
                    return output("L04")

                result = run(case, {"rag": True}, chat)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["model_calls"], 1 + int(followup))
                self.assertEqual(len(result["tool_trace"]), result["tool_calls"])
                self.assertTrue(
                    any(
                        s["tool"] == "library" and s["observation"]["notes"]
                        for s in result["tool_trace"]
                    )
                )


if __name__ == "__main__":
    unittest.main()
