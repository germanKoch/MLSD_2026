import json
import unittest

from experiments.diagnosis.hybrid import run
from experiments.diagnosis.test_agent import CASE, output


class HybridTest(unittest.TestCase):
    def test_requires_new_candidate_evidence_and_preserves_model_answer(self):
        for requested, diagnosis, expected in [
            (True, "S01", "ok"),
            (False, "S01", "partial"),
            (True, "S02", "partial"),
        ]:
            with self.subTest(requested=requested, diagnosis=diagnosis):

                def chat(messages, tools=None):
                    self.assertIn('"proposed_service":"S01"', messages[2]["content"])
                    if not tools:
                        body = json.loads(output("M01")["content"])
                        return {"content": json.dumps({**body, "service": diagnosis})}
                    calls = (
                        [
                            {
                                "id": "r",
                                "function": {
                                    "name": "read",
                                    "arguments": '{"source":"metrics","service":"S01"}',
                                },
                            }
                        ]
                        if requested
                        else []
                    )
                    return {"role": "assistant", "tool_calls": calls}

                result = run(CASE, {"method": "hybrid"}, chat)
                self.assertEqual(result["status"], expected)
                self.assertEqual(result["service"], diagnosis)
                self.assertEqual(result["localizer"], "S01")

    def test_empty_measurements_abstain_without_cost(self):
        result = run({**CASE, "metrics": []}, {"method": "hybrid"}, None)
        self.assertEqual((result["status"], result["model_calls"]), ("abstain", 0))


if __name__ == "__main__":
    unittest.main()
