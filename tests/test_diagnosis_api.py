"""Single-incident CLI and persisted metrics with no OpenRouter connection."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mlsd_2026 import diagnosis_api as api
from mlsd_2026.diagnosis_experiment import diagnose


class IncidentRunTest(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(api, "WORK", folder / "output"))
        self.network = self.enterContext(patch.object(api, "request"))
        self.case = folder / "case.json"
        self.case.write_text(
            json.dumps(
                {
                    "id": "test",
                    "ranking": ["cart"],
                    "services": ["cart"],
                    "b1_fault": "cpu",
                    "window": {},
                    "metrics": [],
                    "logs": [],
                    "traces": [],
                    "graph": [],
                }
            )
        )

    def test_b1_runs_without_key_and_preserves_earlier_results(self):
        first, _ = diagnose(self.case, "B1")
        second, _ = diagnose(self.case, "B1")
        self.network.assert_not_called()
        self.assertNotEqual(first, second)
        report = json.loads(first.read_text())
        self.assertEqual(report["prediction"]["service"], "cart")
        self.assertEqual(report["tokens_in"], 0)

    def test_llm_results_link_tool_traces_to_usage(self):
        message = {
            "service": None,
            "fault": None,
            "evidence": [],
            "explanation": "No signal.",
            "checks": [],
            "alternatives": [],
        }

        def reply(path, raw=None, timeout=None):
            if path == "/key":
                return {"data": {"usage": 0}}
            self.assertEqual(json.loads(raw)["model"], api.MODEL)
            return {
                "provider": "OpenAI",
                "choices": [{"message": {"content": json.dumps(message)}}],
                "usage": {
                    "cost": 0.00015,
                    "prompt_tokens": 125,
                    "completion_tokens": 20,
                },
            }

        self.network.side_effect = reply
        for method, tools in [("B2", 5), ("agent", 0)]:
            with self.subTest(method=method):
                path, status = diagnose(self.case, method)
                self.assertEqual(status, "abstain")
                report = json.loads(path.read_text())
                self.assertEqual(len(report["prediction"]["tool_trace"]), tools)
                self.assertEqual((report["tokens_in"], report["tokens_out"]), (125, 20))
                self.assertEqual(report["cost_usd"], 0.00015)
                self.assertEqual(report["unconfirmed_usd"], 0)
                self.assertGreater(report["elapsed_s"], 0)
