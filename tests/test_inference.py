"""HTTP contract for prepared windows, with no external model calls."""

import asyncio
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx2 as httpx

from mlsd_2026 import diagnosis_api, inference


class InferenceTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cases = root / "cases"
        self.cases.mkdir()
        self.enterContext(patch.object(inference, "CASES", self.cases))
        self.enterContext(patch.object(diagnosis_api, "WORK", root / "reports"))
        self.chat = self.enterContext(patch.object(diagnosis_api, "Chat"))
        case = {
            "id": "ob-001",
            "window": {},
            "ranking": ["cart"],
            "b1_fault": "cpu",
            "metrics": [{"id": "M01", "service": "cart", "metric": "cpu"}],
        }
        (self.cases / "ob-001.json").write_text(json.dumps(case))
        transport = httpx.ASGITransport(app=inference.app)
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=transport, base_url="http://test")
        )

    async def post(self, method="B1", incident_id="ob-001", **extra):
        body = {"method": method, "incident_id": incident_id, **extra}
        return await self.client.post("/v1/diagnose", json=body)

    async def test_only_matching_local_windows_can_be_read(self):
        window = (self.cases / "ob-001.json").read_bytes()
        (self.cases / "wrong.json").write_bytes(window)
        outside = self.cases.parent / "outside.json"
        outside.write_bytes(window)
        (self.cases / "link.json").symlink_to(outside)
        for case, code in [
            ("../outside", 422),
            ("missing", 404),
            ("link", 404),
            ("wrong", 503),
        ]:
            with self.subTest(case=case):
                self.assertEqual((await self.post(incident_id=case)).status_code, code)
        self.assertEqual((await self.post(path="other")).status_code, 422)
        self.assertEqual((await self.post("unknown")).status_code, 422)
        self.chat.assert_not_called()

    async def test_busy_model_leaves_b1_available(self):
        self.assertEqual((await self.client.get("/health")).status_code, 200)
        with patch.object(inference, "MODEL", asyncio.Semaphore(1)):
            async with inference.MODEL:
                for method in ("agent", "B2"):
                    response = await self.post(method)
                    self.assertEqual(response.status_code, 429)
                    self.assertIn("retry-after", response.headers)
                report = (await self.post()).json()
        self.chat.assert_not_called()
        self.assertEqual(report["prediction"]["service"], "cart")
        self.assertIn("M01", report["observations"])
        self.assertIn("cart", report["markdown"])
        self.assertNotIn("tool_trace", report["prediction"])
        self.assertNotIn("calls", report)
        stored = diagnosis_api.WORK / f"{report['run']}.json"
        self.assertIn("tool_trace", json.loads(stored.read_text())["prediction"])

    async def test_unavailable_budget_does_not_block_local_diagnosis(self):
        self.chat.side_effect = sqlite3.OperationalError("database unavailable")
        self.assertEqual((await self.post("B2")).status_code, 503)
        self.assertEqual((await self.post()).status_code, 200)

    async def test_raw_model_output_stays_private(self):
        prediction = {"status": "partial", "raw_report": "private", "tool_trace": []}
        report = {
            "id": "ob-001",
            "method": "B2",
            "prediction": prediction,
            "observations": {},
            "calls": [],
        }
        with patch.object(inference, "infer", return_value=(None, report)):
            response = await self.post("B2")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("raw_report", response.json()["prediction"])
