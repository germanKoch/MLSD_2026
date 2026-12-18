"""HTTP contract for prepared windows, with no external model calls."""

import asyncio
import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx2 as httpx
from fastapi import FastAPI

from mlsd_2026 import inference, storage
from mlsd_2026.llm import client


class InferenceTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cases = root / "cases"
        self.cases.mkdir()
        self.enterContext(patch.object(inference, "CASES", self.cases))
        self.enterContext(patch.object(storage, "WORK", root / "reports"))
        self.chat = self.enterContext(patch.object(client, "Chat"))
        case = {
            "id": "ob-001",
            "window": {},
            "services": ["cart"],
            "logs": [],
            "traces": [],
            "graph": [],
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

    async def test_health_get_and_head(self):
        for expected in [200, 503]:
            self.assertEqual((await self.client.get("/health")).status_code, expected)
            self.assertEqual((await self.client.head("/health")).status_code, expected)
            (self.cases / "ob-001.json").unlink(missing_ok=True)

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

    async def test_missing_source_blocks_model_but_not_baseline(self):
        path = self.cases / "ob-001.json"
        case = json.loads(path.read_text())
        del case["traces"]
        path.write_text(json.dumps(case))
        self.assertEqual((await self.post("B2")).status_code, 503)
        self.assertEqual((await self.post()).status_code, 200)
        self.chat.assert_not_called()

    async def test_local_diagnosis_needs_evidence(self):
        path = self.cases / "ob-001.json"
        case = json.loads(path.read_text())
        case["metrics"] = []
        path.write_text(json.dumps(case))
        result = (await self.post()).json()
        self.assertEqual(result["prediction"]["status"], "abstain")
        self.assertIsNone(result["prediction"]["fault"])
        self.assertEqual(result["observations"], {})

    async def test_invalid_payloads_never_reach_the_model(self):
        for content, media_type, status in [
            (b"{}", "text/plain", 415),
            (b"{", "application/json", 422),
            (b"\xff", "application/json", 422),
        ]:
            response = await self.client.post(
                "/v1/diagnose", content=content, headers={"Content-Type": media_type}
            )
            self.assertEqual(response.status_code, status)
            self.assertIn("error", response.json())
        self.chat.assert_not_called()

    async def test_json_required_behind_a_gateway_prefix(self):
        gateway = FastAPI()
        gateway.mount("/api", inference.app)
        transport = httpx.ASGITransport(app=gateway)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as api:
            response = await api.post(
                "/api/v1/diagnose",
                headers={"Content-Type": "application/other+json"},
                json={"incident_id": "ob-001", "method": "B2"},
            )
        self.assertEqual(response.status_code, 415)
        self.chat.assert_not_called()

    async def test_slow_budget_storage_leaves_b1_available(self):
        started, release = threading.Event(), threading.Event()

        def wait_for_storage(run, *, deadline):
            started.set()
            release.wait(timeout=3)
            raise sqlite3.OperationalError("locked")

        self.chat.side_effect = wait_for_storage
        pending = asyncio.create_task(self.post("B2"))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            self.assertEqual((await self.post()).status_code, 200)
            self.assertFalse(pending.done())
        finally:
            release.set()
        self.assertEqual((await pending).status_code, 503)

    async def test_busy_model_leaves_b1_available(self):
        with patch.object(inference, "MODEL", asyncio.Semaphore(1)):
            async with inference.MODEL:
                for method in ("agent", "B2"):
                    response = await self.post(method)
                    self.assertEqual(response.status_code, 429)
                    self.assertIn("retry-after", response.headers)
                report = (await self.post()).json()
        self.chat.assert_not_called()
        self.assertEqual(report["prediction"]["service"], "cart")
        self.assertEqual(
            set(report["prediction"]),
            {"status", "service", "fault", "alternatives", "evidence"},
        )
        self.assertIn("M01", report["observations"])
        self.assertIn("cart", report["markdown"])
        self.assertNotIn("tool_trace", report["prediction"])
        self.assertNotIn("calls", report)
        stored = storage.WORK / f"{report['run']}.json"
        self.assertIn("tool_trace", json.loads(stored.read_text())["prediction"])

    async def test_raw_model_output_stays_private(self):
        prediction = {
            "status": "partial",
            "service": "cart",
            "fault": "cpu",
            "checks": [],
            "explanation": "",
            "alternatives": [],
            "evidence": [],
            "raw_report": "private",
            "tool_trace": [],
        }
        with patch(
            "mlsd_2026.diagnosis.agent.run_model", return_value=(prediction, [])
        ):
            response = await self.post("B2")
        self.assertEqual(response.status_code, 200)
        report = response.json()
        self.assertNotIn("raw_report", report["prediction"])
        log = json.loads(storage.report_path(report["run"]).read_text())
        self.assertEqual(log["prediction"]["raw_report"], "private")

    async def test_client_setup_failure_is_logged_without_private_details(self):
        self.chat.side_effect = FileNotFoundError("private certificate path")
        response = await self.post("B2")
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("private", response.text)
        log = json.loads(storage.report_path(response.json()["run"]).read_text())
        self.assertEqual(log["prediction"]["error"], "FileNotFoundError")
        self.assertEqual(log["calls"], [])
