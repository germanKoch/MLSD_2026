import json
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from mlsd_2026 import storage
from mlsd_2026.diagnosis.facade import DiagnosisFacade
from mlsd_2026.diagnosis.service import diagnose
from mlsd_2026.llm import client, ledger
from mlsd_2026.messaging import repository


class FacadeTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cases = root / "cases"
        self.cases.mkdir()
        self.enterContext(patch.object(storage, "WORK", root / "reports"))
        self.chat = self.enterContext(patch.object(client, "Chat"))
        self.window = self.cases / "ob-001.json"
        self.case = {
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
        self.window.write_text(json.dumps(self.case))
        self.facade = DiagnosisFacade(self.cases)

    def send(self, method="B1", incident_id="ob-001", key=None, **extra):
        key = key or str(uuid4())
        body = dict(request_id=key, incident_id=incident_id, method=method, **extra)
        return self.facade.handle(key.encode(), json.dumps(body).encode())

    def test_only_matching_local_windows_can_be_read(self):
        (self.cases / "wrong.json").write_bytes(self.window.read_bytes())
        (self.cases / "link.json").symlink_to(self.window)
        for case, error in [
            ("../outside", "invalid_request"),
            ("missing", "unknown_incident"),
            ("link", "unknown_incident"),
            ("wrong", "unavailable_window_or_storage"),
        ]:
            with self.subTest(case=case):
                self.assertEqual(self.send("B2", case).error, error)
        self.assertEqual(self.send(path="other").error, "invalid_request")
        self.assertEqual(self.send("unknown").error, "invalid_request")
        self.chat.assert_not_called()

    def test_invalid_messages_never_reach_model(self):
        key = str(uuid4()).encode()
        valid = json.dumps(
            dict(request_id=str(uuid4()), incident_id="ob-001", method="B2")
        ).encode()
        for k, body in [
            (None, valid),
            (b"\xff", valid),
            (key, valid),
            (key, None),
            (key, b"{"),
            (key, b"\xff"),
        ]:
            reply = self.facade.handle(k, body)
            self.assertEqual(reply.error, "invalid_request")
            self.assertEqual(
                str(reply.request_id) if reply.request_id else None,
                key.decode() if k == key else None,
            )
        self.chat.assert_not_called()

    def test_missing_source_blocks_model_but_not_baseline(self):
        del self.case["traces"]
        self.window.write_text(json.dumps(self.case))
        self.assertEqual(self.send("B2").error, "unavailable_window_or_storage")
        self.assertEqual(self.send().result.prediction.service, "cart")
        self.chat.assert_not_called()

    def test_local_diagnosis_needs_evidence(self):
        self.case["metrics"] = []
        self.window.write_text(json.dumps(self.case))
        report = self.send().result
        self.assertEqual(report.prediction.status, "abstain")
        self.assertIsNone(report.prediction.fault)
        self.assertEqual(report.observations, {})

    def test_completed_and_published_replay_without_window(self):
        key = str(uuid4())
        reply = self.send(key=key)
        self.assertEqual(reply.status, "completed")
        self.assertEqual(reply.result.prediction.service, "cart")
        self.assertIn("M01", reply.result.observations)
        self.assertIn("cart", reply.result.markdown)
        self.window.unlink()
        self.facade = DiagnosisFacade(self.cases)
        self.assertEqual(self.send(key=key).payload(), reply.payload())
        repository.published([reply])
        self.assertEqual(self.send(key=key).payload(), reply.payload())
        self.assertEqual(self.send("agent", key=key).error, "request_conflict")
        self.assertEqual(
            self.send(incident_id="other", key=key).error, "request_conflict"
        )
        self.chat.assert_not_called()

    def test_concurrent_duplicates_share_one_run(self):
        key = str(uuid4())
        with patch("mlsd_2026.diagnosis.facade.diagnose", wraps=diagnose) as run:
            with ThreadPoolExecutor(max_workers=4) as pool:
                replies = list(pool.map(lambda _: self.send(key=key), range(8)))
            run.assert_called_once()
        self.assertEqual(len({r.result.run for r in replies}), 1)

    def test_batch_keeps_key_order_and_runs_distinct_keys_in_parallel(self):
        first, other = uuid4(), uuid4()

        def record(key, incident):
            body = dict(request_id=str(key), incident_id=incident, method="B1")
            return str(key).encode(), json.dumps(body).encode()

        records = [
            record(first, "ob-001"),
            record(first, "ob-002"),
            record(other, "ob-001"),
            record(first.hex, "ob-001"),
        ]
        started = threading.Barrier(2, timeout=3)
        handle = self.facade.handle

        def synchronized(key, payload):
            if (key, payload) in (records[0], records[2]):
                started.wait()
            return handle(key, payload)

        with (
            patch.object(self.facade, "handle", side_effect=synchronized),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            original, conflict, independent, replay = self.facade.handle_batch(
                pool, records
            )

        self.assertEqual(original.result.id, "ob-001")
        self.assertEqual(conflict.error, "request_conflict")
        self.assertEqual(independent.request_id, other)
        self.assertEqual(replay, original)

    def test_independent_requests_run_in_parallel(self):
        started, release = threading.Event(), threading.Event()

        def wait_for_storage(run, *, deadline):
            started.set()
            release.wait(timeout=3)
            raise FileNotFoundError("private certificate path")

        self.chat.side_effect = wait_for_storage
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = pool.submit(self.send, "B2")
            try:
                self.assertTrue(started.wait(2))
                self.assertEqual(
                    pool.submit(self.send).result(timeout=2).status, "completed"
                )
                self.assertFalse(pending.done())
            finally:
                release.set()
        reply = pending.result()
        self.assertEqual(reply.status, "failed")
        self.assertEqual(reply.error, "model_error")
        self.assertNotIn("private", reply.payload())
        self.assertEqual(self.send("B2", key=str(reply.request_id)), reply)
        self.chat.assert_called_once()

    def test_model_and_agent_keep_private_fields_out_of_recovered_response(self):
        prediction = dict(
            status="ok",
            service="cart",
            fault="cpu",
            alternatives=[],
            evidence=["M01"],
            raw_report="private",
            tool_trace=[
                {
                    "tool": "query_metrics",
                    "observation": {"records": self.case["metrics"]},
                }
            ],
        )
        for method in ["B2", "agent"]:
            key = str(uuid4())
            with patch(
                "mlsd_2026.diagnosis.agent.run_model", return_value=(prediction, [])
            ) as model:
                with patch.object(
                    repository, "save", side_effect=sqlite3.OperationalError
                ):
                    with self.assertRaises(sqlite3.OperationalError):
                        self.send(method, key=key)
                self.facade = DiagnosisFacade(self.cases)
                reply = self.send(method, key=key)
                model.assert_awaited_once()
            self.assertEqual(reply.status, "completed")
            self.assertIn("M01", reply.result.observations)
            public = json.loads(reply.payload())["result"]
            self.assertNotIn("calls", public)
            self.assertNotIn("raw_report", public["prediction"])
            self.assertNotIn("tool_trace", public["prediction"])
            self.assertIn("private", storage.report_path(reply.result.run).read_text())

    def test_restart_before_model_call_resumes_processing(self):
        key = str(uuid4())
        with patch("mlsd_2026.diagnosis.facade.diagnose", side_effect=SystemExit):
            with self.assertRaises(SystemExit):
                self.send("B2", key=key)
        self.facade = DiagnosisFacade(self.cases)
        self.chat.side_effect = RuntimeError()
        self.send("B2", key=key)
        self.chat.assert_called_once()

    def test_restart_after_reservation_never_repeats_payment(self):
        def interrupted(run, *, deadline):
            ledger.initialize()
            ledger.reconcile(0)
            ledger.reserve(run, 10, b"{}")
            raise SystemExit

        self.chat.side_effect = interrupted
        key = str(uuid4())
        with self.assertRaises(SystemExit):
            self.send("B2", key=key)
        self.facade = DiagnosisFacade(self.cases)
        self.assertEqual(self.send("B2", key=key).error, "interrupted")
        self.chat.assert_called_once()

    def test_budget_database_failure_is_local_to_one_request(self):
        self.chat.side_effect = sqlite3.OperationalError("locked")
        self.assertEqual(self.send("B2").error, "unavailable_window_or_storage")
        self.assertEqual(self.send().status, "completed")

    def test_recovery_rejects_an_unrelated_saved_report(self):
        key = str(uuid4())
        with patch.object(repository, "save", side_effect=sqlite3.OperationalError):
            with self.assertRaises(sqlite3.OperationalError):
                self.send(key=key)
        saved = next(storage.WORK.glob("*.json"))
        saved.write_text(json.dumps({**json.loads(saved.read_text()), "id": "other"}))
        self.facade = DiagnosisFacade(self.cases)
        self.assertEqual(self.send(key=key).error, "invalid_report")

    def test_deadline_is_a_failure_with_a_report(self):
        with patch.object(client, "DEADLINE", 0):
            reply = self.send()
        self.assertEqual(reply.status, "failed")
        self.assertEqual(reply.error, "over_limit")
        self.assertEqual(reply.result.prediction.status, "over_limit")
