import json
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi import Response

from mlsd_2026 import inference, storage
from mlsd_2026.diagnosis.facade import DiagnosisFacade
from mlsd_2026.diagnosis.models import DiagnosisResponse
from mlsd_2026.diagnosis.service import diagnose
from mlsd_2026.llm import client, ledger
from mlsd_2026.messaging import consumer, repository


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

    def test_health_needs_one_readable_matching_window(self):
        self.enterContext(patch.object(inference, "CASES", self.cases))
        worker = Mock()
        worker.ready.return_value = True
        self.enterContext(
            patch.object(inference.app.state, "worker", worker, create=True)
        )
        (self.cases / "wrong.json").write_bytes(self.window.read_bytes())
        target = self.cases / "other"
        target.write_bytes(self.window.read_bytes())
        self.window.unlink()
        self.window.symlink_to(target)

        def check(ready):
            response = Response()
            self.assertEqual(inference.health(response), {"ready": ready})
            self.assertEqual(response.status_code, 200 if ready else 503)

        check(False)
        self.window.unlink()
        for bad in ["{", "{}", json.dumps({**self.case, "metrics": [{}]})]:
            self.window.write_text(bad)
            check(False)
        self.window.write_bytes(target.read_bytes())
        check(True)
        worker.ready.return_value = False
        check(False)
        self.chat.assert_not_called()

    def test_mount_or_window_failure_allows_retry_with_same_id(self):
        for failure in ("mount", "json"):
            with self.subTest(failure=failure):
                key = str(uuid4())
                offline = self.cases.with_name("offline")
                if failure == "mount":
                    self.cases.rename(offline)
                else:
                    self.window.write_text("{")
                reply = self.send(key=key)
                self.assertEqual(reply.error, "unavailable_window_or_storage")
                repository.published([reply])
                if failure == "mount":
                    offline.rename(self.cases)
                else:
                    self.window.write_text(json.dumps(self.case))
                self.assertEqual(self.send(key=key).status, "completed")

    def worker_with_messages(self, records):
        self.enterContext(patch.object(consumer, "producer"))
        worker = consumer.Worker(self.facade)
        worker.workers = 4
        messages = []
        for offset, (key, incident) in enumerate(records, start=10):
            msg = Mock()
            msg.error.return_value = None
            msg.partition.return_value = 0
            msg.offset.return_value = offset
            msg.key.return_value = str(key).encode()
            msg.value.return_value = json.dumps(
                dict(request_id=str(key), incident_id=incident, method="B1")
            ).encode()
            messages.append(msg)

        def read(count, timeout):
            result = messages[:count]
            del messages[:count]
            if not messages:
                worker.stop.set()
            return result

        reader = Mock()
        reader.consume.side_effect = read
        reader.commit.return_value = []
        return worker, reader

    def test_fast_replies_do_not_skip_slow_offsets_or_reorder_same_uuid(self):
        first, other = uuid4(), uuid4()
        worker, reader = self.worker_with_messages(
            [
                (first, "ob-001"),
                (first, "ob-002"),
                (other, "ob-001"),
                (first.hex, "ob-001"),
            ]
        )
        sent = []
        released = threading.Event()
        handle = self.facade.handle

        def slow_first(key, payload):
            if key == str(first).encode() and not released.wait(3):
                self.fail("Fast reply blocked by another UUID")
            return handle(key, payload)

        def publish(client, topic, records):
            for key, body in records:
                reply = DiagnosisResponse.model_validate_json(body)
                if reply.request_id == other:
                    released.set()
                sent.append(reply)

        with (
            patch.object(self.facade, "handle", side_effect=slow_first),
            patch.object(consumer, "publish", side_effect=publish),
            ThreadPoolExecutor(max_workers=4) as pool,
        ):
            worker.process(reader, pool, threading.Event())

        independent, original, conflict, replay = sent
        self.assertEqual(independent.request_id, other)
        self.assertEqual(original.result.id, "ob-001")
        self.assertEqual(conflict.error, "request_conflict")
        self.assertEqual(replay, original)
        committed = [
            c.kwargs["offsets"][0].offset for c in reader.commit.call_args_list
        ]
        self.assertEqual(committed, [10, 11, 13, 14])

    def test_free_slot_serves_next_request_while_slow_one_is_running(self):
        keys = [uuid4() for _ in range(3)]
        worker, reader = self.worker_with_messages([(key, "ob-001") for key in keys])
        worker.workers = 2
        last_sent = threading.Event()
        handle = self.facade.handle

        def wait_for_last(key, payload):
            if key == str(keys[0]).encode() and not last_sent.wait(3):
                self.fail("Free worker did not pick up a new request")
            return handle(key, payload)

        def publish(client, topic, records):
            for key, _ in records:
                if key == str(keys[-1]).encode():
                    last_sent.set()

        with (
            patch.object(self.facade, "handle", side_effect=wait_for_last),
            patch.object(consumer, "publish", side_effect=publish),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            worker.process(reader, pool, threading.Event())
        committed = [
            c.kwargs["offsets"][0].offset for c in reader.commit.call_args_list
        ]
        self.assertEqual(committed, [10, 10, 13])

    def test_no_commit_on_failed_delivery(self):
        key = uuid4()
        worker, reader = self.worker_with_messages([(key, "ob-001")])
        with (
            patch.object(consumer, "publish", side_effect=TimeoutError),
            ThreadPoolExecutor(max_workers=1) as pool,
            self.assertRaises(TimeoutError),
        ):
            worker.process(reader, pool, threading.Event())
        reader.commit.assert_not_called()
        with repository.database() as db:
            row = db.execute("SELECT status FROM requests").fetchone()
            self.assertEqual(row["status"], "completed")
        with patch("mlsd_2026.diagnosis.facade.diagnose") as model:
            self.assertEqual(self.send(key=str(key)).status, "completed")
            model.assert_not_called()

    def test_revocation_leaves_messages_for_new_owner(self):
        worker, reader = self.worker_with_messages([(uuid4(), "ob-001")])
        revoked = threading.Event()
        revoked.set()
        with ThreadPoolExecutor(max_workers=1) as pool:
            worker.process(reader, pool, revoked)
        reader.commit.assert_not_called()
        with repository.database() as db:
            self.assertIsNone(db.execute("SELECT * FROM requests").fetchone())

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
