import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch
from uuid import uuid4

from mlsd_2026 import cli
from mlsd_2026.diagnosis.models import DiagnosisRequest
from mlsd_2026.messaging import kafka


class CliTest(unittest.TestCase):
    def setUp(self):
        self.key = str(uuid4())
        self.args = ["mlsd-2026", "ob-001", "--method", "B1", "--request-id", self.key]
        self.enterContext(patch.object(sys, "argv", self.args))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))
        self.consumer = self.enterContext(patch.object(kafka, "Consumer"))
        self.reader = self.consumer.return_value
        self.reader.list_topics.return_value.topics = {
            kafka.RESPONSES: Mock(partitions={0: None, 1: None})
        }
        self.reader.get_watermark_offsets.side_effect = [(0, 5), (1, 21)]
        self.enterContext(patch.object(cli, "producer"))
        self.publish = self.enterContext(patch.object(cli, "publish"))
        self.result = {
            "id": "ob-001",
            "method": "B1",
            "run": "run",
            "model": None,
            "input_sha256": "abc",
            "window": {},
            "observations": {},
            "prediction": {
                "status": "ok",
                "service": "cart",
                "fault": "cpu",
                "alternatives": [],
                "evidence": ["M01"],
            },
            "elapsed_s": 0.1,
            "cost_usd": 0,
            "unconfirmed_usd": 0,
            "tokens_in": 0,
            "tokens_out": 0,
        }

    def message(self, key, **body):
        msg = Mock()
        msg.error.return_value = None
        msg.key.return_value = key.encode()
        msg.value.return_value = json.dumps({"request_id": key, **body}).encode()
        return msg

    def test_submit_only_prints_uuid_after_acknowledgement(self):
        cli.main()
        self.consumer.assert_not_called()
        self.assertEqual(self.output.getvalue(), self.key + "\n")
        _, topic, [(key, body)] = self.publish.call_args.args
        self.assertEqual(topic, kafka.REQUESTS)
        self.assertEqual(key, self.key.encode())
        self.assertEqual(json.loads(body)["request_id"], self.key)

    def test_wait_starts_at_current_offsets_before_sending(self):
        self.args.append("--wait")

        def send(*args):
            (parts,) = self.reader.assign.call_args.args
            self.assertEqual(
                [(p.partition, p.offset) for p in parts], [(0, 5), (1, 21)]
            )

        self.publish.side_effect = send
        self.reader.poll.side_effect = [
            self.message(str(uuid4()), status="failed", error="unknown_incident"),
            self.message(self.key, status="completed", result=self.result),
        ]
        cli.main()
        self.assertIn("**cart** / cpu", self.output.getvalue())
        self.reader.close.assert_called_once()

    def test_failed_response_exits_nonzero(self):
        self.args.append("--wait")
        self.reader.poll.return_value = self.message(
            self.key, status="failed", error="request_conflict"
        )
        with self.assertRaises(SystemExit) as exc:
            cli.main()
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("request_conflict", self.errors.getvalue())
        self.reader.close.assert_called_once()

    def test_uncertain_delivery_keeps_original_uuid(self):
        self.publish.side_effect = TimeoutError("Kafka delivery timeout")
        with self.assertRaises(SystemExit):
            cli.main()
        self.assertEqual(self.output.getvalue(), "")
        self.assertIn(f"--request-id {self.key}", self.errors.getvalue())

    def test_timeout_preserves_uuid_and_closes_reader(self):
        self.args.extend(["--wait", "--timeout", "2"])
        self.reader.poll.return_value = None
        with (
            patch.object(cli, "monotonic", side_effect=[10, 11, 12]),
            self.assertRaises(SystemExit),
        ):
            cli.main()
        self.reader.close.assert_called_once()
        self.assertIn(f"--request-id {self.key}", self.errors.getvalue())

    def test_invalid_timeout_is_rejected_before_send(self):
        self.args.extend(["--wait", "--timeout", "nan"])
        with self.assertRaises(SystemExit):
            cli.main()
        self.publish.assert_not_called()

    def test_rejects_mismatched_or_incomplete_responses(self):
        request = DiagnosisRequest(
            request_id=self.key, method="B1", incident_id="ob-001"
        )
        for key, result in [
            (str(uuid4()), self.result),
            (self.key, {**self.result, "id": "ob-002"}),
            (self.key, {**self.result, "method": "agent"}),
            (self.key, None),
        ]:
            with self.assertRaises(ValueError):
                kafka.parse_response(
                    request,
                    self.message(key, status="completed", result=result).value(),
                )
