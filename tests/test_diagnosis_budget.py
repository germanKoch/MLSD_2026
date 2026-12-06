"""Check the shared project budget using mocked network responses."""

import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from mlsd_2026 import diagnosis_api as api


class BudgetTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(api, "WORK", Path(folder)))
        self.network = self.enterContext(patch.object(api, "request"))
        self.network.return_value = {"data": {"usage": 0.93717124}}
        self.chat = api.Chat("trial")
        self.network.reset_mock()

    def test_incomplete_charge_holds_reservation(self):
        self.network.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self.chat([])
        with self.assertRaises(api.BudgetError):
            self.chat([])
        self.network.assert_called_once()
        (call,) = self.chat.calls()
        self.assertIsNone(call["cost_usd"])
        self.assertGreater(call["reserved_usd"], 0)

    def test_local_and_remote_spending_and_per_case_limit(self):
        with api.database() as db:
            prior = db.execute("SELECT prior FROM budget").fetchone()[0]
            self.assertEqual(api.ARCHIVED_SPEND, prior)
        self.network.return_value = {"data": {"usage": 9.9999}}
        other = api.Chat("other")
        self.network.reset_mock()
        with self.assertRaises(api.BudgetError):
            other([])
        with (
            patch.object(api, "PROJECT_CAP", 20 * api.NANO),
            patch.object(api, "CASE_CAP", 10),
            self.assertRaises(api.BudgetError),
        ):
            self.chat([])
        self.network.assert_not_called()

    def test_parallel_runs_cannot_spend_the_same_reservation(self):
        self.network.return_value = {"data": {"usage": 9.9975}}
        other = api.Chat("other")
        reserved, release = threading.Event(), threading.Event()

        def paid(_, raw, timeout):
            with api.database() as db:
                row = db.execute("SELECT * FROM calls").fetchone()
            self.assertEqual(row["status"], "reserved")
            self.assertEqual(row["request"], raw.decode())
            reserved.set()
            release.wait(5)
            return {
                "provider": "OpenAI",
                "usage": {"cost": 0.001},
                "choices": [{"message": {"content": "done"}}],
            }

        self.network.side_effect = paid
        self.network.reset_mock()
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(self.chat, [])
            try:
                self.assertTrue(reserved.wait(5))
                with self.assertRaises(api.BudgetError):
                    other([])
            finally:
                release.set()
            self.assertEqual(first.result()["content"], "done")
        self.network.assert_called_once()
        (call,) = self.chat.calls()
        self.assertEqual(call["cost_usd"], 0.001)
        with api.database() as db:
            row = db.execute("SELECT request,response FROM calls").fetchone()
        self.assertEqual(json.loads(row["request"])["model"], api.MODEL)
        self.assertEqual(json.loads(row["response"])["usage"]["cost"], 0.001)
