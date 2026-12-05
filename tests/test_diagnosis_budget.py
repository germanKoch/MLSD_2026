"""Exercise the API spending limits without making network requests."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mlsd_2026 import diagnosis_api as api


class OpenRouterBudgetTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(patch.stopall)
        patch.object(api, "WORK", Path(temp.name)).start()
        self.connection = api.database()
        self.addCleanup(self.connection.close)
        patch.object(api, "database", return_value=self.connection).start()
        api.initialize()
        self.price = {"prompt": 4e-7, "completion": 1.6e-6}

    def test_failed_request_keeps_reservation(self):
        chat = api.Chat("trial", "dev", "model", self.price)
        with patch.object(api, "request", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                chat([{"role": "user", "content": "test"}])
        amount, actual, status = self.connection.execute(
            "SELECT amount,actual,status FROM calls"
        ).fetchone()
        self.assertGreater(amount, 0)
        self.assertIsNone(actual)
        self.assertEqual(status, "TimeoutError")

    def test_spent_stage_stops_before_next_request(self):
        with api.database() as db:
            db.execute(
                "INSERT INTO calls(run, stage, amount) VALUES(?, ?, ?)",
                ("earlier", "test", api.LIMITS["test"]),
            )
        with patch.object(api, "request") as provider:
            with self.assertRaises(api.BudgetError):
                api.Chat("new", "test", "model", self.price)([])
            provider.assert_not_called()
