"""Offline checks for the shared spending limit and durable billing evidence."""

import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from experiments.diagnosis import api

MODEL = "openai/model"
MESSAGES = [{"role": "user", "content": "Check the available observations"}]


def metadata(path, *args, **kwargs):
    if path == "/key":
        return {"data": {"usage": 0.93717124, "limit_remaining": 49.0}}
    if path == "/models":
        return {
            "data": [
                {
                    "id": MODEL,
                    "canonical_slug": MODEL,
                    "endpoints": ["/api/v1/chat/completions"],
                }
            ]
        }
    if path.endswith("/endpoints"):
        return {
            "data": {
                "endpoints": [
                    {
                        "tag": "openai",
                        "provider_name": "OpenAI",
                        "status": 0,
                        "pricing": {"prompt": "0.000001", "completion": "0.000005"},
                        "max_completion_tokens": 2000,
                        "context_length": 128000,
                        "supported_parameters": ["tools", "max_tokens"],
                    }
                ]
            }
        }
    raise AssertionError("Metadata setup must make no paid calls")


def answer():
    return {
        "provider": "OpenAI",
        "id": "synthetic",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "answer"},
            }
        ],
        "usage": {
            "cost": 0.0002,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "completion_tokens_details": {"reasoning_tokens": 5},
        },
    }


class CostLedgerTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(api, "ROOT", Path(folder)))
        self.enterContext(patch.object(api, "OLD_DB", Path(folder) / "none"))
        with patch.object(api, "request", side_effect=metadata):
            self.spec = api.setup([MODEL])[MODEL]

    def chat(self, run="trial"):
        return api.Chat(run, MODEL, self.spec, max_tokens=600)

    def test_request_persisted_before_network_and_replay_is_free(self):
        def paid(path, payload, timeout):
            with api.database() as db:
                call = db.execute("SELECT * FROM calls").fetchone()
            self.assertEqual("reserved", call["status"])
            self.assertEqual(payload, json.loads(call["payload"]))
            return answer()

        a = self.chat()
        with patch.object(api, "request", side_effect=paid) as provider:
            self.assertEqual(a(MESSAGES)["content"], "answer")
            self.assertEqual(self.chat()(MESSAGES)["content"], "answer")
            self.assertEqual(provider.call_count, 1)
        self.assertEqual(a.summary()["reasoning_tokens"], 5)
        self.assertEqual(api.totals()["total_bound"], 0.93737124)

    def test_unknown_charge_held_and_never_retried(self):
        with patch.object(api, "request", side_effect=TimeoutError) as provider:
            with self.assertRaises(TimeoutError):
                self.chat()(MESSAGES)
            with self.assertRaises(api.BudgetError):
                self.chat()(MESSAGES)
            self.assertEqual(provider.call_count, 1)
        self.assertEqual(api.totals()["unknown"], 1)
        self.assertGreater(api.totals()["reserved"], 0)

    def test_concurrent_runs_cannot_spend_another_reservation(self):
        reserved, release = threading.Event(), threading.Event()

        def paid(*args, **kwargs):
            reserved.set()
            release.wait(4)
            return answer()

        # Leave room for one call with its conservative ~0.005 USD bound.
        with api.database() as db:
            db.execute("UPDATE budget SET prior=?", (api.CAP - 6_000_000,))
        with (
            patch.object(api, "request", side_effect=paid) as provider,
            ThreadPoolExecutor(2) as pool,
        ):
            first = pool.submit(self.chat("one"), MESSAGES)
            try:
                self.assertTrue(reserved.wait(3))
                with self.assertRaises(api.BudgetError):
                    self.chat("two")(MESSAGES)
            finally:
                release.set()
            first.result()
            self.assertEqual(provider.call_count, 1)
        self.assertLessEqual(api.totals()["total_bound"], 10)

    def test_trial_cap_and_unpriced_inputs_never_reach_provider(self):
        with (
            patch.object(api, "request") as provider,
            patch.object(api, "TRIAL_CAP", 100),
        ):
            with self.assertRaises(api.BudgetError):
                self.chat()(MESSAGES)
            with self.assertRaises(ValueError):
                self.chat()(MESSAGES, [{"type": "web_search"}])
            provider.assert_not_called()
