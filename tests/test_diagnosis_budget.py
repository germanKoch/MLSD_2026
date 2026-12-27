"""Exercise the shared ledger through the OpenAI SDK without making network requests."""

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx2 as httpx

from mlsd_2026 import storage
from mlsd_2026.llm import client, ledger


class BudgetTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(storage, "WORK", Path(folder)))
        self.enterContext(patch.dict(os.environ, OPENROUTER_API_KEY="offline"))
        self.usage = 0.93717124
        self.paid_calls = 0

    async def open_chat(self, name, paid=None):
        async def handler(request):
            if request.url.path.endswith("/key"):
                return httpx.Response(200, json={"data": {"usage": self.usage}})
            self.paid_calls += 1
            if paid is None:
                self.fail("Unexpected paid request")
            return await paid(request)

        return await self.enterAsyncContext(
            client.Chat(name, transport=httpx.MockTransport(handler))
        )

    async def ask(self, chat):
        return await chat.client.chat.completions.create(
            model=client.MODEL,
            messages=[],
            max_tokens=client.MAX_OUTPUT,
            extra_body={"provider": client.PROVIDER},
        )

    async def test_incomplete_charge_holds_reservation(self):
        async def interrupted(_):
            raise TimeoutError("Interrupted request")

        chat = await self.open_chat("trial", interrupted)
        with self.assertRaises(TimeoutError):
            await self.ask(chat)
        with self.assertRaises(ledger.BudgetError):
            await self.ask(chat)
        self.assertEqual(self.paid_calls, 1)
        self.assertEqual(chat.call_count, 1)
        (call,) = chat.calls()
        self.assertIsNone(call["cost_usd"])
        self.assertGreater(call["reserved_usd"], 0)

    async def test_deadline_during_reservation_does_not_send_or_charge(self):
        chat = await self.open_chat("trial")
        reserve = ledger.reserve

        def delayed(*args):
            call = reserve(*args)
            chat.deadline = 0
            return call

        with patch.object(ledger, "reserve", delayed), self.assertRaises(TimeoutError):
            await self.ask(chat)
        self.assertEqual(self.paid_calls, 0)
        self.assertEqual(chat.calls()[0]["cost_usd"], 0)

    async def test_local_and_remote_spending_and_per_case_limit(self):
        chat = await self.open_chat("trial")
        with ledger.database() as db:
            prior = db.execute("SELECT prior FROM budget").fetchone()[0]
        self.assertEqual(ledger.ARCHIVED_SPEND, prior)
        self.usage = 9.9999
        other = await self.open_chat("other")
        with self.assertRaises(ledger.BudgetError):
            await self.ask(other)
        with (
            patch.object(ledger, "PROJECT_CAP", 20 * ledger.NANO),
            patch.object(ledger, "CASE_CAP", 10),
            self.assertRaises(ledger.BudgetError),
        ):
            await self.ask(chat)
        self.assertEqual(self.paid_calls, 0)

    async def test_wrong_provider_charge_is_kept_and_stops_future_calls(self):
        async def wrong_provider(_):
            return httpx.Response(
                200, json={"provider": "Other", "usage": {"cost": 0.0001}}
            )

        chat = await self.open_chat("trial", wrong_provider)
        with self.assertRaises(ledger.BudgetError):
            await self.ask(chat)
        other = await self.open_chat("other")
        with self.assertRaises(ledger.BudgetError):
            await self.ask(other)
        self.assertEqual(self.paid_calls, 1)
        (call,) = chat.calls()
        self.assertEqual(
            (call["status"], call["cost_usd"]), ("billing_mismatch", 0.0001)
        )

    async def test_parallel_runs_cannot_spend_the_same_reservation(self):
        reserved, release = asyncio.Event(), asyncio.Event()

        async def reply(request):
            with ledger.database() as db:
                row = db.execute("SELECT * FROM calls").fetchone()
            self.assertEqual(row["status"], "reserved")
            self.assertEqual(row["request"], request.content.decode())
            reserved.set()
            await release.wait()
            return httpx.Response(
                200,
                json={
                    "id": "test",
                    "object": "chat.completion",
                    "created": 1,
                    "model": client.MODEL,
                    "provider": "OpenAI",
                    "usage": {"cost": 0.001},
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "done"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        self.usage = 9.9975
        chat = await self.open_chat("trial", reply)
        other = await self.open_chat("other")
        first = asyncio.create_task(self.ask(chat))
        try:
            await asyncio.wait_for(reserved.wait(), timeout=3)
            with self.assertRaises(ledger.BudgetError):
                await self.ask(other)
        finally:
            release.set()
        result = await first
        self.assertEqual(result.choices[0].message.content, "done")
        self.assertEqual(self.paid_calls, 1)
        (call,) = chat.calls()
        self.assertEqual(call["cost_usd"], 0.001)
        with ledger.database() as db:
            row = db.execute("SELECT request,response FROM calls").fetchone()
        self.assertEqual(json.loads(row["request"])["model"], client.MODEL)
        self.assertEqual(json.loads(row["response"])["usage"]["cost"], 0.001)
