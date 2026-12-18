"""One OpenAI SDK client per incident, shared by B2 and the agent."""

import asyncio
import json
import os
import time

import httpx2 as httpx
from dotenv import dotenv_values
from openai import AsyncOpenAI

from . import ledger
from .ledger import BudgetError

BASE = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-4.1-mini"
DEADLINE = 120
INPUT_RATE, OUTPUT_RATE, MAX_OUTPUT = 400, 1600, 720
PROVIDER = {
    "only": ["openai"],
    "allow_fallbacks": False,
    "require_parameters": True,
    "max_price": {
        "prompt": INPUT_RATE / 1000,
        "completion": OUTPUT_RATE / 1000,
        "request": 0,
    },
}


def api_key() -> str:
    if key := os.getenv("OPENROUTER_API_KEY"):
        return key
    env = dotenv_values(".env", interpolate=False)
    key = (
        env.get("OPENROUTER_API_KEY")
        or os.getenv("OPENROUTER_KEY")
        or env.get("OPENROUTER_KEY")
    )
    if key:
        return key
    raise RuntimeError("Missing OpenRouter key")


def text_only(content):
    if content is None or isinstance(content, str):
        return True
    return isinstance(content, list) and all(
        part.get("type") == "text" for part in content
    )


def cost_bound(raw: bytes) -> int:
    payload = json.loads(raw)
    output = payload.get("max_completion_tokens", payload.get("max_tokens"))
    if (
        payload.get("model") != MODEL
        or payload.get("provider") != PROVIDER
        or output != MAX_OUTPUT
        or payload.get("n", 1) != 1
        or payload.get("stream")
    ):
        raise BudgetError("Request outside the pinned model, provider or token limits")

    messages = payload["messages"]
    if not all(text_only(message.get("content")) for message in messages):
        raise ValueError("Only text observations are supported")
    tools = payload.get("tools") or []
    if any(tool.get("type") != "function" for tool in tools):
        raise ValueError("Only local function tools are supported")
    # UTF-8 bytes conservatively bound text tokens; allow for provider framing.
    prompt = len(raw) + 1024 + 96 * (len(messages) + len(tools))
    return prompt * INPUT_RATE + (output + 32) * OUTPUT_RATE


class Chat(httpx.AsyncClient):
    """Reserve the cost of the exact HTTP request before the SDK sends it."""

    def __init__(self, run: str, *, deadline: float | None = None, transport=None):
        self.run = run
        self.deadline = time.monotonic() + DEADLINE if deadline is None else deadline
        self.call_count = 0
        ledger.initialize()
        super().__init__(transport=transport or httpx.AsyncHTTPTransport(), timeout=60)

    async def __aenter__(self):
        await super().__aenter__()
        try:
            self.client = AsyncOpenAI(
                api_key=api_key(), base_url=BASE, http_client=self, max_retries=0
            )
            key = await self.client.get("/key", cast_to=dict, options={"timeout": 25})
            ledger.reconcile(ledger.nanos(key["data"]["usage"]))
        except BaseException:
            await self.aclose()
            raise
        return self

    def calls(self):
        return ledger.calls(self.run)

    async def send(self, request, **kwargs):
        kwargs["follow_redirects"] = False
        if request.method == "GET" and str(request.url) == BASE + "/key":
            return await super().send(request, **kwargs)
        if request.method != "POST" or str(request.url) != BASE + "/chat/completions":
            raise ValueError("Unsupported OpenRouter endpoint")
        started = time.monotonic()
        if started >= self.deadline:
            raise TimeoutError("Incident deadline")
        bound = cost_bound(request.content)
        call = ledger.reserve(self.run, bound, request.content)
        self.call_count += 1
        body, actual = None, None
        try:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                actual = 0
                raise TimeoutError("Incident deadline")
            async with asyncio.timeout(min(60, remaining)):
                response = await super().send(request, **kwargs)
                await response.aread()
            body = response.text
            body = json.loads(body)
            if response.is_error and (
                not isinstance(body, dict) or "cost" not in (body.get("usage") or {})
            ):
                status = f"HTTP {response.status_code}"
                return response
            actual = ledger.nanos(body["usage"]["cost"])
            if actual > bound or body.get("provider") != "OpenAI":
                raise BudgetError("Charge or provider outside the verified bound")
            status = "charged"
            return response
        except BaseException as exc:
            status = (
                "billing_mismatch"
                if isinstance(exc, BudgetError)
                else type(exc).__name__
            )
            raise
        finally:
            ledger.settle(call, actual, status, body, time.monotonic() - started)
