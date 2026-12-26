"""Client for OpenAI-compatible chat APIs, with fallback between models.

Free tiers limit each model separately, so when one is rate limited the next takes over.
"""

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

import backend.config  # noqa: F401  (loads .env)

log = logging.getLogger("genie.llm")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
MAX_WAIT_SECONDS = 40  # longest pause for a rate limit to clear before giving up


class LLMUnavailable(Exception):
    """No configured model can answer right now."""


@dataclass
class Model:
    name: str
    url: str
    key: str
    ready_at: float = 0.0  # monotonic time at which a rate limit clears


@dataclass
class Reply:
    """One completed model response."""

    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    waited_seconds: float = 0.0


def models_from_env() -> list[Model]:
    """Models in the order they should be tried."""
    models = []
    if key := os.getenv("GROQ_API_KEY", "").strip():
        names = os.getenv("GROQ_MODELS") or "openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b"
        models += [Model(n.strip(), GROQ_URL, key) for n in names.split(",") if n.strip()]
    if key := os.getenv("GEMINI_API_KEY", "").strip():
        models.append(Model(os.getenv("GEMINI_MODEL") or "gemini-flash-latest", GEMINI_URL, key))
    return models


class _TryNext(Exception):
    """This model failed; `cooldown` says how long to leave it alone."""

    def __init__(self, reason: str, cooldown: float) -> None:
        super().__init__(reason)
        self.cooldown = cooldown


class LLM:
    def __init__(self, models: list[Model] | None = None) -> None:
        self.models = models_from_env() if models is None else models
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(45, connect=10))

    async def complete(
        self, messages: list[dict], tools: list[dict], *, require_tool: bool = False
    ) -> Reply:
        """Get one complete reply. Not streamed: the agent checks it before showing any of it."""
        waited = 0.0
        # Bounded by total waiting time, and by attempts in case a model fails instantly.
        for _ in range(5 * len(self.models)):
            now = time.monotonic()
            model = min(self.models, key=lambda m: max(m.ready_at - now, 0))  # ties keep order
            delay = model.ready_at - now
            if delay > 0:
                if waited + delay > MAX_WAIT_SECONDS:
                    break
                await asyncio.sleep(delay)
                waited += delay
            try:
                reply = await self._call(model, messages, tools, require_tool)
                reply.waited_seconds = waited
                return reply
            except _TryNext as error:
                log.warning("%s failed: %s", model.name, error)
                model.ready_at = time.monotonic() + error.cooldown
        raise LLMUnavailable("every configured model is rate limited or failing")

    async def _call(
        self, model: Model, messages: list[dict], tools: list[dict], require_tool: bool
    ) -> Reply:
        payload: dict[str, Any] = {
            "model": model.name, "messages": messages, "temperature": 0.2, "max_tokens": 600,
        }
        if tools:
            payload |= {"tools": tools, "tool_choice": "required" if require_tool else "auto"}
        if "gpt-oss" in model.name:
            payload |= {"reasoning_effort": "low", "include_reasoning": False}
        elif "qwen" in model.name:
            payload |= {"reasoning_effort": "none"}

        try:
            response = await self._http.post(
                model.url, json=payload, headers={"Authorization": f"Bearer {model.key}"}
            )
            if response.status_code != 200:
                raise _TryNext(
                    f"HTTP {response.status_code} {response.text[:300]}", _cooldown(response)
                )
            data = response.json()
            message, usage = data["choices"][0]["message"], data.get("usage") or {}
        except (httpx.HTTPError, ValueError, LookupError) as error:
            raise _TryNext(repr(error), 5) from error

        reply = Reply(
            text=_plain(message.get("content") or ""), model=model.name,
            tool_calls=[
                {"id": call["id"], "type": "function", "function": {
                    "name": call["function"]["name"],
                    "arguments": call["function"].get("arguments") or "{}",
                }}
                for call in message.get("tool_calls") or []
            ],
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )
        if not reply.text and not reply.tool_calls:
            raise _TryNext("empty reply", 1)
        return reply


def _plain(text: str) -> str:
    """Drop leaked reasoning, and the exotic spaces and hyphens that break name matching."""
    text = text.rpartition("</think>")[2]
    return re.sub(r"[\u00a0\u2007\u2009\u202f]", " ", text).replace("\u2011", "-").strip()


def _cooldown(response: httpx.Response) -> float:
    """How long to avoid a model after an HTTP error."""
    if response.status_code == 429:
        try:
            return float(response.headers.get("retry-after", 20)) + 0.5
        except ValueError:
            return 20
    if response.status_code in (401, 403, 404):
        return 3600  # wrong key or retired model: waiting will not help
    return 2
