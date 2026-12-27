"""Configurable OpenAI-compatible LLM backend for the MiniRAG reproduction.

Upstream MiniRAG hard-codes `gpt-4o-mini` in its OpenAI helper and uses a local
Hugging Face pipeline for its small-model experiments. This module replaces both
paths with one explicit, configurable backend so that indexing and QA always use
the same model and credentials.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

logger = logging.getLogger("minirag.api_llm")

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_PROJECT_ROOT / ".env", override=False)

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen2.5-3b-instruct"


class OpenAICompatibleLLM:
    """Async callable compatible with MiniRAG's `llm_model_func` contract."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float = 120.0,
        max_retries: int = 4,
        usage_path: str | os.PathLike | None = None,
        tag: str = "",
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.model = model or os.getenv("LLM_MODEL", DEFAULT_MODEL)
        self.base_url = (
            base_url
            or os.getenv("LLM_BASE_URL")
            or os.getenv("OPENAI_API_BASE")
            or DEFAULT_BASE_URL
        )
        self.api_key = (
            api_key
            or os.getenv("LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )
        if not self.api_key:
            raise RuntimeError(
                "LLM_API_KEY is not set. Copy .env.example to .env, fill in your "
                "API key, and run the script from the repository root. Do not commit .env."
            )
        env_temp = os.getenv("LLM_TEMPERATURE")
        self.temperature = (
            temperature
            if temperature is not None
            else float(env_temp) if env_temp not in (None, "") else 0.0
        )
        env_max_tokens = os.getenv("LLM_MAX_TOKENS")
        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else int(env_max_tokens) if env_max_tokens not in (None, "") else 1024
        )
        self.max_retries = max_retries
        self.tag = tag
        self.extra_body = extra_body or {}
        self.usage_path = Path(usage_path) if usage_path else None
        if self.usage_path:
            self.usage_path.parent.mkdir(parents=True, exist_ok=True)
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout,
            max_retries=0,
        )
        self.usage: dict[str, int] = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    def _record_usage(self, response: Any, latency: float) -> None:
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(
            getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)
        )
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += prompt_tokens
        self.usage["completion_tokens"] += completion_tokens
        self.usage["total_tokens"] += total_tokens
        if self.usage_path:
            record = {
                "timestamp": time.time(),
                "model": self.model,
                "tag": self.tag,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "latency_s": round(latency, 3),
            }
            with self.usage_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    async def _create(self, **request_kwargs: Any) -> Any:
        last_error: Exception | None = None
        retryable_status = {408, 409, 429, 500, 502, 503, 504}
        for attempt in range(self.max_retries):
            try:
                return await self.client.chat.completions.create(**request_kwargs)
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_error = exc
            except APIStatusError as exc:
                if exc.status_code in retryable_status:
                    last_error = exc
                else:
                    raise
            if attempt < self.max_retries - 1:
                delay = min(2**attempt, 20)
                logger.warning(
                    "LLM API call failed (%s); retrying in %ss (%d/%d).",
                    type(last_error).__name__,
                    delay,
                    attempt + 1,
                    self.max_retries - 1,
                )
                await asyncio.sleep(delay)
        assert last_error is not None
        raise last_error

    async def __call__(
        self,
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> str:
        # Upstream passes cache handles (hashing_kv) and occasionally other
        # non-API keyword arguments. This backend does not use them.
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        for message in history_messages or []:
            if (
                isinstance(message, dict)
                and message.get("role")
                and message.get("content") is not None
            ):
                messages.append(
                    {"role": message["role"], "content": message["content"]}
                )
        messages.append({"role": "user", "content": prompt})

        request_kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.extra_body:
            request_kwargs["extra_body"] = self.extra_body
        started = time.perf_counter()
        response = await self._create(**request_kwargs)
        latency = time.perf_counter() - started
        self._record_usage(response, latency)
        if not response.choices:
            raise RuntimeError("LLM response has no choices")
        message = response.choices[0].message
        content = message.content
        if not content:
            # Reasoning-style endpoints may put text in a side channel.
            content = getattr(message, "reasoning_content", None) or ""
        return content


def make_api_llm(**kwargs: Any) -> OpenAICompatibleLLM:
    """Small factory used by the experiment scripts."""

    return OpenAICompatibleLLM(**kwargs)
