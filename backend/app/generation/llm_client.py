"""Small swappable LLM interface with disk caching, rate throttling, and fake client for tests."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class LLMError(RuntimeError):
    """Non-rate-limit LLM failure."""


class RateLimitError(LLMError):
    """Raised when the provider returns 429 / RESOURCE_EXHAUSTED."""


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM generation result."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    cached: bool = False


class LLMClient(Protocol):
    """Minimal provider-agnostic interface for grounded generation and rewriting."""

    model_name: str

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        response_mime_type: str | None = None,
    ) -> LLMResponse: ...


class FakeLLMClient:
    """Deterministic fake client for unit and API tests (never calls real APIs)."""

    def __init__(self, responses: list[str] | None = None, model_name: str = "fake-llm") -> None:
        self.model_name = model_name
        self._responses = list(responses or [])
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        response_mime_type: str | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "temperature": temperature,
                "response_mime_type": response_mime_type,
            }
        )
        if not self._responses:
            raise LLMError("FakeLLMClient ran out of queued responses")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResponse(
            text=item,
            input_tokens=max(1, len(prompt) // 4),
            output_tokens=max(1, len(item) // 4),
            model=self.model_name,
            cached=False,
        )


def list_gemini_models(api_key: str) -> list[str]:
    """List Gemini models supporting generateContent for the provided API key."""
    from google import genai

    client = genai.Client(api_key=api_key)
    names: list[str] = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if not actions or "generateContent" in actions:
            name = getattr(m, "name", "")
            if name:
                names.append(name)
    return sorted(names)


class GeminiClient:
    """Google GenAI SDK (`google-genai`) client with SHA-256 disk cache and rate throttling."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        *,
        cache_dir: Path | None = None,
        min_interval_s: float = 4.2,
        thinking_budget: int | None = 0,
        max_transient_retries: int = 2,
        backoff_base_s: float = 1.5,
    ) -> None:
        from google import genai

        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing")
        self.model_name = model_name
        self._client = genai.Client(api_key=api_key)
        self._cache_dir = cache_dir
        self._min_interval_s = max(0.0, min_interval_s)
        self._thinking_budget = thinking_budget
        self._max_transient_retries = max(0, max_transient_retries)
        self._backoff_base_s = max(0.0, backoff_base_s)
        self._lock = threading.Lock()
        self._last_call_ts = 0.0
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float,
        response_mime_type: str | None,
    ) -> Path | None:
        if self._cache_dir is None:
            return None
        payload = json.dumps(
            {
                "model": self.model_name,
                "system": system_prompt,
                "prompt": prompt,
                "temperature": temperature,
                "mime": response_mime_type or "",
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self._cache_dir / f"{digest}.json"

    def _throttle(self) -> None:
        if self._min_interval_s <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._min_interval_s - (now - self._last_call_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_call_ts = time.monotonic()

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        response_mime_type: str | None = None,
    ) -> LLMResponse:
        from google.genai import types

        cpath = self._cache_path(prompt, system_prompt, temperature, response_mime_type)
        if cpath is not None and cpath.exists():
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            return LLMResponse(
                text=cached["text"],
                input_tokens=int(cached.get("input_tokens", 0)),
                output_tokens=int(cached.get("output_tokens", 0)),
                model=self.model_name,
                cached=True,
            )

        cfg_kwargs: dict[str, object] = {
            "temperature": temperature,
            "system_instruction": system_prompt or None,
            "response_mime_type": response_mime_type or None,
        }
        if self._thinking_budget is not None and "2.5" in self.model_name:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=self._thinking_budget)
        cfg = types.GenerateContentConfig(**cfg_kwargs)
        resp = None
        last_exc: Exception | None = None
        last_is_rate_limit = False
        for attempt in range(self._max_transient_retries + 1):
            self._throttle()
            try:
                resp = self._client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=cfg,
                )
                break
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                msg_u = msg.upper()
                is_rate = "429" in msg or "RESOURCE_EXHAUSTED" in msg_u or "QUOTA" in msg_u
                is_transient = (
                    is_rate
                    or "503" in msg
                    or "UNAVAILABLE" in msg_u
                    or "DEADLINE_EXCEEDED" in msg_u
                    or "CONNECTION" in msg_u
                )
                last_is_rate_limit = is_rate
                if is_transient and attempt < self._max_transient_retries:
                    delay = self._backoff_base_s * (2**attempt)
                    if delay > 0:
                        time.sleep(delay)
                    continue
                if is_rate:
                    raise RateLimitError(f"Gemini rate limit / quota exceeded: {msg[:240]}") from exc
                raise LLMError(f"Gemini call failed: {msg[:240]}") from exc
        if resp is None:
            err_cls = RateLimitError if last_is_rate_limit else LLMError
            raise err_cls(f"Gemini call failed after retries: {last_exc}")

        text = resp.text or ""
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

        if cpath is not None:
            cpath.write_text(
                json.dumps(
                    {
                        "text": text,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "model": self.model_name,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        return LLMResponse(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            model=self.model_name,
            cached=False,
        )
