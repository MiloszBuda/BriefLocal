"""Async LLM client protocol, exceptions, and response sanitization helpers."""

from __future__ import annotations

import re
from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", flags=re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    flags=re.IGNORECASE | re.DOTALL,
)


class LLMError(RuntimeError):
    """Base error raised by LLM client implementations."""


class LLMConnectionError(LLMError):
    """Raised when the local Ollama server is unreachable or returns a transport error."""


class LLMValidationError(LLMError):
    """Raised when an LLM structured JSON response fails Pydantic validation even after retry."""


def strip_thinking_tags(text: str) -> str:
    """Remove ``<think>...</think>`` reasoning blocks emitted by models like Qwen3."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def extract_json_payload(text: str) -> str:
    """Strip thinking tags and optional Markdown fences, isolating the JSON payload."""
    cleaned = strip_thinking_tags(text)
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    if cleaned.startswith("{") or cleaned.startswith("["):
        return cleaned

    first_obj = cleaned.find("{")
    first_arr = cleaned.find("[")
    candidates = [idx for idx in (first_obj, first_arr) if idx != -1]
    if not candidates:
        return cleaned

    start = min(candidates)
    open_ch = cleaned[start]
    close_ch = "}" if open_ch == "{" else "]"
    end = cleaned.rfind(close_ch)
    if end > start:
        return cleaned[start : end + 1].strip()
    return cleaned[start:].strip()


@runtime_checkable
class LLMClient(Protocol):
    """Abstract async interface for local chat inference and batch embeddings."""

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        schema_model: type[T],
        *,
        temperature: float = 0.1,
        num_ctx: int | None = None,
        num_gpu: int | None = None,
        num_predict: int | None = None,
        model: str | None = None,
        think: bool | None = None,
    ) -> T:
        """Send chat messages and parse a strictly validated Pydantic response."""
        ...

    async def chat_text(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        num_ctx: int | None = None,
        num_gpu: int | None = None,
        num_predict: int | None = None,
        model: str | None = None,
        think: bool | None = None,
    ) -> str:
        """Send chat messages and return plain text with reasoning tags stripped."""
        ...

    async def embed_batch(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        """Compute embeddings for a batch of texts in a single batched request."""
        ...

    async def health_check(self) -> bool:
        """Return True if the local LLM backend is reachable and healthy."""
        ...

    async def list_models(self) -> list[str]:
        """Return names of locally installed models."""
        ...
