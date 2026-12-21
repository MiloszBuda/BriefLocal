"""Async LLM client protocol, exceptions, and response sanitization helpers."""

from __future__ import annotations

import inspect
import re
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class _UnsetType:
    """Sentinel distinguishing an omitted optional override from explicit ``None``."""

    def __repr__(self) -> str:
        return "<UNSET>"


_UNSET = _UnsetType()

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


def has_unclosed_thinking_tag(text: str) -> bool:
    """Return True if ``text`` contains an opening ``<think>`` without a closing ``</think>``."""
    stripped_closed = _THINK_BLOCK_RE.sub("", text)
    return bool(_UNCLOSED_THINK_RE.search(stripped_closed))


def strip_thinking_tags(text: str) -> str:
    """Remove ``<think>...</think>`` reasoning blocks emitted by models like Qwen3."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def extract_json_payload(text: str) -> str:
    """Strip thinking tags and optional Markdown fences, isolating the JSON payload."""
    cleaned = strip_thinking_tags(text)
    if not cleaned and has_unclosed_thinking_tag(text):
        raise ValueError("Response truncated inside an unclosed <think> block.")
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
        num_gpu: int | None | _UnsetType = _UNSET,
        num_thread: int | None = None,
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
        num_gpu: int | None | _UnsetType = _UNSET,
        num_thread: int | None = None,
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
        num_gpu: int | None | _UnsetType = _UNSET,
    ) -> list[list[float]]:
        """Compute embeddings for a batch of texts in a single batched request."""
        ...

    async def health_check(self) -> bool:
        """Return True if the local LLM backend is reachable and healthy."""
        ...

    async def list_models(self) -> list[str]:
        """Return names of locally installed models."""
        ...


def accepts_kwarg(fn: Any, kwarg: str) -> bool:
    """Return True if callable ``fn`` accepts keyword argument ``kwarg``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg:
            return True
    return False


async def invoke_chat_json[TModel: BaseModel](
    llm: LLMClient,
    messages: list[dict[str, str]],
    schema_model: type[TModel],
    *,
    temperature: float = 0.1,
    num_ctx: int | None = None,
    num_gpu: int | None | _UnsetType = _UNSET,
    num_thread: int | None = None,
    num_predict: int | None = None,
    model: str | None = None,
    think: bool | None = None,
) -> TModel:
    """Invoke ``llm.chat_json`` safely with optional ``num_gpu`` / ``num_thread`` forwarding."""
    kwargs: dict[str, Any] = {
        "temperature": temperature,
        "num_ctx": num_ctx,
        "model": model,
    }
    if think is not None:
        kwargs["think"] = think
    if num_gpu is not _UNSET:
        kwargs["num_gpu"] = num_gpu
    if num_predict is not None:
        kwargs["num_predict"] = num_predict
    if num_thread is not None and accepts_kwarg(llm.chat_json, "num_thread"):
        kwargs["num_thread"] = num_thread
    return await llm.chat_json(messages, schema_model, **kwargs)


async def invoke_embed_batch(
    llm: LLMClient,
    texts: list[str],
    *,
    model: str | None = None,
    num_gpu: int | None | _UnsetType = _UNSET,
) -> list[list[float]]:
    """Invoke ``llm.embed_batch`` forwarding ``num_gpu`` when supported by the client."""
    if num_gpu is not _UNSET and accepts_kwarg(llm.embed_batch, "num_gpu"):
        return await llm.embed_batch(texts, model=model, num_gpu=num_gpu)
    return await llm.embed_batch(texts, model=model)
