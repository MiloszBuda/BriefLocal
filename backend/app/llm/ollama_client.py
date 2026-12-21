"""Local-only async Ollama HTTP client with Pydantic validation and 1-shot JSON repair."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, TypeVar
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ValidationError

from backend.app.config import DEFAULT_EMBEDDING_MODEL, LOOPBACK_HOSTS, MODEL_PROFILES

from .client import (
    _UNSET,
    LLMConnectionError,
    LLMError,
    LLMValidationError,
    _UnsetType,
    extract_json_payload,
    has_unclosed_thinking_tag,
    strip_thinking_tags,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def _validate_loopback_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    hostname = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or hostname not in LOOPBACK_HOSTS:
        raise ValueError(
            "OllamaClient strictly enforces a local loopback URL "
            f"({sorted(LOOPBACK_HOSTS)}), got: {base_url!r}"
        )
    return cleaned


def _format_httpx_error(exc: httpx.HTTPError) -> str:
    """Format an ``httpx.HTTPError`` with its class name so errors are never blank."""
    exc_name = type(exc).__name__
    msg = str(exc).strip()
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            body = exc.response.text.strip()
        except Exception:
            body = ""
        if body:
            snippet = body[:300]
            return f"{exc_name}: {msg} ({snippet})" if msg else f"{exc_name}: {snippet}"
    return f"{exc_name}: {msg}" if msg else exc_name


class OllamaClient:
    """Async Ollama REST client bound strictly to localhost."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        *,
        default_model: str = MODEL_PROFILES["fast_4gb"].model_name,
        default_embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        default_num_ctx: int = MODEL_PROFILES["fast_4gb"].num_ctx,
        default_num_predict: int = 2048,
        default_num_gpu: int | None = None,
        embed_num_gpu: int | None = 0,
        chat_keep_alive: str = "15m",
        embed_keep_alive: str = "10m",
        timeout_sec: float = 300.0,
        stream_read_timeout_sec: float = 120.0,
        embed_timeout_sec: float = 120.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = _validate_loopback_url(base_url)
        self.default_model = default_model
        self.default_embedding_model = default_embedding_model
        self.default_num_ctx = default_num_ctx
        self.default_num_predict = default_num_predict
        self.default_num_gpu = default_num_gpu
        self.embed_num_gpu = embed_num_gpu
        self.chat_keep_alive = chat_keep_alive
        self.embed_keep_alive = embed_keep_alive
        self.timeout_sec = timeout_sec
        self.stream_read_timeout_sec = stream_read_timeout_sec
        self.embed_timeout_sec = embed_timeout_sec
        self.chat_json_calls: int = 0
        self.chat_text_calls: int = 0
        self.embed_calls: int = 0
        self._model_sizes_cache: dict[str, float] | None = None
        self._model_sizes_cached_at: float = 0.0
        self._model_sizes_ttl_sec: float = 30.0
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_sec, connect=10.0),
        )

    async def __aenter__(self) -> OllamaClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    @staticmethod
    async def _consume_chat_response(response: httpx.Response) -> tuple[str, str | None]:
        """Consume streamed NDJSON chunks (or single JSON) into ``(content, done_reason)``."""
        parts: list[str] = []
        raw_lines: list[str] = []
        parsed_any_chunk = False
        done_reason: str | None = None

        async for line in response.aiter_lines():
            stripped = line.strip()
            if not stripped:
                continue
            raw_lines.append(stripped)
            try:
                chunk = json.loads(stripped)
            except json.JSONDecodeError:
                # Could be a multi-line pretty-printed single JSON response in mocks.
                continue

            if not isinstance(chunk, dict):
                raise LLMError(f"Unexpected Ollama /api/chat response shape: {chunk!r}")
            if chunk.get("error"):
                raise LLMError(f"Ollama /api/chat error: {chunk['error']}")

            parsed_any_chunk = True
            message = chunk.get("message")
            if message is not None:
                if not isinstance(message, dict):
                    raise LLMError(f"Unexpected Ollama /api/chat response shape: {chunk!r}")
                piece = message.get("content", "")
                if not isinstance(piece, str):
                    raise LLMError(f"Unexpected Ollama /api/chat response shape: {chunk!r}")
                if piece:
                    parts.append(piece)

            if chunk.get("done") is True:
                raw_reason = chunk.get("done_reason")
                done_reason = str(raw_reason) if raw_reason is not None else None
                break

        if not parsed_any_chunk and raw_lines:
            try:
                data = json.loads("\n".join(raw_lines))
            except json.JSONDecodeError as exc:
                raise LLMError(f"Invalid JSON from Ollama /api/chat: {exc}") from exc
            if not isinstance(data, dict):
                raise LLMError(f"Unexpected Ollama /api/chat response shape: {data!r}")
            if data.get("error"):
                raise LLMError(f"Ollama /api/chat error: {data['error']}")
            message = data.get("message") or {}
            if not isinstance(message, dict):
                raise LLMError(f"Unexpected Ollama /api/chat response shape: {data!r}")
            content = message.get("content", "")
            if not isinstance(content, str):
                raise LLMError(f"Unexpected Ollama /api/chat response shape: {data!r}")
            raw_reason = data.get("done_reason")
            done_reason = str(raw_reason) if raw_reason is not None else None
            return content, done_reason

        return "".join(parts), done_reason

    async def _post_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        num_ctx: int,
        json_schema: dict[str, Any] | None = None,
        think: bool | None = None,
        num_gpu: int | None | _UnsetType = _UNSET,
        num_thread: int | None = None,
        num_predict: int | None = None,
    ) -> tuple[str, str | None]:
        resolved_num_predict = (
            self.default_num_predict if num_predict is None else num_predict
        )
        resolved_num_gpu: int | None = (
            self.default_num_gpu if isinstance(num_gpu, _UnsetType) else num_gpu
        )
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": num_ctx,
        }
        if resolved_num_predict > 0:
            options["num_predict"] = resolved_num_predict
        if resolved_num_gpu is not None:
            options["num_gpu"] = resolved_num_gpu
        if num_thread is not None:
            options["num_thread"] = num_thread

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": options,
        }
        if self.chat_keep_alive:
            payload["keep_alive"] = self.chat_keep_alive
        if json_schema is not None:
            payload["format"] = json_schema
        if think is not None:
            payload["think"] = think

        read_timeout = min(self.timeout_sec, self.stream_read_timeout_sec)
        stream_timeout = httpx.Timeout(
            connect=min(10.0, self.timeout_sec),
            read=read_timeout,
            write=min(30.0, self.timeout_sec),
            pool=min(10.0, self.timeout_sec),
        )

        async def _stream_once(req_payload: dict[str, Any]) -> tuple[int, str, str | None]:
            async with self._client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=req_payload,
                timeout=stream_timeout,
            ) as response:
                # Some older models/Ollama builds reject the optional `think` parameter with 400.
                if response.status_code == 400 and "think" in req_payload:
                    await response.aread()
                    return 400, "", None
                if response.is_error:
                    await response.aread()
                    response.raise_for_status()
                content, done_reason = await self._consume_chat_response(response)
                return response.status_code, content, done_reason

        try:
            status_code, content, done_reason = await asyncio.wait_for(
                _stream_once(payload),
                timeout=self.timeout_sec,
            )
            if status_code == 400 and "think" in payload:
                retry_payload = {k: v for k, v in payload.items() if k != "think"}
                _, content, done_reason = await asyncio.wait_for(
                    _stream_once(retry_payload),
                    timeout=self.timeout_sec,
                )
        except TimeoutError as exc:
            raise LLMConnectionError(
                f"Ollama /api/chat wall-clock timeout ({self.timeout_sec:.1f}s) exceeded "
                f"for model {model!r} at {self.base_url}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMConnectionError(
                f"Ollama /api/chat failed for model {model!r} at {self.base_url}: "
                f"{_format_httpx_error(exc)}"
            ) from exc

        return content, done_reason

    @staticmethod
    def _should_disable_thinking(model: str, think: bool | None) -> bool | None:
        if think is not None:
            return think
        lowered = model.lower()
        if any(marker in lowered for marker in ("qwen3", "deepseek-r1", "qwq")):
            return False
        return None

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
        self.chat_json_calls += 1
        resolved_model = model or self.default_model
        resolved_ctx = num_ctx or self.default_num_ctx
        resolved_think = self._should_disable_thinking(resolved_model, think)
        schema = schema_model.model_json_schema()

        raw_content, done_reason = await self._post_chat(
            messages=messages,
            model=resolved_model,
            temperature=temperature,
            num_ctx=resolved_ctx,
            json_schema=schema,
            think=resolved_think,
            num_gpu=num_gpu,
            num_thread=num_thread,
            num_predict=num_predict,
        )

        last_error: Exception
        try:
            if done_reason == "length":
                raise ValueError(
                    "Ollama /api/chat response truncated at num_predict limit "
                    "(done_reason='length')."
                )
            return self._parse_schema(raw_content, schema_model)
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc

        # 1 automatic JSON-repair retry with deterministic temperature=0.0
        # Keep the failed response snippet bounded so repair never overflows a 4K context window.
        unclosed_think = has_unclosed_thinking_tag(raw_content)
        repair_think = False if (unclosed_think and resolved_think is not True) else resolved_think
        snippet = (
            raw_content
            if len(raw_content) <= 1200
            else f"{raw_content[:700]}\n...[truncated {len(raw_content) - 1100} chars]...\n"
            f"{raw_content[-400:]}"
        )
        repair_messages = [
            *messages,
            {"role": "assistant", "content": snippet},
            {
                "role": "user",
                "content": (
                    "Your previous response did not match the JSON schema or was cut off.\n"
                    f"Validation error: {last_error}\n"
                    "Return ONLY a single compact, valid JSON object matching the exact schema, "
                    "keeping text fields concise so the complete JSON finishes cleanly without "
                    "truncation, with no markdown fences and no extra commentary."
                ),
            },
        ]
        self.chat_json_calls += 1
        repaired_content, repaired_done_reason = await self._post_chat(
            messages=repair_messages,
            model=resolved_model,
            temperature=0.0,
            num_ctx=resolved_ctx,
            json_schema=schema,
            think=repair_think,
            num_gpu=num_gpu,
            num_thread=num_thread,
            num_predict=num_predict,
        )
        try:
            if repaired_done_reason == "length":
                raise ValueError(
                    "Ollama /api/chat repair response truncated at num_predict limit "
                    "(done_reason='length')."
                )
            return self._parse_schema(repaired_content, schema_model)
        except (ValidationError, json.JSONDecodeError, ValueError) as retry_exc:
            raise LLMValidationError(
                f"Failed to validate {schema_model.__name__} after 1 JSON-repair retry: "
                f"{retry_exc}"
            ) from retry_exc

    @staticmethod
    def _parse_schema(raw_content: str, schema_model: type[T]) -> T:
        json_text = extract_json_payload(raw_content)
        parsed = json.loads(json_text)
        return schema_model.model_validate(parsed)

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
        self.chat_text_calls += 1
        resolved_model = model or self.default_model
        resolved_ctx = num_ctx or self.default_num_ctx
        resolved_think = self._should_disable_thinking(resolved_model, think)
        raw, done_reason = await self._post_chat(
            messages=messages,
            model=resolved_model,
            temperature=temperature,
            num_ctx=resolved_ctx,
            json_schema=None,
            think=resolved_think,
            num_gpu=num_gpu,
            num_thread=num_thread,
            num_predict=num_predict,
        )
        if done_reason == "length":
            logger.warning(
                "Ollama /api/chat text response truncated (done_reason='length') for model %s",
                resolved_model,
            )
        return strip_thinking_tags(raw)

    async def embed_batch(
        self,
        texts: list[str],
        *,
        model: str | None = None,
        num_gpu: int | None | _UnsetType = _UNSET,
    ) -> list[list[float]]:
        if not texts:
            return []
        self.embed_calls += 1
        resolved_model = model or self.default_embedding_model
        resolved_embed_num_gpu: int | None = (
            self.embed_num_gpu if isinstance(num_gpu, _UnsetType) else num_gpu
        )
        payload: dict[str, Any] = {"model": resolved_model, "input": texts}
        if self.embed_keep_alive:
            payload["keep_alive"] = self.embed_keep_alive
        if resolved_embed_num_gpu is not None:
            payload["options"] = {"num_gpu": resolved_embed_num_gpu}
        try:
            response = await self._client.post(
                f"{self.base_url}/api/embed",
                json=payload,
                timeout=self.embed_timeout_sec,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMConnectionError(
                f"Ollama /api/embed failed for model {resolved_model!r} at {self.base_url}: "
                f"{_format_httpx_error(exc)}"
            ) from exc

        data = response.json()
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise LLMError(
                f"Expected {len(texts)} embeddings from Ollama /api/embed, "
                f"got {type(embeddings).__name__}"
            )
        return [[float(x) for x in vec] for vec in embeddings]

    async def health_check(self) -> bool:
        try:
            response = await self._client.get(f"{self.base_url}/api/tags", timeout=5.0)
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[str]:
        try:
            response = await self._client.get(f"{self.base_url}/api/tags", timeout=5.0)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMConnectionError(
                f"Ollama /api/tags failed at {self.base_url}: {_format_httpx_error(exc)}"
            ) from exc

        data = response.json()
        models = data.get("models") or []
        names = [str(item["name"]) for item in models if isinstance(item, dict) and "name" in item]
        return sorted(names)

    async def list_model_sizes(self) -> dict[str, float]:
        """Return installed Ollama model footprints in GiB keyed by model name (briefly cached)."""
        now = time.monotonic()
        if (
            self._model_sizes_cache is not None
            and (now - self._model_sizes_cached_at) < self._model_sizes_ttl_sec
        ):
            return dict(self._model_sizes_cache)

        try:
            response = await self._client.get(f"{self.base_url}/api/tags", timeout=5.0)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMConnectionError(
                f"Ollama /api/tags failed at {self.base_url}: {_format_httpx_error(exc)}"
            ) from exc

        data = response.json()
        models = data.get("models") or []
        sizes: dict[str, float] = {}
        for item in models:
            if not isinstance(item, dict) or "name" not in item:
                continue
            raw_size = item.get("size")
            if isinstance(raw_size, (int, float)) and raw_size > 0:
                sizes[str(item["name"])] = round(float(raw_size) / (1024**3), 2)

        self._model_sizes_cache = dict(sizes)
        self._model_sizes_cached_at = now
        return sizes
