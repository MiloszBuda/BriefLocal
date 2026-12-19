"""Local-only async Ollama HTTP client with Pydantic validation and 1-shot JSON repair."""

from __future__ import annotations

import json
from typing import Any, TypeVar
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ValidationError

from backend.app.config import DEFAULT_EMBEDDING_MODEL, LOOPBACK_HOSTS, MODEL_PROFILES

from .client import (
    LLMConnectionError,
    LLMError,
    LLMValidationError,
    extract_json_payload,
    strip_thinking_tags,
)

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


class OllamaClient:
    """Async Ollama REST client bound strictly to localhost."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        *,
        default_model: str = MODEL_PROFILES["fast_4gb"].model_name,
        default_embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        default_num_ctx: int = MODEL_PROFILES["fast_4gb"].num_ctx,
        timeout_sec: float = 180.0,
        embed_timeout_sec: float = 120.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = _validate_loopback_url(base_url)
        self.default_model = default_model
        self.default_embedding_model = default_embedding_model
        self.default_num_ctx = default_num_ctx
        self.timeout_sec = timeout_sec
        self.embed_timeout_sec = embed_timeout_sec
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

    async def _post_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        num_ctx: int,
        json_schema: dict[str, Any] | None = None,
        think: bool | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
            },
        }
        if json_schema is not None:
            payload["format"] = json_schema
        if think is not None:
            payload["think"] = think

        try:
            response = await self._client.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout_sec,
            )
            # Some older models/Ollama builds reject the optional `think` parameter with HTTP 400.
            if response.status_code == 400 and "think" in payload:
                retry_payload = {k: v for k, v in payload.items() if k != "think"}
                response = await self._client.post(
                    f"{self.base_url}/api/chat",
                    json=retry_payload,
                    timeout=self.timeout_sec,
                )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMConnectionError(
                f"Ollama /api/chat failed for model {model!r} at {self.base_url}: {exc}"
            ) from exc

        data = response.json()
        message = data.get("message") or {}
        content = message.get("content", "")
        if not isinstance(content, str):
            raise LLMError(f"Unexpected Ollama /api/chat response shape: {data!r}")
        return content

    @staticmethod
    def _should_disable_thinking(model: str, think: bool | None) -> bool | None:
        if think is not None:
            return think
        if "qwen3" in model.lower():
            return False
        return None

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        schema_model: type[T],
        *,
        temperature: float = 0.1,
        num_ctx: int | None = None,
        model: str | None = None,
        think: bool | None = None,
    ) -> T:
        resolved_model = model or self.default_model
        resolved_ctx = num_ctx or self.default_num_ctx
        resolved_think = self._should_disable_thinking(resolved_model, think)
        schema = schema_model.model_json_schema()

        raw_content = await self._post_chat(
            messages=messages,
            model=resolved_model,
            temperature=temperature,
            num_ctx=resolved_ctx,
            json_schema=schema,
            think=resolved_think,
        )

        last_error: Exception
        try:
            return self._parse_schema(raw_content, schema_model)
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc

        # 1 automatic JSON-repair retry with deterministic temperature=0.0
        repair_messages = [
            *messages,
            {"role": "assistant", "content": raw_content},
            {
                "role": "user",
                "content": (
                    "Your previous response did not match the required JSON schema.\n"
                    f"Validation error: {last_error}\n"
                    "Return ONLY a single valid JSON object matching the exact schema, "
                    "with no markdown fences and no extra commentary."
                ),
            },
        ]
        repaired_content = await self._post_chat(
            messages=repair_messages,
            model=resolved_model,
            temperature=0.0,
            num_ctx=resolved_ctx,
            json_schema=schema,
            think=resolved_think,
        )
        try:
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
        model: str | None = None,
        think: bool | None = None,
    ) -> str:
        resolved_model = model or self.default_model
        resolved_ctx = num_ctx or self.default_num_ctx
        resolved_think = self._should_disable_thinking(resolved_model, think)
        raw = await self._post_chat(
            messages=messages,
            model=resolved_model,
            temperature=temperature,
            num_ctx=resolved_ctx,
            json_schema=None,
            think=resolved_think,
        )
        return strip_thinking_tags(raw)

    async def embed_batch(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        resolved_model = model or self.default_embedding_model
        try:
            response = await self._client.post(
                f"{self.base_url}/api/embed",
                json={"model": resolved_model, "input": texts},
                timeout=self.embed_timeout_sec,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMConnectionError(
                f"Ollama /api/embed failed for model {resolved_model!r} at {self.base_url}: {exc}"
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
                f"Ollama /api/tags failed at {self.base_url}: {exc}"
            ) from exc

        data = response.json()
        models = data.get("models") or []
        names = [str(item["name"]) for item in models if isinstance(item, dict) and "name" in item]
        return sorted(names)
