"""Deterministic offline MockLLMClient for fast unit and integration testing."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from typing import Any, Literal, TypeVar, Union, get_args, get_origin

import numpy as np
from pydantic import BaseModel

from backend.app.config import DEFAULT_EMBEDDING_MODEL, MODEL_PROFILES
from backend.app.hardware import estimate_model_size_gb
from backend.app.models.schemas import ActionItem, BulletItem, MinutesDocument

from .client import _UNSET, _UnsetType

T = TypeVar("T", bound=BaseModel)

_UTTERANCE_CODE_RE = re.compile(r"\bU\d{3,4}\b")
_WORD_RE = re.compile(r"[a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]+")


def deterministic_hash_embedding(text: str, dim: int = 256) -> list[float]:
    """Produce a deterministic unit-norm embedding with lexical overlap sensitivity.

    Shared words and character trigrams map to the same signed buckets so near-duplicate
    facts and role topic queries naturally achieve high cosine similarity in tests.
    """
    vec = np.zeros(dim, dtype=np.float64)
    normalized = text.lower().strip()
    tokens = _WORD_RE.findall(normalized)

    features: list[tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 2.0))
        if len(tok) >= 4:
            features.append((f"p:{tok[:4]}", 1.2))
        if len(tok) >= 3:
            for idx in range(len(tok) - 2):
                features.append((f"c:{tok[idx : idx + 3]}", 0.5))

    if not features:
        features.append((f"raw:{normalized}", 1.0))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % dim
        sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        vec[0] = 1.0
    else:
        vec /= norm
    return [float(x) for x in vec]


def _extract_utterance_codes(messages: list[dict[str, str]]) -> list[str]:
    seen: list[str] = []
    for msg in messages:
        for code in _UTTERANCE_CODE_RE.findall(msg.get("content", "")):
            if code not in seen:
                seen.append(code)
    return seen


class MockLLMClient:
    """Deterministic zero-network LLMClient implementation for tests and offline dry runs."""

    def __init__(
        self,
        *,
        embedding_dim: int = 256,
        installed_models: list[str] | None = None,
        model_sizes: dict[str, float] | None = None,
        healthy: bool = True,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.healthy = healthy
        self.installed_models = (
            list(installed_models)
            if installed_models is not None
            else sorted(
                {
                    *(spec.model_name for spec in MODEL_PROFILES.values()),
                    DEFAULT_EMBEDDING_MODEL,
                }
            )
        )
        if model_sizes is not None:
            self.model_sizes = dict(model_sizes)
        else:
            self.model_sizes = {}
            for name in self.installed_models:
                est = estimate_model_size_gb(name)
                if est is not None:
                    self.model_sizes[name] = est
        self._handlers: dict[type[BaseModel], Callable[[list[dict[str, str]]], Any]] = {}
        self.chat_json_calls: int = 0
        self.chat_text_calls: int = 0
        self.embed_calls: int = 0
        self.call_log: list[dict[str, Any]] = []

    def register_handler(
        self,
        schema_model: type[T],
        handler: Callable[[list[dict[str, str]]], T | dict[str, Any]],
    ) -> None:
        """Register a custom deterministic response factory for a specific Pydantic schema."""
        self._handlers[schema_model] = handler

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
        logged_num_gpu = None if isinstance(num_gpu, _UnsetType) else num_gpu
        self.call_log.append(
            {
                "method": "chat_json",
                "schema": schema_model.__name__,
                "model": model,
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_gpu": logged_num_gpu,
                "num_thread": num_thread,
                "num_predict": num_predict,
                "think": think,
            }
        )

        if schema_model in self._handlers:
            result = self._handlers[schema_model](messages)
            if isinstance(result, schema_model):
                return result
            return schema_model.model_validate(result)

        codes = _extract_utterance_codes(messages) or ["U001"]
        if schema_model is MinutesDocument:
            return schema_model.model_validate(self._default_minutes_document(codes))

        built = self._synthesize_for_model(schema_model, codes)
        return schema_model.model_validate(built)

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
        logged_num_gpu = None if isinstance(num_gpu, _UnsetType) else num_gpu
        self.call_log.append(
            {
                "method": "chat_text",
                "model": model,
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_gpu": logged_num_gpu,
                "num_thread": num_thread,
                "num_predict": num_predict,
                "think": think,
            }
        )
        codes = _extract_utterance_codes(messages)
        cite = f" [{codes[0]}]" if codes else ""
        return f"Mock response summarizing meeting context{cite}."

    async def embed_batch(
        self,
        texts: list[str],
        *,
        model: str | None = None,
        num_gpu: int | None | _UnsetType = _UNSET,
    ) -> list[list[float]]:
        self.embed_calls += 1
        logged_num_gpu = None if isinstance(num_gpu, _UnsetType) else num_gpu
        self.call_log.append(
            {
                "method": "embed_batch",
                "model": model,
                "count": len(texts),
                "num_gpu": logged_num_gpu,
                "num_gpu_explicit": not isinstance(num_gpu, _UnsetType),
            }
        )
        return [deterministic_hash_embedding(text, dim=self.embedding_dim) for text in texts]

    async def health_check(self) -> bool:
        return self.healthy

    async def list_models(self) -> list[str]:
        return list(self.installed_models)

    async def list_model_sizes(self) -> dict[str, float]:
        return dict(self.model_sizes)

    @staticmethod
    def _default_minutes_document(codes: list[str]) -> dict[str, Any]:
        c1 = codes[0]
        c2 = codes[min(1, len(codes) - 1)]
        return MinutesDocument(
            meeting_title="Mock Meeting",
            role_name="Product Manager",
            output_language="pl",
            executive_summary=f"Podsumowanie spotkania na podstawie wypowiedzi {c1}.",
            for_you=[
                BulletItem(
                    id="mock-b1",
                    text="Priorytetowy temat dla roli.",
                    fact_type="discussion_point",
                    topic_tags=["priorytety"],
                    utterance_codes=[c1],
                    global_importance=0.7,
                    role_relevance=0.9,
                    inclusion_reason="role_quota",
                )
            ],
            decisions=[
                BulletItem(
                    id="mock-d1",
                    text="Zatwierdzono plan wdrożenia.",
                    fact_type="decision",
                    topic_tags=["roadmapa"],
                    utterance_codes=[c1],
                    global_importance=0.9,
                    role_relevance=0.8,
                    inclusion_reason="both",
                )
            ],
            action_items=[
                ActionItem(
                    id="mock-a1",
                    text="Przygotować specyfikację wdrożenia.",
                    owner="Anna",
                    task="Przygotować specyfikację wdrożenia",
                    deadline="piątek",
                    topic_tags=["scope"],
                    utterance_codes=[c2],
                    global_importance=0.85,
                    role_relevance=0.75,
                    inclusion_reason="global_quota",
                )
            ],
            risks_and_questions=[],
            other_topics=[],
        ).model_dump()

    def _synthesize_for_model(self, model_cls: type[BaseModel], codes: list[str]) -> dict[str, Any]:
        data: dict[str, Any] = {}
        for field_name, field_info in model_cls.model_fields.items():
            if not field_info.is_required():
                continue
            data[field_name] = self._synthesize_value(field_name, field_info.annotation, codes)
        return data

    def _synthesize_value(self, field_name: str, annotation: Any, codes: list[str]) -> Any:
        origin = get_origin(annotation)
        args = get_args(annotation)

        if origin is Literal and args:
            return args[0]

        if origin is Union or str(origin) == "types.UnionType":
            non_none = [a for a in args if a is not type(None)]
            if not non_none:
                return None
            return self._synthesize_value(field_name, non_none[0], codes)

        if origin is list:
            elem_type = args[0] if args else str
            if field_name == "utterance_codes":
                return [codes[0]]
            if isinstance(elem_type, type) and issubclass(elem_type, BaseModel):
                return [self._synthesize_for_model(elem_type, codes)]
            if elem_type is str:
                return [f"mock_{field_name}"]
            if elem_type in (int, float):
                return [0.5 if elem_type is float else 1]
            return []

        if origin is dict:
            return {}

        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return self._synthesize_for_model(annotation, codes)

        if annotation is str:
            if "utterance_code" in field_name:
                return codes[0]
            if field_name == "id":
                return "mock-1"
            return f"Mock {field_name}"
        if annotation is bool:
            return True
        if annotation is int:
            return 1
        if annotation is float:
            return 0.75
        return None
