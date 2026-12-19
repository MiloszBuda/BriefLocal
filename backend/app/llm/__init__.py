"""LLM client abstractions, local Ollama implementation, and deterministic test mock."""

from .client import (
    LLMClient,
    LLMConnectionError,
    LLMError,
    LLMValidationError,
    extract_json_payload,
    strip_thinking_tags,
)
from .mock_client import MockLLMClient, deterministic_hash_embedding
from .ollama_client import OllamaClient

__all__ = [
    "LLMClient",
    "LLMConnectionError",
    "LLMError",
    "LLMValidationError",
    "MockLLMClient",
    "OllamaClient",
    "deterministic_hash_embedding",
    "extract_json_payload",
    "strip_thinking_tags",
]
