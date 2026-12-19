"""Meeting minutes 8-stage pipeline package."""

from .baseline import run_baseline_minutes
from .chunker import chunk_utterances, estimate_tokens
from .deep_scan import run_role_deep_scan
from .extractor import extract_chunk_facts, extract_meeting_facts
from .orchestrator import PipelineOrchestrator
from .reducer import reduce_and_deduplicate_facts
from .scorer import ScoredFact, compute_heuristic_global_importance, score_facts
from .selector import SelectedFact, select_facts_with_quotas
from .synthesizer import resolve_output_language, synthesize_minutes
from .verifier import ground_and_verify_deterministic, verify_minutes_document

__all__ = [
    "PipelineOrchestrator",
    "ScoredFact",
    "SelectedFact",
    "chunk_utterances",
    "compute_heuristic_global_importance",
    "estimate_tokens",
    "extract_chunk_facts",
    "extract_meeting_facts",
    "ground_and_verify_deterministic",
    "reduce_and_deduplicate_facts",
    "resolve_output_language",
    "run_baseline_minutes",
    "run_role_deep_scan",
    "score_facts",
    "select_facts_with_quotas",
    "synthesize_minutes",
    "verify_minutes_document",
]
