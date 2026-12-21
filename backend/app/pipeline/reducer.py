"""Stage 4 (Reduce): Batched embedding, semantic clustering, and duplicate fact merging."""

from __future__ import annotations

import re

import numpy as np
from pydantic import BaseModel, Field

from backend.app.llm.client import (
    _UNSET,
    LLMClient,
    LLMError,
    _UnsetType,
    invoke_chat_json,
    invoke_embed_batch,
)
from backend.app.models.schemas import ExtractedFact, FactType

_TOKEN_RE = re.compile(r"[a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{2,}")
_NUMERIC_TOKEN_RE = re.compile(r"(?<!\w)q[1-4](?!\w)|\d+(?:[.,:/-]\d+)*%?", flags=re.IGNORECASE)
_OWNER_PARENS_RE = re.compile(r"\s*\([^)]*\)")
_SAME_OWNER_ACTION_COSINE_THRESHOLD = 0.74
_ACTION_STUB_MAX_CHARS = 42
_STUB_MAX_UTTERANCE_DIST = 3
_RISK_DUPLICATE_COSINE_THRESHOLD = 0.86
_RISK_MIN_SHARED_STEMS = 3
_UCODE_NUM_RE = re.compile(r"(\d+)")
_ISSUE_CODE_RE = re.compile(r"\b([A-Z]{2,10}-\d{1,6})\b")
_NON_TICKET_CODE_PREFIXES = frozenset(
    {"SEV", "ISO", "RFC", "TLS", "HTTP", "UTF", "SHA", "PRIO", "SAML", "AUTH", "OAUTH"}
)

_TEAM_PREFIXES = frozenset({"zespół", "zespol", "team", "dział", "dzial"})

_POLISH_NAME_SUFFIXES: tuple[str, ...] = (
    "owi",
    "iem",
    "em",
    "ia",
    "ię",
    "ią",
    "ii",
    "ie",
    "ą",
    "ę",
    "a",
    "y",
    "i",
    "u",
    "e",
)

_ACTION_GENERIC_STOPWORDS = frozenset(
    {
        "do",
        "na",
        "w",
        "z",
        "ze",
        "dla",
        "od",
        "po",
        "przed",
        "przy",
        "oraz",
        "się",
        "sie",
        "to",
        "tego",
        "ten",
        "ta",
        "te",
        "jest",
        "będzie",
        "bedzie",
        "ma",
        "musi",
        "trzeba",
        "należy",
        "nalezy",
        "the",
        "and",
        "for",
        "with",
        "will",
        "of",
        "in",
        "on",
        "by",
        "from",
        "przygotuje",
        "przygotować",
        "przygotowac",
        "przygotowuje",
        "wyśle",
        "wysle",
        "wysyła",
        "wysyla",
        "wysłać",
        "wyslac",
        "prześle",
        "przesle",
        "przekaże",
        "przekaze",
        "sprawdzi",
        "sprawdzić",
        "sprawdzic",
        "zrobi",
        "zrobić",
        "zrobic",
        "ogarnie",
        "ogarnąć",
        "ogarnac",
        "ustali",
        "ustalić",
        "ustalic",
        "umówi",
        "umowi",
        "umówić",
        "umowic",
        "skontaktuje",
        "zakomunikuje",
        "zamrozi",
        "odpowiada",
        "zajmie",
        "doda",
        "dodać",
        "dodac",
        "wpisze",
        "wpiszesz",
        "wpisać",
        "wpisac",
        "zadanie",
        "akcja",
        "task",
        "action",
        "jutro",
        "jutra",
        "rano",
        "południu",
        "poludniu",
        "wieczorem",
        "dziś",
        "dzis",
        "dzisiaj",
        "wczoraj",
        "poniedziałek",
        "poniedzialek",
        "poniedziałku",
        "poniedzialku",
        "wtorek",
        "wtorku",
        "środa",
        "sroda",
        "środy",
        "srody",
        "czwartek",
        "czwartku",
        "piątek",
        "piatek",
        "piątku",
        "piatku",
        "sobota",
        "niedziela",
        "tydzień",
        "tydzien",
        "tygodnia",
        "miesiąca",
        "miesiaca",
        "końca",
        "konca",
        "przyszłego",
        "przyszlego",
        "oficjalnie",
        "nowym",
        "nowy",
        "nową",
        "nowa",
        "tomorrow",
        "today",
        "morning",
        "afternoon",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "week",
        "end",
        "send",
        "prepare",
        "schedule",
        "check",
        "update",
        "handle",
    }
)

_RISK_GENERIC_STOPWORDS = frozenset(
    {
        "ryzyko",
        "ryzyka",
        "ryzykiem",
        "zagrożenie",
        "zagrozenie",
        "problem",
        "problemy",
        "bloker",
        "blokery",
        "krytyczny",
        "krytyczne",
        "otwarty",
        "zespół",
        "zespol",
        "zespołu",
        "zespolu",
        "risk",
        "risks",
        "issue",
        "issues",
        "blocker",
        "critical",
        "team",
    }
)

_WEEKDAY_CANONICAL: tuple[tuple[str, str], ...] = (
    ("poniedzia", "mon"),
    ("monday", "mon"),
    ("wtork", "tue"),
    ("wtorek", "tue"),
    ("tuesday", "tue"),
    ("środ", "wed"),
    ("srod", "wed"),
    ("wednesday", "wed"),
    ("czwart", "thu"),
    ("thursday", "thu"),
    ("piąt", "fri"),
    ("piat", "fri"),
    ("friday", "fri"),
    ("sobot", "sat"),
    ("saturday", "sat"),
    ("niedziel", "sun"),
    ("sunday", "sun"),
    ("jutr", "tomorrow"),
    ("tomorrow", "tomorrow"),
    ("dzis", "today"),
    ("dziś", "today"),
    ("today", "today"),
)

_DEADLINE_MONTH_RE = re.compile(
    r"(?:stycz|lut|marc|kwiet|maj|czerw|lipc|sierp|wrze|paździ|pazdzi|listop|grud|"
    r"jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|q[1-4])",
    flags=re.IGNORECASE,
)

# Fact types that may safely merge only when semantically near-identical.
_COMPATIBLE_TYPE_PAIRS: frozenset[frozenset[FactType]] = frozenset(
    {
        frozenset({"metric", "discussion_point"}),
        frozenset({"risk", "open_question"}),
    }
)


class MergedFactResponse(BaseModel):
    """Structured response for LLM-assisted merging of a duplicate fact cluster."""

    content: str = Field(min_length=1)
    owner: str | None = None
    deadline: str | None = None
    topic_tags: list[str] = Field(default_factory=list)
    quote: str = ""


def fact_embedding_text(fact: ExtractedFact) -> str:
    """Build a compact canonical string representing a fact for embedding or matching."""
    parts = [fact.content.strip()]
    if fact.topic_tags:
        parts.append(" ".join(tag.strip() for tag in fact.topic_tags if tag.strip()))
    if fact.owner:
        parts.append(fact.owner.strip())
    if fact.deadline:
        parts.append(fact.deadline.strip())
    return " | ".join(part for part in parts if part)


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def lexical_jaccard(text_a: str, text_b: str) -> float:
    """Compute token Jaccard similarity as an offline ablation fallback without embeddings."""
    toks_a = _tokenize(text_a)
    toks_b = _tokenize(text_b)
    if not toks_a and not toks_b:
        return 1.0
    if not toks_a or not toks_b:
        return 0.0
    return len(toks_a & toks_b) / len(toks_a | toks_b)


def _extract_numeric_tokens(text: str) -> set[str]:
    """Extract normalized numeric/date/quarter signatures (e.g. ``99.95%``, ``180``, ``q3``)."""
    tokens: set[str] = set()
    for raw in _NUMERIC_TOKEN_RE.findall(text):
        norm = raw.lower()
        # Normalize Polish decimal comma (99,95 -> 99.95) for consistent comparison.
        norm = re.sub(r"(?<=\d),(?=\d)", ".", norm)
        tokens.add(norm)
    return tokens


def has_numeric_conflict(fact_a: ExtractedFact, fact_b: ExtractedFact) -> bool:
    """Return True if two facts contain conflicting numeric/date figures and must NOT merge."""
    nums_a = _extract_numeric_tokens(f"{fact_a.content} {fact_a.deadline or ''}")
    nums_b = _extract_numeric_tokens(f"{fact_b.content} {fact_b.deadline or ''}")
    if not nums_a or not nums_b:
        return False
    return bool(nums_a - nums_b) and bool(nums_b - nums_a)


def _normalize_owner_key(owner: str | None) -> str:
    """Normalize an action owner into a comparable first-name stem or team key."""
    if not owner:
        return ""
    cleaned = _OWNER_PARENS_RE.sub("", owner).strip().lower()
    tokens = _TOKEN_RE.findall(cleaned)
    if not tokens:
        return ""
    if tokens[0] in _TEAM_PREFIXES:
        return " ".join(tokens)
    first = tokens[0]
    # Handle Polish fleeting 'e' in masculine names (e.g. Marek -> mark, Tomek -> tomk)
    if len(first) >= 5 and first.endswith("ek"):
        return first[:-2] + "k"
    for suffix in _POLISH_NAME_SUFFIXES:
        if first.endswith(suffix) and len(first) - len(suffix) >= 3:
            return first[: -len(suffix)]
    return first


def _owners_match(owner_a: str | None, owner_b: str | None) -> bool:
    key_a = _normalize_owner_key(owner_a)
    key_b = _normalize_owner_key(owner_b)
    if not key_a or not key_b:
        return False
    return key_a == key_b


def _extract_weekday_keys(text: str | None) -> set[str]:
    if not text:
        return set()
    lowered = text.lower()
    return {canon for prefix, canon in _WEEKDAY_CANONICAL if prefix in lowered}


def _has_deadline_conflict(fact_a: ExtractedFact, fact_b: ExtractedFact) -> bool:
    """Return True if two action items specify conflicting weekdays/dates."""
    days_a = _extract_weekday_keys(fact_a.deadline)
    days_b = _extract_weekday_keys(fact_b.deadline)
    if days_a and days_b and not (days_a & days_b):
        return True
    return False


def _deadlines_match(deadline_a: str | None, deadline_b: str | None) -> bool:
    if not deadline_a or not deadline_b:
        return False
    norm_a = " ".join(deadline_a.lower().split())
    norm_b = " ".join(deadline_b.lower().split())
    if norm_a == norm_b or norm_a in norm_b or norm_b in norm_a:
        return True
    days_a = _extract_weekday_keys(norm_a)
    days_b = _extract_weekday_keys(norm_b)
    if days_a and days_b and bool(days_a & days_b):
        return True
    nums_a = _extract_numeric_tokens(norm_a)
    nums_b = _extract_numeric_tokens(norm_b)
    if nums_a and nums_b and bool(nums_a & nums_b):
        return True
    return False


def _domain_tokens(fact: ExtractedFact) -> set[str]:
    """Extract non-stopword content/tag tokens excluding the owner's own name."""
    owner_key = _normalize_owner_key(fact.owner)
    owner_tokens = (
        set(_TOKEN_RE.findall(_OWNER_PARENS_RE.sub("", fact.owner).lower()))
        if fact.owner
        else set()
    )
    raw_tokens = _tokenize(f"{fact.content} {' '.join(fact.topic_tags)}")
    out: set[str] = set()
    for tok in raw_tokens:
        if len(tok) < 3 or tok in _ACTION_GENERIC_STOPWORDS or tok in owner_tokens:
            continue
        if owner_key and _normalize_owner_key(tok) == owner_key:
            continue
        out.add(tok)
    return out


def _domain_stems(fact: ExtractedFact) -> set[str]:
    """Extract 4-char stems of non-stopword content/tag tokens excluding owner name."""
    return {tok[:4] if len(tok) >= 4 else tok for tok in _domain_tokens(fact)}


def _shared_domain_concept_count(fact_a: ExtractedFact, fact_b: ExtractedFact) -> int:
    """Count distinct overlapping domain concepts (4-char stems + Polish prefix roots)."""
    toks_a = _domain_tokens(fact_a)
    toks_b = _domain_tokens(fact_b)
    if not toks_a or not toks_b:
        return 0
    matched: set[str] = set()
    stems_b = {tok[:4] if len(tok) >= 4 else tok for tok in toks_b}
    for tok_a in toks_a:
        stem_a = tok_a[:4] if len(tok_a) >= 4 else tok_a
        if stem_a in stems_b:
            matched.add(stem_a)
            continue
        # Catch Polish verb/noun aspect pairs like 'skonsultuje' <-> 'konsultację'
        if len(tok_a) >= 6:
            for tok_b in toks_b:
                if len(tok_b) >= 6 and (tok_a[:5] in tok_b or tok_b[:5] in tok_a):
                    matched.add(min(tok_a[:5], tok_b[:5]))
                    break
    return len(matched)


def _has_domain_topic_overlap(fact_a: ExtractedFact, fact_b: ExtractedFact) -> bool:
    return _shared_domain_concept_count(fact_a, fact_b) >= 1


def _min_utterance_distance(codes_a: list[str], codes_b: list[str]) -> int | None:
    nums_a = [int(m.group(1)) for c in codes_a if (m := _UCODE_NUM_RE.search(c))]
    nums_b = [int(m.group(1)) for c in codes_b if (m := _UCODE_NUM_RE.search(c))]
    if not nums_a or not nums_b:
        return None
    return min(abs(a - b) for a in nums_a for b in nums_b)


def _unmatched_domain_token_count(short_fact: ExtractedFact, long_fact: ExtractedFact) -> int:
    """Count distinct domain tokens in ``short_fact`` not matched by ``long_fact``."""
    short_toks = _domain_tokens(short_fact)
    long_toks = _domain_tokens(long_fact)
    if not short_toks:
        return 0
    long_stems = {tok[:4] if len(tok) >= 4 else tok for tok in long_toks}
    unmatched = 0
    for tok in short_toks:
        stem = tok[:4] if len(tok) >= 4 else tok
        if stem in long_stems:
            continue
        if len(tok) >= 6 and any(
            len(lt) >= 6 and (tok[:5] in lt or lt[:5] in tok) for lt in long_toks
        ):
            continue
        unmatched += 1
    return unmatched


def _extract_issue_codes(text: str) -> set[str]:
    """Extract explicit issue/ticket identifiers (e.g. ``BUG-402``, ``JIRA-123``)."""
    codes: set[str] = set()
    for match in _ISSUE_CODE_RE.findall(text):
        prefix = match.split("-", 1)[0]
        if prefix not in _NON_TICKET_CODE_PREFIXES:
            codes.add(match)
    return codes


def _shared_risk_domain_concept_count(fact_a: ExtractedFact, fact_b: ExtractedFact) -> int:
    """Count overlapping domain concepts between two risks excluding generic risk words."""
    toks_a = _domain_tokens(fact_a) - _RISK_GENERIC_STOPWORDS
    toks_b = _domain_tokens(fact_b) - _RISK_GENERIC_STOPWORDS
    if not toks_a or not toks_b:
        return 0
    matched: set[str] = set()
    stems_b = {tok[:4] if len(tok) >= 4 else tok for tok in toks_b}
    for tok_a in toks_a:
        stem_a = tok_a[:4] if len(tok_a) >= 4 else tok_a
        if stem_a in stems_b:
            matched.add(stem_a)
            continue
        if len(tok_a) >= 6:
            for tok_b in toks_b:
                if len(tok_b) >= 6 and (tok_a[:5] in tok_b or tok_b[:5] in tok_a):
                    matched.add(min(tok_a[:5], tok_b[:5]))
                    break
    return len(matched)


def _should_merge_duplicate_risks(
    fact_a: ExtractedFact,
    fact_b: ExtractedFact,
    sim: float,
    *,
    enable_embeddings: bool,
) -> bool:
    """Merge duplicate risks sharing an explicit ticket code or strong topical + semantic match."""
    if fact_a.fact_type != "risk" or fact_b.fact_type != "risk":
        return False
    if has_numeric_conflict(fact_a, fact_b):
        return False

    codes_a = _extract_issue_codes(fact_a.content)
    codes_b = _extract_issue_codes(fact_b.content)
    if codes_a and codes_b and bool(codes_a & codes_b):
        return True

    if enable_embeddings and sim >= _RISK_DUPLICATE_COSINE_THRESHOLD:
        if _shared_risk_domain_concept_count(fact_a, fact_b) >= _RISK_MIN_SHARED_STEMS:
            return True

    return False


def _should_merge_same_owner_actions(
    fact_a: ExtractedFact,
    fact_b: ExtractedFact,
    sim: float,
    *,
    enable_embeddings: bool,
) -> bool:
    """Safe dedup rule for same-owner action items (mid-call agreement + recap).

    NEVER merges two distinct tasks solely because they share the same owner and
    deadline (e.g. two unrelated ``jutro rano`` tasks). Requires either:
      1. ``>= 2`` shared meaningful domain stems, OR
      2. high embedding cosine (``>= 0.74``) when embeddings are enabled, OR
      3. one item is a short vague stub (``len < 42`` with ``< 2`` distinct domain
         nouns absent from the other) and either their utterances are adjacent
         (``<= 3``) or every domain token in the stub is already covered by the other.
    """
    if fact_a.fact_type != "action_item" or fact_b.fact_type != "action_item":
        return False
    if not _owners_match(fact_a.owner, fact_b.owner):
        return False
    if has_numeric_conflict(fact_a, fact_b):
        return False

    shared_concepts = _shared_domain_concept_count(fact_a, fact_b)
    # Strong topical match (>=2 shared domain concepts) overrides soft weekday recap shifts
    # (e.g. mid-call "do piątku" vs end-of-call recap "dziś" / "do wtorku").
    if _has_deadline_conflict(fact_a, fact_b) and shared_concepts < 2:
        return False

    if shared_concepts >= 2:
        return True

    if enable_embeddings and sim >= _SAME_OWNER_ACTION_COSINE_THRESHOLD:
        return True

    len_a = len(fact_a.content.strip())
    len_b = len(fact_b.content.strip())
    short_fact, long_fact = (fact_a, fact_b) if len_a <= len_b else (fact_b, fact_a)
    short_len = min(len_a, len_b)
    long_len = max(len_a, len_b)
    if short_len < _ACTION_STUB_MAX_CHARS and long_len >= short_len + 10:
        unmatched = _unmatched_domain_token_count(short_fact, long_fact)
        if unmatched < 2:
            utt_dist = _min_utterance_distance(fact_a.utterance_codes, fact_b.utterance_codes)
            if (utt_dist is not None and utt_dist <= _STUB_MAX_UTTERANCE_DIST) or (
                shared_concepts >= 1 and unmatched == 0
            ):
                return True

    return False


def _pick_most_specific_deadline(cluster: list[ExtractedFact]) -> str | None:
    """Choose the most specific non-null deadline in a merged cluster."""
    candidates = [f.deadline.strip() for f in cluster if f.deadline and f.deadline.strip()]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda d: (
            int(bool(re.search(r"\d", d))),
            int(bool(_DEADLINE_MONTH_RE.search(d))),
            len(d),
        ),
    )


def _pick_best_content(cluster: list[ExtractedFact]) -> str:
    """Prefer longer, declarative (non-question) descriptions when merging duplicates."""
    return max(
        cluster,
        key=lambda f: (
            int(not f.content.strip().endswith("?")),
            len(f.content.strip()),
            f.base_global_importance,
        ),
    ).content.strip()


def _pick_best_owner(cluster: list[ExtractedFact], fallback: str | None) -> str | None:
    owners = [f.owner.strip() for f in cluster if f.owner and f.owner.strip()]
    if not owners:
        return fallback
    return max(owners, key=len)


def _are_types_compatible(
    type_a: FactType,
    type_b: FactType,
    similarity: float,
    auto_merge_threshold: float,
) -> bool:
    if type_a == type_b:
        return True
    if frozenset({type_a, type_b}) in _COMPATIBLE_TYPE_PAIRS:
        return similarity >= auto_merge_threshold
    return False


def _normalize_matrix(vectors: list[list[float]]) -> np.ndarray:
    mat = np.asarray(vectors, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return mat / norms


def _union_utterance_codes(cluster: list[ExtractedFact]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for fact in cluster:
        for code in fact.utterance_codes:
            if code not in seen:
                seen.add(code)
                ordered.append(code)
    return sorted(ordered)


def _union_topic_tags(
    cluster: list[ExtractedFact],
    extra_tags: list[str] | None = None,
) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    all_tags = [tag for fact in cluster for tag in fact.topic_tags]
    if extra_tags:
        all_tags.extend(extra_tags)
    for tag in all_tags:
        clean = tag.strip()
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            merged.append(clean)
    return merged


def _pick_representative_fact(cluster: list[ExtractedFact]) -> ExtractedFact:
    return max(
        cluster,
        key=lambda f: (
            f.base_global_importance,
            int(bool(f.owner)) + int(bool(f.deadline)),
            len(f.content),
        ),
    )


def _deterministic_merge(cluster: list[ExtractedFact]) -> ExtractedFact:
    rep = _pick_representative_fact(cluster)
    best_content = _pick_best_content(cluster)
    owner = _pick_best_owner(cluster, rep.owner)
    deadline = _pick_most_specific_deadline(cluster)
    quote = rep.quote or next((f.quote for f in cluster if f.quote), "")
    scope = "base" if any(f.scope == "base" for f in cluster) else rep.scope
    role_hash = None if scope == "base" else rep.role_hash

    return ExtractedFact(
        id=rep.id,
        scope=scope,
        role_hash=role_hash,
        fact_type=rep.fact_type,
        content=best_content,
        owner=owner,
        deadline=deadline,
        topic_tags=_union_topic_tags(cluster),
        utterance_codes=_union_utterance_codes(cluster),
        quote=quote,
        base_global_importance=max(f.base_global_importance for f in cluster),
    )


async def _llm_merge_cluster(
    cluster: list[ExtractedFact],
    llm: LLMClient,
    chat_model: str,
    num_ctx: int = 4096,
    num_gpu: int | None = None,
    num_thread: int | None = None,
    think: bool | None = None,
) -> ExtractedFact:
    rep = _pick_representative_fact(cluster)
    items_desc = "\n".join(
        f"- [{f.fact_type}] content={f.content!r}, owner={f.owner!r}, "
        f"deadline={f.deadline!r}, codes={f.utterance_codes}, quote={f.quote!r}"
        for f in cluster
    )
    system_prompt = (
        "You merge duplicate extracted meeting facts into a single concise, accurate fact.\n"
        "Preserve all concrete details (numbers, owners, deadlines) without inventing anything.\n"
        "Keep the same language as the input facts."
    )
    user_prompt = (
        f"Merge these duplicate facts of type `{rep.fact_type}` into one canonical fact:\n"
        f"{items_desc}"
    )

    try:
        merged = await invoke_chat_json(
            llm,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            MergedFactResponse,
            temperature=0.0,
            num_ctx=num_ctx,
            num_gpu=num_gpu,
            num_thread=num_thread,
            model=chat_model,
            think=think,
        )
    except LLMError:
        return _deterministic_merge(cluster)

    fallback = _deterministic_merge(cluster)
    clean_owner = merged.owner.strip() if merged.owner and merged.owner.strip() else fallback.owner
    clean_deadline = (
        merged.deadline.strip()
        if merged.deadline and merged.deadline.strip()
        else fallback.deadline
    )
    clean_quote = merged.quote.strip() or fallback.quote

    return ExtractedFact(
        id=fallback.id,
        scope=fallback.scope,
        role_hash=fallback.role_hash,
        fact_type=fallback.fact_type,
        content=merged.content.strip() or fallback.content,
        owner=clean_owner,
        deadline=clean_deadline,
        topic_tags=_union_topic_tags(cluster, merged.topic_tags),
        utterance_codes=fallback.utterance_codes,
        quote=clean_quote,
        base_global_importance=fallback.base_global_importance,
    )


async def reduce_and_deduplicate_facts(
    facts: list[ExtractedFact],
    llm: LLMClient,
    embed_model: str,
    chat_model: str,
    enable_embeddings: bool = True,
    sim_threshold: float = 0.84,
    auto_merge_threshold: float = 0.93,
    use_llm_merge: bool = False,
    num_ctx: int = 4096,
    num_gpu: int | None = None,
    num_thread: int | None = None,
    embed_num_gpu: int | None | _UnsetType = _UNSET,
    think: bool | None = None,
) -> tuple[list[ExtractedFact], dict[str, list[float]]]:
    """Embed extracted facts in one batch, cluster duplicates, and merge clusters.

    Returns ``(reduced_facts, embeddings_by_fact_id)``. When ``enable_embeddings=False``,
    falls back to lexical Jaccard similarity and returns an empty embeddings dict.
    """
    if not facts:
        return [], {}

    n = len(facts)
    norm_mat: np.ndarray | None = None
    sim_matrix = np.zeros((n, n), dtype=np.float64)

    if enable_embeddings:
        texts = [fact_embedding_text(fact) for fact in facts]
        raw_embeddings = await invoke_embed_batch(
            llm,
            texts,
            model=embed_model,
            num_gpu=embed_num_gpu,
        )
        norm_mat = _normalize_matrix(raw_embeddings)
        sim_matrix = norm_mat @ norm_mat.T
    else:
        for i in range(n):
            sim_matrix[i, i] = 1.0
            for j in range(i + 1, n):
                score = lexical_jaccard(facts[i].content, facts[j].content)
                sim_matrix[i, j] = score
                sim_matrix[j, i] = score

    # Union-Find clustering for compatible pairs meeting sim_threshold.
    parent = list(range(n))
    members: dict[int, list[int]] = {i: [i] for i in range(n)}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def can_merge_components(ra: int, rb: int) -> bool:
        for a in members[ra]:
            for b in members[rb]:
                if has_numeric_conflict(facts[a], facts[b]):
                    return False
                if (
                    facts[a].fact_type == "action_item"
                    and facts[b].fact_type == "action_item"
                    and _has_deadline_conflict(facts[a], facts[b])
                    and _shared_domain_concept_count(facts[a], facts[b]) < 2
                ):
                    return False
                # Complete-linkage guard for risk clusters: every pair across merged
                # risk components must itself satisfy the strict risk duplicate criteria.
                if facts[a].fact_type == "risk" and facts[b].fact_type == "risk":
                    pair_sim = float(sim_matrix[a, b])
                    if enable_embeddings:
                        if not _should_merge_duplicate_risks(
                            facts[a],
                            facts[b],
                            pair_sim,
                            enable_embeddings=True,
                        ):
                            return False
                    else:
                        codes_a = _extract_issue_codes(facts[a].content)
                        codes_b = _extract_issue_codes(facts[b].content)
                        shared_ticket = bool(codes_a and codes_b and (codes_a & codes_b))
                        if not shared_ticket and pair_sim < sim_threshold:
                            return False
        return True

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return True
        if not can_merge_components(ra, rb):
            return False
        if ra < rb:
            parent[rb] = ra
            members[ra].extend(members.pop(rb))
        else:
            parent[ra] = rb
            members[rb].extend(members.pop(ra))
        return True

    linked_sims: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            sim = float(sim_matrix[i, j])
            both_risks = facts[i].fact_type == "risk" and facts[j].fact_type == "risk"
            standard_match = (
                not (both_risks and enable_embeddings)
                and sim >= sim_threshold
                and _are_types_compatible(
                    facts[i].fact_type,
                    facts[j].fact_type,
                    sim,
                    auto_merge_threshold,
                )
                and not has_numeric_conflict(facts[i], facts[j])
            )
            same_owner_action_match = not standard_match and _should_merge_same_owner_actions(
                facts[i],
                facts[j],
                sim,
                enable_embeddings=enable_embeddings,
            )
            duplicate_risk_match = (
                not standard_match
                and not same_owner_action_match
                and _should_merge_duplicate_risks(
                    facts[i],
                    facts[j],
                    sim,
                    enable_embeddings=enable_embeddings,
                )
            )
            if (standard_match or same_owner_action_match or duplicate_risk_match) and union(i, j):
                linked_sims[(i, j)] = sim

    clusters_by_root: dict[int, list[int]] = {}
    for idx in range(n):
        root = find(idx)
        clusters_by_root.setdefault(root, []).append(idx)

    reduced_facts: list[ExtractedFact] = []
    embeddings_out: dict[str, list[float]] = {}

    for indices in clusters_by_root.values():
        cluster_facts = [facts[i] for i in indices]
        if len(indices) == 1:
            merged_fact = cluster_facts[0]
        else:
            edge_sims = [
                linked_sims[(a, b)]
                for pos, a in enumerate(indices)
                for b in indices[pos + 1 :]
                if (a, b) in linked_sims
            ]
            min_edge_sim = min(edge_sims) if edge_sims else 1.0
            if not use_llm_merge or min_edge_sim >= auto_merge_threshold:
                merged_fact = _deterministic_merge(cluster_facts)
            else:
                merged_fact = await _llm_merge_cluster(
                    cluster=cluster_facts,
                    llm=llm,
                    chat_model=chat_model,
                    num_ctx=num_ctx,
                    num_gpu=num_gpu,
                    num_thread=num_thread,
                    think=think,
                )

        reduced_facts.append(merged_fact)

        if norm_mat is not None:
            mean_vec = norm_mat[indices].mean(axis=0)
            norm = float(np.linalg.norm(mean_vec))
            if norm > 0.0:
                mean_vec = mean_vec / norm
            embeddings_out[merged_fact.id] = [float(x) for x in mean_vec]

    return reduced_facts, embeddings_out
