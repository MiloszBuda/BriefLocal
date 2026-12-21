"""Transcript normalization, speaker merging, filler cleanup, and offline language detection."""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.app.models.schemas import (
    DetectedLanguage,
    ParsedTranscript,
    SourceFormat,
    Utterance,
)

DEFAULT_SPEAKER = "Unknown"

# Timestamp regex supporting HH:MM:SS(.mmm|,mmm), MM:SS(.mmm|,mmm), HH:MM:SS, MM:SS
TIMESTAMP_PATTERN = r"(?:\d{1,3}:)?\d{1,2}:[0-5]\d(?:[.,]\d{1,3})?"
_TIMESTAMP_RE = re.compile(
    r"^(?:(?P<h>\d{1,3}):)?(?P<m>\d{1,2}):(?P<s>[0-5]\d)(?:[.,](?P<ms>\d{1,3}))?$"
)

# Words that look like "Label: ..." in plain prose rather than a speaker name
_NON_SPEAKER_LABELS = frozenset(
    {
        "http",
        "https",
        "ftp",
        "mailto",
        "file",
        "url",
        "link",
        "note",
        "uwaga",
        "agenda",
        "summary",
        "podsumowanie",
        "topic",
        "temat",
        "date",
        "data",
        "time",
        "czas",
        "warning",
        "error",
        "info",
        "tip",
        "example",
        "przykład",
        "przyklad",
        "subject",
        "re",
        "fw",
        "fwd",
        "ps",
        "nb",
        "action",
        "decision",
        "risk",
        "question",
        "status",
        "title",
        "tytuł",
        "tytul",
        "decyzja",
        "ryzyko",
        "cel",
        "wniosek",
        "zadanie",
        "priorytet",
    }
)

# Spoken hesitation filler pattern (core token without word boundaries)
# Targets: yyy+, eee+, uhm+, umm+, hmm+, ehm+, erm+
_FILLER_CORE = r"(?:y{3,}|e{3,}|u+h+m+|u+m{2,}|h+m{2,}|e+h+m+|e+r+m+)"
_FILLER_TOKEN_RE = re.compile(rf"(?<![\w-]){_FILLER_CORE}(?![\w-])", re.IGNORECASE)
_ALL_CAPS_PROTECTED = frozenset({"YYYY", "EEE", "ERM", "HMM"})

# Disjoint Polish stopwords (excluding cross-language homographs like i, a, o, to, do, on, my, no)
_PL_STOPWORDS = frozenset(
    {
        "w",
        "na",
        "z",
        "ze",
        "że",
        "się",
        "sie",
        "nie",
        "jest",
        "są",
        "sa",
        "ale",
        "jak",
        "tak",
        "dla",
        "od",
        "po",
        "za",
        "czy",
        "już",
        "juz",
        "tylko",
        "też",
        "tez",
        "jeszcze",
        "może",
        "moze",
        "można",
        "mozna",
        "będzie",
        "bedzie",
        "będziemy",
        "bedziemy",
        "będą",
        "beda",
        "mamy",
        "mam",
        "masz",
        "mają",
        "maja",
        "był",
        "byl",
        "była",
        "byla",
        "było",
        "bylo",
        "były",
        "byly",
        "być",
        "byc",
        "tego",
        "ten",
        "ta",
        "te",
        "tym",
        "tych",
        "tej",
        "który",
        "ktory",
        "która",
        "ktora",
        "które",
        "ktore",
        "których",
        "ktorych",
        "nas",
        "nam",
        "nasz",
        "nasza",
        "nasze",
        "naszej",
        "naszych",
        "wy",
        "oni",
        "one",
        "co",
        "kto",
        "gdzie",
        "kiedy",
        "dlaczego",
        "bo",
        "ponieważ",
        "poniewaz",
        "więc",
        "wiec",
        "żeby",
        "zeby",
        "aby",
        "przed",
        "przez",
        "przy",
        "pod",
        "nad",
        "bez",
        "oraz",
        "albo",
        "lub",
        "ani",
        "bardzo",
        "wszystko",
        "wszyscy",
        "wszystkim",
        "trzeba",
        "musimy",
        "musi",
        "muszę",
        "musze",
        "chcemy",
        "chce",
        "chcę",
        "powinniśmy",
        "powinnismy",
        "powinien",
        "dzisiaj",
        "wczoraj",
        "jutro",
        "teraz",
        "tutaj",
        "tam",
        "więcej",
        "wiecej",
        "mniej",
        "dobrze",
        "dzięki",
        "dzieki",
        "cześć",
        "czesc",
        "zrobić",
        "zrobic",
        "mogę",
        "moge",
        "możemy",
        "mozemy",
        "moglibyśmy",
        "będę",
        "bede",
        "jestem",
        "jesteśmy",
        "jestesmy",
        "jako",
        "jeśli",
        "jesli",
        "jeżeli",
        "jezeli",
        "chyba",
        "raczej",
        "właśnie",
        "wlasnie",
        "wtedy",
        "potem",
        "później",
        "pozniej",
        "najpierw",
        "dalej",
        "sobie",
        "siebie",
        "mnie",
        "ciebie",
        "niego",
        "niej",
        "nich",
        "nim",
        "nią",
        "swoje",
        "swój",
        "swoj",
        "każdy",
        "kazdy",
        "inny",
        "inne",
        "innych",
        "jeden",
        "dwa",
        "trzy",
        "cztery",
        "pięć",
        "piec",
        "rok",
        "roku",
        "lat",
        "dni",
        "czas",
        "czasu",
        "spotkanie",
        "spotkania",
        "ustaliliśmy",
        "ustalilismy",
        "omówimy",
        "omowimy",
        "proszę",
        "prosze",
        "zgadzam",
    }
)

# Disjoint English stopwords (excluding Polish homographs)
_EN_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "of",
        "in",
        "is",
        "it",
        "that",
        "for",
        "with",
        "as",
        "was",
        "were",
        "be",
        "been",
        "being",
        "are",
        "this",
        "these",
        "those",
        "from",
        "by",
        "at",
        "or",
        "but",
        "not",
        "what",
        "which",
        "who",
        "whom",
        "where",
        "when",
        "why",
        "how",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "than",
        "too",
        "very",
        "can",
        "will",
        "would",
        "should",
        "could",
        "shall",
        "may",
        "might",
        "must",
        "have",
        "has",
        "had",
        "having",
        "does",
        "did",
        "doing",
        "done",
        "we",
        "you",
        "your",
        "our",
        "ours",
        "they",
        "their",
        "them",
        "he",
        "she",
        "his",
        "her",
        "its",
        "us",
        "me",
        "about",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "between",
        "under",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "also",
        "just",
        "only",
        "now",
        "already",
        "still",
        "because",
        "since",
        "while",
        "if",
        "unless",
        "until",
        "though",
        "although",
        "need",
        "needs",
        "needed",
        "want",
        "wants",
        "think",
        "know",
        "make",
        "get",
        "got",
        "going",
        "let",
        "lets",
        "please",
        "thanks",
        "thank",
        "yes",
        "yeah",
        "okay",
        "agree",
        "agreed",
        "next",
        "week",
        "month",
        "quarter",
        "today",
        "tomorrow",
        "yesterday",
        "first",
        "second",
        "new",
        "same",
        "well",
        "really",
        "actually",
        "basically",
        "however",
        "therefore",
        "otherwise",
        "everyone",
        "meeting",
    }
)

# English IT / workplace vocabulary common in IT Ponglish transcripts
_EN_TECH_TERMS = frozenset(
    {
        "deployment",
        "deploy",
        "staging",
        "production",
        "latency",
        "rollback",
        "refactor",
        "refactoring",
        "outage",
        "incident",
        "postmortem",
        "throughput",
        "scalability",
        "microservice",
        "microservices",
        "endpoint",
        "endpoints",
        "pipeline",
        "workflow",
        "roadmap",
        "milestone",
        "milestones",
        "deliverable",
        "deliverables",
        "stakeholder",
        "stakeholders",
        "headcount",
        "revenue",
        "churn",
        "onboarding",
        "offboarding",
        "upsell",
        "renewal",
        "scope",
        "timeline",
        "deadline",
        "blocker",
        "blockers",
        "backlog",
        "sprint",
        "standup",
        "retrospective",
        "review",
        "merge",
        "branch",
        "commit",
        "pull",
        "request",
        "release",
        "hotfix",
        "workaround",
        "downtime",
        "uptime",
        "monitoring",
        "alerting",
        "logging",
        "tracing",
        "dashboard",
        "metrics",
        "benchmark",
        "migration",
        "schema",
        "database",
        "cache",
        "caching",
        "queue",
        "broker",
        "cluster",
        "container",
        "kubernetes",
        "docker",
        "serverless",
        "frontend",
        "backend",
        "fullstack",
        "middleware",
        "gateway",
        "proxy",
        "payload",
        "token",
        "authentication",
        "authorization",
        "encryption",
        "compliance",
        "audit",
        "security",
        "vulnerability",
        "performance",
        "optimization",
        "bottleneck",
        "regression",
        "integration",
        "unit",
        "testing",
        "tests",
        "coverage",
        "automation",
        "estimate",
        "estimation",
        "velocity",
        "capacity",
        "bandwidth",
        "alignment",
        "sync",
        "followup",
        "ownership",
        "escalation",
        "priority",
        "priorities",
        "feedback",
        "customer",
        "customers",
        "client",
        "vendor",
        "contract",
        "pricing",
        "budget",
        "forecast",
        "target",
        "growth",
        "issue",
        "issues",
        "ticket",
        "tickets",
        "feature",
        "features",
        "flag",
        "flags",
        "bug",
        "bugs",
        "fix",
        "patch",
        "upgrade",
        "update",
        "service",
        "services",
        "environment",
        "infrastructure",
        "architecture",
        "design",
        "implementation",
        "requirements",
        "specification",
        "documentation",
        "support",
        "maintenance",
        "schedule",
        "overview",
        "risk",
        "risks",
        "impact",
        "root",
        "cause",
        "analysis",
        "solution",
        "approach",
        "strategy",
        "proposal",
        "decision",
        "decisions",
        "team",
        "teams",
        "manager",
        "lead",
        "engineer",
        "engineers",
        "developer",
        "developers",
        "product",
        "sales",
        "executive",
        "board",
        "quarterly",
        "annual",
        "weekly",
        "daily",
        "monthly",
        "high",
        "low",
        "critical",
        "major",
        "minor",
        "urgent",
        "ready",
        "blocked",
        "pending",
        "approved",
        "delayed",
        "ship",
        "shipping",
        "launch",
        "build",
        "check",
        "verify",
        "confirm",
        "approve",
        "discuss",
        "track",
        "investigate",
        "resolve",
        "mitigate",
        "error",
        "errors",
        "rate",
        "limit",
        "limits",
        "load",
        "memory",
        "cost",
        "costs",
        "value",
        "price",
        "deal",
        "deals",
        "code",
        "system",
        "systems",
        "user",
        "users",
        "access",
        "friday",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
    }
)

# Strong English IT/workplace terms & acronyms indicative of IT Ponglish when dense in PL text
_PONGLISH_TECH_TERMS = frozenset(
    {
        "architecture",
        "review",
        "gateway",
        "latency",
        "legacy",
        "release",
        "feature",
        "development",
        "cutover",
        "code",
        "security",
        "payload",
        "plaintext",
        "compliance",
        "request",
        "call",
        "pause",
        "envelope",
        "encryption",
        "producer",
        "consumer",
        "tech",
        "debt",
        "staging",
        "plugin",
        "claim",
        "revocation",
        "pagination",
        "deprecation",
        "header",
        "bugfix",
        "hotfix",
        "runbook",
        "canary",
        "rollout",
        "blameless",
        "postmortem",
        "downtime",
        "timeline",
        "root",
        "cause",
        "deploy",
        "deployment",
        "error",
        "rate",
        "war",
        "room",
        "connection",
        "pool",
        "rollback",
        "query",
        "recovery",
        "timeout",
        "pipeline",
        "linter",
        "freeze",
        "non-emergency",
        "emergency",
        "churn",
        "enterprise",
        "read-only",
        "on-call",
        "outage",
        "refactor",
        "refactoring",
        "throughput",
        "bottleneck",
        "scalability",
        "integration",
        "tests",
        "environment",
        "production",
        "monitoring",
        "alerting",
        "incident",
        "workaround",
        "failover",
        "backoff",
        "circuit",
        "breaker",
        "shard",
        "mesh",
        "ingress",
        "egress",
        "sidecar",
        "helm",
        "terraform",
        "observability",
        "telemetry",
        "tracing",
        "slo",
        "sla",
        "mttr",
        "rto",
        "rpo",
        "poc",
        "bff",
        "dlq",
        "cdc",
        "pii",
        "rbac",
        "jwks",
        "jwt",
        "acl",
        "kms",
        "rca",
        "gmv",
        "arr",
        "sev",
        "sre",
        "ci/cd",
        "adr",
        "oom",
        "gc",
        "trade-off",
        "big-bang",
        "game",
        "day",
        "action",
        "microservice",
        "microservices",
        "endpoint",
        "workflow",
        "benchmark",
        "regression",
        "vulnerability",
        "middleware",
        "proxy",
        "kubernetes",
        "docker",
    }
)

_PL_DIACRITICS_RE = re.compile(r"[ąćęłńóśźż]")
_WORD_RE = re.compile(r"[a-ząćęłńóśźż]+")
_COMPOUND_TOKEN_RE = re.compile(
    r"[a-ząćęłńóśźż0-9]+(?:[-'/][a-ząćęłńóśźż0-9]+)*", re.IGNORECASE
)
_PL_INFLECTION_SUFFIXES = ("em", "ów", "ow", "ach", "ami", "om", "ie", "e", "y", "i", "u", "a")


@dataclass
class RawUtterance:
    """Intermediate utterance structure emitted by format-specific parsers."""

    speaker: str
    text: str
    start_sec: float | None = None
    end_sec: float | None = None
    allow_merge_without_timestamps: bool = True


def normalize_whitespace(text: str) -> str:
    """Collapse internal runs of whitespace into single spaces and strip ends."""
    return re.sub(r"\s+", " ", text).strip()


def parse_timestamp(value: str) -> float | None:
    """Parse ``HH:MM:SS(.mmm|,mmm)`` or ``MM:SS(.mmm|,mmm)`` into seconds."""
    cleaned = value.strip()
    match = _TIMESTAMP_RE.match(cleaned)
    if not match:
        return None

    hours = int(match.group("h")) if match.group("h") is not None else 0
    minutes = int(match.group("m"))
    seconds = int(match.group("s"))
    ms_str = match.group("ms")
    millis = int(ms_str.ljust(3, "0")) / 1000.0 if ms_str is not None else 0.0

    # If 3 parts were provided, minutes must be < 60
    if match.group("h") is not None and minutes >= 60:
        return None

    return hours * 3600.0 + minutes * 60.0 + seconds + millis


def format_timestamp(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS`` (floored to non-negative whole seconds)."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def is_valid_speaker_name(candidate: str) -> bool:
    """Return True if *candidate* looks like a plausible speaker name rather than prose."""
    name = normalize_whitespace(candidate)
    if not name or len(name) > 60:
        return False
    if name.lower() in _NON_SPEAKER_LABELS:
        return False
    # Reject leading bullets or list markers
    if name[0] in "-*•#>":
        return False
    # Reject sentence punctuation that does not appear in names
    if any(ch in name for ch in "?!;\"`{}[]=/\\"):
        return False
    # Must contain at least one alphabetic character
    if not any(ch.isalpha() for ch in name):
        return False
    # At most 5 words (e.g. "Dr. Anna Maria Nowak-Kowalska (PM)")
    words = name.split()
    if len(words) > 5:
        return False
    # Reject periods except initials or short honorifics (e.g., "Dr.", "Mr.", "J.")
    for word in words:
        if "." in word:
            stripped = word.rstrip(".")
            if "." in stripped or len(stripped) > 4:
                return False
    return True


def extract_speaker_prefix(text: str) -> tuple[str | None, str]:
    """Extract a leading ``Speaker: text`` prefix if *text* begins with a valid speaker name."""
    stripped = text.strip()
    colon_idx = stripped.find(":")
    if colon_idx <= 0:
        return None, stripped

    # Avoid URLs like https://... or bare times like 12:30
    after_colon = stripped[colon_idx + 1 :]
    if after_colon.startswith("//"):
        return None, stripped
    if after_colon and not after_colon[0].isspace():
        return None, stripped

    candidate = stripped[:colon_idx].strip()
    if not is_valid_speaker_name(candidate):
        return None, stripped

    return normalize_whitespace(candidate), after_colon.strip()


def clean_fillers(text: str) -> str:
    """Lightly strip obvious spoken hesitation fillers without mangling real PL/EN words."""
    if not text:
        return ""

    # Track whether the very first token was a capitalized filler (to re-capitalize sentence start)
    leading_cap_filler = False
    leading_match = re.match(
        rf"^\s*({_FILLER_CORE})(?![\w-])(?:\.{{2,3}}|[,;])?\s+",
        text,
        flags=re.IGNORECASE,
    )
    if leading_match:
        token = leading_match.group(1)
        if token not in _ALL_CAPS_PROTECTED and token[0].isupper():
            leading_cap_filler = True

    def _replace_parenthetical(match: re.Match[str]) -> str:
        token = match.group(1)
        if token in _ALL_CAPS_PROTECTED:
            return match.group(0)
        return " "

    # 1. Remove parenthetical fillers wrapped in commas: ", yyy," -> " "
    cleaned = re.sub(
        rf",\s*({_FILLER_CORE})(?![\w-])(?:\.{{2,3}})?\s*,",
        _replace_parenthetical,
        text,
        flags=re.IGNORECASE,
    )

    def _replace_sentence_initial(match: re.Match[str]) -> str:
        prefix = match.group(1)
        token = match.group(2)
        next_char = match.group(3)
        if token in _ALL_CAPS_PROTECTED:
            return match.group(0)
        if token[0].isupper():
            next_char = next_char.upper()
        return f"{prefix}{next_char}"

    # 2. Remove fillers after sentence boundary (. ! ?) and preserve sentence capitalization
    cleaned = re.sub(
        rf"(^|[.!?]\s+)({_FILLER_CORE})(?![\w-])(?:\.{{2,3}}|[,;])?\s+(\w)",
        _replace_sentence_initial,
        cleaned,
        flags=re.IGNORECASE,
    )

    def _replace_standalone(match: re.Match[str]) -> str:
        token = match.group(1)
        if token in _ALL_CAPS_PROTECTED:
            return match.group(0)
        return ""

    # 3. Remove remaining standalone filler tokens (with optional trailing ellipsis)
    cleaned = re.sub(
        rf"(?<![\w-])({_FILLER_CORE})(?![\w-])(?:\.{{2,3}})?",
        _replace_standalone,
        cleaned,
        flags=re.IGNORECASE,
    )

    # 4. Repair punctuation & spacing artifacts left by removed fillers
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r",\s*,+", ",", cleaned)
    cleaned = re.sub(r",\s*([.!?])", r"\1", cleaned)
    cleaned = re.sub(r"^\s*[,;:.]+\s*", "", cleaned)
    cleaned = normalize_whitespace(cleaned)

    if leading_cap_filler and cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]

    return cleaned


def _is_ponglish_tech_token(token: str) -> bool:
    """Return True if *token* matches an English IT Ponglish term (including PL inflections)."""
    low = token.lower()
    if low in _PONGLISH_TECH_TERMS:
        return True
    # Handle apostrophe Polish inflections like "release'u", "feature'ów", "service'u"
    base = low.split("'")[0]
    if base in _PONGLISH_TECH_TERMS:
        return True
    # Handle Polish noun/verb endings attached to English stems (e.g. "stagingu", "deploye")
    for suf in _PL_INFLECTION_SUFFIXES:
        if len(base) > len(suf) + 3 and base.endswith(suf):
            if base[: -len(suf)] in _PONGLISH_TECH_TERMS:
                return True
    return False


def detect_language(text: str) -> DetectedLanguage:
    """Deterministic offline classifier for Polish (pl), English (en), and Ponglish (mixed)."""
    if not text or not text.strip():
        return "en"

    tokens = _WORD_RE.findall(text.lower())
    if not tokens:
        return "en"

    pl_stop_hits = 0
    pl_diacritic_only_hits = 0
    en_stop_hits = 0
    en_tech_hits = 0

    for tok in tokens:
        has_pl_diacritic = bool(_PL_DIACRITICS_RE.search(tok))
        if tok in _PL_STOPWORDS:
            pl_stop_hits += 1
        elif has_pl_diacritic:
            pl_diacritic_only_hits += 1
        elif tok in _EN_STOPWORDS:
            en_stop_hits += 1
        elif tok in _EN_TECH_TERMS:
            en_tech_hits += 1

    pl_score = pl_stop_hits + 0.85 * pl_diacritic_only_hits
    en_score = en_stop_hits + 0.55 * en_tech_hits

    if pl_score == 0.0 and en_score == 0.0:
        return "pl" if _PL_DIACRITICS_RE.search(text.lower()) else "en"

    total = pl_score + en_score
    pl_share = pl_score / total

    # 1. Bilingual / code-switched PL + EN text (significant share from both languages)
    if (
        pl_score >= 1.0
        and en_score >= 1.0
        and 0.18 <= pl_share <= 0.82
        and (en_stop_hits >= 2 or en_tech_hits >= 3 or (total <= 6.0 and en_score >= 1.0))
        and (pl_stop_hits >= 2 or pl_diacritic_only_hits >= 2 or (total <= 6.0 and pl_score >= 1.0))
    ):
        return "mixed"

    # 2. Polish-grammar IT Ponglish: Polish is dominant, but English IT/engineering jargon
    #    (including Polish-inflected stems like "release'u", "stagingu", "deploye") is dense.
    if pl_score > en_score and pl_stop_hits >= 3:
        compound_tokens = _COMPOUND_TOKEN_RE.findall(text)
        if compound_tokens:
            ponglish_hits = sum(1 for t in compound_tokens if _is_ponglish_tech_token(t))
            ponglish_density = ponglish_hits / len(compound_tokens)
            if ponglish_hits >= 4 and ponglish_density >= 0.045:
                return "mixed"

    return "pl" if pl_score >= en_score else "en"


_UNKNOWN_MAX_MERGE_GAP_SEC = 1.5
_MAX_MERGED_WORDS = 220
_MAX_MERGED_DURATION_SEC = 45.0


def _merge_raw_utterances(
    raw_utterances: list[RawUtterance],
    max_merge_gap_sec: float = 3.0,
    max_merged_words: int = _MAX_MERGED_WORDS,
    max_merged_duration_sec: float = _MAX_MERGED_DURATION_SEC,
) -> list[RawUtterance]:
    """Merge consecutive utterances from the same speaker within safe gap and length bounds."""
    merged: list[RawUtterance] = []
    # Track the latest timestamp seen in each merged entry for multi-turn chaining
    last_timestamps: list[float | None] = []

    for item in raw_utterances:
        speaker = normalize_whitespace(item.speaker) or DEFAULT_SPEAKER
        cleaned_text = clean_fillers(item.text)
        if not cleaned_text:
            continue

        item_last_ts = item.end_sec if item.end_sec is not None else item.start_sec

        if merged:
            prev = merged[-1]
            prev_last_ts = last_timestamps[-1]
            same_speaker = prev.speaker.casefold() == speaker.casefold()
            is_unknown = speaker.casefold() == DEFAULT_SPEAKER.casefold()
            effective_gap_limit = (
                min(max_merge_gap_sec, _UNKNOWN_MAX_MERGE_GAP_SEC)
                if is_unknown
                else max_merge_gap_sec
            )

            should_merge = False
            if same_speaker:
                if prev_last_ts is not None and item.start_sec is not None:
                    gap = item.start_sec - prev_last_ts
                    if 0.0 <= gap <= effective_gap_limit:
                        should_merge = True
                elif (
                    not is_unknown
                    and item.allow_merge_without_timestamps
                    and prev.allow_merge_without_timestamps
                ):
                    should_merge = True

            if should_merge:
                combined_words = len(prev.text.split()) + len(cleaned_text.split())
                if combined_words > max_merged_words:
                    should_merge = False
            if should_merge and prev.start_sec is not None and item_last_ts is not None:
                if (item_last_ts - prev.start_sec) > max_merged_duration_sec:
                    should_merge = False

            if should_merge:
                prev.text = f"{prev.text} {cleaned_text}"
                if item.end_sec is not None:
                    if prev.end_sec is None or item.end_sec > prev.end_sec:
                        prev.end_sec = item.end_sec
                if item_last_ts is not None:
                    last_timestamps[-1] = (
                        item_last_ts
                        if prev_last_ts is None
                        else max(prev_last_ts, item_last_ts)
                    )
                continue

        merged.append(
            RawUtterance(
                speaker=speaker,
                text=cleaned_text,
                start_sec=item.start_sec,
                end_sec=item.end_sec,
                allow_merge_without_timestamps=item.allow_merge_without_timestamps,
            )
        )
        last_timestamps.append(item_last_ts)

    return merged


def normalize_utterances(
    raw_utterances: list[RawUtterance],
    source_format: SourceFormat,
    max_merge_gap_sec: float = 3.0,
) -> ParsedTranscript:
    """Merge, clean, assign U-codes, render canonical_text with exact offsets, and detect lang."""
    merged = _merge_raw_utterances(raw_utterances, max_merge_gap_sec=max_merge_gap_sec)

    # Fallback if filler cleaning stripped everything from non-empty raw utterances
    if not merged and raw_utterances:
        for item in raw_utterances:
            fallback_text = normalize_whitespace(item.text)
            if fallback_text:
                merged.append(
                    RawUtterance(
                        speaker=normalize_whitespace(item.speaker) or DEFAULT_SPEAKER,
                        text=fallback_text,
                        start_sec=item.start_sec,
                        end_sec=item.end_sec,
                    )
                )

    canonical_lines: list[str] = []
    utterances: list[Utterance] = []
    cursor = 0

    for idx, item in enumerate(merged):
        num = idx + 1
        code = f"U{num:04d}" if num >= 1000 else f"U{num:03d}"

        if item.start_sec is not None:
            line = f"[{code}] [{format_timestamp(item.start_sec)}] {item.speaker}: {item.text}"
        else:
            line = f"[{code}] {item.speaker}: {item.text}"

        start_char = cursor
        end_char = start_char + len(line)
        canonical_lines.append(line)
        cursor = end_char + 1  # +1 for the '\n' separator joining lines

        utterances.append(
            Utterance(
                utterance_code=code,
                seq_index=idx,
                speaker=item.speaker,
                start_sec=item.start_sec,
                end_sec=item.end_sec,
                start_char=start_char,
                end_char=end_char,
                text=item.text,
            )
        )

    canonical_text = "\n".join(canonical_lines)
    # Detect language strictly on spoken utterance text (excluding speaker names and U-codes)
    spoken_text = " ".join(u.text for u in utterances)
    detected_language = detect_language(spoken_text)

    return ParsedTranscript(
        source_format=source_format,
        detected_language=detected_language,
        canonical_text=canonical_text,
        utterances=utterances,
    )
