"""Adapter for importing AMI Meeting Corpus meetings into the eval benchmark schema.

Supports:
- AMI NXT XML per-speaker word files (``*.A.words.xml``, ``*.B.words.xml``, ...)
- Merged utterance XML files (``<utterance>``, ``<turn>``, ``<segment>``)
- AMI JSON exports (structured utterance lists or HuggingFace dialogue/summary JSON)
- Plain-text AMI transcripts (``Speaker: text``, ``[HH:MM:SS] Speaker: text``,
  or ``start end Speaker: text``)
- AMI abstractive/extractive summary files (``*.abssumm.xml``, ``*.extsumm.xml``,
  JSON, or sectioned plain-text summaries)

Converted meetings produce ``transcript.txt`` and ``gold.json`` using the exact
same schema as the curated datasets in ``eval/datasets/``.
"""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval import CANONICAL_ROLE_IDS

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "have", "will",
        "would", "could", "should", "they", "their", "them", "been", "being",
        "were", "was", "are", "not", "but", "about", "into", "over", "also",
        "more", "than", "then", "when", "what", "which", "while", "there",
        "here", "some", "each", "other", "such", "only", "very", "just",
        "need", "needs", "made", "make", "next", "meeting", "group", "team",
        "decided", "agreed", "discussed", "going", "want", "wanted", "using",
    }
)

_AMI_ROLE_SPEAKER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(project\s+manager|pm)\b", re.IGNORECASE), "Project Manager"),
    (re.compile(r"\b(industrial\s+designer|id)\b", re.IGNORECASE), "Industrial Designer"),
    (
        re.compile(
            r"\b(user\s+interface\s+designer|interface\s+designer|ui\s+designer|ui)\b",
            re.IGNORECASE,
        ),
        "User Interface Designer",
    ),
    (re.compile(r"\b(marketing\s+expert|marketing|me)\b", re.IGNORECASE), "Marketing Expert"),
    (re.compile(r"\b(speaker\s+[A-Z])\b", re.IGNORECASE), ""),
)

_DEADLINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(by\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday"
        r"|tomorrow|next\s+\w+|end\s+of\s+\w+|\w+\s+\d{1,2}))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(before\s+(?:the\s+)?next\s+meeting|before\s+\w+\s+\d{1,2}|next\s+week)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(within\s+\d+\s+(?:days?|weeks?|hours?))\b", re.IGNORECASE),
)

_NO_SPACE_BEFORE = frozenset({".", ",", "?", "!", ";", ":", ")", "]", "}", "%"})
_CONTRACTION_PREFIXES = ("'", "n't", "'s", "'re", "'ve", "'ll", "'d", "'m")

_DEV_HINTS = (
    "design", "technical", "interface", "button", "chip", "battery", "hardware",
    "component", "lcd", "voice", "sensor", "prototype", "architecture", "api",
    "scroll", "infrared", "bluetooth", "material", "rubber", "titanium", "speech",
    "engineering", "integration", "system",
)
_PM_HINTS = (
    "user", "feature", "target", "market", "product", "customer", "price",
    "selling", "scope", "requirement", "roadmap", "young", "fashion", "look",
    "usability", "priority", "brand", "remote", "function",
)
_EM_HINTS = (
    "budget", "cost", "schedule", "deadline", "time", "risk", "problem",
    "issue", "constraint", "dependency", "process", "milestone", "coordinate",
    "delay", "limit", "euro", "dollar", "staff", "team",
)


@dataclass
class AMIUtterance:
    """Normalized utterance parsed from an AMI transcript source."""

    speaker: str
    text: str
    start_sec: float | None = None
    end_sec: float | None = None

    def format_line(self) -> str:
        """Render as ``[HH:MM:SS] Speaker: text`` (or ``Speaker: text`` if untimed)."""
        if self.start_sec is not None:
            ts = _format_timestamp(self.start_sec)
            return f"[{ts}] {self.speaker}: {self.text}"
        return f"{self.speaker}: {self.text}"


def _format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _normalize_speaker(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        return "Speaker Unknown"
    if len(cleaned) == 1 and cleaned.isalpha():
        return f"Speaker {cleaned.upper()}"
    return cleaned


def _join_ami_words(words: list[tuple[str, bool]]) -> str:
    parts: list[str] = []
    for token, is_punc in words:
        tok = token.strip()
        if not tok:
            continue
        if not parts:
            parts.append(tok)
            continue
        if is_punc or tok in _NO_SPACE_BEFORE or tok.startswith(_CONTRACTION_PREFIXES):
            parts[-1] = parts[-1] + tok
        else:
            parts.append(tok)
    return " ".join(parts).strip()


def _parse_float(value: str | float | int | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_timestamp_str(ts: str) -> float | None:
    match = re.match(r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:[.,](\d+))?$", ts.strip())
    if not match:
        return None
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2))
    secs = int(match.group(3))
    frac = float(f"0.{match.group(4)}") if match.group(4) else 0.0
    return hours * 3600 + minutes * 60 + secs + frac


def _extract_speaker_from_words_filename(path: Path) -> str:
    match = re.search(r"\.([A-Za-z0-9]+)\.words\.xml$", path.name)
    if match:
        return _normalize_speaker(match.group(1))
    return _normalize_speaker(path.stem.split(".")[-1])


def _parse_words_xml_files(
    xml_files: list[Path], pause_threshold_sec: float = 2.0
) -> list[AMIUtterance]:
    """Parse one or more AMI NXT ``*.words.xml`` files into merged utterances."""
    tokens: list[tuple[float, float, str, str, bool]] = []
    fallback_time = 0.0

    for xml_path in sorted(xml_files):
        speaker = _extract_speaker_from_words_filename(xml_path)
        tree = ET.parse(xml_path)
        root = tree.getroot()
        for elem in root.iter():
            tag = elem.tag.split("}")[-1].lower()
            if tag != "w":
                continue
            text = (elem.text or "").strip()
            if not text:
                continue
            start = _parse_float(elem.attrib.get("starttime") or elem.attrib.get("start"))
            end = _parse_float(elem.attrib.get("endtime") or elem.attrib.get("end"))
            if start is None:
                start = fallback_time
            if end is None:
                end = start + 0.2
            fallback_time = max(fallback_time, end)
            is_punc = str(elem.attrib.get("punc", "")).lower() == "true"
            tokens.append((start, end, speaker, text, is_punc))

    tokens.sort(key=lambda item: (item[0], item[1]))
    if not tokens:
        return []

    utterances: list[AMIUtterance] = []
    cur_speaker = tokens[0][2]
    cur_start = tokens[0][0]
    cur_end = tokens[0][1]
    cur_words: list[tuple[str, bool]] = [(tokens[0][3], tokens[0][4])]

    for start, end, speaker, text, is_punc in tokens[1:]:
        gap = start - cur_end
        if speaker == cur_speaker and gap <= pause_threshold_sec:
            cur_words.append((text, is_punc))
            cur_end = max(cur_end, end)
        else:
            joined = _join_ami_words(cur_words)
            if joined:
                utterances.append(
                    AMIUtterance(
                        speaker=cur_speaker,
                        text=joined,
                        start_sec=cur_start,
                        end_sec=cur_end,
                    )
                )
            cur_speaker = speaker
            cur_start = start
            cur_end = end
            cur_words = [(text, is_punc)]

    joined = _join_ami_words(cur_words)
    if joined:
        utterances.append(
            AMIUtterance(
                speaker=cur_speaker,
                text=joined,
                start_sec=cur_start,
                end_sec=cur_end,
            )
        )
    return utterances


def _parse_single_xml_transcript(xml_path: Path) -> list[AMIUtterance]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    utterances: list[AMIUtterance] = []

    has_w = any(elem.tag.split("}")[-1].lower() == "w" for elem in root.iter())
    if has_w and not any(
        elem.tag.split("}")[-1].lower() in {"utterance", "turn", "segment"}
        for elem in root.iter()
    ):
        return _parse_words_xml_files([xml_path])

    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag not in {"utterance", "turn", "segment"}:
            continue
        speaker = _normalize_speaker(
            elem.attrib.get("speaker")
            or elem.attrib.get("participant")
            or elem.attrib.get("channel")
            or "Unknown"
        )
        start = _parse_float(
            elem.attrib.get("starttime")
            or elem.attrib.get("start")
            or elem.attrib.get("transcriber_start")
        )
        end = _parse_float(
            elem.attrib.get("endtime")
            or elem.attrib.get("end")
            or elem.attrib.get("transcriber_end")
        )
        text = " ".join("".join(elem.itertext()).split())
        if text:
            utterances.append(
                AMIUtterance(speaker=speaker, text=text, start_sec=start, end_sec=end)
            )
    return utterances


def _parse_txt_transcript(text: str) -> list[AMIUtterance]:
    utterances: list[AMIUtterance] = []
    bracket_ts = re.compile(r"^\[([0-9:.,]+)\]\s*([^:]{1,60}):\s*(.+)$")
    sec_pair = re.compile(r"^(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+([^:]{1,60}):\s*(.+)$")
    speaker_only = re.compile(r"^([^:]{1,60}):\s*(.+)$")

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_ts = bracket_ts.match(line)
        if m_ts:
            utterances.append(
                AMIUtterance(
                    speaker=_normalize_speaker(m_ts.group(2)),
                    text=m_ts.group(3).strip(),
                    start_sec=_parse_timestamp_str(m_ts.group(1)),
                )
            )
            continue
        m_sec = sec_pair.match(line)
        if m_sec:
            utterances.append(
                AMIUtterance(
                    speaker=_normalize_speaker(m_sec.group(3)),
                    text=m_sec.group(4).strip(),
                    start_sec=float(m_sec.group(1)),
                    end_sec=float(m_sec.group(2)),
                )
            )
            continue
        m_spk = speaker_only.match(line)
        if m_spk:
            utterances.append(
                AMIUtterance(
                    speaker=_normalize_speaker(m_spk.group(1)),
                    text=m_spk.group(2).strip(),
                )
            )
            continue
        if utterances:
            utterances[-1].text = f"{utterances[-1].text} {line}"
        else:
            utterances.append(AMIUtterance(speaker="Speaker Unknown", text=line))
    return utterances


def _parse_json_transcript(json_path: Path) -> list[AMIUtterance]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if isinstance(data.get("dialogue"), str):
            return _parse_txt_transcript(data["dialogue"])
        records = data.get("utterances") or data.get("transcript") or data.get("turns") or []
    elif isinstance(data, list):
        records = data
    else:
        records = []

    utterances: list[AMIUtterance] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        text = str(rec.get("text") or rec.get("utterance") or rec.get("content") or "").strip()
        if not text:
            continue
        speaker = _normalize_speaker(
            str(rec.get("speaker") or rec.get("participant") or rec.get("role") or "Unknown")
        )
        start = _parse_float(rec.get("start_sec") or rec.get("starttime") or rec.get("start"))
        end = _parse_float(rec.get("end_sec") or rec.get("endtime") or rec.get("end"))
        utterances.append(
            AMIUtterance(speaker=speaker, text=text, start_sec=start, end_sec=end)
        )
    return utterances


def parse_ami_transcript(source: Path, pause_threshold_sec: float = 2.0) -> list[AMIUtterance]:
    """Parse an AMI transcript file or directory into normalized utterances."""
    source = Path(source)
    if source.is_dir():
        words_files = sorted(source.glob("*.words.xml"))
        if words_files:
            return _parse_words_xml_files(words_files, pause_threshold_sec=pause_threshold_sec)
        patterns = (
            "*transcript*.xml",
            "*transcript*.json",
            "*transcript*.txt",
            "*.json",
            "*.txt",
        )
        for pattern in patterns:
            matches = [
                p
                for p in sorted(source.glob(pattern))
                if not any(tag in p.name.lower() for tag in ("summ", "gold", "manifest"))
            ]
            if matches:
                return parse_ami_transcript(matches[0], pause_threshold_sec=pause_threshold_sec)
        raise FileNotFoundError(f"No supported AMI transcript files found in {source}")

    suffix = source.suffix.lower()
    if suffix == ".xml":
        return _parse_single_xml_transcript(source)
    if suffix == ".json":
        return _parse_json_transcript(source)
    if suffix == ".txt":
        return _parse_txt_transcript(source.read_text(encoding="utf-8"))
    raise ValueError(f"Unsupported AMI transcript format: {source}")


def _extract_keywords(text: str, max_keywords: int = 5) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_./-]{1,}", text)
    seen: set[str] = set()
    keywords: list[str] = []
    for tok in tokens:
        low = tok.lower().strip(".,;:")
        if len(low) < 3 or low in _STOPWORDS:
            continue
        if low not in seen:
            seen.add(low)
            keywords.append(tok.strip(".,;:"))
        if len(keywords) >= max_keywords:
            break
    if not keywords and tokens:
        keywords.append(tokens[0])
    return keywords


def _infer_owner(text: str) -> str:
    for pattern, canonical in _AMI_ROLE_SPEAKER_PATTERNS:
        m = pattern.search(text)
        if m:
            return canonical or m.group(1).title()
    lead_name = re.match(
        r"^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:will|to|should|must|is\s+to)\b",
        text,
    )
    if lead_name and lead_name.group(1).lower() not in {"the", "they", "team", "group"}:
        return lead_name.group(1)
    return "Unassigned"


def _infer_deadline(text: str) -> str | None:
    for pattern in _DEADLINE_PATTERNS:
        m = pattern.search(text)
        if m:
            return m.group(1).strip()
    return None


def _parse_abssumm_xml(xml_path: Path) -> dict[str, list[str]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    sections: dict[str, list[str]] = {
        "abstract": [],
        "decisions": [],
        "actions": [],
        "problems": [],
    }
    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag in sections:
            sentences = [
                " ".join("".join(child.itertext()).split())
                for child in elem
                if child.tag.split("}")[-1].lower() in {"sentence", "s", "item"}
            ]
            sentences = [s for s in sentences if s]
            if sentences:
                sections[tag].extend(sentences)
            else:
                direct = " ".join("".join(elem.itertext()).split())
                if direct:
                    sections[tag].append(direct)
    return sections


def _parse_summary_txt(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {
        "abstract": [],
        "decisions": [],
        "actions": [],
        "problems": [],
    }
    header_map = {
        "abstract": "abstract",
        "summary": "abstract",
        "decisions": "decisions",
        "decision": "decisions",
        "actions": "actions",
        "action items": "actions",
        "problems": "problems",
        "risks": "problems",
        "issues": "problems",
        "problems/issues": "problems",
    }
    current_section: str | None = None
    unclassified: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        header_key = line.rstrip(":").lower()
        if header_key in header_map:
            current_section = header_map[header_key]
            continue
        cleaned = re.sub(r"^[-*•]\s+|\d+[.)]\s+", "", line).strip()
        if not cleaned:
            continue
        if current_section is not None:
            sections[current_section].append(cleaned)
        else:
            unclassified.append(cleaned)

    if unclassified:
        blob = " ".join(unclassified)
        for sent in re.split(r"(?<=[.!?])\s+", blob):
            s = sent.strip()
            if not s:
                continue
            low = s.lower()
            if any(w in low for w in ("decided", "agreed", "decision", "chosen", "selected")):
                sections["decisions"].append(s)
            elif any(
                w in low for w in ("will ", "action", "prepare", "research", "work on", "present")
            ):
                sections["actions"].append(s)
            elif any(
                w in low for w in ("problem", "issue", "risk", "concern", "constraint", "limit")
            ):
                sections["problems"].append(s)
            else:
                sections["abstract"].append(s)
    return sections


def _build_role_gold(
    decisions: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    risks: list[dict[str, Any]],
) -> dict[str, dict[str, list[str]]]:
    all_items: list[str] = (
        [d["text"] for d in decisions]
        + [a["task"] for a in actions]
        + [r["text"] for r in risks]
    )

    def _score(text: str, hints: tuple[str, ...]) -> int:
        low = text.lower()
        return sum(1 for h in hints if h in low)

    role_hints = {
        "preset-pm": _PM_HINTS,
        "preset-dev": _DEV_HINTS,
        "preset-em": _EM_HINTS,
    }
    role_gold: dict[str, dict[str, list[str]]] = {}
    for role_id, hints in role_hints.items():
        ranked = sorted(all_items, key=lambda item: _score(item, hints), reverse=True)
        must = [item for item in ranked if _score(item, hints) > 0][:3]
        if not must and ranked:
            must = ranked[: min(2, len(ranked))]
        low_prio = [item for item in reversed(ranked) if item not in must][:2]
        if not low_prio:
            low_prio = ["Minor off-topic conversational remarks and procedural chatter"]
        role_gold[role_id] = {
            "must_surface": must,
            "low_priority": low_prio,
        }
    return role_gold


def parse_ami_summary(
    source: Path,
    meeting_id: str | None = None,
    title: str | None = None,
    transcript_file: str = "transcript.txt",
) -> dict[str, Any]:
    """Parse an AMI summary file (XML, JSON, or TXT) into the canonical ``gold.json`` schema."""
    source = Path(source)
    resolved_id = meeting_id or source.stem.split(".")[0]
    resolved_title = title or f"AMI Meeting Corpus — {resolved_id}"

    glossary_terms: list[dict[str, str]] = []
    explicit_role_gold: dict[str, Any] | None = None

    if source.suffix.lower() == ".xml":
        sections = _parse_abssumm_xml(source)
        raw_decisions = sections["decisions"]
        raw_actions = sections["actions"]
        raw_risks = sections["problems"]
    elif source.suffix.lower() == ".json":
        data = json.loads(source.read_text(encoding="utf-8"))
        resolved_id = str(data.get("meeting_id") or data.get("id") or resolved_id)
        resolved_title = str(data.get("title") or resolved_title)
        glossary_terms = list(data.get("glossary_terms") or [])
        explicit_role_gold = data.get("role_gold")

        if "gold_decisions" in data or "gold_action_items" in data or "gold_risks" in data:
            gold_decisions = list(data.get("gold_decisions") or [])
            gold_actions = list(data.get("gold_action_items") or [])
            gold_risks = list(data.get("gold_risks") or [])
            role_gold = explicit_role_gold or _build_role_gold(
                gold_decisions, gold_actions, gold_risks
            )
            return {
                "meeting_id": resolved_id,
                "title": resolved_title,
                "language": str(data.get("language") or "en"),
                "transcript_file": transcript_file,
                "glossary_terms": glossary_terms,
                "gold_decisions": gold_decisions,
                "gold_action_items": gold_actions,
                "gold_risks": gold_risks,
                "role_gold": role_gold,
            }

        if isinstance(data.get("summary"), str) and not any(
            k in data for k in ("decisions", "actions", "action_items", "problems", "risks")
        ):
            sections = _parse_summary_txt(data["summary"])
            raw_decisions = sections["decisions"]
            raw_actions = sections["actions"]
            raw_risks = sections["problems"]
        else:
            raw_decisions = list(data.get("decisions") or [])
            raw_actions = list(data.get("actions") or data.get("action_items") or [])
            raw_risks = list(data.get("problems") or data.get("risks") or [])
    elif source.suffix.lower() == ".txt":
        sections = _parse_summary_txt(source.read_text(encoding="utf-8"))
        raw_decisions = sections["decisions"]
        raw_actions = sections["actions"]
        raw_risks = sections["problems"]
    else:
        raise ValueError(f"Unsupported AMI summary format: {source}")

    gold_decisions: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_decisions, start=1):
        if isinstance(item, dict):
            text = str(item.get("text") or "").strip()
            keywords = list(item.get("keywords") or _extract_keywords(text))
            speaker = str(item.get("speaker") or _infer_owner(text))
        else:
            text = str(item).strip()
            keywords = _extract_keywords(text)
            speaker = _infer_owner(text)
        if text:
            gold_decisions.append(
                {
                    "id": f"D{idx}",
                    "text": text,
                    "keywords": keywords,
                    "speaker": speaker,
                }
            )

    gold_actions: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_actions, start=1):
        if isinstance(item, dict):
            task = str(item.get("task") or item.get("text") or "").strip()
            owner = str(item.get("owner") or _infer_owner(task))
            deadline = item.get("deadline", _infer_deadline(task))
            keywords = list(item.get("keywords") or _extract_keywords(task))
        else:
            task = str(item).strip()
            owner = _infer_owner(task)
            deadline = _infer_deadline(task)
            keywords = _extract_keywords(task)
        if task:
            gold_actions.append(
                {
                    "id": f"A{idx}",
                    "owner": owner,
                    "task": task,
                    "deadline": deadline,
                    "keywords": keywords,
                }
            )

    gold_risks: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_risks, start=1):
        if isinstance(item, dict):
            text = str(item.get("text") or "").strip()
            keywords = list(item.get("keywords") or _extract_keywords(text))
        else:
            text = str(item).strip()
            keywords = _extract_keywords(text)
        if text:
            gold_risks.append(
                {
                    "id": f"R{idx}",
                    "text": text,
                    "keywords": keywords,
                }
            )

    role_gold = explicit_role_gold or _build_role_gold(gold_decisions, gold_actions, gold_risks)
    # Keep only canonical preset role IDs
    role_gold = {k: v for k, v in role_gold.items() if k in CANONICAL_ROLE_IDS}

    return {
        "meeting_id": resolved_id,
        "title": resolved_title,
        "language": "en",
        "transcript_file": transcript_file,
        "glossary_terms": glossary_terms,
        "gold_decisions": gold_decisions,
        "gold_action_items": gold_actions,
        "gold_risks": gold_risks,
        "role_gold": role_gold,
    }


def _find_summary_file(input_dir: Path) -> Path | None:
    for pattern in (
        "*.abssumm.xml",
        "*.extsumm.xml",
        "*summary*.json",
        "*summary*.txt",
        "*abssumm*.txt",
        "gold.json",
    ):
        matches = sorted(input_dir.glob(pattern))
        if matches:
            return matches[0]
    # Single combined AMI JSON (contains both dialogue/utterances and summary/decisions)
    for json_file in sorted(input_dir.glob("*.json")):
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and any(
            k in data for k in ("summary", "decisions", "actions", "gold_decisions")
        ):
            return json_file
    return None


def load_ami_meeting(
    input_path: Path,
    meeting_id: str | None = None,
    title: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Load an AMI meeting directory or JSON file into ``(transcript_text, gold)``."""
    input_path = Path(input_path)
    if input_path.is_file():
        utterances = parse_ami_transcript(input_path)
        resolved_id = meeting_id or input_path.stem.split(".")[0]
        gold = parse_ami_summary(input_path, meeting_id=resolved_id, title=title)
    else:
        utterances = parse_ami_transcript(input_path)
        resolved_id = meeting_id or input_path.name
        summary_file = _find_summary_file(input_path)
        if summary_file is not None:
            gold = parse_ami_summary(summary_file, meeting_id=resolved_id, title=title)
        else:
            gold = {
                "meeting_id": resolved_id,
                "title": title or f"AMI Meeting Corpus — {resolved_id}",
                "language": "en",
                "transcript_file": "transcript.txt",
                "glossary_terms": [],
                "gold_decisions": [],
                "gold_action_items": [],
                "gold_risks": [],
                "role_gold": _build_role_gold([], [], []),
            }

    transcript_text = "\n".join(u.format_line() for u in utterances) + "\n"
    return transcript_text, gold


def convert_ami_meeting(
    input_path: Path,
    output_dir: Path,
    meeting_id: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Convert an AMI meeting into ``output_dir/transcript.txt`` and ``output_dir/gold.json``."""
    transcript_text, gold = load_ami_meeting(input_path, meeting_id=meeting_id, title=title)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / gold["transcript_file"]).write_text(transcript_text, encoding="utf-8")
    (output_dir / "gold.json").write_text(
        json.dumps(gold, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return gold


def import_ami_directory(source_root: Path, output_root: Path) -> list[dict[str, Any]]:
    """Batch-import all AMI meeting subdirectories or combined JSON files under ``source_root``."""
    source_root = Path(source_root)
    output_root = Path(output_root)
    imported: list[dict[str, Any]] = []

    candidates: list[Path] = []
    if any(source_root.glob("*.words.xml")):
        candidates.append(source_root)
    else:
        for child in sorted(source_root.iterdir()):
            if child.is_dir():
                candidates.append(child)
            elif (
                child.is_file()
                and child.suffix.lower() == ".json"
                and child.name != "manifest.json"
            ):
                candidates.append(child)

    for candidate in candidates:
        case_id = candidate.stem.split(".")[0] if candidate.is_file() else candidate.name
        gold = convert_ami_meeting(candidate, output_root / case_id, meeting_id=case_id)
        imported.append(gold)

    manifest = {
        "schema_version": "1.0",
        "canonical_roles": list(CANONICAL_ROLE_IDS),
        "datasets": [
            {
                "meeting_id": g["meeting_id"],
                "title": g["title"],
                "language": g["language"],
                "format": "txt",
                "transcript_path": f"{g['meeting_id']}/{g['transcript_file']}",
                "gold_path": f"{g['meeting_id']}/gold.json",
                "roles": list(g["role_gold"].keys()),
                "category": "ami_corpus",
                "is_long": False,
            }
            for g in imported
        ],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return imported


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import AMI Meeting Corpus transcripts and summaries into eval dataset format."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input AMI file or directory")
    parser.add_argument(
        "--output", required=True, type=Path, help="Output directory for converted datasets"
    )
    parser.add_argument(
        "--meeting-id", default=None, help="Optional meeting_id override (single meeting)"
    )
    parser.add_argument(
        "--batch", action="store_true", help="Import all AMI meetings in the input directory"
    )
    args = parser.parse_args(argv)

    if args.batch:
        imported = import_ami_directory(args.input, args.output)
        print(f"Imported {len(imported)} AMI meeting(s) into {args.output}")
    else:
        gold = convert_ami_meeting(args.input, args.output, meeting_id=args.meeting_id)
        print(f"Converted AMI meeting '{gold['meeting_id']}' into {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
