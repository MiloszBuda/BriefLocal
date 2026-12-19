# Summary — Local, Offline, Role-Personalized Meeting Minutes

A **100% local, privacy-first web and CLI application** that transforms raw meeting transcripts (`.txt`, `.vtt`, `.srt`, `.docx`, or pasted text) in **Polish, English, or mixed IT "Ponglish"** into structured, role-personalized meeting minutes with clickable transcript citations and two-stage hallucination verification.

> Full architectural specification (Polish): [`docs/SPEC.md`](docs/SPEC.md)

---

## Why This Exists (Problem Statement)

Naive single-prompt LLM summarization breaks down on real meetings in three predictable ways:

1. **Context degradation on long meetings:** stuffing a 45–60 minute transcript into a single prompt drops buried decisions, merges unrelated threads, and hits context/VRAM limits on consumer GPUs (such as a 4 GB VRAM GTX 1650).
2. **Personalization vs. global coverage trade-off:** asking an LLM to *"summarize for a Developer"* or *"summarize for an Executive"* often causes it to drop critical global decisions, deadlines, or cross-team risks outside the narrow role prompt.
3. **Unverifiable hallucinations:** standard summaries rarely ground claims to exact speaker turns, making it hard to verify who owns an action item, whether a deadline was actually stated, or whether a metric was invented.

**Summary** solves all three by decoupling **role-agnostic Map–Reduce fact extraction (cached in SQLite)** from **fast hybrid scoring, quota-based selection, and two-stage grounding verification**, all running strictly on localhost via **Ollama**.

---

## Key Features & 100% Offline Privacy Guarantees

- **Strict Localhost-Only Execution:** All LLM chat and embedding requests go exclusively to local **Ollama** (`http://127.0.0.1:11434`). Both `Settings` (`backend/app/config.py`) and `OllamaClient` (`backend/app/llm/ollama_client.py`) enforce loopback-only hosts (`127.0.0.1`, `localhost`, `::1`).
- **Zero External Requests & Zero Telemetry:** No external CDNs, no Google Fonts, no analytics, and no telemetry packages in `pyproject.toml` or `frontend/package.json`.
- **Designed for 4 GB VRAM (GTX 1650) & Scalable to Larger GPUs:** Pipeline execution is phased (LLM Extraction → single batched `bge-m3` Embedding phase → LLM Scoring/Synthesis/Verification) to prevent VRAM/RAM thrashing, with switchable model profiles (`4B`, `7B`, `8B`).
- **Multi-Format & Multilingual Input:** Parses Microsoft Teams/Zoom `.vtt`, `.srt`, `.docx` (both paragraphs and transcript tables), `.txt`, and pasted text across **Polish (`pl`)**, **English (`en`)**, and **mixed Ponglish (`mixed`)**, with configurable output language (`auto`, `pl`, `en`).
- **Instant Role Switching & Side-by-Side Comparison:** Base facts and embeddings are cached per meeting in SQLite. Switching from *Product Manager* to *Software Developer* or *Executive* skips Map–Reduce and completes in seconds.
- **Interactive Split-View Workspace:** Click any bullet or `[U042] 14:10` citation chip on the left to smoothly scroll and highlight the exact grounded utterance in the transcript on the right.
- **Inline Manual Editing & Multi-Format Export:** Edit bullets, update action-item owners/deadlines, add/delete items, reset to AI output, and export to **Markdown (`.md`)**, **Word (`.docx`)**, or **JSON (`.json`)**.
- **Reproducible Ablation Evaluation Harness (`eval/`):** Includes 7 manually annotated PL/EN/Ponglish transcripts (including a ~4,600-word quarterly sync), an **AMI Meeting Corpus** adapter, and automated Recall/Precision/NDCG/Role-Lift/Grounding benchmarks.

---

## Architecture & 8-Stage Pipeline

```mermaid
flowchart TD
    IN["Transcript (.txt, .vtt, .srt, .docx, paste)"] --> P1["1. Preprocessing & U001..Un Anchoring"]
    P1 --> P2["2. Utterance-Boundary Chunking (overlap)"]
    P2 --> P3["3. Role-Agnostic Map Extraction (JSON Schema, temp=0.05)"]
    P3 --> P4["4. Reduce: bge-m3 Batch Embeddings & Duplicate Merging"]
    P4 --> CACHE[("SQLite Cache: Chunks, Base Facts & Embeddings")]

    ROLE["Role Profile + Domain Glossary"] --> DS{"Role Deep Scan?"}
    CACHE --> DS
    DS -- "Yes" --> DS_RUN["Top-K Chunks (bge-m3) + Targeted Niche Extraction"]
    DS_RUN --> POOL["Candidate Fact Pool (base + role_deep_scan)"]
    DS -- "No" --> POOL

    POOL --> P5["5. Hybrid Scoring (global_importance + role_relevance)"]
    P5 --> P6["6. Quota Selection (Global Must-Have + For You + Other)"]
    P6 --> P7["7. 6-Section Synthesis (MinutesDocument + [Uxxx] citations)"]
    P7 --> P8["8. Two-Stage Grounding & Hallucination Verification"]
    P8 --> OUT["Split-View UI / Inline Editor / 2-Role Compare / MD, DOCX, JSON"]
```

### Stage-by-Stage Walkthrough

1. **Preprocessing & Utterance Anchoring (`backend/app/parsers/`):** Normalizes speakers, merges consecutive short turns (`gap <= 3.0s`), gently strips filler tokens (`yyy`, `eee`, `uhm`, `umm`, `hmm`) without mangling real words, detects language (`pl`/`en`/`mixed`), assigns sequential codes (`U001..Un`), and computes exact `(start_char, end_char)` spans into `canonical_text`.
2. **Chunking (`backend/app/pipeline/chunker.py`):** Splits strictly along utterance boundaries into ~1,800-token chunks with a 2-utterance overlap to fit comfortably within `num_ctx=4096`.
3. **Map Extraction (`backend/app/pipeline/extractor.py`):** Extracts role-agnostic structured facts (`decision`, `action_item`, `risk`, `open_question`, `metric`, `discussion_point`) with `temperature=0.05`, domain glossary injection, and immediate rejection of any `utterance_codes` not present in the source chunk.
4. **Reduce & Deduplication (`backend/app/pipeline/reducer.py`):** Computes all fact embeddings in a single batched `bge-m3` call, clusters compatible duplicates (`cos >= 0.84`), auto-merges near-identical clusters deterministically (`cos >= 0.93`), and uses concise LLM merge for `0.84–0.93`—always taking the union of `utterance_codes` and `max(base_global_importance)`. Supports lexical Jaccard fallback when `enable_embeddings=False` for ablation studies.
5. **SQLite Cache + Optional Role Deep Scan (`backend/app/db/`, `backend/app/pipeline/deep_scan.py`):** Persists chunks, base facts, and float32 embedding BLOBs in SQLite. When **Role Deep Scan** is enabled, retrieves top-$K$ role-relevant chunks and runs targeted extraction for subtle/niche role facts not yet in the base pool (cached per `(meeting_id, role_hash)`).
6. **Hybrid Scoring (`backend/app/pipeline/scorer.py`):**
   - `global_importance` $\in [0, 1]$: blends deterministic heuristics (fact type weights, owner/deadline completeness, multi-utterance consensus bonus) with LLM base importance (`w_heur=0.5`, `w_llm_global=0.5`).
   - `role_relevance` $\in [0, 1]$: blends `bge-m3` cosine similarity (`max_cos(focus_topics) - lambda * max_cos(deprioritize)`) with optional batched LLM role scoring (`w_emb=0.5`, `w_llm_role=0.5`).
7. **Quota Selection (`backend/app/pipeline/selector.py`):** Guarantees all critical global items (`fact_type in role.always_include` and `global_importance >= 0.72`), fills the personalized **"For You"** quota (`role_relevance >= 0.55`), and tops up remaining high-importance items up to `role.max_bullets` without dropping global decisions.
8. **Synthesis & 2-Stage Verification (`backend/app/pipeline/synthesizer.py`, `verifier.py`):**
   - Synthesizes a 6-section `MinutesDocument` (*Executive Summary*, *For You*, *Decisions*, *Action Items*, *Risks & Open Questions*, *Other Topics*) using only selected facts.
   - **Stage 1 (Deterministic, ~0 ms):** Validates all `utterance_codes`, resolves exact `SourceSpan` character offsets and timestamps, checks numeric/date/owner grounding, and flags missing/invalid citations as `unsupported`.
   - **Stage 2 (Optional LLM Verifier):** Batched faithfulness check marking each bullet `supported`, `partial`, or `unsupported` with a short justification note. Enabling **Strict Mode** automatically removes `unsupported` bullets and logs `dropped_unsupported_count`.

---

## Hardware & Local Ollama Model Profiles

| Profile ID | Ollama Model | `num_ctx` | Est. VRAM | Best For |
|---|---|---:|---|---|
| `fast_4gb` *(default)* | `qwen3:4b` | `4096` | ~2.5–3.0 GB | Fast local inference on GTX 1650 (4 GB VRAM); sets `think: false` for fast JSON |
| `polish_7b` | `hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q4_K_M` | `4096` | ~4.5 GB | Dedicated Polish/Ponglish model comparison (Bielik 7B Q4) |
| `quality_8b` | `qwen3:8b` | `6144` | ~5.2 GB | Higher synthesis quality and evaluation benchmarks on stronger GPUs |
| *Embeddings* | `bge-m3` | — | ~1.2 GB | Multilingual embeddings across Polish, English, and IT Ponglish |

### Built-In Role Presets (5 Presets + Custom CRUD)

| Preset ID | Role Name | Focus Highlights | `detail_level` | `max_bullets` |
|---|---|---|---:|---:|
| `preset-pm` | Product Manager | Roadmap, priorities, user requirements, scope, release dates, customer feedback | `medium` | 14 |
| `preset-dev` | Software Developer | Architecture, APIs, tech debt, bugs, technical requirements, deployment, estimates | `high` | 14 |
| `preset-em` | Engineering Manager | Staffing, delivery risks, cross-team dependencies, velocity, blockers, timelines | `medium` | 12 |
| `preset-sales` | Sprzedaż / Account Manager | Client requirements, budget, rollout dates, objections, competition, contract terms | `medium` | 12 |
| `preset-exec` | Zarząd / Executive | Strategic goals, budget/ROI, major business risks, key milestones, high-level decisions | `low` | 10 |

All presets can be edited, duplicated, or restored to factory defaults alongside custom user roles and a persistent domain glossary.

---

## Quick Start

### Prerequisites
- **Python 3.12 or 3.13** managed by [`uv`](https://docs.astral.sh/uv/) (pinned via `.python-version` to `3.13`)
- **Node.js 20+** (for building the React/Vite frontend)
- **Ollama** installed and running locally at `http://127.0.0.1:11434`

### 1. Pull Local Models in Ollama

```powershell
# Required minimum set (4 GB VRAM friendly)
ollama pull qwen3:4b
ollama pull bge-m3

# Optional additional profiles for Polish & quality benchmarks
ollama pull hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q4_K_M
ollama pull qwen3:8b
```

### 2. Install Backend & Build Offline Frontend

```powershell
# Sync Python dependencies (.venv from uv.lock)
uv sync

# Build React + Tailwind SPA into frontend/dist (100% offline bundle)
cd frontend
npm install
npm run build
cd ..
```

### 3. Launch Locally (`127.0.0.1:8000`)

**One-command Windows PowerShell launcher:**
```powershell
.\scripts\start_local.ps1
```
The script verifies local Ollama connectivity (`127.0.0.1:11434`), builds `frontend/dist` if missing, and serves both the FastAPI REST/SSE API and the compiled frontend at **`http://127.0.0.1:8000`**.

**Development mode (hot-reloading frontend + backend):**
```powershell
# Terminal 1 — FastAPI backend on 127.0.0.1:8000
uv run python -m backend.cli serve

# Terminal 2 — Vite dev server on 127.0.0.1:5173 (proxies /api -> 127.0.0.1:8000)
cd frontend
npm run dev
```

---

## Usage

### Web UI Workflow
1. **Upload or Paste Transcript:** Drag & drop `.txt`, `.vtt`, `.srt`, `.docx` or paste raw text, choose a role profile, model profile (`fast_4gb` / `polish_7b` / `quality_8b`), output language (`auto` / `pl` / `en`), and optional toggles (**Role Deep Scan**, **LLM Verification**, **Strict Mode**, **Single-Prompt Baseline**), plus optional per-meeting glossary terms.
2. **Live SSE Progress:** Watch stage-by-stage progress (`Parsing → Chunking → Map → Reduce → Scoring → Synthesis → Verification`) with live chunk counts and elapsed time.
3. **Split-View Review & Citation Grounding:** Inspect all 6 minutes sections with verification badges (`supported` / `partial` / `unsupported`), hover score pills (`Global | Role`), and click any `[Uxxx]` citation chip to jump to and highlight the source utterance in the transcript pane.
4. **Inline Editing & 2-Role Comparison:** Toggle edit mode to refine text or action-item owners/deadlines (persisted in SQLite as `edited_minutes_json`, resettable at any time), switch roles instantly using the SQLite extraction cache, or open the **Side-by-Side 2-Role Comparator** to inspect shared global bullets vs. role-unique insights.
5. **Export:** Download `.md`, `.docx`, or `.json`, or copy Markdown directly to the clipboard.

### CLI Commands (`backend/cli.py`)

```powershell
# Start local web server on 127.0.0.1:8000
uv run python -m backend.cli serve

# Check local Ollama reachability and installed models
uv run python -m backend.cli health

# List configured role profiles
uv run python -m backend.cli roles

# Generate meeting minutes from a transcript file (Markdown, DOCX, or JSON)
uv run python -m backend.cli summarize eval/datasets/01_pl_sprint_planning/transcript.vtt `
  --role preset-dev `
  --model-profile fast_4gb `
  --format md `
  --output minutes_dev.md

# With Role Deep Scan, strict verification, or offline --mock dry run
uv run python -m backend.cli summarize eval/datasets/02_ponglish_arch_review/transcript.txt `
  --role preset-em `
  --deep-scan `
  --strict `
  --format docx `
  --output minutes_em.docx
```

### Evaluation Harness & Ablation Studies (`eval/`)

The `eval/` module contains **7 annotated meeting transcripts** (`eval/datasets/01`–`07`, mixing PL, EN, and IT Ponglish across `.vtt`, `.srt`, and `.txt`, including `06_pl_long_quarterly_sync` with 99 utterances / 4,688 words) plus an **AMI Meeting Corpus adapter** (`eval/adapters/ami.py` supporting XML/JSON/TXT).

**Ablation variants:**
- `baseline_single_prompt` — whole transcript in a single prompt
- `pipeline_llm_only` — Map–Reduce pipeline without `bge-m3` embeddings
- `pipeline_hybrid` — full Map–Reduce + `bge-m3` + hybrid scoring + 2-stage verification
- `pipeline_hybrid_deep_scan` — full hybrid pipeline + Role Deep Scan

**Measured metrics:** `decision_recall`, `decision_precision`, `decision_f1`, `action_item_recall`, `action_owner_accuracy`, `action_deadline_accuracy`, `risk_recall`, `role_ndcg_at_k`, `role_personalization_lift`, `grounding_rate`, `hallucination_rate`, `latency_sec`, `stage_latencies`, and `llm_calls`.

```powershell
# Fast offline dry run using MockLLMClient (writes report.md, results.csv, results.json)
uv run python -m eval.run_eval --mock --output-dir eval/reports/mock_run

# Live ablation benchmark on local Ollama across models
uv run python -m eval.run_eval `
  --variants baseline_single_prompt,pipeline_llm_only,pipeline_hybrid,pipeline_hybrid_deep_scan `
  --models fast_4gb,polish_7b `
  --output-dir eval/reports/live_benchmark

# Evaluate external AMI Meeting Corpus transcripts
uv run python -m eval.run_eval --ami-dir path/to/ami_meetings --models fast_4gb
```

---

## Testing

All standard tests run 100% offline using `MockLLMClient` and isolated temporary SQLite databases:

```powershell
# Full offline backend + evaluation test suite
uv run pytest

# Python linting
uv run ruff check backend eval

# Frontend TypeScript check & production build
cd frontend
npx tsc --noEmit
npm run build
cd ..
```

### Live Local Ollama Smoke Test

`backend/tests/test_live_ollama.py` is marked `@pytest.mark.live_ollama` and skipped by default so `uv run pytest` remains fast and deterministic. To execute the live end-to-end smoke test against local Ollama (`qwen3:4b` + `bge-m3` + SQLite cache-hit check on role switch):

```powershell
$env:RUN_LIVE_OLLAMA = "1"
uv run pytest backend/tests/test_live_ollama.py -v
Remove-Item Env:RUN_LIVE_OLLAMA
```

---

## Repository Structure

```text
Summary/
├── README.md                     # Project overview, architecture, setup, and usage
├── docs/SPEC.md                  # Full architectural specification
├── pyproject.toml                # uv-managed Python dependencies (zero telemetry)
├── scripts/start_local.ps1       # Windows PowerShell 5.1 local launcher (127.0.0.1)
├── backend/
│   ├── cli.py                    # Typer CLI (serve, summarize, roles, health)
│   ├── app/
│   │   ├── main.py               # FastAPI app factory (loopback CORS + static UI)
│   │   ├── config.py             # Model profiles, scoring weights, offline guards
│   │   ├── models/               # Shared Pydantic v2 schemas
│   │   ├── db/                   # SQLite schema, repositories, embedding BLOB cache, 5 presets
│   │   ├── llm/                  # Async LLMClient protocol, OllamaClient, MockLLMClient
│   │   ├── parsers/              # .txt, .vtt, .srt, .docx parsers & U001..Un normalizer
│   │   ├── pipeline/             # baseline, chunker, extractor, reducer, deep_scan, scorer, selector, synthesizer, verifier, orchestrator
│   │   ├── exporters/            # Markdown, Word (.docx), and JSON exporters
│   │   └── api/                  # REST endpoints + SSE JobManager
│   └── tests/                    # Unit, integration, and optional live_ollama tests
├── frontend/                     # React 19 + Vite 6 + TypeScript + Tailwind CSS v4 (100% offline)
└── eval/
    ├── datasets/                 # 7 annotated PL/EN/Ponglish transcripts + gold.json
    ├── adapters/ami.py           # AMI Meeting Corpus importer (XML/JSON/TXT)
    ├── metrics.py                # Recall/Precision/F1, Role Lift/NDCG, Grounding, Latency
    └── run_eval.py               # CLI benchmark runner (report.md, results.csv, results.json)
```
