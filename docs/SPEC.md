# Application Specification: Local, Role-Personalized Meeting Minutes (v1)

> [!IMPORTANT]
> This document defines the architectural specification and implementation plan for v1 of the application (BriefLocal). Following approval, implementation was partitioned into independent workstreams and delivered in `/swarm` mode.

---

## 1. Project Goal & Key Principles

- **Purpose:** academic / portfolio project — a complete, cleanly engineered application with measurable evaluation (ablation studies, baseline vs. pipeline comparison, and cross-model benchmarks).
- **100% Local & Private Execution:**
  - LLM and embedding inference run exclusively through local **Ollama** (`http://127.0.0.1:11434`),
  - backend and frontend bind strictly to `127.0.0.1`,
  - zero external fonts or CDNs, zero library telemetry, and zero outbound network requests during runtime.
- **Target Hardware (Development Machine):** ~14 GB RAM + **NVIDIA GTX 1650 (4 GB VRAM)** — the pipeline must run reliably and responsively on this budget (including adaptive GPU/CPU hardware profiling and fast synthesis defaults), while supporting larger model profiles (8B/11B/24B+) on higher-end hardware.
- **Languages:** Polish, English, and mixed ("Ponglish", typical for Polish IT meetings); output minutes language is configurable (`auto` = match transcript, `pl`, `en`).
- **Input Scope (v1):** text transcripts only — pasted text plus `.txt`, `.vtt` (Teams/Zoom), `.srt`, and `.docx` files with speaker and timestamp normalization. Local audio/video ASR (`faster-whisper`) and Tauri desktop packaging are intentionally scoped to v2 (see `docs/SPEC_V2.md`).

---

## 2. High-Level Architecture

The core architectural decision is **decoupling expensive role-independent fact extraction (cached in SQLite)** from **fast role-specific personalization**, complemented by an optional **Role Deep Scan** for subtle or niche topics relevant to a specific role.

```mermaid
flowchart TD
    IN["Transcript (.txt, .vtt, .srt, .docx, pasted text)"] --> P1["1. Preprocessing & Utterance Numbering U001..Un"]
    P1 --> P2["2. Chunking (1.5-2.5k tokens + overlap, speaker/topic boundaries)"]
    P2 --> P3["3. Map Extraction (LLM JSON Schema, temp 0.0-0.1)"]
    P3 --> P4["4. Reduce: bge-m3 Embeddings + Clustering & Deduplication"]
    P4 --> CACHE[("SQLite: Meeting Fact Cache + Chunk/Fact Embeddings")]

    ROLE["Role Profile + Glossary"] --> DS{"Role Deep Scan enabled?"}
    CACHE --> DS
    DS -- "Yes" --> DS_RUN["Retrieve top-K chunks (bge-m3) + targeted extraction of niche facts"]
    DS_RUN --> POOL["Combined Base + Role Deep Scan Fact Pool"]
    DS -- "No" --> POOL

    POOL --> P5["5. Hybrid Scoring (global_importance + role_relevance)"]
    P5 --> P6["6. Quota Selection (global threshold + top N per role)"]
    P6 --> P7["7. Final Minutes Synthesis (fixed sections + anchored [14:10]/[#8] citations)"]
    P7 --> P8["8. Two-Stage Verification (deterministic + optional LLM)"]
    P8 --> OUT["Split-View UI / 2-Role Comparison / Manual Editing / Export MD, DOCX, JSON"]
```

### 4 GB VRAM Memory Management (GTX 1650) & Adaptive Execution

To prevent model thrashing between VRAM and system RAM, the pipeline runs in **batched phases** and adapts execution to detected local hardware:
1. **LLM Phase #1 (Map + Reduce + optional Deep Scan):** only the chat model occupies VRAM (default ~4B, e.g., `qwen3:4b`, ~2.5–3.0 GB VRAM, `num_ctx=4096`–`6144`, with automatic GPU layer offloading or CPU thread tuning based on detected VRAM/CPU).
2. **Embedding Phase (Batched):** a single batched call to `bge-m3` computes embeddings for facts, role `focus_topics`/`deprioritize` phrases, and (on demand when Deep Scan is enabled) transcript chunks.
3. **LLM Phase #2 (optional LLM Scoring + Synthesis + optional Selective LLM Verification):** reuses the chat model on compact context containing only selected facts. By default, **Fast Synthesis** materializes all structured sections deterministically 1:1 from verified facts and invokes one tiny LLM call solely for the executive summary, while **Selective LLM Verification** skips high-overlap verbatim bullets to minimize latency on 4 GB GPUs and CPUs.

---

## 3. Technology Stack

| Layer | Technology | Rationale |
|---|---|---|
| Python environment | `uv` + `pyproject.toml`, Python **3.12** or **3.13** | Stable prebuilt wheels (avoiding Python 3.14 compatibility issues) and reproducible `uv.lock` |
| Backend API | **FastAPI** + Uvicorn + SSE (`text/event-stream`) | Asynchronous streaming of stage and per-chunk progress updates to the UI |
| Validation & contracts | **Pydantic v2** | Strict JSON Schemas passed directly to Ollama Structured Outputs |
| Database | **SQLite** (local file in the app data directory) | Zero configuration; stores meetings, utterances, fact cache, role profiles, glossary, and generated/edited minutes |
| LLM inference | **Ollama** (local REST API) + `LLMClient` abstraction | Swappable model profiles; protocol allows full deterministic unit testing via mock client without running Ollama |
| Default model profiles | **Fast 4GB (default):** `qwen3:4b` (2.5 GB)<br>**Polish 7B:** `hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q4_K_M` (4.5 GB)<br>**Quality 8B:** `qwen3:8b` (~5.2 GB, for benchmarks / larger GPUs)<br>**Embeddings:** `bge-m3` (1.2 GB) | 4B fits entirely in 4 GB VRAM; official Bielik Minitron 7B Q4 provides strong Polish quality at lower overhead than 11B; `bge-m3` handles multilingual PL + EN + Ponglish semantics |
| Frontend | **React + Vite + TypeScript + Tailwind CSS** (100% local assets, system/local fonts) | Clean split-view with clickable transcript highlighting, zero telemetry, ready for Tauri packaging in v2 |
| Parsing & export | `python-docx`, custom zero-dependency VTT/SRT/TXT parsers, Markdown/DOCX/JSON exporters | Full Teams/Zoom transcript support and share-ready export formats |
| CLI | `typer` / `argparse` thin wrapper over the same engine | Fast terminal execution, batch mode, and evaluation runner |

---

## 4. Data Model & SQLite Schema

```mermaid
erDiagram
    MEETINGS ||--o{ UTTERANCES : "contains"
    MEETINGS ||--o{ CHUNKS : "split into"
    MEETINGS ||--o{ EXTRACTED_FACTS : "yields (base cache)"
    MEETINGS ||--o{ ROLE_DEEP_SCANS : "optional extra facts"
    ROLE_PROFILES ||--o{ ROLE_DEEP_SCANS : "scopes"
    MEETINGS ||--o{ MINUTES_RUNS : "summarized as"
    ROLE_PROFILES ||--o{ MINUTES_RUNS : "personalized for"

    MEETINGS {
        string id PK
        string title
        string source_filename
        string source_format
        string detected_language
        string raw_text
        string canonical_text
        string adhoc_glossary_json
        string extraction_model
        datetime created_at
    }

    UTTERANCES {
        string id PK
        string meeting_id FK
        string utterance_code
        int seq_index
        string speaker
        float start_sec
        float end_sec
        int start_char
        int end_char
        string text
    }

    CHUNKS {
        string id PK
        string meeting_id FK
        int chunk_index
        string utterance_codes_json
        string text
        int token_estimate
        blob embedding
    }

    EXTRACTED_FACTS {
        string id PK
        string meeting_id FK
        string scope
        string role_hash
        string fact_type
        string content
        string owner
        string deadline
        string topic_tags_json
        string utterance_codes_json
        string quote
        float base_global_importance
        blob embedding
    }

    ROLE_DEEP_SCANS {
        string id PK
        string meeting_id FK
        string role_profile_id FK
        string role_hash
        string model_name
        int extra_facts_count
        datetime created_at
    }

    ROLE_PROFILES {
        string id PK
        string name
        boolean is_preset
        string focus_topics_json
        string deprioritize_json
        string always_include_json
        string detail_level
        int max_bullets
        datetime updated_at
    }

    GLOSSARY_TERMS {
        string id PK
        string term
        string expansion
        string category
        string notes
    }

    MINUTES_RUNS {
        string id PK
        string meeting_id FK
        string role_profile_id FK
        string role_name
        string config_json
        string generated_minutes_json
        string edited_minutes_json
        string metrics_json
        datetime created_at
        datetime updated_at
    }

    APP_SETTINGS {
        string key PK
        string value
    }
```

### Core Fact Types (`fact_type`)
- `decision` — an agreed decision (who/what was decided and rationale),
- `action_item` — an assigned task (`owner`, `task`, and `deadline` when stated),
- `risk` — a risk, blocker, or external dependency,
- `open_question` — an unresolved question requiring follow-up or a future decision,
- `metric` — a concrete number, budget figure, milestone date, or KPI,
- `discussion_point` — a substantive topic (architecture, client needs, roadmap, staffing, etc.).

### Built-in Role Presets (5 Presets)
1. **`"Product Manager"`** (`preset-pm`) — `focus_topics`: roadmap, priorities, user requirements, scope, release dates, customer feedback; `deprioritize`: low-level code/CI details; `always_include`: `["decision", "action_item", "risk"]`; `detail_level`: `medium`; `max_bullets`: `14`
2. **`"Software Developer"`** (`preset-dev`) — `focus_topics`: architecture, API, technical debt, bugs, technical requirements, environments/deployment, estimates; `deprioritize`: sales and budget details; `always_include`: `["decision", "action_item", "risk"]`; `detail_level`: `high`; `max_bullets`: `14`
3. **`"Engineering Manager"`** (`preset-em`) — `focus_topics`: staffing/resourcing, delivery risks, cross-team dependencies, velocity, blockers, processes and timelines; `deprioritize`: implementation micro-details; `always_include`: `["decision", "action_item", "risk"]`; `detail_level`: `medium`; `max_bullets`: `12`
4. **`"Sprzedaż / Account Manager"`** (`preset-sales`, Sales / Account Manager) — `focus_topics`: client requirements, budget, rollout timelines, objections, competitors, upsell, contractual terms; `deprioritize`: internal refactoring and technical debt; `always_include`: `["decision", "action_item"]`; `detail_level`: `medium`; `max_bullets`: `12`
5. **`"Zarząd / Executive"`** (`preset-exec`, Executive / C-Level) — `focus_topics`: strategic goals, budget/ROI, key business risks, major milestones, high-level decisions; `deprioritize`: technical specifics and operational task details; `always_include`: `["decision", "risk"]`; `detail_level`: `low`; `max_bullets`: `10`

Every preset can be edited, duplicated, or reset to defaults, and users can create arbitrary custom roles.

---

## 5. Detailed Pipeline Specification (8 Stages + Deep Scan)

### Stage 1: Preprocessing & Utterance Anchoring
- Automatic format detection (`.vtt`, `.srt`, `.docx`, `.txt` / raw text) and parsing into an ordered list of `Utterance` records:
  - assigns unique sequential codes `[U001]`, `[U002]`, ...,
  - normalizes speakers (merging adjacent lines from the same speaker across short gaps),
  - preserves exact character offsets `(start_char, end_char)` and timestamps `(start_sec, end_sec)` for clickable citations in the UI,
  - applies light filler-word cleanup (e.g., "yyy", "eee", "uhm") without stripping meaningful content, and detects transcript language (`pl` / `en` / `mixed`).

### Stage 2: Chunking
- Splits strictly on `Utterance` boundaries targeting **~1500–2200 tokens** (leaving a safe margin for `num_ctx=4096`–`6144` on 4 GB VRAM) with a **2-utterance overlap** (`chunk_overlap_utterances=2`).
- Optional future extension: topic-shift detection via cosine similarity drops between adjacent utterance windows.

### Stage 3: Structured Extraction (Map)
- For each chunk, the model receives:
  - numbered utterances `[U042] [00:14:10] Anna: ...`,
  - the active domain glossary (global + meeting ad-hoc terms),
  - a strict JSON Schema (Pydantic `ChunkExtractionResult`) at `temperature = 0.0–0.1`.
- Each extracted fact captures `fact_type`, `content`, optional `owner`/`deadline`, `topic_tags`, `utterance_codes` (e.g., `["U042", "U043"]`), and a short `quote`.
- **Immediate validation:** drops any `utterance_codes` not present in the current chunk; on malformed JSON, performs one automatic schema-repair retry.

### Stage 4: Merging & Deduplication (Reduce)
- Computes batched `bge-m3` embeddings for all Map-extracted facts (and stores chunk/fact embeddings in SQLite cache).
- Groups semantic duplicates (cosine similarity $\ge 0.84$, with a tighter risk deduplication threshold of `0.86`, especially facts of the same type extracted across overlapping chunk boundaries).
- Clusters of $\ge 2$ facts are merged deterministically by default (`use_llm_reduce_merge=False`; optional LLM merge in the $0.84$–$0.93$ band can be enabled via `SUMMARY_USE_LLM_REDUCE_MERGE=true`, while $\ge 0.93$ always auto-merges deterministically) while taking the **union of unique `utterance_codes`** so full source provenance is preserved.

### Optional Module: Role Deep Scan (Hidden / Niche Role Threads)
- Opt-in per role, cached per `(meeting_id, role_hash)`.
- Computes cosine similarity between the role's `focus_topics` and stored chunk embeddings to select the top-$K$ ($K=3$–$5$) most relevant chunks.
- Runs targeted extraction: *"Inspect the following excerpt for subtle or secondary information important to role X (`focus_topics`) that is missing from the base fact list."*
- Newly discovered facts enter the pool tagged with `scope = "role_deep_scan"` and obey the same citation and verification rules.

### Stage 5: Hybrid Scoring (`global_importance` and `role_relevance`)
All weights are configurable to support **ablation studies** in `eval/`:

1. **`global_importance` $\in [0, 1]$:**
   - heuristic component: `decision` ($+0.85$), `action_item` with owner/deadline ($+0.85$–$0.88$, without deadline $+0.70$–$0.78$), critical `risk` ($+0.75$–$0.78$), plus a multi-utterance consensus/frequency bonus,
   - LLM component (initial importance score from extraction in $[0, 1]$),
   - weighted combination: $w_h \cdot S_{\text{heur}} + w_{\text{llm}} \cdot S_{\text{llm\_global}}$ (default $0.5 / 0.5$).
2. **`role_relevance` $\in [0, 1]$:**
   - embedding component (`bge-m3`, calibrated for multilingual cosine anisotropy): $\max(\cos(\text{fact}, \text{focus\_topics})) - \lambda \cdot \max(\cos(\text{fact}, \text{deprioritize}))$ normalized to $[0, 1]$,
   - LLM component (optional batched LLM scoring against the role profile — disabled in Fast mode or embedding-only ablations),
   - weighted combination: $w_{\text{emb}} \cdot S_{\text{emb}} + w_{\text{llm}} \cdot S_{\text{llm\_role}}$ (default $0.5 / 0.5$, or $1.0 / 0.0$ when LLM scoring is disabled).

### Stage 6: Quota Selection
Solves the core trade-off of **personalizing without losing globally critical outcomes**:
1. **Guaranteed Pool (Global Must-Have):** all facts whose `fact_type` is in `role.always_include` **and** `global_importance >= global_threshold` (default `0.72`).
2. **Personalized Pool ("For You"):** highest-ranking facts with `role_relevance >= role_threshold` (default `0.55`) up to the role's dedicated budget.
3. **Supplemental General Pool ("Other Relevant Topics"):** remaining high `global_importance` items up to `max_bullets` (critical decisions and action items are never truncated below a safe minimum).
4. Each selected fact retains its full scoring metadata (`global_importance`, `role_relevance`, and `inclusion_reason`: `global_quota` / `role_quota` / `both`), inspectable in the UI.

### Stage 7: Final Minutes Synthesis
- Receives only the selected, deduplicated, priority-sorted facts plus the role profile (`detail_level`, target language) at `temperature = 0.2`.
- Produces a structured JSON document (`MinutesDocument`) mapped to 6 fixed sections:
  1. **Executive Summary** (2–3 concise sentences capturing meeting context and outcomes),
  2. **For You (`[Role Name]`)** — top role-personalized highlights surfaced at the top,
  3. **Decisions** — key global agreements,
  4. **Action Items** — structured rows with `owner`, `task`, and `deadline`,
  5. **Risks & Open Questions**,
  6. **Other Relevant Topics**.
- **Fast Synthesis (default) vs. Full LLM Synthesis:** in same-language runs, Fast Synthesis deterministically materializes all 5 structured sections 1:1 from selected facts (~1 ms) and invokes a single compact LLM JSON call for `executive_summary`. When cross-language translation is requested (or Fast Synthesis is disabled), full LLM synthesis enforces a strict **1:1 fact-to-bullet rule** (multi-fact glued blobs are rejected deterministically and materialized 1:1) and carries forward exact `utterance_codes` without inventing new citations.

### Stage 8: Two-Stage Anti-Hallucination Verification
1. **Stage 1 — Deterministic (always active, ~0 ms):**
   - validates that every `utterance_code` exists in the transcript,
   - checks coverage of key entities (speaker/owner names, dates, numbers, currencies, percentages) against cited utterances,
   - resolves exact character spans `(start_char, end_char)` and timestamps for clickable citations.
2. **Stage 2 — LLM Faithfulness Verifier (optional toggle; selective mode enabled by default):**
   - evaluates whether each bullet is faithfully entailed by its cited utterances (`supported` / `partial` / `unsupported`) with a concise justification note; in selective mode, high-overlap verbatim bullets already verified by Stage 1 are skipped to save latency.
3. **UI Behavior:**
   - default: `partial` and `unsupported` bullets remain visible with clear verification badges and explanations,
   - **Strict Mode** enabled: `unsupported` bullets are automatically dropped from the final minutes (with counts recorded in run metrics for evaluation).

---

## 6. User Interface (React + FastAPI) & Export

### Core v1 Views & Capabilities
1. **New Meeting (Upload / Paste):**
   - drag & drop `.txt`, `.vtt`, `.srt`, `.docx` or paste raw text,
   - select from 5 built-in presets or custom roles, output language, model profile (`Fast 4GB` / `Polish 7B` / `Quality 8B`), speed preset (`Fast` / `Thorough`, i.e., `fast` / `thorough`), and toggles for **Role Deep Scan**, **Fact Verification (LLM)**, and **Strict Mode**,
   - optional ad-hoc glossary entries scoped to the current meeting.
2. **Live Progress Bar (SSE) & Job Control:**
   - real-time stage progression (`Parsing → Chunking → Map [3/7] → Reduce → Scoring → Synthesis → Verification`) with elapsed time, chunk counters, active job cancellation (`POST /api/jobs/{id}/cancel`), and on-demand hardware re-detection (`POST /api/hardware/refresh`).
3. **Split-View: Minutes + Interactive Transcript:**
   - left pane: structured minutes with discreet verification warning badges shown **only** for `Partial` (`partial`) and `Needs review` (`unsupported`) bullets (fully `supported` bullets remain visually clean with no green badge clutter), clickable `[14:10]` (or `[#8]` when untimed) citation chips (internal `U001..Un` codes stay hidden unless inspection details are enabled), and expandable scoring breakdown (`global_importance` vs. `role_relevance`),
   - right pane: searchable full transcript with speakers and timestamps; clicking any bullet or citation chip smoothly scrolls to and highlights its cited utterances.
4. **Manual Editing Before Export:**
   - edit any bullet text, update action item owner/deadline, add custom bullets to any section, remove bullets, or revert to the model-generated output; edits persist in SQLite as `edited_minutes_json`.
5. **Instant Role Switching & Side-by-Side 2-Role Comparison:**
   - switching roles on an already-processed meeting reuses the SQLite extraction cache (completing in seconds rather than minutes),
   - side-by-side comparison view highlights shared global outcomes vs. bullets unique to each role.
6. **Meeting History, Role Profile Editor & Domain Glossary:**
   - browse prior meetings and all generated role views,
   - full CRUD for role profiles and the global acronym/domain glossary.
7. **Export:**
   - **Markdown (`.md`)** — clean document with an Action Items table and optional timestamps/citations,
   - **Word (`.docx`)** — formatted document with headings, action items table, and meeting metadata,
   - **JSON (`.json`)** — complete structured payload with metrics and `source_spans`,
   - one-click copy to clipboard.

---

## 7. Evaluation Module (`eval/`) — Stage 5

Built as a deterministic, reproducible CLI runner generating analysis-ready reports:

1. **Benchmark Dataset (6–8 annotated transcripts in `eval/datasets/`):**
   - language mix: Polish, English, and IT "Ponglish",
   - diverse formats (`.vtt`, `.srt`, `.txt`) and lengths (short standups through 30–60 minute product/engineering/business meetings with topic shifts and conversational noise),
   - paired `gold.json` per meeting: reference decisions, reference action items `(owner, task, deadline)`, reference risks, and expected priorities across 2–3 roles,
   - **AMI Meeting Corpus adapter** (`eval/adapters/ami.py`) for one-command ingestion and evaluation of public AMI corpus transcripts.
2. **Compared Variants (Ablations) & Baseline:**
   - `baseline_single_prompt` (Stage 1 — full transcript in a single role-prompted call),
   - `pipeline_fast` (Default Fast Mode — `fast_synthesis=True`, `enable_embeddings=True`, `enable_llm_scoring=False`, `enable_llm_verification=False`),
   - `pipeline_llm_only` (Map-Reduce without `bge-m3` embeddings),
   - `pipeline_hybrid` (full Map-Reduce + `bge-m3` + heuristics + verification),
   - `pipeline_hybrid_deep_scan` (full hybrid + Role Deep Scan),
   - repeatable across model profiles (`qwen3:4b` vs. `qwen3:8b` vs. `hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q4_K_M`).
3. **Metrics:**
   - **Decision Recall & Precision**, **Action-Item Recall**, and **Risk Recall** (calibrated `bge-m3` cosine threshold `>= 0.68` vs. `0.35` lexical/keyword fallback; `owner`/`deadline` accuracy excludes `eligible == 0` runs from means via `None`; role-aware `risk_recall_eligible` isolates roles that keep `risk` in `always_include`),
   - **Role Personalization Lift / NDCG@K** (verifying that target-role gold items rank significantly higher than in other roles' minutes while preserving global decision recall),
   - **Grounding Rate / Hallucination Rate** (share of bullets with valid `source_span` anchors and positive faithfulness verification),
   - **Performance:** total wall-clock latency, per-stage timings, and LLM call counts.
4. **Outputs:** Markdown summary report with comparison tables plus raw `.csv` and `.json` artifacts.

---

## 8. Repository Structure

```text
Summary/
├── pyproject.toml                 # Backend/CLI/eval dependencies managed by uv
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI entrypoint (127.0.0.1, CORS, static UI)
│   │   ├── config.py              # Model profiles, thresholds, scoring weights, offline mode
│   │   ├── db/                    # SQLite schema, repositories, 5 built-in role presets
│   │   ├── models/                # Pydantic v2 schemas (Utterance, Fact, Role, Minutes)
│   │   ├── parsers/               # .txt, .vtt, .srt, .docx parsers + normalization
│   │   ├── llm/                   # LLMClient protocol, Ollama client (chat + embed), mock
│   │   ├── pipeline/
│   │   │   ├── baseline.py        # Stage 1: single-prompt baseline for comparisons
│   │   │   ├── chunker.py         # Stage 2: utterance-aligned overlapping chunker
│   │   │   ├── extractor.py       # Stage 3: Map extraction + Role Deep Scan
│   │   │   ├── reducer.py         # Stage 4: embeddings + deduplication & merging
│   │   │   ├── scorer.py          # Stages 5 & 6: hybrid scoring + quota selection
│   │   │   ├── synthesizer.py     # Stage 7: final minutes synthesis (fast & full)
│   │   │   ├── verifier.py        # Stage 8: deterministic + optional LLM verification
│   │   │   └── orchestrator.py    # End-to-end execution with SQLite cache & SSE events
│   │   ├── exporters/             # Markdown, DOCX, and JSON exporters
│   │   └── api/                   # REST + SSE endpoints
│   ├── cli.py                     # Command-line interface
│   └── tests/                     # Unit & integration tests (mock + optional live Ollama)
├── frontend/                      # React + Vite + TypeScript + Tailwind (100% offline)
│   ├── src/
│   │   ├── api/                   # REST client + SSE consumer
│   │   ├── components/            # Upload, Progress, SplitView, TranscriptPane, BulletEditor, RoleCompare
│   │   └── pages/                 # Workspace, History, Roles, Glossary, Settings
│   └── package.json
└── eval/
    ├── datasets/                  # 6-8 annotated meetings (PL, EN, Ponglish) + gold.json
    ├── adapters/ami.py            # AMI Meeting Corpus adapter
    ├── metrics.py                 # Recall/Precision, Role Lift/NDCG, Grounding, Latency
    └── run_eval.py                # CLI runner generating MD/CSV/JSON reports
```

---

## 9. `/swarm` Implementation Plan

After specification approval (with Ollama and `qwen3:4b` + `bge-m3` installed locally), execution was organized into three parallel phases with a dedicated verifier:

1. **Phase 1 — Foundation & Baseline (in parallel):**
   - `backend-core`: `uv` setup, Pydantic schemas, SQLite database + seed of 5 role presets + glossary, Ollama client + test mock.
   - `parsers`: `.txt`, `.vtt`, `.srt`, `.docx` parsers + normalization and `U001..Un` anchoring + tests.
   - `baseline`: Stage 1 single-prompt baseline + CLI.
   - `verifier`: unit test validation and schema contract consistency checks.
2. **Phase 2 — Pipeline Core (in parallel after Phase 1 contracts):**
   - `pipeline-extract`: Chunker, Extractor (Map), Reducer (`bge-m3` deduplication), Role Deep Scan.
   - `pipeline-select`: Hybrid Scorer, Quota Selector, Synthesizer, 2-Stage Verifier, Orchestrator with cache and SSE.
   - `api-export`: FastAPI endpoints (REST + SSE) and Markdown / DOCX / JSON exporters.
   - `verifier`: end-to-end pipeline tests (mock + optional live Ollama) and 100% offline audit.
3. **Phase 3 — Frontend UI & Evaluation Suite (in parallel):**
   - `frontend`: React + Vite + TypeScript SPA (upload, SSE progress, split-view with clickable highlights, manual bullet editing, 2-role comparison, role/glossary CRUD, history, export).
   - `eval-suite`: 6–8 rich annotated transcripts (PL/EN/Ponglish) + AMI adapter + metrics runner and MD/CSV report generator.
   - `verifier`: production frontend build, FastAPI integration verification, test execution, and evaluation dry-run.

### Installed Local Models (Ollama)
Target local model set configured on Ollama:
1. `qwen3:4b` (default fast profile for 4 GB VRAM),
2. `bge-m3` (multilingual embeddings),
3. `qwen3:8b` (higher-accuracy quality / benchmark profile),
4. `hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q4_K_M` (official Polish Bielik 7B for PL/Ponglish benchmarks).
