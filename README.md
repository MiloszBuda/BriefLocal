# BriefLocal (Summary) — Local, Offline, Role-Personalized Meeting Minutes

A **100% local, privacy-first Windows desktop, web, and CLI application** that transforms raw meeting transcripts (`.txt`, `.vtt`, `.srt`, `.docx`, or pasted text) **and audio/video recordings** (`.mp3`, `.wav`, `.m4a`, `.mp4`, `.webm`, `.ogg`, `.flac`) in **Polish, English, or mixed IT "Ponglish"** into structured, role-personalized meeting minutes with clickable transcript citations and two-stage hallucination verification.

> Architectural specifications: [`docs/SPEC.md`](docs/SPEC.md) (v1 core pipeline) · [`docs/SPEC_V2.md`](docs/SPEC_V2.md) (v2 local Audio/Video ASR & Tauri v2 desktop app)

---

## Why This Exists (Problem Statement)

Naive single-prompt LLM summarization breaks down on real meetings in three predictable ways:

1. **Context degradation on long meetings:** stuffing a 45–60 minute transcript into a single prompt drops buried decisions, merges unrelated threads, and hits context/VRAM limits on consumer laptops and desktops (from CPU-only / integrated graphics to 4–8 GB VRAM GPUs).
2. **Personalization vs. global coverage trade-off:** asking an LLM to _"summarize for a Developer"_ or _"summarize for an Executive"_ often causes it to drop critical global decisions, deadlines, or cross-team risks outside the narrow role prompt.
3. **Unverifiable hallucinations:** standard summaries rarely ground claims to exact speaker turns, making it hard to verify who owns an action item, whether a deadline was actually stated, or whether a metric was invented.

**BriefLocal** solves all three by decoupling **local Whisper audio transcription** and **role-agnostic Map–Reduce fact extraction (cached in SQLite)** from **fast hybrid scoring, quota-based selection, and two-stage grounding verification**, all running strictly on localhost via **Ollama** and **`faster-whisper`**.

---

## Key Features & 100% Offline Privacy Guarantees

- **Strict Localhost-Only Execution:** All LLM chat and embedding requests go exclusively to local **Ollama** (`http://127.0.0.1:11434`). Both `Settings` (`backend/app/config.py`) and `OllamaClient` (`backend/app/llm/ollama_client.py`) enforce loopback-only hosts (`127.0.0.1`, `localhost`, `::1`).
- **Zero External Requests & Zero Telemetry:** No external CDNs, no Google Fonts, no analytics, and no telemetry packages in `pyproject.toml`, `frontend/package.json`, or `src-tauri/Cargo.toml`.
- **Local Audio & Video Transcription (`faster-whisper`, v2):**
  - Drop **`.mp3`, `.wav`, `.m4a`, `.mp4`, `.webm`, `.ogg`, `.flac`** directly into the unified upload panel alongside text formats. Media decoding uses bundled **`PyAV`** — **no manual `ffmpeg.exe` installation required**.
  - **2 ASR Profiles:** `small` (_default, ~500 MB — fast PL/EN_) and `large-v3-turbo` (_~1.6 GB `int8` — highest accuracy for Polish and IT Ponglish_), selectable in **Settings** and upload **Options**.
  - **Auto CUDA/CPU Detection & 4 GB VRAM Handoff:** Automatically runs `int8_float16` on CUDA or falls back cleanly to CPU `int8`. Immediately after transcription finishes, the Whisper model is explicitly unloaded (`del model; gc.collect()`) before Ollama starts so ASR and LLM never compete for 4 GB VRAM.
  - **Zero Leftover Media & Instant Re-Summarization:** Temporary audio/video files are deleted immediately (`finally:`) once timestamped `U001..Un` utterances are persisted to SQLite. Switching roles or regenerating minutes never re-runs Whisper.
  - **One-Time Local Model Cache & Transcript Export:** Whisper weights download once into `whisper_cache/` (on first use or via the **Settings** pre-download button) and run 100% offline afterward. Export the generated timestamped transcript directly from Split-View as **`.txt`** or **`.vtt`**.
- **Native Windows Desktop App (Tauri v2 + PyInstaller Sidecar, v2):**
  - Clean `src-tauri/` Rust desktop shell wrapping the built offline frontend (`frontend/dist`) in a native Windows window.
  - Automatically reserves an ephemeral loopback port (`127.0.0.1:<port>`), spawns the bundled PyInstaller sidecar (`brieflocal-backend-x86_64-pc-windows-msvc.exe`), polls `/api/health`, exposes the URL to the frontend via `get_backend_url`, and cleanly terminates the sidecar process tree on exit.
  - Persists user SQLite data (`summary.db`) and cached Whisper models (`whisper_cache/`) in **`%APPDATA%\BriefLocal\`** (never inside `Program Files`).
- **Automatic 4-Tier Hardware Adaptation (`CPU / iGPU`, `4 GB VRAM`, `6–8 GB VRAM`, `12 GB+ / Apple Silicon`):** Detects local NVIDIA/AMD/Intel GPUs, Apple Silicon unified memory, RAM, and CPU cores 100% offline (ignoring weak iGPUs when a discrete GPU is present) and dynamically tunes Ollama GPU layer offload (`num_gpu`), CPU thread count (`num_thread`), context window (`num_ctx`), chunk size, and `bge-m3` CPU/GPU placement—with instant manual override persisted in SQLite via **Settings** or `SUMMARY_HARDWARE_OVERRIDE`. Pipeline execution remains phased (Whisper ASR + VRAM release → LLM Extraction → batched `bge-m3` Embeddings → LLM Scoring/Synthesis/Verification) to prevent VRAM/RAM thrashing across all tiers.
- **Interactive Split-View, Inline Editing & Multi-Format Export:** Click any bullet or `[U042] 14:10` citation chip to scroll and highlight the exact utterance, compare 2 roles side-by-side, edit bullets/owners/deadlines inline, and export minutes to **Markdown (`.md`)**, **Word (`.docx`)**, or **JSON (`.json`)**, plus raw transcripts to **`.txt`** or **`.vtt`**.
- **Reproducible Ablation Evaluation Harness (`eval/`):** Includes 7 manually annotated PL/EN/Ponglish transcripts (including a ~4,600-word quarterly sync), an **AMI Meeting Corpus** adapter, and automated Recall/Precision/NDCG/Role-Lift/Grounding benchmarks.

---

## Architecture & Pipeline

```mermaid
flowchart TD
    DESKTOP["Tauri v2 Desktop Window (.exe) or Local Browser"] -->|"127.0.0.1:port (REST + SSE)"| API["FastAPI Backend / PyInstaller Sidecar"]
    API -->|"audio/video (.mp3/.wav/.m4a/.mp4/.webm/.ogg/.flac)"| ASR["faster-whisper (small / large-v3-turbo, bundled PyAV)"]
    ASR -->|"free VRAM + delete temp media"| P1
    API -->|"text (.txt/.vtt/.srt/.docx/paste)"| P1["1. Preprocessing & U001..Un Anchoring"]
    P1 --> P2["2. Utterance-Boundary Chunking (overlap)"]
    P2 --> P3["3. Role-Agnostic Map Extraction (JSON Schema, temp=0.05)"]
    P3 --> P4["4. Reduce: bge-m3 Batch Embeddings & Duplicate Merging"]
    P4 --> CACHE[("SQLite Cache (%APPDATA%\\BriefLocal\\summary.db or data/summary.db)")]

    ROLE["Role Profile + Domain Glossary"] --> DS{"Role Deep Scan?"}
    CACHE --> DS
    DS -- "Yes" --> DS_RUN["Top-K Chunks (bge-m3) + Targeted Niche Extraction"]
    DS_RUN --> POOL["Candidate Fact Pool (base + role_deep_scan)"]
    DS -- "No" --> POOL

    POOL --> P5["5. Hybrid Scoring (global_importance + role_relevance)"]
    P5 --> P6["6. Quota Selection (Global Must-Have + For You + Other)"]
    P6 --> P7["7. 6-Section Synthesis (MinutesDocument + [Uxxx] citations)"]
    P7 --> P8["8. Two-Stage Grounding & Hallucination Verification"]
    P8 --> OUT["Split-View UI / Inline Editor / 2-Role Compare / MD, DOCX, JSON / TXT, VTT"]
```

### Stage-by-Stage Walkthrough

0. **Local Audio/Video Transcription (`backend/app/asr/`, optional for media inputs):** Decodes audio/video via `faster-whisper` + bundled `PyAV`, streams live `transcribing` SSE progress (`mm:ss / mm:ss`), converts timestamped segments into normalized `U001..Un` utterances, deletes the temporary media file in `finally:`, and releases Whisper VRAM/RAM before Ollama runs.
1. **Preprocessing & Utterance Anchoring (`backend/app/parsers/`):** Normalizes speakers, merges consecutive short turns (`gap <= 3.0s`), gently strips filler tokens (`yyy`, `eee`, `uhm`, `umm`, `hmm`) without mangling real words, detects language (`pl`/`en`/`mixed`), assigns sequential codes (`U001..Un`), and computes exact `(start_char, end_char)` spans into `canonical_text`.
2. **Chunking (`backend/app/pipeline/chunker.py`):** Splits strictly along utterance boundaries into ~1,800-token chunks with a 2-utterance overlap to fit comfortably within `num_ctx=4096`.
3. **Map Extraction (`backend/app/pipeline/extractor.py`):** Extracts role-agnostic structured facts (`decision`, `action_item`, `risk`, `open_question`, `metric`, `discussion_point`) with `temperature=0.05`, domain glossary injection, and immediate rejection of any `utterance_codes` not present in the source chunk.
4. **Reduce & Deduplication (`backend/app/pipeline/reducer.py`):** Computes all fact embeddings in a single batched `bge-m3` call, clusters compatible duplicates (`cos >= 0.84`), auto-merges near-identical clusters deterministically (`cos >= 0.93`), and uses concise LLM merge for `0.84–0.93`—always taking the union of `utterance_codes` and `max(base_global_importance)`.
5. **SQLite Cache + Optional Role Deep Scan (`backend/app/db/`, `backend/app/pipeline/deep_scan.py`):** Persists utterances, chunks, base facts, and float32 embedding BLOBs in SQLite. When **Role Deep Scan** is enabled, retrieves top-$K$ role-relevant chunks and runs targeted extraction for niche role facts not yet in the base pool (cached per `(meeting_id, role_hash)`).
6. **Hybrid Scoring (`backend/app/pipeline/scorer.py`):**
   - `global_importance` $\in [0, 1]$: blends deterministic heuristics (fact type weights, owner/deadline completeness, multi-utterance consensus bonus) with LLM base importance (`w_heur=0.5`, `w_llm_global=0.5`).
   - `role_relevance` $\in [0, 1]$: blends `bge-m3` cosine similarity (`max_cos(focus_topics) - lambda * max_cos(deprioritize)`) with optional batched LLM role scoring (`w_emb=0.5`, `w_llm_role=0.5`).
7. **Quota Selection (`backend/app/pipeline/selector.py`):** Guarantees all critical global items (`fact_type in role.always_include` and `global_importance >= 0.72`), fills the personalized **"For You"** quota (`role_relevance >= 0.55`), and tops up remaining high-importance items up to `role.max_bullets` without dropping global decisions.
8. **Synthesis & 2-Stage Verification (`backend/app/pipeline/synthesizer.py`, `verifier.py`):**
   - Synthesizes a 6-section `MinutesDocument` (_Executive Summary_, _For You_, _Decisions_, _Action Items_, _Risks & Open Questions_, _Other Topics_) using only selected facts.
   - **Stage 1 (Deterministic, ~0 ms):** Validates all `utterance_codes`, resolves exact `SourceSpan` character offsets and timestamps, checks numeric/date/owner grounding, and flags missing/invalid citations as `unsupported`.
   - **Stage 2 (Optional LLM Verifier):** Batched faithfulness check marking each bullet `supported`, `partial`, or `unsupported`. Enabling **Strict Mode** automatically drops `unsupported` bullets and logs `dropped_unsupported_count`.

---

## Hardware & Local Model Profiles

### Automatic 4-Tier Hardware Adaptation

BriefLocal automatically detects your local compute hardware 100% offline on startup (`GET/PUT/POST /api/hardware`) and adapts Ollama inference, embedding placement, and chunk sizes dynamically without restarting:

| Hardware Tier   | Detected Hardware                                              | Chat `num_gpu`                                                | `bge-m3` Embeddings                     | `num_ctx` / Chunk   | Recommended Profile & ASR                             |
| --------------- | -------------------------------------------------------------- | ------------------------------------------------------------- | --------------------------------------- | ------------------- | ----------------------------------------------------- |
| `cpu_igpu`      | CPU-only or integrated GPU (`< 3.5 GB` dGPU VRAM)              | `0` (clean CPU + tuned `num_thread`)                          | CPU (`num_gpu=0`)                       | `3072` / `1100 tok` | `fast_4gb`, Fast mode, Whisper `small`                |
| `gpu_4gb`       | Discrete GPU `3.5–5.5 GB` VRAM                                 | `99` for `<= 3.1 GB` models (`4B`); auto-hybrid for `7B`/`8B` | CPU (`num_gpu=0`, zero VRAM eviction)   | `4096` / `1350 tok` | `fast_4gb`, Fast mode, Whisper `small`                |
| `gpu_6_8gb`     | Discrete GPU `5.5–10.5 GB` VRAM or Apple Silicon `8–15 GB` RAM | `99` up to `7B`/`8B` (`<= max(5.6, VRAM - 1.4 GB)`)           | GPU when `>= 2.5 GB` headroom, else CPU | `6144` / `1600 tok` | `polish_7b`, Fast mode, Whisper `small`               |
| `gpu_12gb_plus` | Discrete GPU `>= 10.5 GB` VRAM or Apple Silicon `>= 16 GB` RAM | `99` (all models full GPU)                                    | GPU (auto, zero eviction)               | `8192` / `1800 tok` | `quality_8b`, Thorough mode, Whisper `large-v3-turbo` |

You can override the active tier anytime in **Settings → Profil sprzętowy i optymalizacja** (persisted in SQLite) or via the `SUMMARY_HARDWARE_OVERRIDE` environment variable.

### Local Ollama LLM & Embedding Profiles

| Profile ID             | Ollama Model                                                    | `num_ctx` | Est. VRAM   | Best For                                                                                  |
| ---------------------- | --------------------------------------------------------------- | --------: | ----------- | ----------------------------------------------------------------------------------------- |
| `fast_4gb` _(default)_ | `qwen3:4b`                                                      |    `4096` | ~2.5–3.0 GB | Fast local inference on CPU / iGPU and 4 GB+ VRAM GPUs; sets `think: false` for fast JSON |
| `polish_7b`            | `hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q4_K_M` |    `4096` | ~4.5 GB     | Dedicated Polish/Ponglish model comparison (Bielik 7B Q4)                                 |
| `quality_8b`           | `qwen3:8b`                                                      |    `6144` | ~5.2 GB     | Higher synthesis quality and evaluation benchmarks on stronger GPUs                       |
| _Embeddings_           | `bge-m3`                                                        |         — | ~1.2 GB     | Multilingual embeddings across Polish, English, and IT Ponglish                           |

### Local Whisper ASR Profiles (`faster-whisper`)

| Profile ID          | Model            | Download Size | Compute Type                     | Best For                                                       |
| ------------------- | ---------------- | ------------: | -------------------------------- | -------------------------------------------------------------- |
| `small` _(default)_ | `small`          |       ~500 MB | CUDA `int8_float16` / CPU `int8` | Fast local transcription for Polish & English meetings         |
| `large-v3-turbo`    | `large-v3-turbo` |       ~1.6 GB | CUDA `int8_float16` / CPU `int8` | Highest transcription quality for Polish and mixed IT Ponglish |

### Built-In Role Presets (5 Presets + Custom CRUD)

| Preset ID      | Role Name                  | Focus Highlights                                                                        | `detail_level` | `max_bullets` |
| -------------- | -------------------------- | --------------------------------------------------------------------------------------- | -------------: | ------------: |
| `preset-pm`    | Product Manager            | Roadmap, priorities, user requirements, scope, release dates, customer feedback         |       `medium` |            14 |
| `preset-dev`   | Software Developer         | Architecture, APIs, tech debt, bugs, technical requirements, deployment, estimates      |         `high` |            14 |
| `preset-em`    | Engineering Manager        | Staffing, delivery risks, cross-team dependencies, velocity, blockers, timelines        |       `medium` |            12 |
| `preset-sales` | Sprzedaż / Account Manager | Client requirements, budget, rollout dates, objections, competition, contract terms     |       `medium` |            12 |
| `preset-exec`  | Zarząd / Executive         | Strategic goals, budget/ROI, major business risks, key milestones, high-level decisions |          `low` |            10 |

---

## Quick Start (Web & CLI)

### Prerequisites

- **Python 3.12 or 3.13** managed by [`uv`](https://docs.astral.sh/uv/) (pinned via `.python-version` to `3.13`)
- **Node.js 20+** (for building the React/Vite frontend)
- **Ollama** installed and running locally at `http://127.0.0.1:11434`
- _(For desktop builds only)_ **Rust toolchain (`cargo`/`rustc`)** and **Tauri v2 CLI** (`cargo install tauri-cli --version "^2"`)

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
# Sync Python dependencies (.venv from uv.lock, including faster-whisper)
uv sync

# Build React + Tailwind SPA into frontend/dist (100% offline bundle)
cd frontend
npm install
npm run build
cd ..
```

### 3. Launch Web Mode (`127.0.0.1:8000`)

```powershell
.\scripts\start_local.ps1
```

Verifies local Ollama connectivity (`127.0.0.1:11434`), builds `frontend/dist` if missing, and serves both the FastAPI REST/SSE API and compiled SPA at **`http://127.0.0.1:8000`**.

---

## Native Windows Desktop App (Tauri v2 + PyInstaller Sidecar)

BriefLocal v2 includes a native Windows desktop shell in `src-tauri/` powered by **Tauri v2** and a standalone **PyInstaller** Python backend sidecar.

### Persistent Data Storage

- **Desktop sidecar mode:** User database (`summary.db`) and local Whisper model cache (`whisper_cache/`) are stored in **`%APPDATA%\BriefLocal\`** (passed to the sidecar via `--data-dir`).
- **Repo / CLI / Web mode:** Defaults to `data/summary.db` and `data/whisper_cache/` (configurable via `--data-dir` or `SUMMARY_DATA_DIR`).
- **Ollama** remains an independent local service on `http://127.0.0.1:11434`; the in-app **Settings** page displays Ollama reachability and model `ollama pull` commands.

### Rapid Desktop Development Mode

Starts FastAPI locally via `uv run` on `127.0.0.1:8000` and opens the Tauri v2 window pointed directly at it (`BRIEFLOCAL_BACKEND_URL=http://127.0.0.1:8000`) without waiting for a PyInstaller rebuild:

```powershell
.\scripts\dev_desktop.ps1
```

Pass `-UseBuiltFrontend` to launch the Tauri window against `frontend/dist` via `cargo run` even without `tauri-cli` installed.

### Production Windows Desktop Build (`.exe` + NSIS Installer)

Runs the full 3-stage pipeline:

1. Builds `frontend/dist` (`npm run build`)
2. Syncs `uv sync --extra desktop` and compiles `backend/sidecar_entry.py` into `src-tauri/binaries/brieflocal-backend-x86_64-pc-windows-msvc.exe` via PyInstaller (`--onefile`, bundling `faster_whisper`, `ctranslate2`, `av`, `tokenizers`, `onnxruntime`, `docx`, and `uvicorn`)
3. Runs `cargo tauri build` to produce `src-tauri/target/release/brieflocal-desktop.exe` and the per-user NSIS installer under `src-tauri/target/release/bundle/nsis/`

```powershell
# One-time prerequisite for packaging the Windows installer
cargo install tauri-cli --version "^2"

# Full reproducible desktop build
.\scripts\build_desktop.ps1
```

---

## Usage

### Web & Desktop UI Workflow

1. **Upload Text or Audio/Video:** Drag & drop `.txt`, `.vtt`, `.srt`, `.docx`, or audio/video (`.mp3`, `.wav`, `.m4a`, `.mp4`, `.webm`, `.ogg`, `.flac`), or paste raw text. Choose a role profile, Ollama model profile, Whisper ASR profile (for media files), output language (`auto` / `pl` / `en`), and optional toggles (**Role Deep Scan**, **LLM Verification**, **Strict Mode**, **Single-Prompt Baseline**).
2. **Pre-Download Whisper Models (Optional):** In **Settings → Transkrypcja audio (Whisper)**, inspect active compute device (`CUDA` / `CPU`), local cache directory, and download `small` or `large-v3-turbo` once for 100% offline transcription.
3. **Live SSE Progress:** Watch stage-by-stage progress (`Transcribing (mm:ss / mm:ss)` for audio/video → `Parsing → Chunking → Map → Reduce → Scoring → Synthesis → Verification`).
4. **Split-View Review & Citation Grounding:** Inspect all 6 minutes sections with verification badges (`supported` / `partial` / `unsupported`), hover score pills (`Global | Role`), and click any `[Uxxx]` citation chip to jump to and highlight the source utterance.
5. **Inline Editing, Instant Role Switch & Export:** Edit bullets/owners/deadlines inline, switch roles instantly from SQLite cache (never re-running Whisper), compare 2 roles side-by-side, export minutes as `.md` / `.docx` / `.json`, and export the generated transcript as `.txt` or `.vtt`.

### CLI Commands (`backend/cli.py`)

```powershell
# Start local web server on 127.0.0.1:8000 (optional --data-dir override)
uv run python -m backend.cli serve --data-dir .\data

# Check local Ollama reachability and installed models
uv run python -m backend.cli health

# List configured role profiles
uv run python -m backend.cli roles

# Generate meeting minutes from a transcript or audio/video file
uv run python -m backend.cli summarize eval/datasets/01_pl_sprint_planning/transcript.vtt `
  --role preset-dev `
  --model-profile fast_4gb `
  --format md `
  --output minutes_dev.md

# Audio/video input with Whisper transcription + Role Deep Scan + strict verification
uv run python -m backend.cli summarize path/to/recording.mp4 `
  --role preset-em `
  --deep-scan `
  --strict `
  --format docx `
  --output minutes_em.docx
```

### Evaluation Harness & Ablation Studies (`eval/`)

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

## Testing & Verification

All standard tests run 100% offline using `MockLLMClient`, `MockASRProvider`, and isolated temporary SQLite databases:

```powershell
# Full offline backend + ASR v2 + evaluation test suite
uv run pytest -v

# Python linting
uv run ruff check backend eval

# Frontend TypeScript check & production build
cd frontend
npx tsc --noEmit
npm run build
cd ..

# Tauri v2 Rust check & unit tests
cd src-tauri
cargo check
cargo test
cd ..
```

### Live Local Ollama Smoke Test

`backend/tests/test_live_ollama.py` is marked `@pytest.mark.live_ollama` and skipped by default so `uv run pytest` remains fast and deterministic:

```powershell
$env:RUN_LIVE_OLLAMA = "1"
uv run pytest backend/tests/test_live_ollama.py -v
Remove-Item Env:RUN_LIVE_OLLAMA
```

---

## Repository Structure

```text
Summary/
├── README.md                     # Project overview, architecture, desktop build, and usage
├── docs/
│   ├── SPEC.md                   # v1 architectural specification
│   └── SPEC_V2.md                # v2 Audio/Video ASR & Tauri desktop specification
├── pyproject.toml                # uv-managed Python dependencies (faster-whisper + desktop extra)
├── scripts/
│   ├── start_local.ps1           # Windows PowerShell 5.1 local web launcher (127.0.0.1)
│   ├── dev_desktop.ps1           # Rapid Tauri v2 desktop dev launcher (local uv FastAPI)
│   └── build_desktop.ps1         # 3-stage desktop builder (Vite -> PyInstaller -> Tauri NSIS)
├── src-tauri/
│   ├── Cargo.toml                # Tauri v2 desktop crate (tauri, tauri-plugin-shell)
│   ├── tauri.conf.json           # Window, bundle, NSIS, and externalBin sidecar config
│   ├── capabilities/default.json # Minimal Tauri v2 capabilities (core + sidecar execute)
│   ├── icons/                    # Local BriefLocal PNG/ICO application icons
│   └── src/                      # main.rs + lib.rs (ephemeral port, sidecar lifecycle, get_backend_url)
├── backend/
│   ├── cli.py                    # Typer CLI (serve, summarize, roles, health)
│   ├── sidecar_entry.py          # PyInstaller sidecar entrypoint (--host, --port, --data-dir)
│   ├── app/
│   │   ├── main.py               # FastAPI app factory (loopback + Tauri CORS + static UI)
│   │   ├── config.py             # Ollama & Whisper profiles, SUMMARY_DATA_DIR, SUMMARY_HARDWARE_OVERRIDE, offline guards
│   │   ├── hardware.py           # Zero-dependency offline hardware detector & 4-tier adaptive runtime tuner
│   │   ├── asr/                  # ASRProvider protocol, FasterWhisperProvider, MockASRProvider
│   │   ├── models/               # Shared Pydantic v2 schemas (minutes + ASR)
│   │   ├── db/                   # SQLite schema, repositories, embedding BLOB cache, 5 presets
│   │   ├── llm/                  # Async LLMClient protocol, OllamaClient, MockLLMClient
│   │   ├── parsers/              # .txt, .vtt, .srt, .docx parsers & U001..Un normalizer
│   │   ├── pipeline/             # baseline, chunker, extractor, reducer, deep_scan, scorer, selector, synthesizer, verifier, orchestrator
│   │   ├── exporters/            # Minutes (.md, .docx, .json) + transcript (.txt, .vtt) exporters
│   │   └── api/                  # REST endpoints (/api/asr/*, /api/meetings/from-audio, etc.) + SSE JobManager
│   └── tests/                    # Unit, integration, ASR v2, and optional live_ollama tests
├── frontend/                     # React 19 + Vite 6 + TypeScript + Tailwind CSS v4 (100% offline)
└── eval/
    ├── datasets/                 # 7 annotated PL/EN/Ponglish transcripts + gold.json
    ├── adapters/ami.py           # AMI Meeting Corpus importer (XML/JSON/TXT)
    ├── metrics.py                # Recall/Precision/F1, Role Lift/NDCG, Grounding, Latency
    └── run_eval.py               # CLI benchmark runner (report.md, results.csv, results.json)
```
