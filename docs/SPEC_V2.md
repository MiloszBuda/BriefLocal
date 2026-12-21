# Version 2 Specification — BriefLocal (Audio/Video ASR + Tauri Desktop App)

> [!IMPORTANT]
> This document summarizes the agreed v2 scope for BriefLocal: local audio/video transcription (`faster-whisper`) and native Windows desktop packaging (Tauri v2 + PyInstaller sidecar), implemented in parallel `/swarm` streams with automated verification, tests, `.gitignore` updates, and documentation.

---

## 1. v2 Scope (2 Core Pillars)

1. **Local Audio & Video Transcription (`faster-whisper`):**
   - Supported formats in the unified upload dropzone alongside `.txt`/`.vtt`/`.srt`/`.docx`: **`.mp3`, `.wav`, `.m4a`, `.mp4`, `.webm`, `.ogg`, `.flac`** (decoded via `PyAV` bundled with `faster-whisper` — no manual `ffmpeg.exe` installation required).
   - **2 ASR profiles** selectable in `Settings` and in the `Options` modal:
     - `small` *(default, ~500 MB)* — fast PL/EN transcription.
     - `large-v3-turbo` *(~1.6 GB in `int8`)* — highest accuracy for Polish and "Ponglish".
   - **CUDA / CPU Auto-Detection + 4 GB VRAM Protection (GTX 1650):**
     - When CUDA + cuDNN are available, Whisper runs in `int8_float16`; otherwise it falls back seamlessly to CPU `int8` (zero crashes on CPU-only machines).
     - Immediately after transcription completes, the Whisper model object is explicitly released (`del model; gc.collect()`) before the pipeline invokes Ollama (`qwen3:4b` / `bge-m3`), ensuring ASR and LLM inference never compete for 4 GB VRAM.
   - **Privacy & Zero Leftover Disk Artifacts:**
     - Uploaded temporary audio/video files are **immediately deleted** (in a `finally:` block) once the structured, timestamped transcript is persisted to SQLite.
     - Switching roles or regenerating minutes for the same meeting **never re-runs Whisper transcription** (it reuses the stored utterances in SQLite).
     - Whisper model weights are downloaded once (on first use or via the pre-download button in `Settings`) into the local cache directory; afterwards, execution is 100% offline.
   - **Single-Step UX Flow + Transcript Export:**
     - Dropping an audio/video file and clicking `Generate` streams SSE progress seamlessly from `transcribing` (`mm:ss / mm:ss` and audio completion percentage) through the full 8-stage minutes pipeline to completion.
     - `TranscriptPane` (Split-View) adds buttons to export the generated transcript itself to **`.txt`** and **`.vtt`** (preserving exact Whisper timestamps).

2. **Native Windows Desktop Application (Tauri v2 + PyInstaller Sidecar):**
   - New `src-tauri/` module (Tauri v2, Rust) wrapping the compiled frontend (`frontend/dist`) in a native Windows desktop window with a strict loopback-only Content Security Policy (CSP).
   - **Python Sidecar Lifecycle & Security:**
     - In production mode (`.exe` / NSIS installer): Tauri binds a free ephemeral local port `127.0.0.1:<port>`, generates a per-launch authentication token (`X-BriefLocal-Token`), spawns the bundled PyInstaller sidecar binary (`brieflocal-backend-x86_64-pc-windows-msvc.exe --host 127.0.0.1 --port <port> --data-dir <AppData>\BriefLocal`), attaches it to a Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), polls `/api/health`, exposes the dynamic API URL and token to the frontend via Tauri IPC, and guarantees clean sidecar process-tree termination on window/application exit or crash.
     - In developer mode (`.\scripts\dev_desktop.ps1`): Tauri connects to the local Python/`uv` backend without requiring a PyInstaller rebuild on every edit.
   - **Persistent User Data:**
     - In desktop mode, the SQLite database (`summary.db`) and Whisper model cache live under `%APPDATA%\BriefLocal\` (never inside `Program Files`).
     - In repository/CLI/web mode, the default remains `data/summary.db` (configurable via `--data-dir` / `SUMMARY_DATA_DIR`).
   - **Reproducible Desktop Build:**
     - `scripts/build_desktop.ps1` orchestrates the full build pipeline sequentially: frontend (`npm run build`), PyInstaller sidecar (`backend/sidecar_entry.py` → `src-tauri/binaries/brieflocal-backend-x86_64-pc-windows-msvc.exe`), and the Tauri binary / NSIS installer (`cargo tauri build`).
     - Ollama remains a standalone local service (the app checks `127.0.0.1:11434` and surfaces live status plus copyable `ollama pull` commands in `Settings`).

---

## 2. v2 Data & Execution Flow Architecture

```mermaid
flowchart LR
    T["Tauri v2 Window (.exe)"] -->|"spawns on free 127.0.0.1:port"| SC["Python Sidecar (FastAPI + PyInstaller)"]
    T -->|"REST + SSE"| SC
    SC -->|"text (.txt/.vtt/.srt/.docx)"| PARSE["Parsers + U-ID Normalizer"]
    SC -->|"audio/video (.mp3/.wav/.m4a/.mp4/.webm)"| ASR["faster-whisper (small / large-v3-turbo)"]
    ASR -->|"free VRAM + delete temp file"| PARSE
    PARSE --> DB[("SQLite (%APPDATA%\\BriefLocal\\summary.db)")]
    DB --> PIPE["8-Stage Pipeline + Local Ollama"]
```

---

## 3. API, Backend, Frontend & Tauri Changes

### Backend (`backend/app/asr/`, `api/`, `config.py`, `sidecar_entry.py`)
- **`backend/app/asr/` (`provider.py`, `whisper_provider.py`, `mock_asr.py`):**
  - `ASRProvider` protocol enabling fast deterministic tests without downloading Whisper weights.
  - `FasterWhisperProvider`: supports `small` and `large-v3-turbo`, CUDA/CPU auto-detection, `vad_filter=True`, streaming progress callback `(processed_sec, total_sec)`, direct segment conversion into `ParsedTranscript` via the existing `U001..Un` normalizer with exact timestamps, and explicit VRAM/RAM release upon completion.
  - ASR model status and pre-download endpoints: `GET /api/asr/status`, `POST /api/asr/download` (with download state exposed in `Settings`).
- **Audio Upload, Job Control, Hardware Refresh & Transcript Export Endpoints:**
  - `POST /api/meetings/from-audio` returning `{job_id}`: streams the uploaded file to a temporary path, launches an SSE job (`transcribing → parsing → chunking → extracting → ... → completed`), deletes the temporary file in `finally:`, and emits `run_id` + `meeting_id` in the `completed` event.
  - `POST /api/jobs/{id}/cancel` for cancelling active transcription or summarization jobs cleanly, and `POST /api/hardware/refresh` for on-demand local hardware re-detection.
  - `GET /api/meetings/{meeting_id}/transcript/export?format=txt|vtt` for downloading clean transcripts from Split-View.
- **Sidecar, Per-Launch Auth & `--data-dir`:**
  - `backend/sidecar_entry.py` supporting `--host`, `--port`, and `--data-dir` (resolving `db_path = data_dir / "summary.db"` and `whisper_cache_dir = data_dir / "whisper_cache"`), paired with per-launch `X-BriefLocal-Token` header verification when launched by Tauri.

### Frontend (`frontend/src/`)
- **`api/client.ts`:** dynamic `API_BASE_URL` and per-launch `X-BriefLocal-Token` resolution (under Tauri, fetches the sidecar URL and auth token via `window.__TAURI_INTERNALS__` / Tauri IPC; in web mode, keeps relative `/api`).
- **`UploadPanel.tsx`:** extends the dropzone to accept `.mp3`, `.wav`, `.m4a`, `.mp4`, `.webm`, `.ogg`, `.flac`; detecting an audio/video file displays the active ASR profile badge (`Whisper Small` / `Whisper Turbo`), enables profile selection in `Options`, and runs a single-click SSE job. Also supports `Fast` (`fast`, default: deterministic Fast Synthesis + embeddings) and `Thorough` (`thorough`: Fast Synthesis + LLM Scoring + Selective LLM Verification) speed presets, with full LLM synthesis available in `Advanced`.
- **`ProgressPanel.tsx`:** adds the `Audio Transcription` step (shown only for audio/video uploads) with a playback-time progress bar (`04:12 / 30:00`) and cancel support (`POST /api/jobs/{id}/cancel`).
- **`MinutesPane.tsx` & `TranscriptPane.tsx`:** renders clean `[14:10]` (or `[#8]` when untimed) clickable citation chips without green `Supported` badge clutter, plus compact transcript export buttons (`.txt` / `.vtt`).
- **`SettingsPage.tsx`:** compact **Audio Transcription (Whisper)** section alongside Ollama status and adaptive hardware controls (`GET/PUT /api/hardware`, `POST /api/hardware/refresh`) — default ASR model selector (`small` / `large-v3-turbo`), local cache download state, active compute device (`CUDA` / `CPU`), and one-time model download trigger.

### Tauri v2 (`src-tauri/` + `scripts/build_desktop.ps1`)
- `src-tauri/Cargo.toml`, `src-tauri/tauri.conf.json`, `src-tauri/src/main.rs`, `src-tauri/src/lib.rs`:
  - Loopback-only CSP in `tauri.conf.json`, ephemeral TCP port allocation on `127.0.0.1`, per-launch `X-BriefLocal-Token` generation, sidecar spawning (`tauri-plugin-shell`) attached to a Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), `/api/health` readiness polling, Tauri IPC commands for backend URL/token, and guaranteed sidecar termination on window close, shutdown, or crash.
- `scripts/dev_desktop.ps1` & `scripts/build_desktop.ps1`: rapid desktop dev launcher (connects Tauri to local `uv` FastAPI) and automated end-to-end desktop build (`frontend/dist` → PyInstaller sidecar → Tauri `.exe` / NSIS installer).

---

## 4. `/swarm` Implementation Plan

1. **`asr-backend`:** add `faster-whisper` to `pyproject.toml`, implement `backend/app/asr/` (`provider`, `whisper_provider`, `mock_asr`), audio upload + `.txt`/`.vtt` transcript export endpoints, `--data-dir` + `sidecar_entry.py`, and full unit/integration tests using `MockASRProvider` (plus optional live Whisper test).
2. **`frontend-v2`:** dynamic `API_BASE_URL` for Tauri, audio/video support in `UploadPanel` + `ProgressPanel` + `WorkspacePage`, `.txt`/`.vtt` export in `TranscriptPane`, and the Whisper section in `SettingsPage`.
3. **`tauri-desktop`:** Tauri v2 configuration (`src-tauri/`), sidecar lifecycle management (ephemeral port, `%APPDATA%\BriefLocal`, clean shutdown), `scripts/build_desktop.ps1`, `cargo check` verification, `.gitignore` updates, and English `README.md`.
4. **`verifier-v2`:** full contract verification, `uv run pytest`, `ruff`, `tsc` + `vite build`, `cargo check`, offline network audit, and clean commits.
