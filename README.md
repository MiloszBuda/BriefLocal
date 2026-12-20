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

## Evaluation & Benchmark Results

All benchmarks below were measured locally offline on a consumer 4 GB VRAM Windows laptop using real **Ollama** inference (no cloud APIs, no mocked responses):

- **Hardware & OS:** NVIDIA GeForce GTX 1650 (`4096 MB` VRAM), AMD Ryzen 5 5600H (6C/12T), `13.9 GB` RAM, Windows 11
- **Adaptive Runtime Profile:** Auto-detected `gpu_4gb` tier (`qwen3:4b` Q4_K_M full GPU offload `num_gpu=99`, `num_ctx=4096`, `1350`-token utterance chunks; `bge-m3` pinned to CPU `embed_num_gpu=0` so embedding batches never evict LLM weights from 4 GB VRAM)
- **Evaluated Datasets (4 multilingual meetings × 2 contrasting roles = 8 runs/variant, 24 runs total):** `01_pl_sprint_planning` (PL `.vtt`), `02_ponglish_arch_review` (mixed IT Ponglish `.txt`), `03_en_product_roadmap` (EN `.srt`), and `08_pl_q1_novatech_planning` (PL `.txt`, 63 turns / ~29 min)

### Multilingual Ablation Study (`fast_4gb`: `qwen3:4b` + `bge-m3`)

| Variant | Dec Recall | Dec F1 | Action Recall | Owner Acc | Deadline Acc | Risk Recall | Role NDCG@10 | Role Lift | Grounding Rate | Halluc. Rate | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_single_prompt` | 60.4% | 70.9% | 75.6% | 84.2% | 58.8% | 37.5% | 0.944 | -0.004 | 29.8% | 49.6% | 102.57 s |
| `pipeline_llm_only` | **85.0%** | **79.1%** | 91.7% | **92.0%** | **87.8%** | **70.8%** | 0.942 | +0.053 | 95.4% | **0.0%** | **95.29 s** |
| `pipeline_hybrid` (`qwen3:4b` + `bge-m3`) | **85.0%** | 77.8% | **96.4%** | 89.6% | 85.4% | 60.4% | **0.976** | **+0.082** | **96.7%** | **0.0%** | 101.05 s |

**Key Takeaways:**

- **Map–Reduce extraction prevents context drop-off:** `baseline_single_prompt` misses nearly 40% of decisions overall (collapsing to `28.6%` Decision F1 on the denser `08_pl_q1_novatech_planning` transcript) and captures only `37.5%` of risks and `58.8%` of deadlines. Structured chunk-level extraction lifts Decision Recall to **`85.0%`** (+24.6 pp), Action Item Recall to **`96.4%`** (+20.8 pp), and Deadline Accuracy to **`85.4%–87.8%`**.
- **Hybrid `bge-m3` scoring drives real role differentiation:** Prompting a 4B model directly for a role (`baseline_single_prompt`) yields essentially zero cross-role personalization (`Role Lift = -0.004`). Combining `bge-m3` focus/deprioritize cosine similarity with quota selection in `pipeline_hybrid` achieves the highest **`Role NDCG@10` (`0.976`)** and **`Role Personalization Lift` (`+0.082`**, +54% over `pipeline_llm_only`). Dense semantic deduplication (`cos >= 0.84`) occasionally merges closely related risk bullets (`60.4%` Risk Recall vs. `70.8%` in `pipeline_llm_only`), trading slight risk granularity for cleaner, higher-relevance summaries.
- **Two-stage verification eliminates ungrounded citations:** Single-prompt outputs suffer a `49.6%` hallucination/ungrounded rate (`29.8%` grounded), whereas utterance-code anchoring + deterministic/LLM verification raises Grounding Rate to **`96.7%`** (`100.0%` on 3 of 4 meetings) and cuts Hallucination Rate to **`0.0%`**.

### Polish Model Comparison (`qwen3:4b` vs. `Bielik-Minitron-7B`)

To evaluate a dedicated Polish 7B model against the default 4B profile under identical conditions, both `fast_4gb` (`qwen3:4b` Q4_K_M + `bge-m3`) and `polish_7b` (`hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q4_K_M` + `bge-m3`) were benchmarked on `01_pl_sprint_planning` (`pipeline_hybrid`, 2 roles: `preset-pm` and `preset-dev`, 4 runs total) on the same GTX 1650 4 GB VRAM laptop:

| Model Profile | Dec Recall | Dec F1 | Action Recall | Owner Acc | Deadline Acc | Risk Recall | Role NDCG@10 | Role Lift | Grounding Rate | Halluc. Rate | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fast_4gb` (`qwen3:4b` + `bge-m3`) | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **85.7%** | **100.0%** | **0.995** | **+0.240** | **100.0%** | **0.0%** | **106.08 s** |
| `polish_7b` (`Bielik-Minitron-7B` Q4_K_M + `bge-m3`) | **100.0%** | 83.3% | **100.0%** | 71.4% | 42.9% | 0.0% | 0.954 | +0.092 | **100.0%** | **0.0%** | 525.80 s |

> **Cold vs. SQLite-Cached Latency (`preset-pm` → `preset-dev`):** `fast_4gb` ran in **`171.51 s`** cold (`5` LLM + `2` embed calls) and **`40.65 s`** cached (`2` LLM + `1` embed call, **4.2× faster**). `polish_7b` ran in **`883.95 s`** cold (`5` LLM + `2` embed calls) and **`167.66 s`** cached (`2` LLM + `1` embed call, **5.3× faster**).

**Key Takeaways (Quality vs. 4 GB VRAM Hardware Trade-Off):**

- **Structured JSON extraction favors `qwen3:4b` on this pipeline:** Both models achieve **`100.0%` Decision Recall**, **`100.0%` Action Item Recall**, **`100.0%` Grounding Rate**, and **`0.0%` Hallucination Rate** thanks to utterance-code anchoring and two-stage verification. However, `qwen3:4b` follows the structured extraction schema more reliably—delivering higher Decision F1 (`100.0%` vs. `83.3%`), Owner Accuracy (`100.0%` vs. `71.4%`), Deadline Accuracy (`85.7%` vs. `42.9%`), and Risk Recall (`100.0%` vs. `0.0%`, where Bielik assigns risk-related points to discussion/action items rather than `risk`).
- **4 GB VRAM fit drives the ~5× latency difference:** On `gpu_4gb` (GTX 1650 `4096 MB`), `qwen3:4b` (`2.5 GB`) fits **100% in VRAM** (`37/37` GPU layers), whereas `Bielik-Minitron-7B` (`4.5 GB`) exceeds 4 GB VRAM and spills to **hybrid CPU/GPU execution** (`18/41` GPU layers), pushing average latency from `106.08 s` to `525.80 s`.
- **Recommended hardware pairing:** Keep **`fast_4gb` (`qwen3:4b`)** as the default on `cpu_igpu` and `gpu_4gb` laptops for the best structured extraction accuracy and ~5× faster turnaround; use **`polish_7b` (`Bielik-Minitron-7B`)** on `gpu_6_8gb`+ GPUs (where it runs 100% on GPU) when native Polish phrasing or local Polish model benchmarking is desired.

### Cold Extraction vs. SQLite-Cached Role-Switch Latency

Because Map–Reduce fact extraction and `bge-m3` fact embeddings are **role-agnostic and persisted in SQLite**, generating minutes for additional roles skips extraction completely:

| Execution Mode | Cold Run (Role 1: Map–Reduce + Cache Write) | Warm Role Switch (Role 2: SQLite Cache Hit) | Role-Switch Speedup |
| --- | ---: | ---: | ---: |
| **Default Fast Mode** (`08_pl_q1_novatech_planning`, 63 turns, `bge-m3` scoring + Stage-1 deterministic verification) | **144.43 s** (`4` LLM + `2` embed calls) | **12.07 s** (`1` LLM + `1` embed call) | **12.0× faster** |
| **Thorough Eval Mode** (`pipeline_hybrid` 4-dataset mean, batched LLM role scoring + Stage-2 LLM verifier enabled) | **159.89 s** (`5.0` avg LLM calls) | **42.22 s** (`2.25` avg LLM calls) | **3.8× faster** |
| **Single-Prompt Baseline** (`baseline_single_prompt` 4-dataset mean, no reusable fact cache) | 102.57 s (`1` full-context LLM call) | 102.57 s (re-runs full transcript) | 1.0× (no cache) |

### Reproduce This Benchmark

```powershell
# 1. Multilingual ablation study (qwen3:4b across 4 PL/EN/Ponglish meetings)
uv run python -m eval.run_eval `
  --datasets 01_pl_sprint_planning,02_ponglish_arch_review,03_en_product_roadmap,08_pl_q1_novatech_planning `
  --variants baseline_single_prompt,pipeline_llm_only,pipeline_hybrid `
  --models fast_4gb `
  --limit-roles 2 `
  --output-dir eval/reports/live_ablation_qwen3_4b

# 2. Polish model comparison (qwen3:4b vs. Bielik-Minitron-7B on 01_pl_sprint_planning)
uv run python -m eval.run_eval `
  --datasets 01_pl_sprint_planning `
  --variants pipeline_hybrid `
  --models fast_4gb,polish_7b `
  --limit-roles 2 `
  --output-dir eval/reports/live_model_compare_pl
```

---

## Example Output: Same Meeting, Two Role Perspectives

Below are two **verbatim, unedited Markdown exports** generated from the exact same 29-minute Polish Q1 planning transcript (`eval/datasets/08_pl_q1_novatech_planning/transcript.txt`, 63 speaker turns) using `fast_4gb` (`qwen3:4b` + `bge-m3`, default Fast Mode) on GTX 1650 4 GB:

- **Role 1 (Cold Run — `144.43 s`, `100.0%` grounded):** `Software Developer` (`preset-dev`, `detail_level=high`, `always_include=[decision, action_item, risk]`)
- **Role 2 (SQLite Cache Hit — `12.07 s`, `100.0%` grounded):** `Zarząd / Executive` (`preset-exec`, `detail_level=low`, `always_include=[decision, risk]`, `deprioritize=["szczegóły techniczne", "operacyjne detale zadań"]`)

| Section | `Software Developer` (`preset-dev`) | `Zarząd / Executive` (`preset-exec`) |
| --- | --- | --- |
| **`Podsumowanie wykonawcze`** | Leads with `BUG-402` double-webhook fix in RabbitMQ, idempotency keys, GitLab CI/CD updates, and Feb 15 SAML 2.0 + EUR/USD pilot scope. | Leads with the 99.9% SLA / 5% penalty cap, SLA negotiation risk, 70k PLN B2B contractor ROI, and 420k PLN/yr NovaTech contract (15% of annual growth). |
| **`Dla Ciebie` (Personalized)** | Surfaces 2-week SAML 2.0 dev estimate `[06:32]`, `BUG-402` double-charge webhooks `[08:02]`, missing RabbitMQ idempotency key `[09:05]`, 3-week billing API regression tests `[08:02]`, and anonymized staging DB + GitLab CI/CD pipeline updates `[10:15]`. | Surfaces 99.9% SLA + 5% penalty cap `[18:30]`, 30–35k PLN/mo (70k PLN Q1) B2B contractor cost `[14:40]`, NovaTech 99.98% → 99.9% SLA objection `[24:55]`, and 70k PLN budget reallocation `[23:55]`. |
| **`Decyzje` (Global Must-Have)** | **All 8 global decisions preserved** (phased Feb 15 / Mar 15 rollout, 99.9% SLA cap, B2B contractor ownership, scope cuts, PostgreSQL 14→16 deferral to Q2). | **Exact same 8 global decisions preserved** — executive conciseness never drops critical cross-team decisions. |
| **`Zadania` & `Ryzyka`** | Lists **all 6 operational action items** across engineering, product, and sales plus 4 technical & delivery risks. | Preserves the **3 strategic business/delivery risks** (`[24:55]`) while filtering operational engineering tasks down to the executive-facing client SLA negotiation (`Kamil` `[25:40]`). |
| **Stage-1 Deterministic Verifier** | Flags `⚠️ [Częściowo potwierdzone]` in ~0 ms when numeric details (e.g., PostgreSQL `14, 16`) appeared in the preceding question `[22:25]` rather than the cited confirmation turn `[22:58]`. | Applies the same deterministic numeric/citation verification (`0` unsupported bullets across both roles). |

<details>
<summary><strong>Verbatim Output 1 — Software Developer (<code>preset-dev</code>, cold run: 144.43 s)</strong></summary>

# Planowanie Q1 — moduł subskrypcyjny, kontrakt NovaTech i ryzyka dostawy

**Rola:** Software Developer  
**Język:** PL

## Podsumowanie wykonawcze

Zespół backendu naprawi krytyczny błąd `BUG-402` z duplikowanymi wpłatami w RabbitMQ do końca tygodnia (Dawid). NovaTech wymaga w Q1 wsparcia dla płatności wielowalutowych i SSO przez SAML 2.0, a panel analityczny zostanie wyrzucony. Klucz idempotencji w RabbitMQ i aktualizacja CI/CD są kluczowe dla uniknięcia duplikatów, a etapowanie pilotażu SAML 2.0 i płatności w EUR/USD uruchomimy 15 lutego.

## Dla Ciebie (Software Developer)

- Estymacja na 2 tygodnie pracy dla jednego dewelopera na implementację SAML 2.0 [06:32]
- Krytyczny błąd `BUG-402` – webhooki z bramki płatniczej potrafią przyjść podwójnie i zaksięgować wpłatę dwa razy [08:02]
- Brak klucza idempotencji w kolejce RabbitMQ powoduje krytyczny błąd `BUG-402` z duplikowanymi wpłatami ⚠️ [Częściowo potwierdzone] *(Niepotwierdzona wartość lub data w cytowanym fragmencie: 402.)* [09:05]
- Testy regresji starego API i poprawki w mikroserwisie fakturowania zjedzą trzy tygodnie [08:02]
- Zespół backendu musi odświeżyć zanonimizowany zrzut bazy i zaktualizować pipeline CI/CD w GitLabie przed testowaniem wielowalutowości [10:15]

## Decyzje

- Zespół backendu zdecydował, że kontraktor B2B będzie odpowiadać za SAML 2.0 i naprawę błędu `BUG-402` [16:00]
- NovaTech wymaga wsparcia dla płatności wielowalutowych z automatycznym przewalutowaniem po kursie EBC oraz SSO przez SAML 2.0 w Q1 [01:02]
- W Q1 zostanie wyrzucony z zakresu panel analityczny dla obecnych klientów oraz przeprojektowanie onboardingu [03:20]
- Zarząd zgodzi się na SLA 99.9% z wyłączeniem planowanych okien serwisowych i limit kar do 5% miesięcznej faktury [18:30]
- Zaproponowano etapowanie pilotażu: 15 lutego uruchamiamy SAML 2.0 i płatności w EUR/USD, a pełna automatyzacja raportów księgowych i pozostałe waluty do 15 marca [17:12]
- Przesuwamy migrację bazy danych PostgreSQL z wersji 14 na 16 na Q2 ⚠️ [Częściowo potwierdzone] *(Niepotwierdzona wartość lub data w cytowanym fragmencie: 14, 16.)* [22:58]
- Zespół backendu zatrzymuje się na trójkę przez luty i marzec, zanim zatrudni nową osobę po odchodzie Michała [12:35]
- NovaTech chce uruchomić pilotaż do 15 lutego, a pełny rollout zrobić do końca marca [01:52]

## Zadania (Action Items)

| Kto | Zadanie | Termin | Źródło |
| --- | --- | --- | --- |
| Dawid | Naprawi `BUG-402` z kluczem idempotencji w RabbitMQ i odświeży środowisko stagingowe | do końca tygodnia | [26:45] |
| Ola | Załatwia formalności z software house'em i umowę B2B do piątku oraz pomaga Julii z finalnym slajdem o ryzykach dla zarządu | do piątku | [27:40] |
| Bartek | Przygotuje listę zadań dla kontraktora na SAML 2.0 i zacznie rotację "Batman" | od poniedziałku | [27:15] |
| Weronika | Zamrozi oficjalnie prace nad nowym panelem analitycznym na Q1 i poinformuje dwóch klientów | jutro rano | [14:25] [26:10] |
| Kamil | Skontaktuje się z NovaTech po południu i zareaguje na propozycję SLA i harmonogramu na Slacku | po południu | [25:40] |
| Kamil | Musi wysłać zaktualizowany harmonogram na dziś | dzień dzisiejszy | [16:50] |

## Ryzyka i pytania otwarte

- Brak klucza idempotencji w kolejce RabbitMQ powoduje krytyczny błąd `BUG-402` z duplikowanymi wpłatami ⚠️ [Częściowo potwierdzone] *(Niepotwierdzona wartość lub data w cytowanym fragmencie: 402.)* [09:05]
- Opóźnienie w dostarczeniu specyfikacji VAT przez zespół Data Science [24:55]
- Ryzyko przegrania przetargu z PayFlow, jeśli etapowanie wdrożenia na 15 lutego i 15 marca nie wystarczy [24:55]
- Brak zgody NovaTech na obniżenie SLA z 99.98% do 99.9% [24:55]

## Pozostałe istotne tematy

- Zatrzymanie spadku konwersji w segmentie SMB z 30% na 2 kroki onboardingu ⚠️ [Częściowo potwierdzone] *(Niepotwierdzona wartość lub data w cytowanym fragmencie: 2.)* [20:25]
- Dodanie 70 tysięcy złotych na zewnętrznego kontraktora B2B na dwa miesiące do zrekompensowania odejścia Michała [23:55]
- Kontrakt z NovaTech w wysokości 420 tysięcy złotych rocznie [23:55]

</details>

<details>
<summary><strong>Verbatim Output 2 — Zarząd / Executive (<code>preset-exec</code>, SQLite-cached role switch: 12.07 s)</strong></summary>

# Planowanie Q1 — moduł subskrypcyjny, kontrakt NovaTech i ryzyka dostawy

**Rola:** Zarząd / Executive  
**Język:** PL

## Podsumowanie wykonawcze

Zarząd zgodził się na SLA 99,9% z limitem kar 5% miesięcznej faktury. NovaTech nie zgodził się na obniżenie SLA z 99,98% do 99,9%, co stanowi kluczowe ryzyko. W Q1 należy zrealizować pilotaż SAML 2.0 i płatności w EUR/USD do 15 lutego, a pełna automatyzacja do 15 marca, przy jednoczesnym zrekompensowaniu 70 tysięcy złotych na kontraktora B2B. Kontrakt NovaTech wynosi 420 tysięcy złotych rocznie i stanowi 15% wzrostu przychodu.

## Dla Ciebie (Zarząd / Executive)

- Zarząd zgodzi się na SLA 99.9% z wyłączeniem planowanych okien serwisowych i limit kar do 5% miesięcznej faktury [18:30]
- Koszt seniora B2B wynosi około 30-35 tysięcy miesięcznie, co odpowiada 70 tysięciom PLN na Q1 [14:40]
- Brak zgody NovaTech na obniżenie SLA z 99.98% do 99.9% [24:55]
- Dodanie 70 tysięcy złotych na zewnętrznego kontraktora B2B na dwa miesiące do zrekompensowania odejścia Michała [23:55]

## Decyzje

- Zarząd zgodzi się na SLA 99.9% z wyłączeniem planowanych okien serwisowych i limit kar do 5% miesięcznej faktury [18:30]
- NovaTech wymaga wsparcia dla płatności wielowalutowych z automatycznym przewalutowaniem po kursie EBC oraz SSO przez SAML 2.0 w Q1 [01:02]
- Zaproponowano etapowanie pilotażu: 15 lutego uruchamiamy SAML 2.0 i płatności w EUR/USD, a pełna automatyzacja raportów księgowych i pozostałe waluty do 15 marca [17:12]
- W Q1 zostanie wyrzucony z zakresu panel analityczny dla obecnych klientów oraz przeprojektowanie onboardingu [03:20]
- Zespół backendu zatrzymuje się na trójkę przez luty i marzec, zanim zatrudni nową osobę po odchodzie Michała [12:35]
- NovaTech chce uruchomić pilotaż do 15 lutego, a pełny rollout zrobić do końca marca [01:52]
- Przesuwamy migrację bazy danych PostgreSQL z wersji 14 na 16 na Q2 ⚠️ [Częściowo potwierdzone] *(Niepotwierdzona wartość lub data w cytowanym fragmencie: 14, 16.)* [22:58]
- Zespół backendu zdecydował, że kontraktor B2B będzie odpowiadać za SAML 2.0 i naprawę błędu `BUG-402` [16:00]

## Zadania (Action Items)

| Kto | Zadanie | Termin | Źródło |
| --- | --- | --- | --- |
| Kamil | Skontaktuje się z NovaTech po południu i zareaguje na propozycję SLA i harmonogramu na Slacku | po południu | [25:40] |

## Ryzyka i pytania otwarte

- Brak zgody NovaTech na obniżenie SLA z 99.98% do 99.9% [24:55]
- Ryzyko przegrania przetargu z PayFlow, jeśli etapowanie wdrożenia na 15 lutego i 15 marca nie wystarczy [24:55]
- Opóźnienie w dostarczeniu specyfikacji VAT przez zespół Data Science [24:55]

## Pozostałe istotne tematy

- Kontrakt z NovaTech w wysokości 420 tysięcy złotych rocznie [23:55]
- Koszt kampanii płatnych wynosi 180 tysięcy w Q4 [05:10]
- Kontrakt z NovaTech stanowi 15% wzrostu przychodu na ten rok [05:10]

</details>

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
- **Reproducible Ablation Evaluation Harness (`eval/`):** Includes 8 manually annotated PL/EN/Ponglish transcripts (including a ~4,600-word quarterly sync), an **AMI Meeting Corpus** adapter, and automated Recall/Precision/NDCG/Role-Lift/Grounding benchmarks.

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
    ├── datasets/                 # 8 annotated PL/EN/Ponglish transcripts + gold.json
    ├── adapters/ami.py           # AMI Meeting Corpus importer (XML/JSON/TXT)
    ├── metrics.py                # Recall/Precision/F1, Role Lift/NDCG, Grounding, Latency
    └── run_eval.py               # CLI benchmark runner (report.md, results.csv, results.json)
```
