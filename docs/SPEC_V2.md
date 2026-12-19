# Specyfikacja wersji v2 — BriefLocal (Audio/Wideo ASR + Aplikacja Desktopowa Tauri)

> [!IMPORTANT]
> Dokument podsumowuje uzgodniony zakres v2 po wywiadzie `/grill-me`. Po akceptacji uruchomimy realizację równoległą w trybie `/swarm` z weryfikacją, testami, aktualizacją `.gitignore` i angielskiego `README.md`.

---

## 1. Zakres v2 (2 główne filary)

1. **Lokalna transkrypcja z plików audio i wideo (`faster-whisper`):**
   - Obsługiwane formaty w jednym wspólnym polu uploadu obok `.txt`/`.vtt`/`.srt`/`.docx`: **`.mp3`, `.wav`, `.m4a`, `.mp4`, `.webm`, `.ogg`, `.flac`** (dekodowanie przez wbudowane `PyAV` w `faster-whisper` — brak wymogu ręcznej instalacji `ffmpeg.exe`).
   - **2 profile ASR** wybieralne w `Ustawieniach` i w popupie `Opcje`:
     - `small` *(domyślny, ~500 MB)* — szybka transkrypcja PL/EN.
     - `large-v3-turbo` *(~1.6 GB w `int8`)* — najwyższa jakość dla polskiego i „Ponglish”.
   - **Auto-wykrywanie CUDA / CPU + ochrona 4 GB VRAM (GTX 1650):**
     - Jeśli dostępna jest CUDA + cuDNN, Whisper uruchamia się w `int8_float16`; w przeciwnym razie płynny fallback na CPU `int8` (zero crashy na maszynach bez CUDA).
     - Zaraz po zakończeniu transkrypcji obiekt modelu Whisper jest jawnie zwalniany (`del model; gc.collect()`), zanim pipeline wywoła Ollamę (`qwen3:4b` / `bge-m3`), dzięki czemu ASR i LLM nigdy nie walczą o 4 GB VRAM.
   - **Prywatność i brak śmieci na dysku:**
     - Tymczasowy plik audio/wideo jest **natychmiast usuwany** (`finally:`) po zapisaniu ustrukturyzowanej transkrypcji z timestampami do SQLite.
     - Przełączanie ról lub ponowne generowanie minutes dla tego samego spotkania **nigdy nie powtarza transkrypcji Whisperem** (korzysta z zapisanych wypowiedzi w SQLite).
     - Modele Whisper pobierają się jednorazowo (przy pierwszym użyciu lub przyciskiem w `Ustawieniach`) do lokalnego katalogu cache; potem działanie jest w 100% offline.
   - **Jednoetapowy przepływ UX + eksport transkrypcji:**
     - Po wrzuceniu pliku audio/wideo i kliknięciu `Generuj`, SSE strumieniuje postęp od etapu `transcribing` (`mm:ss / mm:ss` i procent nagrania) płynnie przez cały dotychczasowy pipeline do gotowych minutes.
     - W panelu `TranscriptPane` (Split-View) dochodzą przyciski eksportu samej wygenerowanej transkrypcji do **`.txt`** i **`.vtt`** (z dokładnymi timestampami z Whispera).

2. **Natywna aplikacja desktopowa Windows (Tauri v2 + PyInstaller Sidecar):**
   - Nowy moduł `src-tauri/` (Tauri v2, Rust) opakowujący istniejący zbudowany frontend (`frontend/dist`) w natywne okno Windows.
   - **Zarządzanie sidecarem Pythona:**
     - W trybie produkcyjnym (`.exe` / instalator NSIS): Tauri rezerwuje wolny lokalny port `127.0.0.1:<port>`, uruchamia wbudowany binarny sidecar PyInstaller (`brieflocal-backend-x86_64-pc-windows-msvc.exe --host 127.0.0.1 --port <port> --data-dir <AppData>\BriefLocal`), czeka na `/api/health`, wstrzykuje dynamiczny adres API do frontendu i czysto zamyka proces sidecara przy wyjściu z aplikacji.
     - W trybie developerskim (`npm run tauri dev` / skrypt dev): Tauri łączy się z lokalnym backendem Python/`uv` bez konieczności każdorazowego budowania PyInstallera.
   - **Trwałe dane użytkownika:**
     - W trybie desktopowym baza SQLite (`summary.db`) i cache modeli Whispera są przechowywane w `%APPDATA%\BriefLocal\` (nigdy w `Program Files`).
     - W trybie repo/CLI/web nadal domyślnie `data/summary.db` (konfigurowalne przez `--data-dir` / `SUMMARY_DATA_DIR`).
   - **Powtarzalny build desktopowy:**
     - Skrypt `scripts/build_desktop.ps1` budujący kolejno: frontend (`npm run build`), sidecar PyInstaller (`backend/sidecar_entry.py` → `src-tauri/binaries/brieflocal-backend-x86_64-pc-windows-msvc.exe`) oraz instalator/binarkę Tauri (`cargo tauri build`).
     - Ollama pozostaje niezależną lokalną usługą (aplikacja sprawdza `127.0.0.1:11434` i w `Ustawieniach` jasno pokazuje status oraz komendy `ollama pull`).

---

## 2. Architektura przepływu v2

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

## 3. Zmiany w API, Backendzie, Frontendzie i Tauri

### Backend (`backend/app/asr/`, `api/`, `config.py`, `sidecar_entry.py`)
- **`backend/app/asr/` (`provider.py`, `whisper_provider.py`, `mock_asr.py`):**
  - Protokół `ASRProvider` (umożliwia szybkie testy bez pobierania wag Whispera).
  - `FasterWhisperProvider`: obsługa `small` i `large-v3-turbo`, detekcja CUDA/CPU, `vad_filter=True`, strumieniowy callback postępu `(processed_sec, total_sec)`, konwersja segmentów bezpośrednio do `ParsedTranscript` (przez istniejący normalizator `U001..Un` z dokładnymi timestampami!), zwalnianie pamięci VRAM/RAM po zakończeniu.
  - Status & pre-download modeli ASR: `GET /api/asr/status`, `POST /api/asr/download` (z SSE lub statusem postępu w `Ustawieniach`).
- **Endpointy uploadu i eksportu transkrypcji:**
  - Nowy endpoint `POST /api/meetings/upload-audio` (lub asynchroniczny job `POST /api/meetings/from-audio` zwracający `{job_id}`): zapisuje strumieniowo plik tymczasowy, odpala job SSE `transcribing → parsing → chunking → extracting → ... → completed`, usuwa plik tymczasowy w `finally:` i zwraca `run_id` + `meeting_id` w zdarzeniu `completed`!
  - Nowy endpoint `GET /api/meetings/{meeting_id}/transcript/export?format=txt|vtt` do pobrania czystej transkrypcji ze Split-View.
- **Sidecar & `--data-dir`:**
  - `backend/sidecar_entry.py` + flagi `--host`, `--port`, `--data-dir` (rozwiązuje `db_path = data_dir / "summary.db"` i `whisper_cache_dir = data_dir / "whisper_cache"`).

### Frontend (`frontend/src/`)
- **`api/client.ts`:** obsługa dynamicznego `API_BASE_URL` (w Tauri pobiera port sidecara przez `window.__TAURI_INTERNALS__` / `invoke('get_backend_url')`, w trybie webowym bez zmian `/api`).
- **`UploadPanel.tsx`:** rozszerzenie dropzone o `.mp3`, `.wav`, `.m4a`, `.mp4`, `.webm`, `.ogg`, `.flac`; wykrycie pliku audio/wideo automatycznie pokazuje dyskretny wybór profilu ASR (`Whisper Small · Szybki` / `Whisper Turbo · Dokładny`) w `Opcje` i uruchamia 1-klikowy job SSE.
- **`ProgressPanel.tsx`:** dodanie kroku `Transkrypcja audio` (widocznego tylko przy plikach audio/wideo) z paskiem postępu czasu nagrania (`04:12 / 30:00`).
- **`TranscriptPane.tsx`:** dyskretne przyciski eksportu transkrypcji (`.txt` / `.vtt`).
- **`SettingsPage.tsx`:** nowa zwarta sekcja **Transkrypcja audio (Whisper)** obok statusu Ollamy — wybór domyślnego modelu (`small` / `large-v3-turbo`), status pobrania w lokalnym cache, informacja o aktywnym urządzeniu (`CUDA` / `CPU`) oraz przycisk jednorazowego pobrania modelu.

### Tauri v2 (`src-tauri/` + `scripts/build_desktop.ps1`)
- `src-tauri/Cargo.toml`, `src-tauri/tauri.conf.json`, `src-tauri/src/main.rs`, `src-tauri/src/lib.rs`:
  - Rezerwacja wolnego portu TCP `127.0.0.1`, start sidecara (`tauri-plugin-shell`), polling `/api/health`, komenda Tauri `get_backend_url`, zamykanie sidecara przy zamknięciu okna / procesie shutdown.
- `scripts/build_desktop.ps1`: zautomatyzowany build (frontend `dist` → PyInstaller sidecar → Tauri `.exe`/NSIS).

---

## 4. Plan realizacji w trybie `/swarm`

1. **`asr-backend`:** `faster-whisper` w `pyproject.toml`, moduł `backend/app/asr/` (`provider`, `whisper_provider`, `mock_asr`), endpointy audio + eksport transkrypcji `.txt`/`.vtt`, `--data-dir` + `sidecar_entry.py`, pełne testy na `MockASRProvider` + opcjonalny test live Whispera.
2. **`frontend-v2`:** dynamiczny `API_BASE_URL` dla Tauri, obsługa audio/wideo w `UploadPanel` + `ProgressPanel` + `WorkspacePage`, eksport `.txt`/`.vtt` w `TranscriptPane`, sekcja Whisper w `SettingsPage`.
3. **`tauri-desktop`:** konfiguracja Tauri v2 (`src-tauri/`), lifecycle sidecara (wolny port, `%APPDATA%\BriefLocal`, clean shutdown), skrypt `scripts/build_desktop.ps1`, weryfikacja `cargo check`, aktualizacja `.gitignore` i angielskiego `README.md`.
4. **`verifier-v2`:** pełna weryfikacja kontraktów, `uv run pytest`, `ruff`, `tsc` + `vite build`, `cargo check`, audyt offline i czyste commity.
