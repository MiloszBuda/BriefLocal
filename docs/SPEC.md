# Specyfikacja aplikacji: Lokalne, spersonalizowane streszczenia spotkań (Meeting Minutes)

> [!IMPORTANT]
> Dokument stanowi uzgodnioną specyfikację architektoniczną i plan realizacji przed rozpoczęciem pisania kodu. Po akceptacji specyfikacji prace zostaną podzielone na niezależne strumienie i zrealizowane w trybie `/swarm`.

---

## 1. Cel projektu i założenia kluczowe

- **Przeznaczenie:** projekt na studia / portfolio — kompletna, czysto zaprojektowana aplikacja z mierzalną ewaluacją (badania ablacyjne, porównanie baseline vs pipeline, porównanie modeli).
- **100% lokalności i prywatności:**
  - inferencja LLM i embeddingów wyłącznie przez lokalną **Ollamę** (`http://127.0.0.1:11434`),
  - backend i frontend bindowane wyłącznie na `127.0.0.1`,
  - brak zewnętrznych fontów/CDN-ów, brak telemetrii w bibliotekach i brak zapytań sieciowych w czasie pracy aplikacji.
- **Środowisko docelowe (maszyna robocza):** ~14 GB RAM + **NVIDIA GTX 1650 (4 GB VRAM)** — pipeline musi działać sprawnie na tej konfiguracji, a jednocześnie pozwalać na przełączanie profili modeli na mocniejszym sprzęcie (8B/11B/24B+).
- **Języki:** polski, angielski oraz mieszany („Ponglish” typowy dla spotkań IT); język wynikowych minutes konfigurowalny (`auto` = jak transkrypcja, `pl`, `en`).
- **Zakres wejścia (v1):** wyłącznie transkrypcje tekstowe — wklejony tekst oraz pliki `.txt`, `.vtt` (Teams/Zoom), `.srt`, `.docx` z normalizacją mówców i znaczników czasu. Audio/ASR (`faster-whisper` + diaryzacja) oraz pakowanie w Tauri odkładamy świadomie do v2.

---

## 2. Architektura wysokopoziomowa

Kluczową decyzją architektoniczną jest **rozdzielenie kosztownej ekstrakcji niezależnej od roli (cache w SQLite)** od **szybkiej personalizacji pod rolę**, uzupełnione o opcjonalny **Role Deep Scan** dla ukrytych/niszowych wątków danej roli.

```mermaid
flowchart TD
    IN["Transkrypcja (.txt, .vtt, .srt, .docx, tekst)"] --> P1["1. Preprocessing i numeracja wypowiedzi U001..Un"]
    P1 --> P2["2. Chunking (1.5-2.5k tok + overlap, granice mówców/tematów)"]
    P2 --> P3["3. Ekstrakcja Map (LLM JSON Schema, temp 0.0-0.1)"]
    P3 --> P4["4. Reduce: Embeddingi bge-m3 + klasteryzacja i scalanie duplikatów"]
    P4 --> CACHE[("SQLite: Cache faktów spotkania + embeddingi chunków/faktów")]

    ROLE["Profil roli + Słowniczek"] --> DS{"Role Deep Scan włączony?"}
    CACHE --> DS
    DS -- "Tak" --> DS_RUN["Wyszukanie top-K chunków (bge-m3) + celowana ekstrakcja niszowych faktów"]
    DS_RUN --> POOL["Pula faktów bazowych + dodatkowych dla roli"]
    DS -- "Nie" --> POOL

    POOL --> P5["5. Hybrydowy Scoring (global_importance + role_relevance)"]
    P5 --> P6["6. Selekcja z kwotami (próg globalny + top N wg roli)"]
    P6 --> P7["7. Synteza finalnych Minutes (stałe sekcje + cytowania U-ID)"]
    P7 --> P8["8. Weryfikacja dwustopniowa (deterministyczna + opcjonalny LLM)"]
    P8 --> OUT["UI Split-View / Porównanie 2 ról / Edycja ręczna / Eksport MD, DOCX, JSON"]
```

### Zarządzanie pamięcią 4 GB VRAM (GTX 1650)

Aby uniknąć ciągłego przeładowywania modeli między VRAM i RAM (thrashing), pipeline działa **fazowo (wsadowo)**:
1. **Faza LLM #1 (Map + Reduce + opcjonalny Deep Scan):** w VRAM pracuje tylko model czatowy (domyślnie ~4B, np. `qwen3:4b`, ~2.5–3.0 GB VRAM, `num_ctx=4096`–`6144`).
2. **Faza Embeddingów (wsadowa):** pojedyncze wywołanie batch dla `bge-m3` (embeddingi chunków, faktów oraz `focus_topics`/`deprioritize` roli).
3. **Faza LLM #2 (opcjonalny Scoring LLM + Synteza + opcjonalna Weryfikacja LLM):** ponowne użycie modelu czatowego na krótkim kontekście (wyłącznie wybrane fakty).

---

## 3. Stack technologiczny

| Warstwa | Technologia | Uzasadnienie |
|---|---|---|
| Zarządzanie Pythonem | `uv` + `pyproject.toml`, Python **3.12** lub **3.13** | Stabilne prekompilowane koła (bez ryzyka problemów kompatybilności Pythona 3.14), powtarzalne `uv.lock` |
| Backend API | **FastAPI** + Uvicorn + SSE (`text/event-stream`) | Asynchroniczne strumieniowanie postępu etapów i chunków do UI |
| Walidacja i kontrakty | **Pydantic v2** | Twarde schematy JSON przekazywane do Ollama Structured Outputs |
| Baza danych | **SQLite** (lokalny plik w katalogu danych aplikacji) | Zero konfiguracji; przechowuje spotkania, wypowiedzi, cache faktów, profile ról, słowniczek, wygenerowane i ręcznie edytowane minutes |
| Inferencja LLM | **Ollama** (lokalne REST API) + abstrakcja `LLMClient` | Prosta zamiana modeli; interfejs umożliwia pełne testy jednostkowe z mockiem bez odpalania Ollamy |
| Domyślne profile modeli | **Fast 4GB (domyślny):** `qwen3:4b` (2.5 GB)<br>**Polish 7B:** `hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q4_K_M` (4.5 GB)<br>**Quality 8B:** `qwen3:8b` (~5.2 GB, do benchmarków / mocniejszego GPU)<br>**Embeddingi:** `bge-m3` (1.2 GB) | 4B mieści się w całości w 4 GB VRAM; oficjalny Bielik Minitron 7B Q4 daje świetne porównanie dla języka polskiego przy mniejszym narzucie niż 11B; `bge-m3` zapewnia wielojęzyczność (PL + EN + Ponglish) |
| Frontend | **React + Vite + TypeScript + Tailwind CSS** (100% lokalne zasoby, systemowe lub lokalne fonty) | Nowoczesny split-view z klikalnym podświetleniem transkrypcji, brak telemetrii, gotowość pod Tauri w v2 |
| Parsowanie i eksport | `python-docx`, `webvtt-py` / własny parser VTT/SRT, generator Markdown/DOCX/JSON | Pełna obsługa formatów Teams/Zoom i eksport gotowy do udostępnienia |
| CLI | `typer` / `argparse` jako cienka nakładka na ten sam silnik | Szybkie uruchamianie z terminala, tryb wsadowy i runner ewaluacyjny |

---

## 4. Model danych i schemat SQLite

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
        string config_json
        string generated_minutes_json
        string edited_minutes_json
        string metrics_json
        datetime created_at
        datetime updated_at
    }
```

### Kluczowe typy faktów (`fact_type`)
- `decision` — podjęta decyzja (kto/co ustalił, uzasadnienie),
- `action_item` — zadanie do wykonania (`owner`, `task`, `deadline` jeśli podany),
- `risk` — ryzyko, bloker, zależność zewnętrzna,
- `open_question` — nierozwiązane pytanie wymagające decyzji/follow-upu,
- `metric` — kluczowa liczba, budżet, termin, KPI,
- `discussion_point` — ważny wątek merytoryczny (architektura, klient, roadmapa, staffing itp.).

### Struktura wbudowanych presetów ról (5 presetów)
1. **Product Manager** (`focus_topics`: roadmapa, priorytety, wymagania użytkownika, scope, terminy wydań, feedback klientów; `deprioritize`: niskopoziomowe szczegóły kodu/CI; `always_include`: `["decision", "action_item", "risk"]`; `detail_level`: `medium`; `max_bullets`: `14`)
2. **Software Developer** (`focus_topics`: architektura, API, dług techniczny, bugi, wymagania techniczne, środowiska/deployment, estymacje; `deprioritize`: szczegóły sprzedażowe i budżetowe; `always_include`: `["decision", "action_item", "risk"]`; `detail_level`: `high`; `max_bullets`: `14`)
3. **Engineering Manager** (`focus_topics`: zasoby/staffing, ryzyka dostaw, zależności między zespołami, velocity, blokery, procesy i terminy; `deprioritize`: mikroszczegóły implementacyjne; `always_include`: `["decision", "action_item", "risk"]`; `detail_level`: `medium`; `max_bullets`: `12`)
4. **Sprzedaż / Account Manager** (`focus_topics`: wymagania klienta, budżet, terminy wdrożenia, obiekcje, konkurencja, upsell, ustalenia kontraktowe; `deprioritize`: wewnętrzny refactoring i dług techniczny; `always_include`: `["decision", "action_item"]`; `detail_level`: `medium`; `max_bullets`: `12`)
5. **Zarząd / Executive** (`focus_topics`: cele strategiczne, budżet/ROI, kluczowe ryzyka biznesowe, główne kamienie milowe, decyzje wysokiego poziomu; `deprioritize`: szczegóły techniczne i operacyjne detale zadań; `always_include`: `["decision", "risk"]`; `detail_level`: `low`; `max_bullets`: `10`)

Każdy preset można edytować, duplikować, przywrócić do domyślnych oraz dodawać dowolne własne role.

---

## 5. Szczegółowa specyfikacja pipeline'u (8 etapów + Deep Scan)

### Etap 1: Preprocessing i kotwiczenie wypowiedzi
- Detekcja formatu (`.vtt`, `.srt`, `.docx`, `.txt` / surowy tekst) i parsowanie na uporządkowaną listę wypowiedzi `Utterance`:
  - nadanie unikalnych kodów `[U001]`, `[U002]`, ...,
  - normalizacja mówców (np. łączenie sąsiednich linii tego samego mówcy z małą przerwą),
  - zachowanie dokładnych offsetów znakowych `(start_char, end_char)` i timestampów `(start_sec, end_sec)` na potrzeby klikalnych cytowań w UI,
  - lekkie czyszczenie wypełniaczy (np. „yyy”, „eee”, „uhm”) bez usuwania słów niosących treść oraz detekcja języka (PL / EN / mieszany).

### Etap 2: Chunking
- Dzielenie po granicach wypowiedzi (`Utterance`) do docelowego rozmiaru **~1500–2200 tokenów** (bezpieczny margines pod `num_ctx=4096`–`6144` na 4 GB VRAM) z **overlapem 2–3 wypowiedzi** (~150–250 tokenów).
- W przyszłości / opcjonalnie detekcja zmiany tematu na podstawie spadku podobieństwa kosinusowego sąsiednich okien wypowiedzi.

### Etap 3: Ekstrakcja ustrukturyzowana (Map)
- Dla każdego chunka model otrzymuje:
  - ponumerowane wypowiedzi `[U042] [00:14:10] Anna: ...`,
  - aktywny słowniczek domenowy (globalny + ad-hoc spotkania),
  - twardy JSON Schema (Pydantic `ChunkExtractionResult`), `temperature = 0.0–0.1`.
- Każdy wyciągnięty fakt zawiera `fact_type`, `content`, opcjonalne `owner`/`deadline`, `topic_tags`, listę `utterance_codes` (np. `["U042", "U043"]`) oraz krótki `quote`.
- **Walidacja natychmiastowa:** odrzucenie nieistniejących w danym chunku `utterance_codes`; w razie błędu JSON — 1 automatyczny retry z naprawą schematu.

### Etap 4: Scalanie i deduplikacja (Reduce)
- Wsadowe obliczenie embeddingów `bge-m3` dla wszystkich faktów z etapu Map (oraz dla chunków, zapisywane w cache SQLite).
- Grupowanie semantycznych duplikatów (podobieństwo kosinusowe $\ge 0.84$, szczególnie dla faktów z nakładających się chunków tego samego typu).
- Klastry $\ge 2$ faktów są scalane (deterministycznie przy bardzo wysokim podobieństwie $\ge 0.93$, lub przez krótki prompt LLM dla $0.84$–$0.93$) z **sumą unikalnych `utterance_codes`** — dzięki czemu zachowujemy pełne źródła.

### Opcjonalny moduł: Role Deep Scan (ukryte/niszowe wątki roli)
- Uruchamiany opcjonalnie przez użytkownika dla wybranej roli (wynik cache'owany per `(meeting_id, role_hash)`).
- Oblicza podobieństwo kosinusowe zapytań z `focus_topics` roli do zapisanych embeddingów chunków i wybiera top-$K$ (np. $K=3$–$5$) najbardziej relewantnych chunków.
- Przeprowadza celowaną ekstrakcję: *„Sprawdź poniższy fragment pod kątem subtelnych/ukrytych informacji ważnych dla roli X (`focus_topics`), których nie ma jeszcze na liście bazowych faktów”*.
- Nowe fakty trafiają do puli z flagą `scope = "role_deep_scan"` i podlegają tym samym regułom cytowania oraz weryfikacji.

### Etap 5: Hybrydowy Scoring (`global_importance` i `role_relevance`)
Wszystkie wagi są konfigurowalne (co umożliwia **badania ablacyjne** w module `eval/`):

1. **`global_importance` $\in [0, 1]$:**
   - składnik heurystyczny (regułowy): `decision` ($+0.85$), `action_item` z właścicielem/terminem ($+0.85$, bez terminu $+0.70$), `risk` krytyczne ($+0.75$), wzmianka w wielu wypowiedziach (bonus za konsensus/częstość),
   - składnik LLM (wstępna ocena wagi z ekstrakcji / korekta w skali 0–1),
   - kombinacja ważona: $w_h \cdot S_{\text{heur}} + w_{\text{llm}} \cdot S_{\text{llm\_global}}$ (domyślnie $0.5 / 0.5$).
2. **`role_relevance` $\in [0, 1]$:**
   - składnik embeddingowy (`bge-m3`): $\max(\cos(\text{fact}, \text{focus\_topics})) - \lambda \cdot \max(\cos(\text{fact}, \text{deprioritize}))$ znormalizowany do $[0, 1]$,
   - składnik LLM (opcjonalny batch scoring faktów względem profilu roli — możliwość wyłączenia w trybie Fast / w badaniach ablacyjnych),
   - kombinacja ważona: $w_{\text{emb}} \cdot S_{\text{emb}} + w_{\text{llm}} \cdot S_{\text{llm\_role}}$ (domyślnie $0.5 / 0.5$, a w trybie bez LLM scoringu $1.0 / 0.0$).

### Etap 6: Selekcja z kwotami (Quota Selection)
Rozwiązanie kluczowego problemu „personalizuj bez gubienia ogólnych ustaleń”:
1. **Pula gwarantowana (Global Must-Have):** wszystkie fakty, których `fact_type` należy do `role.always_include` **oraz** `global_importance >= global_threshold` (domyślnie `0.72`).
2. **Pula spersonalizowana („Dla Ciebie”):** fakty o najwyższym `role_relevance >= role_threshold` (domyślnie `0.55`), wybierane wg rankingu aż do wypełnienia budżetu roli.
3. **Pula ogólna uzupełniająca („Pozostałe tematy”):** pozostałe wysokie `global_importance` do limitu `max_bullets` (przy czym krytyczne decyzje i zadania nigdy nie są ucinane poniżej bezpiecznego minimum).
4. Każdy wybrany fakt zachowuje pełną metrykę (`global_importance`, `role_relevance`, powód włączenia: `global_quota` / `role_quota` / `both`), widoczną w UI po najechaniu na punkt.

### Etap 7: Synteza finalnych Minutes
- Model dostaje wyłącznie wyselekcjonowane fakty (już oczyszczone i posortowane) oraz profil roli (`detail_level`, język wyjściowy), `temperature = 0.2`.
- Generuje ustrukturyzowany JSON (`MinutesDocument`) odwzorowany na stały układ 6 sekcji:
  1. **Podsumowanie wykonawcze** (2–3 zwięzłe zdania kontekstu spotkania),
  2. **Dla Ciebie (`[Nazwa Roli]`)** — najważniejsze punkty spersonalizowane pod rolę na samej górze,
  3. **Decyzje** — kluczowe ustalenia globalne,
  4. **Zadania (Action Items)** — struktura: `kto`, `co`, `termin`,
  5. **Ryzyka i pytania otwarte**,
  6. **Pozostałe istotne tematy**.
- Każdy wygenerowany punkt musi przepisać `utterance_codes` z faktów źródłowych (zakaz wymyślania nowych kodów).

### Etap 8: Dwustopniowa weryfikacja anty-halucynacyjna
1. **Poziom 1 — Deterministyczny (zawsze aktywny, ~0 ms):**
   - weryfikacja, czy wszystkie `utterance_codes` istnieją w transkrypcji,
   - sprawdzenie pokrycia kluczowych encji (nazwisk/mówców, dat, liczb/kwot) w cytowanych wypowiedziach,
   - wyznaczenie dokładnych zakresów `(start_char, end_char)` i timestampów dla klikalnych cytatów.
2. **Poziom 2 — Weryfikator LLM (opcjonalny przełącznik, domyślnie włączony dla trybu pełnego):**
   - dla każdego punktu krótki check wierności (faithfulness): czy treść punktu wynika bezpośrednio z cytowanych wypowiedzi (`supported` / `partial` / `unsupported`) + krótkie uzasadnienie.
3. **Zachowanie w UI:**
   - domyślnie: punkty `partial`/`unsupported` pozostają widoczne z wyraźną odznaką ostrzegawczą (badge pewności + powód),
   - włączony **„Tryb ścisły”**: punkty `unsupported` są automatycznie usuwane z finalnych minutes (z zapisem w logu metryk na potrzeby ewaluacji).

---

## 6. Interfejs użytkownika (React + FastAPI) i eksport

### Główne widoki i funkcje v1
1. **Nowe spotkanie (Upload / Wklej):**
   - drag & drop `.txt`, `.vtt`, `.srt`, `.docx` lub wklejenie tekstu,
   - wybór roli z 5 presetów lub własnej, języka wyjściowego, profilu modelu (`Fast 4GB` / `Quality 8B+`), przełączników **Role Deep Scan**, **Weryfikacja LLM** i **Tryb ścisły**,
   - opcjonalne szybkie dopisanie terminów do słowniczka dla tego spotkania.
2. **Pasek postępu na żywo (SSE):**
   - wizualizacja aktualnego etapu (`Parsing → Chunking → Map [3/7] → Reduce → Scoring → Synteza → Weryfikacja`) z czasem i liczbą przetworzonych chunków.
3. **Split-View: Minutes + Interaktywna Transkrypcja:**
   - lewa kolumna: sekcje minutes z odznakami weryfikacji (`Potwierdzone` / `Częściowe` / `Wymaga sprawdzenia`) oraz podglądem wag (`global_importance` vs `role_relevance`),
   - prawa kolumna: pełna transkrypcja z wyszukiwarką, podziałem na mówców i timestampami; kliknięcie dowolnego punktu po lewej płynnie przewija i podświetla cytowane wypowiedzi po prawej.
4. **Ręczna edycja przed eksportem:**
   - edycja treści każdego punktu, zmiana właściciela/terminu w zadaniach, dodanie własnego punktu w dowolnej sekcji, usunięcie punktu, przywrócenie wersji wygenerowanej przez model; zmiany zapisywane w SQLite jako `edited_minutes_json`.
5. **Szybkie przełączanie ról i Porównywarka 2 ról (Side-by-Side):**
   - zmiana roli na już przetworzonym spotkaniu korzysta z cache ekstrakcji (trwa sekundy zamiast minut),
   - widok porównawczy 2 ról obok siebie z wyróżnieniem punktów wspólnych (globalne) vs unikalnych dla każdej roli.
6. **Historia spotkań, Edytor Profili Ról i Słowniczek domenowy:**
   - przeglądanie poprzednich spotkań i wygenerowanych widoków ról,
   - pełny CRUD profili ról (JSON/formularz) oraz globalnego słowniczka skrótów/nazw własnych.
7. **Eksport:**
   - **Markdown (`.md`)** — czysty format z tabelą Action Items i opcjonalnymi timestampami/cytatami,
   - **Word (`.docx`)** — sformatowany dokument z nagłówkami, tabelą zadań i metadanymi spotkania,
   - **JSON (`.json`)** — pełna struktura z metrykami i `source_spans`,
   - szybkie kopiowanie do schowka.

---

## 7. Moduł ewaluacji (`eval/`) — Etap 5

Zbudowany jako deterministyczny, powtarzalny runner CLI generujący raporty gotowe do analizy i obrony projektu:

1. **Zbiór testowy (6–8 zaanotowanych transkrypcji w `eval/datasets/`):**
   - miks języków: polski, angielski oraz „Ponglish” (IT),
   - zróżnicowane formaty (`.vtt`, `.srt`, `.txt`) i długości (krótkie standupy, 30–60 min spotkania produktowo-techniczne i biznesowe ze zmianami tematów i szumem konwersacyjnym),
   - dla każdego spotkania plik `gold.json`: wzorcowe decyzje, wzorcowe zadania `(owner, task, deadline)`, wzorcowe ryzyka oraz oczekiwane priorytety dla 2–3 ról,
   - **adapter AMI Meeting Corpus** (`eval/adapters/ami.py`) pozwalający jednym poleceniem wczytać i ocenić publiczne transkrypcje z korpusu AMI.
2. **Porównywane warianty (ablacje) i baseline:**
   - `baseline_single_prompt` (Etap 1 — cała transkrypcja w jednym prompcie pod rolę),
   - `pipeline_llm_only` (Map-Reduce bez embeddingów `bge-m3`),
   - `pipeline_hybrid` (pełny Map-Reduce + `bge-m3` + heurystyki + weryfikacja),
   - `pipeline_hybrid_deep_scan` (jak wyżej + Role Deep Scan),
   - możliwość uruchomienia tej samej macierzy dla różnych modeli (`qwen3:4b` vs `qwen3:8b` vs `hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q4_K_M`).
3. **Metryki:**
   - **Decision Recall & Precision** i **Action-Item Recall** (dopasowanie semantyczne przez `bge-m3` + dopasowanie atrybutów `owner`/`deadline`),
   - **Role Personalization Lift / NDCG@K** (czy punkty wzorcowe dla roli docelowej lądują wyraźnie wyżej niż w streszczeniu dla innej roli, przy zachowaniu recall globalnych decyzji),
   - **Grounding Rate / Hallucination Rate** (odsetek punktów z poprawnym `source_span` i pozytywną weryfikacją wierności),
   - **Wydajność:** łączny czas wykonania, czas na etap, liczba wywołań LLM.
4. **Wyjście:** raport Markdown z tabelami porównawczymi + surowe pliki `.csv` i `.json`.

---

## 8. Struktura repozytorium

```text
Summary/
├── pyproject.toml                 # Zależności backend/CLI/eval zarządzane przez uv
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI entrypoint (127.0.0.1, CORS, static UI)
│   │   ├── config.py              # Profile modeli, progi, wagi scoringu, tryb offline
│   │   ├── db/                    # SQLite schema, repozytoria, seed 5 presetów ról
│   │   ├── models/                # Schematy Pydantic v2 (Utterance, Fact, Role, Minutes)
│   │   ├── parsers/               # Parsery .txt, .vtt, .srt, .docx + normalizacja
│   │   ├── llm/                   # Protokół LLMClient, klient Ollama (chat + embed), mock
│   │   ├── pipeline/
│   │   │   ├── baseline.py        # Etap 1: baseline single-prompt do porównań
│   │   │   ├── chunker.py         # Etap 2: chunking z overlapem po wypowiedziach
│   │   │   ├── extractor.py       # Etap 3: ekstrakcja Map + Role Deep Scan
│   │   │   ├── reducer.py         # Etap 4: embeddingi + deduplikacja i scalanie
│   │   │   ├── scorer.py          # Etap 5 & 6: hybrydowy scoring + selekcja z kwotami
│   │   │   ├── synthesizer.py     # Etap 7: generowanie finalnych minutes
│   │   │   ├── verifier.py        # Etap 8: weryfikacja deterministyczna + LLM
│   │   │   └── orchestrator.py    # Pełny przebieg z cache SQLite i emisją zdarzeń SSE
│   │   ├── exporters/             # Eksport Markdown, DOCX, JSON
│   │   └── api/                   # Endpointy REST + SSE
│   ├── cli.py                     # Interfejs wiersza poleceń
│   └── tests/                     # Testy jednostkowe i integracyjne (na mocku + opcjonalnie live Ollama)
├── frontend/                      # React + Vite + TypeScript + Tailwind (100% offline)
│   ├── src/
│   │   ├── api/                   # Klient REST + obsługa SSE
│   │   ├── components/            # Upload, Progress, SplitView, TranscriptPane, BulletEditor, RoleCompare
│   │   └── pages/                 # Workspace, History, Roles, Glossary, Settings
│   └── package.json
└── eval/
    ├── datasets/                  # 6-8 zaanotowanych spotkań (PL, EN, Ponglish) + gold.json
    ├── adapters/ami.py            # Adapter pod AMI Meeting Corpus
    ├── metrics.py                 # Recall/Precision, Role Lift/NDCG, Grounding, Latency
    └── run_eval.py                # CLI runner generujący raporty MD/CSV/JSON
```

---

## 9. Plan realizacji w trybie `/swarm` (po Twojej akceptacji)

Po zatwierdzeniu specyfikacji (i zainstalowaniu Ollamy z modelami `qwen3:4b` + `bge-m3`) podzielimy prace na fazy z równoległymi workerami i dedykowanym weryfikatorem:

1. **Faza 1 — Fundament i Baseline (równolegle):**
   - `backend-core`: konfiguracja `uv`, schematy Pydantic, baza SQLite + seed 5 presetów ról + słowniczek, klient Ollama + mock testowy.
   - `parsers`: parsery `.txt`, `.vtt`, `.srt`, `.docx` + normalizacja i kotwiczenie `U001..Un` + testy.
   - `baseline`: szybki Etap 1 (single-prompt baseline) + CLI.
   - `verifier`: weryfikacja testów jednostkowych i spójności kontraktów.
2. **Faza 2 — Rdzeń Pipeline'u (równolegle po kontraktach z Fazy 1):**
   - `pipeline-extract`: Chunker, Extractor (Map), Reducer (deduplikacja `bge-m3`), Role Deep Scan.
   - `pipeline-select`: Hybrydowy Scorer, Quota Selector, Synthesizer, 2-stopniowy Verifier, Orchestrator z cache i SSE.
   - `api-export`: endpointy FastAPI (REST + SSE) oraz eksportery Markdown / DOCX / JSON.
   - `verifier`: testy end-to-end pipeline'u (mock + opcjonalnie live Ollama), weryfikacja trybu 100% offline.
3. **Faza 3 — Frontend UI i Moduł Ewaluacji (równolegle):**
   - `frontend`: React + Vite + TypeScript SPA (upload, SSE progress, split-view z klikalnym podświetleniem, edycja ręczna punktów, porównywarka 2 ról, CRUD ról/słowniczka, historia, eksport).
   - `eval-suite`: 6–8 bogatych zaanotowanych transkrypcji (PL/EN/Ponglish) + adapter AMI + runner metryk i generator raportów MD/CSV.
   - `verifier`: build produkcyjny frontu, weryfikacja integracji z FastAPI, uruchomienie testów i dry-runu ewaluacji.

### Zainstalowane modele lokalne (Ollama)
Na maszynie działa już Ollama z docelowym zestawem modeli:
1. `qwen3:4b` (domyślny szybki model pod 4 GB VRAM),
2. `bge-m3` (wielojęzyczne embeddingi),
3. `qwen3:8b` (profil jakościowy / benchmark),
4. `hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q4_K_M` (oficjalny polski Bielik 7B do porównań PL/Ponglish).
