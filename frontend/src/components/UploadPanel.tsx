import { useMemo, useRef, useState, type DragEvent, type FormEvent } from 'react';
import {
  AlertTriangle,
  BookMarked,
  ChevronDown,
  ChevronUp,
  Cpu,
  FileText,
  FileUp,
  Globe,
  Layers,
  Plus,
  SearchCode,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
  UploadCloud,
  Users,
  Zap,
} from 'lucide-react';
import type {
  AdhocGlossaryEntry,
  GenerateMinutesRequest,
  ModelProfile,
  OutputLanguage,
  RoleProfile,
} from '../types/api';

const FALLBACK_MODEL_PROFILES: ModelProfile[] = [
  {
    id: 'fast_4gb',
    label: 'Fast 4GB (Qwen3 4B)',
    model_name: 'qwen3:4b',
    description: 'Zoptymalizowany pod 4 GB VRAM (GTX 1650). Szybka ekstrakcja JSON.',
    vram_hint: '~2.5 GB VRAM',
  },
  {
    id: 'polish_7b',
    label: 'Polish 7B (Bielik Minitron)',
    model_name: 'hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q4_K_M',
    description: 'Polski model SpeakLeash — świetny do spotkań PL i Ponglish.',
    vram_hint: '~4.5 GB VRAM',
  },
  {
    id: 'quality_8b',
    label: 'Quality 8B (Qwen3 8B)',
    model_name: 'qwen3:8b',
    description: 'Wyższa jakość syntezy i weryfikacji (do benchmarków / mocniejszego GPU).',
    vram_hint: '~5.2 GB VRAM',
  },
];

const SAMPLE_TRANSCRIPT = `[00:00:12] Anna (PM): Cześć wszystkim, zaczynamy sync przed wydaniem Q3 dla modułu płatności BLIK One-Click.
[00:00:35] Marek (Tech Lead): Mamy gotowe API v2 na środowisku staging, ale podczas testów obciążeniowych wykryliśmy wzrost opóźnień bazy PostgreSQL przy 800 req/s.
[00:01:08] Anna (PM): Czy to blokuje launch zaplanowany na 15 października? Zarząd i dział sprzedaży już zakomunikowali datę kluczowemu klientowi FinPay.
[00:01:32] Marek (Tech Lead): Jeśli włączymy connection pooling przez PgBouncer i dodamy indeks złożony na tabeli transactions, zejdziemy poniżej 40 ms. Potrzebuję na to 2 dni — do czwartku 10 października.
[00:02:05] Kasia (Sales): Dla FinPay kluczowe jest SLA 99.95% i wsparcie faktur zbiorczych w Q4. Jeśli dowieziemy BLIK 15 października, podpiszą aneks na 180 tys. PLN rocznie.
[00:02:38] Piotr (EM): Zatwierdzamy plan Marka. Decyzja: wdrażamy PgBouncer i indeks przed piątkiem, a pełny release robimy 15 października z feature flagą dla pierwszych 10% ruchu.
[00:03:10] Anna (PM): Super. Piotr, czy mamy pokrycie on-call na weekend po wdrożeniu?
[00:03:25] Piotr (EM): To wciąż otwarte pytanie — Tomek bierze urlop, muszę do poniedziałku ustalić zastępstwo w zespole SRE, inaczej mamy ryzyko braku wsparcia L2.
[00:03:54] Kasia (Sales): Wyślę do FinPay zaktualizowany harmonogram rolloutu do jutra do 12:00.`;

export interface UploadAndGenerateData {
  mode: 'file' | 'paste';
  file: File | null;
  text: string;
  title: string;
  adhocGlossary: AdhocGlossaryEntry[];
  generateConfig: GenerateMinutesRequest;
}

interface UploadPanelProps {
  roles: RoleProfile[];
  modelProfiles: ModelProfile[];
  installedModels: string[];
  ollamaReachable: boolean;
  submitting: boolean;
  onSubmit: (data: UploadAndGenerateData) => void;
}

export function UploadPanel({
  roles,
  modelProfiles,
  installedModels,
  ollamaReachable,
  submitting,
  onSubmit,
}: UploadPanelProps) {
  const [inputMode, setInputMode] = useState<'file' | 'paste'>('file');
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState('');
  const [title, setTitle] = useState('');
  const [dragActive, setDragActive] = useState(false);

  const [roleId, setRoleId] = useState<string>('');
  const [modelProfile, setModelProfile] = useState<string>('fast_4gb');
  const [outputLanguage, setOutputLanguage] = useState<OutputLanguage>('auto');

  const [enableDeepScan, setEnableDeepScan] = useState(false);
  const [enableLlmVerification, setEnableLlmVerification] = useState(true);
  const [strictVerification, setStrictVerification] = useState(false);
  const [isBaseline, setIsBaseline] = useState(false);

  const [showAdvanced, setShowAdvanced] = useState(false);
  const [enableLlmScoring, setEnableLlmScoring] = useState(true);
  const [enableEmbeddings, setEnableEmbeddings] = useState(true);
  const [forceReextract, setForceReextract] = useState(false);

  const [showGlossary, setShowGlossary] = useState(false);
  const [adhocGlossary, setAdhocGlossary] = useState<AdhocGlossaryEntry[]>([]);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const profiles = modelProfiles.length > 0 ? modelProfiles : FALLBACK_MODEL_PROFILES;
  const effectiveRoleId = roleId || roles[0]?.id || 'preset-pm';
  const selectedRole = useMemo(
    () => roles.find((r) => r.id === effectiveRoleId) ?? roles[0],
    [roles, effectiveRoleId],
  );

  const handleFileSelect = (picked: File | null) => {
    if (!picked) return;
    setFile(picked);
    if (!title.trim()) {
      const stripped = picked.name.replace(/\.(txt|vtt|srt|docx)$/i, '');
      setTitle(stripped);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) {
      handleFileSelect(dropped);
    }
  };

  const addGlossaryRow = () => {
    setShowGlossary(true);
    setAdhocGlossary((prev) => [...prev, { term: '', expansion: '', notes: '' }]);
  };

  const updateGlossaryRow = (
    idx: number,
    field: keyof AdhocGlossaryEntry,
    value: string,
  ) => {
    setAdhocGlossary((prev) =>
      prev.map((row, i) => (i === idx ? { ...row, [field]: value } : row)),
    );
  };

  const removeGlossaryRow = (idx: number) => {
    setAdhocGlossary((prev) => prev.filter((_, i) => i !== idx));
  };

  const loadSampleTranscript = () => {
    setInputMode('paste');
    setText(SAMPLE_TRANSCRIPT);
    setTitle('Sync Q3 — Płatności BLIK One-Click (FinPay)');
    setAdhocGlossary([
      { term: 'PgBouncer', expansion: 'Lekki connection pooler dla PostgreSQL' },
      { term: 'FinPay', expansion: 'Kluczowy klient enterprise (aneks Q4)' },
    ]);
    setShowGlossary(true);
  };

  const canSubmit =
    !submitting &&
    ((inputMode === 'file' && file !== null) ||
      (inputMode === 'paste' && text.trim().length >= 20));

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!canSubmit) return;
    onSubmit({
      mode: inputMode,
      file,
      text,
      title: title.trim() || file?.name.replace(/\.[^.]+$/, '') || 'Nowe spotkanie',
      adhocGlossary,
      generateConfig: {
        role_profile_id: effectiveRoleId,
        model_profile: modelProfile,
        output_language: outputLanguage,
        enable_deep_scan: isBaseline ? false : enableDeepScan,
        enable_llm_verification: isBaseline ? false : enableLlmVerification,
        strict_verification: isBaseline ? false : strictVerification,
        enable_llm_scoring: enableLlmScoring,
        enable_embeddings: enableEmbeddings,
        force_reextract: forceReextract,
        mode: isBaseline ? 'baseline' : 'pipeline',
      },
    });
  };

  return (
    <div className="max-w-5xl mx-auto py-8 px-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 mb-7">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 dark:bg-indigo-950/60 border border-indigo-200/70 dark:border-indigo-800/70 px-3 py-1 text-xs font-semibold text-indigo-700 dark:text-indigo-300 mb-2">
            <Sparkles className="h-3.5 w-3.5" />
            Pipeline Map-Reduce + Hybrydowy Scoring + Cytowania U-ID
          </span>
          <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Nowe streszczenie spotkania
          </h2>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Wgraj transkrypcję (Teams, Zoom, tekst) i wybierz profil roli. Całe przetwarzanie
            odbywa się lokalnie w Ollamie.
          </p>
        </div>
        <button
          type="button"
          onClick={loadSampleTranscript}
          className="inline-flex items-center gap-1.5 self-start sm:self-auto rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-3.5 py-2 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:border-indigo-400 hover:text-indigo-600 dark:hover:text-indigo-400 transition cursor-pointer"
        >
          <FileText className="h-3.5 w-3.5" />
          Wczytaj przykład PL/IT
        </button>
      </div>

      {!ollamaReachable && (
        <div className="mb-6 flex items-start gap-3 rounded-xl border border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/40 px-4 py-3 text-sm text-amber-900 dark:text-amber-200">
          <AlertTriangle className="h-5 w-5 shrink-0 text-amber-600 dark:text-amber-400 mt-0.5" />
          <div>
            <p className="font-semibold">Lokalna Ollama nie odpowiada na porcie 11434</p>
            <p className="text-xs opacity-90 mt-0.5">
              Uruchom usługę Ollama (np. <code className="font-mono">ollama serve</code>), aby
              generować streszczenia. Nadal możesz przeglądać historię, role i słowniczek.
            </p>
          </div>
        </div>
      )}

      <form onSubmit={handleSubmit} className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Transcript Source & Ad-hoc Glossary */}
        <div className="lg:col-span-7 space-y-5">
          {/* Title */}
          <div className="rounded-2xl border border-slate-200/90 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 shadow-xs">
            <label
              htmlFor="meeting-title"
              className="block text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2"
            >
              Tytuł spotkania
            </label>
            <input
              id="meeting-title"
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="np. Weekly Product Sync — Wdrożenie Q3"
              className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-950/50 px-3.5 py-2.5 text-sm text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:border-indigo-500 focus:bg-white dark:focus:bg-slate-950 focus:outline-none focus:ring-2 focus:ring-indigo-500/25 transition"
            />

            {/* Source Tabs */}
            <div className="mt-5">
              <div className="flex items-center gap-1 rounded-xl bg-slate-100 dark:bg-slate-800/80 p-1 w-fit">
                <button
                  type="button"
                  onClick={() => setInputMode('file')}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition cursor-pointer ${
                    inputMode === 'file'
                      ? 'bg-white dark:bg-slate-900 text-indigo-600 dark:text-indigo-400 shadow-xs'
                      : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                  }`}
                >
                  <FileUp className="h-3.5 w-3.5" />
                  Wgraj plik (.txt, .vtt, .srt, .docx)
                </button>
                <button
                  type="button"
                  onClick={() => setInputMode('paste')}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition cursor-pointer ${
                    inputMode === 'paste'
                      ? 'bg-white dark:bg-slate-900 text-indigo-600 dark:text-indigo-400 shadow-xs'
                      : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                  }`}
                >
                  <FileText className="h-3.5 w-3.5" />
                  Wklej tekst
                </button>
              </div>

              {inputMode === 'file' ? (
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragActive(true);
                  }}
                  onDragLeave={() => setDragActive(false)}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                  className={`mt-3 flex flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-10 text-center transition cursor-pointer ${
                    dragActive
                      ? 'border-indigo-500 bg-indigo-50/70 dark:bg-indigo-950/30'
                      : file
                        ? 'border-emerald-400 dark:border-emerald-700 bg-emerald-50/40 dark:bg-emerald-950/20'
                        : 'border-slate-300 dark:border-slate-700 bg-slate-50/60 dark:bg-slate-950/40 hover:border-indigo-400 dark:hover:border-indigo-600'
                  }`}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".txt,.vtt,.srt,.docx"
                    onChange={(e) => handleFileSelect(e.target.files?.[0] ?? null)}
                    className="hidden"
                  />
                  <div
                    className={`h-12 w-12 rounded-2xl flex items-center justify-center mb-3 ${
                      file
                        ? 'bg-emerald-100 dark:bg-emerald-900/50 text-emerald-600 dark:text-emerald-400'
                        : 'bg-indigo-100 dark:bg-indigo-950/70 text-indigo-600 dark:text-indigo-400'
                    }`}
                  >
                    <UploadCloud className="h-6 w-6" />
                  </div>
                  {file ? (
                    <div>
                      <p className="text-sm font-semibold text-slate-900 dark:text-white">
                        {file.name}
                      </p>
                      <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                        {(file.size / 1024).toFixed(1)} KB · Kliknij lub upuść inny plik, aby
                        zmienić
                      </p>
                    </div>
                  ) : (
                    <div>
                      <p className="text-sm font-semibold text-slate-800 dark:text-slate-200">
                        Przeciągnij plik transkrypcji lub kliknij, aby wybrać
                      </p>
                      <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                        Obsługiwane formaty: MS Teams / Zoom <span className="font-mono">.vtt</span>,{' '}
                        <span className="font-mono">.srt</span>,{' '}
                        <span className="font-mono">.docx</span> oraz{' '}
                        <span className="font-mono">.txt</span>
                      </p>
                    </div>
                  )}
                </div>
              ) : (
                <div className="mt-3">
                  <textarea
                    rows={10}
                    value={text}
                    onChange={(e) => setText(e.target.value)}
                    placeholder={`[00:00:15] Anna: Zaczynamy przegląd sprintu...\n[00:00:42] Marek: Wdrożyliśmy nową wersję API...`}
                    className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-950/50 p-3.5 font-mono text-xs leading-relaxed text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:border-indigo-500 focus:bg-white dark:focus:bg-slate-950 focus:outline-none focus:ring-2 focus:ring-indigo-500/25 transition resize-y"
                  />
                  <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
                    <span>Rozpoznawane są znaczniki czasu i mówcy (np. „Imię: wypowiedź”).</span>
                    <span>{text.trim().length} znaków</span>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Ad-hoc Glossary for this meeting */}
          <div className="rounded-2xl border border-slate-200/90 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 shadow-xs">
            <div className="flex items-center justify-between">
              <button
                type="button"
                onClick={() => setShowGlossary((v) => !v)}
                className="flex items-center gap-2 text-left cursor-pointer"
              >
                <BookMarked className="h-4 w-4 text-indigo-500" />
                <div>
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                    Słowniczek ad-hoc spotkania{' '}
                    {adhocGlossary.length > 0 && (
                      <span className="ml-1 rounded-full bg-indigo-100 dark:bg-indigo-950 px-2 py-0.5 text-[11px] text-indigo-700 dark:text-indigo-300">
                        {adhocGlossary.length}
                      </span>
                    )}
                  </h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Opcjonalne skróty, nazwy projektów lub klientów obowiązujące w tym spotkaniu
                  </p>
                </div>
              </button>
              <button
                type="button"
                onClick={addGlossaryRow}
                className="inline-flex items-center gap-1 rounded-lg bg-slate-100 dark:bg-slate-800 px-2.5 py-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-indigo-50 hover:text-indigo-600 dark:hover:bg-indigo-950/60 dark:hover:text-indigo-300 transition cursor-pointer"
              >
                <Plus className="h-3.5 w-3.5" />
                Dodaj termin
              </button>
            </div>

            {showGlossary && (
              <div className="mt-4 space-y-2.5">
                {adhocGlossary.length === 0 ? (
                  <p className="text-xs text-slate-400 italic">
                    Brak dodatkowych terminów — zostanie użyty globalny słowniczek z bazy.
                  </p>
                ) : (
                  adhocGlossary.map((row, idx) => (
                    <div key={idx} className="grid grid-cols-12 gap-2 items-center">
                      <input
                        type="text"
                        value={row.term}
                        onChange={(e) => updateGlossaryRow(idx, 'term', e.target.value)}
                        placeholder="Skrót / nazwa"
                        className="col-span-4 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5 text-xs text-slate-900 dark:text-slate-100 focus:border-indigo-500 focus:outline-none"
                      />
                      <input
                        type="text"
                        value={row.expansion}
                        onChange={(e) => updateGlossaryRow(idx, 'expansion', e.target.value)}
                        placeholder="Rozwinięcie / kontekst"
                        className="col-span-7 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5 text-xs text-slate-900 dark:text-slate-100 focus:border-indigo-500 focus:outline-none"
                      />
                      <button
                        type="button"
                        onClick={() => removeGlossaryRow(idx)}
                        className="col-span-1 flex items-center justify-center rounded-lg p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/50 cursor-pointer"
                        aria-label="Usuń termin"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))
                )}
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Role, Model, Language, Toggles */}
        <div className="lg:col-span-5 space-y-5">
          <div className="rounded-2xl border border-slate-200/90 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 shadow-xs space-y-5">
            {/* Role Profile Selector */}
            <div>
              <label
                htmlFor="role-select"
                className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2"
              >
                <Users className="h-3.5 w-3.5 text-indigo-500" />
                Profil roli odbiorcy
              </label>
              <select
                id="role-select"
                value={effectiveRoleId}
                onChange={(e) => setRoleId(e.target.value)}
                className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-950 px-3 py-2.5 text-sm font-medium text-slate-900 dark:text-slate-100 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/25"
              >
                {roles.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.name} {r.is_preset ? '(Preset)' : '(Własna)'}
                  </option>
                ))}
              </select>
              {selectedRole && (
                <div className="mt-2.5 flex flex-wrap gap-1">
                  {selectedRole.focus_topics.slice(0, 5).map((topic) => (
                    <span
                      key={topic}
                      className="rounded-md bg-indigo-50 dark:bg-indigo-950/50 px-2 py-0.5 text-[11px] font-medium text-indigo-700 dark:text-indigo-300"
                    >
                      {topic}
                    </span>
                  ))}
                  {selectedRole.focus_topics.length > 5 && (
                    <span className="text-[11px] text-slate-400 self-center">
                      +{selectedRole.focus_topics.length - 5}
                    </span>
                  )}
                </div>
              )}
            </div>

            {/* Model Profile Selector */}
            <div>
              <label className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">
                <Cpu className="h-3.5 w-3.5 text-indigo-500" />
                Profil modelu lokalnego
              </label>
              <div className="space-y-2">
                {profiles.map((p) => {
                  const selected = modelProfile === p.id;
                  const isInstalled =
                    installedModels.length === 0 ||
                    installedModels.some(
                      (m) => m === p.model_name || m.startsWith(`${p.model_name}:`),
                    );
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => setModelProfile(p.id)}
                      className={`w-full text-left rounded-xl border p-3 transition cursor-pointer ${
                        selected
                          ? 'border-indigo-500 bg-indigo-50/70 dark:bg-indigo-950/40 ring-1 ring-indigo-500/40'
                          : 'border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-bold text-slate-900 dark:text-white">
                          {p.label}
                        </span>
                        <span className="rounded-md bg-slate-100 dark:bg-slate-800 px-1.5 py-0.5 text-[10px] font-semibold text-slate-600 dark:text-slate-300">
                          {p.vram_hint}
                        </span>
                      </div>
                      <p className="mt-0.5 font-mono text-[11px] text-slate-500 dark:text-slate-400 truncate">
                        {p.model_name}
                      </p>
                      {!isInstalled && (
                        <p className="mt-1 text-[10px] font-medium text-amber-600 dark:text-amber-400">
                          Nie wykryto na liście zainstalowanych modeli Ollamy
                        </p>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Output Language */}
            <div>
              <label className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">
                <Globe className="h-3.5 w-3.5 text-indigo-500" />
                Język wynikowych minutes
              </label>
              <div className="grid grid-cols-3 gap-1.5">
                {(
                  [
                    { id: 'auto', label: 'Auto' },
                    { id: 'pl', label: 'Polski (PL)' },
                    { id: 'en', label: 'English (EN)' },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setOutputLanguage(opt.id)}
                    className={`rounded-xl border px-3 py-2 text-xs font-semibold transition cursor-pointer ${
                      outputLanguage === opt.id
                        ? 'border-indigo-500 bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300'
                        : 'border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400 hover:bg-slate-50 dark:hover:bg-slate-800'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Pipeline Toggles */}
            <div className="space-y-2.5 pt-2 border-t border-slate-100 dark:border-slate-800">
              <ToggleRow
                icon={SearchCode}
                title="Role Deep Scan"
                description="Celowany skan top-K chunków pod kątem niszowych wątków dla roli"
                checked={enableDeepScan}
                disabled={isBaseline}
                onChange={setEnableDeepScan}
              />
              <ToggleRow
                icon={ShieldCheck}
                title="Weryfikacja LLM (Faithfulness)"
                description="Sprawdza wierność każdego punktu względem cytowanych wypowiedzi"
                checked={enableLlmVerification}
                disabled={isBaseline}
                onChange={(v) => {
                  setEnableLlmVerification(v);
                  if (!v) setStrictVerification(false);
                }}
              />
              <ToggleRow
                icon={ShieldAlert}
                title="Tryb ścisły (usuń niepotwierdzone)"
                description="Automatycznie usuwa punkty oznaczone jako unsupported"
                checked={strictVerification}
                disabled={isBaseline || !enableLlmVerification}
                onChange={setStrictVerification}
              />
              <ToggleRow
                icon={Zap}
                title="Tryb Baseline (1 prompt)"
                description="Pojedynczy prompt bez Map-Reduce — do porównań jakościowych"
                checked={isBaseline}
                onChange={setIsBaseline}
              />
            </div>

            {/* Advanced Collapsible */}
            <div className="pt-1">
              <button
                type="button"
                onClick={() => setShowAdvanced((v) => !v)}
                className="flex items-center gap-1.5 text-xs font-semibold text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200 cursor-pointer"
              >
                <Layers className="h-3.5 w-3.5" />
                Parametry zaawansowane (ablacje / cache)
                {showAdvanced ? (
                  <ChevronUp className="h-3.5 w-3.5" />
                ) : (
                  <ChevronDown className="h-3.5 w-3.5" />
                )}
              </button>
              {showAdvanced && (
                <div className="mt-3 space-y-2 rounded-xl bg-slate-50 dark:bg-slate-950/60 border border-slate-200/80 dark:border-slate-800 p-3 text-xs">
                  <label className="flex items-center justify-between gap-2 cursor-pointer">
                    <span className="text-slate-700 dark:text-slate-300">
                      Embeddingi semantyczne (bge-m3)
                    </span>
                    <input
                      type="checkbox"
                      checked={enableEmbeddings}
                      disabled={isBaseline}
                      onChange={(e) => setEnableEmbeddings(e.target.checked)}
                      className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                    />
                  </label>
                  <label className="flex items-center justify-between gap-2 cursor-pointer">
                    <span className="text-slate-700 dark:text-slate-300">
                      Scoring LLM względem roli
                    </span>
                    <input
                      type="checkbox"
                      checked={enableLlmScoring}
                      disabled={isBaseline}
                      onChange={(e) => setEnableLlmScoring(e.target.checked)}
                      className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                    />
                  </label>
                  <label className="flex items-center justify-between gap-2 cursor-pointer">
                    <span className="text-slate-700 dark:text-slate-300">
                      Wymuś ponowną ekstrakcję (pomiń cache)
                    </span>
                    <input
                      type="checkbox"
                      checked={forceReextract}
                      disabled={isBaseline}
                      onChange={(e) => setForceReextract(e.target.checked)}
                      className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                    />
                  </label>
                </div>
              )}
            </div>

            {/* Submit Button */}
            <button
              type="submit"
              disabled={!canSubmit}
              className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 hover:bg-indigo-700 active:bg-indigo-800 disabled:bg-slate-300 dark:disabled:bg-slate-800 disabled:text-slate-500 px-4 py-3 text-sm font-bold text-white shadow-md shadow-indigo-600/20 transition cursor-pointer disabled:cursor-not-allowed"
            >
              <Sparkles className="h-4 w-4" />
              {submitting ? 'Przesyłanie i uruchamianie...' : 'Generuj spersonalizowane minutes'}
            </button>
          </div>
        </div>
      </form>
    </div>
  );
}

interface ToggleRowProps {
  icon: typeof ShieldCheck;
  title: string;
  description: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (value: boolean) => void;
}

function ToggleRow({
  icon: Icon,
  title,
  description,
  checked,
  disabled,
  onChange,
}: ToggleRowProps) {
  return (
    <label
      className={`flex items-start justify-between gap-3 rounded-xl p-2 transition ${
        disabled ? 'opacity-45 cursor-not-allowed' : 'hover:bg-slate-50 dark:hover:bg-slate-800/50 cursor-pointer'
      }`}
    >
      <div className="flex items-start gap-2.5 min-w-0">
        <Icon className="h-4 w-4 text-indigo-500 shrink-0 mt-0.5" />
        <div>
          <p className="text-xs font-semibold text-slate-800 dark:text-slate-200">{title}</p>
          <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-snug">
            {description}
          </p>
        </div>
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        disabled={disabled}
        onClick={() => !disabled && onChange(!checked)}
        className={`relative inline-flex h-5 w-9 shrink-0 rounded-full border-2 border-transparent transition-colors focus:outline-none focus:ring-2 focus:ring-indigo-500/40 ${
          checked ? 'bg-indigo-600' : 'bg-slate-300 dark:bg-slate-700'
        }`}
      >
        <span
          className={`pointer-events-none inline-block h-4 w-4 transform rounded-full bg-white shadow-xs transition ${
            checked ? 'translate-x-4' : 'translate-x-0'
          }`}
        />
      </button>
    </label>
  );
}
