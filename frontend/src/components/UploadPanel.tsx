import { useMemo, useRef, useState, type DragEvent, type FormEvent } from 'react';
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  FileText,
  FileUp,
  Plus,
  SlidersHorizontal,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type {
  AdhocGlossaryEntry,
  GenerateMinutesRequest,
  ModelProfile,
  OutputLanguage,
  RoleProfile,
} from '../types/api';
import { getShortModelLabel } from '../utils/format';

const FALLBACK_MODEL_PROFILES: ModelProfile[] = [
  {
    id: 'fast_4gb',
    label: 'Qwen3 4B · Szybki',
    model_name: 'qwen3:4b',
    description: 'Szybkie przetwarzanie lokalne.',
    vram_hint: '',
  },
  {
    id: 'polish_7b',
    label: 'Bielik 7B · Polski',
    model_name: 'bielik-7b',
    description: 'Model zoptymalizowany pod język polski.',
    vram_hint: '',
  },
  {
    id: 'quality_8b',
    label: 'Qwen3 8B · Dokładny',
    model_name: 'qwen3:8b',
    description: 'Wyższa dokładność syntezy i weryfikacji.',
    vram_hint: '',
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
  ollamaReachable: boolean;
  submitting: boolean;
  sidebarCollapsed: boolean;
  onOpenSettings: () => void;
  onSubmit: (data: UploadAndGenerateData) => void;
}

export function UploadPanel({
  roles,
  modelProfiles,
  ollamaReachable,
  submitting,
  sidebarCollapsed,
  onOpenSettings,
  onSubmit,
}: UploadPanelProps) {
  const [inputMode, setInputMode] = useState<'file' | 'paste'>('file');
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState('');
  const [title, setTitle] = useState('');
  const [dragActive, setDragActive] = useState(false);

  const [roleId, setRoleId] = useState<string>('');
  const [modelProfile, setModelProfile] = useState<string>('fast_4gb');

  // Options popup state
  const [optionsOpen, setOptionsOpen] = useState(false);
  const [outputLanguage, setOutputLanguage] = useState<OutputLanguage>('auto');
  const [enableDeepScan, setEnableDeepScan] = useState(false);
  const [enableLlmVerification, setEnableLlmVerification] = useState(true);
  const [strictVerification, setStrictVerification] = useState(false);

  // Ad-hoc glossary inside options popup
  const [showGlossary, setShowGlossary] = useState(false);
  const [adhocGlossary, setAdhocGlossary] = useState<AdhocGlossaryEntry[]>([]);

  // Collapsed Advanced section inside options popup
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [isBaseline, setIsBaseline] = useState(false);
  const [enableEmbeddings, setEnableEmbeddings] = useState(true);
  const [enableLlmScoring, setEnableLlmScoring] = useState(true);
  const [forceReextract, setForceReextract] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const profiles = modelProfiles.length > 0 ? modelProfiles : FALLBACK_MODEL_PROFILES;
  const effectiveRoleId = roleId || roles[0]?.id || 'preset-pm';

  const nonDefaultCount = useMemo(() => {
    let count = 0;
    if (outputLanguage !== 'auto') count++;
    if (enableDeepScan) count++;
    if (!enableLlmVerification) count++;
    if (strictVerification) count++;
    if (isBaseline) count++;
    if (!enableEmbeddings) count++;
    if (!enableLlmScoring) count++;
    if (forceReextract) count++;
    const validTerms = adhocGlossary.filter((g) => g.term.trim() && g.expansion.trim()).length;
    if (validTerms > 0) count++;
    return count;
  }, [
    outputLanguage,
    enableDeepScan,
    enableLlmVerification,
    strictVerification,
    isBaseline,
    enableEmbeddings,
    enableLlmScoring,
    forceReextract,
    adhocGlossary,
  ]);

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
    <div className={`max-w-5xl mx-auto py-10 px-8 ${sidebarCollapsed ? 'pl-16' : ''}`}>
      {/* Minimalist Editorial Header */}
      <div className="flex items-baseline justify-between gap-4 mb-6">
        <h2 className="text-2xl font-semibold tracking-tight text-[var(--ink)]">
          Nowe spotkanie
        </h2>
        <button
          type="button"
          onClick={loadSampleTranscript}
          className="text-xs font-medium text-[var(--ink-secondary)] hover:text-[var(--ink)] underline underline-offset-4 decoration-[var(--border-strong)] hover:decoration-[var(--ink)] transition cursor-pointer"
        >
          Wczytaj przykład
        </button>
      </div>

      {/* Discreet Offline Notice (only when Ollama unreachable) */}
      {!ollamaReachable && (
        <div className="mb-5 editorial-card border-l-2 border-l-amber-600 px-4 py-3 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5 text-xs text-[var(--ink)] min-w-0">
            <AlertTriangle className="h-4 w-4 text-amber-600 dark:text-amber-400 shrink-0" />
            <span className="truncate">
              Lokalna usługa Ollama nie odpowiada na porcie <span className="font-mono">11434</span>.
            </span>
          </div>
          <button
            type="button"
            onClick={onOpenSettings}
            className="btn-editorial-secondary px-2.5 py-1 text-xs font-medium shrink-0 cursor-pointer"
          >
            Ustawienia
          </button>
        </div>
      )}

      {/* Single Opaque Matte Composer Panel */}
      <form onSubmit={handleSubmit} className="editorial-card">
        <div className="p-7 sm:p-8 space-y-6">
          {/* Meeting Title */}
          <div>
            <label
              htmlFor="meeting-title"
              className="block font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)] mb-1.5"
            >
              Tytuł spotkania
            </label>
            <input
              id="meeting-title"
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="np. Weekly Product Sync — Wydanie Q3"
              className="editorial-input w-full px-3 py-2 text-sm"
            />
          </div>

          {/* Minimal Hairline Tabs */}
          <div>
            <div className="flex items-center gap-5 border-b border-[var(--border-subtle)] mb-4">
              <button
                type="button"
                onClick={() => setInputMode('file')}
                className={`inline-flex items-center gap-1.5 pb-2.5 text-xs font-medium border-b-2 -mb-px transition cursor-pointer ${
                  inputMode === 'file'
                    ? 'border-[var(--accent)] text-[var(--ink)] font-semibold'
                    : 'border-transparent text-[var(--ink-muted)] hover:text-[var(--ink)]'
                }`}
              >
                <FileUp className="h-3.5 w-3.5" />
                Wgraj plik
              </button>
              <button
                type="button"
                onClick={() => setInputMode('paste')}
                className={`inline-flex items-center gap-1.5 pb-2.5 text-xs font-medium border-b-2 -mb-px transition cursor-pointer ${
                  inputMode === 'paste'
                    ? 'border-[var(--accent)] text-[var(--ink)] font-semibold'
                    : 'border-transparent text-[var(--ink-muted)] hover:text-[var(--ink)]'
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
                className="flex flex-col items-center justify-center rounded-[2px] border border-dashed px-6 py-14 min-h-[260px] text-center transition cursor-pointer"
                style={{
                  borderColor: dragActive
                    ? 'var(--accent)'
                    : file
                      ? 'var(--ink)'
                      : 'var(--border-strong)',
                  backgroundColor: dragActive
                    ? 'rgba(var(--accent-rgb), 0.05)'
                    : 'var(--surface-subtle)',
                }}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".txt,.vtt,.srt,.docx"
                  onChange={(e) => handleFileSelect(e.target.files?.[0] ?? null)}
                  className="hidden"
                />
                <Upload className="h-5 w-5 text-[var(--ink-secondary)] mb-3" />
                {file ? (
                  <div className="space-y-1">
                    <p className="text-sm font-semibold text-[var(--ink)]">{file.name}</p>
                    <p className="text-xs text-[var(--ink-muted)]">
                      {(file.size / 1024).toFixed(1)} KB · Kliknij lub upuść inny plik, aby zmienić
                    </p>
                  </div>
                ) : (
                  <div className="space-y-1">
                    <p className="text-sm font-medium text-[var(--ink)]">
                      Upuść plik transkrypcji lub kliknij, aby wybrać
                    </p>
                    <p className="font-mono text-[11px] text-[var(--ink-muted)]">
                      .txt · .vtt · .srt · .docx
                    </p>
                  </div>
                )}
              </div>
            ) : (
              <div>
                <textarea
                  rows={13}
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  placeholder={`[00:00:15] Anna: Zaczynamy przegląd sprintu...\n[00:00:42] Marek: Wdrożyliśmy nową wersję API...`}
                  className="editorial-input w-full p-3.5 font-mono text-xs leading-relaxed resize-y"
                />
                <div className="mt-1.5 flex items-center justify-between text-[11px] text-[var(--ink-muted)]">
                  <span>Obsługiwane znaczniki czasu i mówcy</span>
                  <span className="font-mono">{text.trim().length} znaków</span>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Unified Bottom Control Bar */}
        <div className="px-7 sm:px-8 py-4 border-t border-[var(--border-strong)] bg-[var(--surface-subtle)] flex items-center justify-between gap-2.5 flex-wrap">
          <div className="flex items-center gap-2 flex-wrap flex-1 min-w-0">
            {/* Role Select — ONLY role names */}
            <select
              id="role-select"
              aria-label="Rola"
              value={effectiveRoleId}
              onChange={(e) => setRoleId(e.target.value)}
              className="editorial-input px-2.5 py-1.5 text-xs font-medium max-w-[200px] truncate cursor-pointer"
            >
              {roles.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name}
                </option>
              ))}
            </select>

            {/* Model Select — ONLY clean short human labels */}
            <select
              id="model-select"
              aria-label="Model"
              value={modelProfile}
              onChange={(e) => setModelProfile(e.target.value)}
              className="editorial-input px-2.5 py-1.5 text-xs font-medium max-w-[200px] truncate cursor-pointer"
            >
              {profiles.map((p) => (
                <option key={p.id} value={p.id}>
                  {getShortModelLabel(p)}
                </option>
              ))}
            </select>

            {/* Options Popup Trigger */}
            <button
              type="button"
              onClick={() => setOptionsOpen(true)}
              className="btn-editorial-secondary inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium cursor-pointer"
            >
              <SlidersHorizontal className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
              <span>Opcje</span>
              {nonDefaultCount > 0 && (
                <span
                  className="inline-flex items-center justify-center min-w-[16px] h-4 px-1 rounded-[2px] font-mono text-[10px] font-semibold"
                  style={{
                    backgroundColor: 'rgba(var(--accent-rgb), 0.14)',
                    color: 'var(--accent)',
                  }}
                >
                  {nonDefaultCount}
                </span>
              )}
            </button>
          </div>

          {/* Neutral Editorial Ink Primary CTA */}
          <button
            type="submit"
            disabled={!canSubmit}
            className="btn-editorial-primary inline-flex items-center justify-center px-5 py-1.5 text-xs font-semibold tracking-wide cursor-pointer shrink-0"
          >
            {submitting ? 'Przesyłanie...' : 'Generuj'}
          </button>
        </div>
      </form>

      {/* Crisp Sharp-Edged Options Popup Modal */}
      {optionsOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
          role="dialog"
          aria-modal="true"
          aria-label="Opcje generowania"
          onClick={() => setOptionsOpen(false)}
        >
          <div
            className="editorial-card w-full max-w-lg max-h-[85vh] flex flex-col overflow-hidden shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            {/* Modal Header */}
            <div className="px-5 py-3.5 border-b border-[var(--border-strong)] flex items-center justify-between">
              <h3 className="text-sm font-semibold text-[var(--ink)]">Opcje generowania</h3>
              <button
                type="button"
                onClick={() => setOptionsOpen(false)}
                aria-label="Zamknij opcje"
                className="p-1 text-[var(--ink-muted)] hover:text-[var(--ink)] cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Modal Body */}
            <div className="p-5 overflow-y-auto space-y-6">
              {/* 1. Output Language */}
              <div>
                <p className="font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)] mb-2">
                  Język wynikowy
                </p>
                <div className="grid grid-cols-3 gap-1.5">
                  {(
                    [
                      { id: 'auto', label: 'Auto' },
                      { id: 'pl', label: 'Polski' },
                      { id: 'en', label: 'English' },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setOutputLanguage(opt.id)}
                      className={`rounded-[2px] border px-3 py-1.5 text-xs font-medium transition cursor-pointer ${
                        outputLanguage === opt.id
                          ? 'bg-[var(--cta-bg)] text-[var(--cta-fg)] border-[var(--cta-bg)]'
                          : 'bg-[var(--surface)] text-[var(--ink-secondary)] border-[var(--border-strong)] hover:bg-[var(--surface-hover)]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* 2. Analysis Mode */}
              <div className="space-y-2.5 pt-4 border-t border-[var(--border-subtle)]">
                <p className="font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)]">
                  Tryb analizy
                </p>
                <OptionCheckbox
                  title="Głębokie wyszukiwanie pod rolę"
                  description="Dodatkowe przeszukanie fragmentów pod kątem wątków kluczowych dla wybranej roli."
                  checked={enableDeepScan}
                  disabled={isBaseline}
                  onChange={setEnableDeepScan}
                />
                <OptionCheckbox
                  title="Weryfikacja faktów"
                  description="Sprawdza zgodność każdego punktu z cytowanymi wypowiedziami."
                  checked={enableLlmVerification}
                  disabled={isBaseline}
                  onChange={(v) => {
                    setEnableLlmVerification(v);
                    if (!v) setStrictVerification(false);
                  }}
                />
                <OptionCheckbox
                  title="Odrzucaj niepotwierdzone punkty"
                  description="Automatycznie usuwa punkty bez pokrycia w transkrypcji."
                  checked={strictVerification}
                  disabled={isBaseline || !enableLlmVerification}
                  onChange={setStrictVerification}
                />
              </div>

              {/* 3. Ad-hoc Meeting Glossary (collapsible) */}
              <div className="pt-4 border-t border-[var(--border-subtle)]">
                <div className="flex items-center justify-between">
                  <button
                    type="button"
                    onClick={() => setShowGlossary((v) => !v)}
                    className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--ink)] cursor-pointer"
                  >
                    <span>Słowniczek spotkania</span>
                    {adhocGlossary.length > 0 && (
                      <span className="font-mono text-[10px] text-[var(--ink-muted)]">
                        ({adhocGlossary.length})
                      </span>
                    )}
                    {showGlossary ? (
                      <ChevronUp className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
                    ) : (
                      <ChevronDown className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={addGlossaryRow}
                    className="btn-editorial-secondary inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium cursor-pointer"
                  >
                    <Plus className="h-3 w-3" />
                    Dodaj termin
                  </button>
                </div>

                {showGlossary && (
                  <div className="mt-3 space-y-2">
                    {adhocGlossary.length === 0 ? (
                      <p className="text-xs text-[var(--ink-muted)]">
                        Brak terminów spotkania — używany będzie słowniczek globalny.
                      </p>
                    ) : (
                      adhocGlossary.map((row, idx) => (
                        <div key={idx} className="grid grid-cols-12 gap-1.5 items-center">
                          <input
                            type="text"
                            value={row.term}
                            onChange={(e) => updateGlossaryRow(idx, 'term', e.target.value)}
                            placeholder="Termin"
                            className="editorial-input col-span-4 px-2 py-1 text-xs"
                          />
                          <input
                            type="text"
                            value={row.expansion}
                            onChange={(e) => updateGlossaryRow(idx, 'expansion', e.target.value)}
                            placeholder="Znaczenie / kontekst"
                            className="editorial-input col-span-7 px-2 py-1 text-xs"
                          />
                          <button
                            type="button"
                            onClick={() => removeGlossaryRow(idx)}
                            aria-label="Usuń termin"
                            className="col-span-1 flex items-center justify-center p-1 text-[var(--ink-muted)] hover:text-rose-600 cursor-pointer"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      ))
                    )}
                  </div>
                )}
              </div>

              {/* 4. Collapsed Advanced Section */}
              <div className="pt-4 border-t border-[var(--border-subtle)]">
                <button
                  type="button"
                  onClick={() => setShowAdvanced((v) => !v)}
                  className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--ink-secondary)] hover:text-[var(--ink)] cursor-pointer"
                >
                  <span>Zaawansowane</span>
                  {showAdvanced ? (
                    <ChevronUp className="h-3.5 w-3.5" />
                  ) : (
                    <ChevronDown className="h-3.5 w-3.5" />
                  )}
                </button>

                {showAdvanced && (
                  <div className="mt-3 space-y-2.5 rounded-[2px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] p-3">
                    <OptionCheckbox
                      title="Tryb Baseline (1 prompt)"
                      description="Pojedyncze zapytanie bez podziału na etapy — do porównań."
                      checked={isBaseline}
                      onChange={setIsBaseline}
                    />
                    <OptionCheckbox
                      title="Embeddingi semantyczne"
                      description="Dopasowanie semantyczne fragmentów do profilu roli."
                      checked={enableEmbeddings}
                      disabled={isBaseline}
                      onChange={setEnableEmbeddings}
                    />
                    <OptionCheckbox
                      title="Scoring LLM"
                      description="Ocena istotności faktów względem roli za pomocą modelu."
                      checked={enableLlmScoring}
                      disabled={isBaseline}
                      onChange={setEnableLlmScoring}
                    />
                    <OptionCheckbox
                      title="Pomiń cache ekstrakcji"
                      description="Wymusza ponowne przetworzenie całej transkrypcji."
                      checked={forceReextract}
                      disabled={isBaseline}
                      onChange={setForceReextract}
                    />
                  </div>
                )}
              </div>
            </div>

            {/* Modal Footer */}
            <div className="px-5 py-3 border-t border-[var(--border-strong)] bg-[var(--surface-subtle)] flex justify-end">
              <button
                type="button"
                onClick={() => setOptionsOpen(false)}
                className="btn-editorial-primary px-4 py-1.5 text-xs font-semibold cursor-pointer"
              >
                Gotowe
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

interface OptionCheckboxProps {
  title: string;
  description: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (value: boolean) => void;
}

function OptionCheckbox({
  title,
  description,
  checked,
  disabled,
  onChange,
}: OptionCheckboxProps) {
  return (
    <label
      className={`flex items-start gap-2.5 ${
        disabled ? 'opacity-45 cursor-not-allowed' : 'cursor-pointer'
      }`}
    >
      <input
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(e) => !disabled && onChange(e.target.checked)}
        className="mt-0.5 h-3.5 w-3.5 rounded-[1px] cursor-pointer"
        style={{ accentColor: 'var(--accent)' }}
      />
      <div className="min-w-0">
        <p className="text-xs font-medium text-[var(--ink)]">{title}</p>
        <p className="text-[11px] text-[var(--ink-muted)] leading-snug">{description}</p>
      </div>
    </label>
  );
}
