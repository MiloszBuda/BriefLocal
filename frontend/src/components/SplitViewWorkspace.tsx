import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type PointerEvent,
} from 'react';
import { Edit3, GitCompare, Info, RotateCcw } from 'lucide-react';
import { STORAGE_KEYS } from '../themes/palettes';
import type {
  MeetingDetail,
  MinutesDocument,
  MinutesRunDetail,
  ModelProfile,
  RoleProfile,
} from '../types/api';
import { formatDuration, getShortModelLabelById } from '../utils/format';
import { ExportToolbar } from './ExportToolbar';
import { MinutesPane } from './MinutesPane';
import { RoleCompareModal } from './RoleCompareModal';
import { TranscriptPane } from './TranscriptPane';

interface SplitViewWorkspaceProps {
  meeting: MeetingDetail;
  run: MinutesRunDetail;
  roles: RoleProfile[];
  modelProfiles: ModelProfile[];
  savingEdits: boolean;
  sidebarCollapsed: boolean;
  onSaveEdits: (doc: MinutesDocument) => Promise<boolean>;
  onResetEdits: () => Promise<boolean>;
  onSelectExistingRun: (runId: string) => void;
  onGenerateForRole: (roleId: string) => void;
  onDirtyChange?: (dirty: boolean) => void;
  onNotify: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
}

const DEFAULT_SPLIT_RATIO = 55;
const MIN_SPLIT_RATIO = 30;
const MAX_SPLIT_RATIO = 70;

function clampSplitRatio(value: number): number {
  return Math.min(MAX_SPLIT_RATIO, Math.max(MIN_SPLIT_RATIO, Math.round(value * 10) / 10));
}

export function SplitViewWorkspace({
  meeting,
  run,
  roles,
  modelProfiles,
  savingEdits,
  sidebarCollapsed,
  onSaveEdits,
  onResetEdits,
  onSelectExistingRun,
  onGenerateForRole,
  onDirtyChange,
  onNotify,
}: SplitViewWorkspaceProps) {
  const effectiveDoc = run.edited_minutes ?? run.generated_minutes;
  const hasEditedVersion = run.edited_minutes !== null;

  const [editMode, setEditMode] = useState(false);
  const [draftDoc, setDraftDoc] = useState<MinutesDocument>(effectiveDoc);
  const [highlightedCodes, setHighlightedCodes] = useState<string[]>([]);
  const [highlightTrigger, setHighlightTrigger] = useState(0);
  const [compareOpen, setCompareOpen] = useState(false);
  const [showDetails, setShowDetails] = useState(false);

  const [splitRatio, setSplitRatio] = useState<number>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEYS.splitRatio);
      if (saved !== null) {
        const parsed = Number(saved);
        if (Number.isFinite(parsed)) {
          return clampSplitRatio(parsed);
        }
      }
    } catch {
      // ignore storage errors
    }
    return DEFAULT_SPLIT_RATIO;
  });
  const [isDragging, setIsDragging] = useState(false);
  const splitContainerRef = useRef<HTMLDivElement>(null);
  const splitRatioRef = useRef(splitRatio);
  splitRatioRef.current = splitRatio;

  const persistSplitRatio = useCallback((value: number) => {
    try {
      localStorage.setItem(STORAGE_KEYS.splitRatio, String(value));
    } catch {
      // ignore storage errors
    }
  }, []);

  const isDirty = useMemo(() => {
    if (!editMode) return false;
    try {
      return JSON.stringify(draftDoc) !== JSON.stringify(effectiveDoc);
    } catch {
      return true;
    }
  }, [editMode, draftDoc, effectiveDoc]);

  useEffect(() => {
    onDirtyChange?.(isDirty);
  }, [isDirty, onDirtyChange]);

  useEffect(() => {
    return () => {
      onDirtyChange?.(false);
    };
  }, [onDirtyChange]);

  useEffect(() => {
    if (!isDirty) return;
    const handleBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = '';
    };
    window.addEventListener('beforeunload', handleBeforeUnload);
    return () => window.removeEventListener('beforeunload', handleBeforeUnload);
  }, [isDirty]);

  useEffect(() => {
    if (!isDragging) return;
    const prevUserSelect = document.body.style.userSelect;
    const prevCursor = document.body.style.cursor;
    document.body.style.userSelect = 'none';
    document.body.style.cursor = 'col-resize';
    return () => {
      document.body.style.userSelect = prevUserSelect;
      document.body.style.cursor = prevCursor;
    };
  }, [isDragging]);

  const handleSplitterPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setIsDragging(true);
  };

  const handleSplitterPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!isDragging || !splitContainerRef.current) return;
    const rect = splitContainerRef.current.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((e.clientX - rect.left) / rect.width) * 100;
    setSplitRatio(clampSplitRatio(pct));
  };

  const handleSplitterPointerUp = (e: PointerEvent<HTMLDivElement>) => {
    if (!isDragging) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setIsDragging(false);
    persistSplitRatio(splitRatioRef.current);
  };

  const handleSplitterKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 5 : 2;
    let next: number | null = null;
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      next = clampSplitRatio(splitRatioRef.current - step);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      next = clampSplitRatio(splitRatioRef.current + step);
    } else if (e.key === 'Home') {
      e.preventDefault();
      next = MIN_SPLIT_RATIO;
    } else if (e.key === 'End') {
      e.preventDefault();
      next = MAX_SPLIT_RATIO;
    } else if (e.key === 'Enter' || e.key === '0') {
      e.preventDefault();
      next = DEFAULT_SPLIT_RATIO;
    }
    if (next !== null) {
      setSplitRatio(next);
      persistSplitRatio(next);
    }
  };

  // Sync draft when run changes or edits are saved/reset
  useEffect(() => {
    setDraftDoc(structuredClone(run.edited_minutes ?? run.generated_minutes));
    setEditMode(false);
    setHighlightedCodes([]);
  }, [run.id, run.edited_minutes, run.generated_minutes]);

  const handleClickCitations = (codes: string[]) => {
    if (codes.length === 0) return;
    setHighlightedCodes(codes);
    setHighlightTrigger((n) => n + 1);
  };

  const handleSave = async () => {
    const ok = await onSaveEdits(draftDoc);
    if (ok) {
      setEditMode(false);
    }
  };

  const handleCancelEdit = () => {
    setDraftDoc(structuredClone(effectiveDoc));
    setEditMode(false);
  };

  const handleResetToAi = async () => {
    const ok = await onResetEdits();
    if (ok) {
      setEditMode(false);
    }
  };

  const handleQuickRoleChange = (targetRoleId: string) => {
    if (targetRoleId === run.role_profile_id) return;
    if (
      isDirty &&
      !window.confirm(
        'Masz niezapisane zmiany w trybie edycji. Czy na pewno chcesz przełączyć rolę i odrzucić zmiany?',
      )
    ) {
      return;
    }
    const existing = meeting.runs.find((r) => r.role_profile_id === targetRoleId);
    if (existing) {
      onSelectExistingRun(existing.id);
    } else {
      onGenerateForRole(targetRoleId);
    }
  };

  const metrics = run.metrics ?? {};
  const modelDisplay = getShortModelLabelById(
    run.config?.model_profile || run.config?.model_name,
    modelProfiles,
  );

  return (
    <div className="flex flex-col h-screen overflow-hidden">
      {/* 100% Opaque Matte Top Bar */}
      <header
        className={`shrink-0 border-b border-[var(--border-strong)] bg-[var(--surface)] px-5 py-3 space-y-2.5 ${
          sidebarCollapsed ? 'pl-16' : ''
        }`}
      >
        <div className="flex items-center justify-between gap-4 flex-wrap">
          {/* Left: Title + Quick Role Switcher + Actions */}
          <div className="flex items-center gap-3 flex-wrap min-w-0">
            <div className="flex items-center gap-2 min-w-0">
              <h2 className="text-sm font-semibold text-[var(--ink)] truncate max-w-xs sm:max-w-md">
                {meeting.title}
              </h2>
              {hasEditedVersion && (
                <span className="rounded-[4px] border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-[var(--ink-secondary)] shrink-0">
                  Edytowane
                </span>
              )}
              {run.config?.mode === 'baseline' && (
                <span className="rounded-[4px] border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-[var(--ink-secondary)] shrink-0">
                  Baseline
                </span>
              )}
            </div>

            <div className="hidden sm:block h-4 w-px bg-[var(--border-strong)]" />

            {/* Clean Role Switcher */}
            <select
              value={run.role_profile_id}
              onChange={(e) => handleQuickRoleChange(e.target.value)}
              aria-label="Przełącz rolę"
              className="editorial-input px-2.5 py-1.5 text-xs font-medium cursor-pointer"
            >
              {roles.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name}
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={() => setCompareOpen(true)}
              className="btn-editorial-secondary inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium cursor-pointer"
            >
              <GitCompare className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
              <span>Porównaj</span>
            </button>

            <button
              type="button"
              onClick={() => {
                if (editMode) {
                  handleCancelEdit();
                } else {
                  setDraftDoc(structuredClone(effectiveDoc));
                  setEditMode(true);
                }
              }}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium cursor-pointer ${
                editMode ? 'btn-editorial-primary' : 'btn-editorial-secondary'
              }`}
            >
              <Edit3 className="h-3.5 w-3.5" />
              <span>{editMode ? 'Anuluj edycję' : 'Edytuj'}</span>
            </button>

            {hasEditedVersion && !editMode && (
              <button
                type="button"
                onClick={handleResetToAi}
                disabled={savingEdits}
                title="Przywróć wersję oryginalną"
                className="btn-editorial-secondary inline-flex items-center gap-1 px-2 py-1.5 text-xs font-medium cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
                <span>Reset</span>
              </button>
            )}

            {/* Szczegóły Toggle (Default OFF) */}
            <button
              type="button"
              onClick={() => setShowDetails((v) => !v)}
              aria-pressed={showDetails}
              className="btn-editorial-secondary inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium cursor-pointer"
              style={
                showDetails
                  ? {
                      borderColor: 'var(--accent)',
                      color: 'var(--accent)',
                      backgroundColor: 'rgba(var(--accent-rgb), 0.08)',
                    }
                  : undefined
              }
            >
              <Info className="h-3.5 w-3.5" />
              <span>Szczegóły</span>
            </button>
          </div>

          {/* Right: Export Controls */}
          <ExportToolbar
            runId={run.id}
            activeDoc={editMode ? draftDoc : effectiveDoc}
            hasEditedVersion={hasEditedVersion}
            hasUnsavedEdits={isDirty}
            onNotify={onNotify}
          />
        </div>

        {/* Details Metrics Bar — Visible ONLY when Szczegóły is toggled ON */}
        {showDetails && (
          <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-3 py-1.5 flex items-center flex-wrap gap-x-5 gap-y-1 font-mono text-[11px] text-[var(--ink-secondary)]">
            <span>Model: {modelDisplay}</span>
            {typeof metrics.total_seconds === 'number' && (
              <span>Czas: {formatDuration(metrics.total_seconds)}</span>
            )}
            {typeof metrics.llm_calls === 'number' && <span>Wywołania: {metrics.llm_calls}</span>}
            {typeof metrics.chunks_count === 'number' && <span>Segmenty: {metrics.chunks_count}</span>}
            {typeof metrics.facts_extracted === 'number' && (
              <span>
                Fakty: {metrics.facts_extracted}
                {typeof metrics.facts_after_dedup === 'number'
                  ? ` → ${metrics.facts_after_dedup}`
                  : ''}
              </span>
            )}
            {Boolean(metrics.cache_hit) && <span>Cache: trafienie</span>}
          </div>
        )}
      </header>

      {/* Main Split-View: Draggable Left Editorial Minutes / Right Interactive Transcript */}
      <div
        ref={splitContainerRef}
        className={`flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden ${isDragging ? 'select-none' : ''}`}
        style={{ '--split-left': `${splitRatio}%` } as CSSProperties}
      >
        <div className="min-h-0 min-w-0 h-1/2 lg:h-full lg:w-[var(--split-left)] lg:shrink-0 overflow-hidden border-b lg:border-b-0 border-[var(--border-strong)]">
          <MinutesPane
            document={editMode ? draftDoc : effectiveDoc}
            utterances={meeting.utterances}
            editMode={editMode}
            showDetails={showDetails}
            hasEditedVersion={hasEditedVersion}
            savingEdits={savingEdits}
            activeHighlightedCodes={highlightedCodes}
            onChangeDraft={setDraftDoc}
            onSaveEdits={handleSave}
            onCancelEdits={handleCancelEdit}
            onResetToAi={handleResetToAi}
            onClickCitations={handleClickCitations}
          />
        </div>

        {/* Desktop Draggable Splitter Handle (double-click resets to 55%) */}
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Zmień proporcje paneli"
          aria-valuenow={Math.round(splitRatio)}
          aria-valuemin={MIN_SPLIT_RATIO}
          aria-valuemax={MAX_SPLIT_RATIO}
          tabIndex={0}
          title="Przeciągnij, aby zmienić szerokość (podwójne kliknięcie resetuje do 55%)"
          onPointerDown={handleSplitterPointerDown}
          onPointerMove={handleSplitterPointerMove}
          onPointerUp={handleSplitterPointerUp}
          onPointerCancel={handleSplitterPointerUp}
          onDoubleClick={() => {
            setSplitRatio(DEFAULT_SPLIT_RATIO);
            persistSplitRatio(DEFAULT_SPLIT_RATIO);
          }}
          onKeyDown={handleSplitterKeyDown}
          className="hidden lg:flex relative z-10 w-2 -mx-1 shrink-0 items-center justify-center cursor-col-resize select-none touch-none group focus:outline-none"
        >
          <span
            className={`h-full transition-colors ${
              isDragging
                ? 'w-[2px] bg-[var(--accent)]'
                : 'w-px bg-[var(--border-strong)] group-hover:w-[2px] group-hover:bg-[var(--accent)] group-focus-visible:w-[2px] group-focus-visible:bg-[var(--accent)]'
            }`}
          />
        </div>

        <div className="min-h-0 min-w-0 flex-1 h-1/2 lg:h-full overflow-hidden">
          <TranscriptPane
            meetingId={meeting.id}
            meetingTitle={meeting.title}
            utterances={meeting.utterances}
            highlightedCodes={highlightedCodes}
            highlightTrigger={highlightTrigger}
            onClearHighlight={() => setHighlightedCodes([])}
            onSelectUtteranceCode={(code) => {
              setHighlightedCodes([code]);
            }}
            onNotify={onNotify}
          />
        </div>
      </div>

      {/* Side-by-Side 2-Role Comparison Modal */}
      <RoleCompareModal
        open={compareOpen}
        onClose={() => setCompareOpen(false)}
        meeting={meeting}
        roles={roles}
        currentRunId={run.id}
        onGenerateSecondRole={onGenerateForRole}
      />
    </div>
  );
}
