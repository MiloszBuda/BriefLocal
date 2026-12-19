import { useEffect, useState } from 'react';
import {
  Activity,
  ChevronDown,
  ChevronUp,
  Clock,
  Cpu,
  Edit3,
  GitCompare,
  Globe,
  RotateCcw,
  Sparkles,
  Users,
  Zap,
} from 'lucide-react';
import type {
  MeetingDetail,
  MinutesDocument,
  MinutesRunDetail,
  RoleProfile,
} from '../types/api';
import { formatDuration, LANGUAGE_LABELS } from '../utils/format';
import { ExportToolbar } from './ExportToolbar';
import { MinutesPane } from './MinutesPane';
import { RoleCompareModal } from './RoleCompareModal';
import { TranscriptPane } from './TranscriptPane';

interface SplitViewWorkspaceProps {
  meeting: MeetingDetail;
  run: MinutesRunDetail;
  roles: RoleProfile[];
  savingEdits: boolean;
  onSaveEdits: (doc: MinutesDocument) => Promise<void>;
  onResetEdits: () => Promise<void>;
  onSelectExistingRun: (runId: string) => void;
  onGenerateForRole: (roleId: string) => void;
  onNotify: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
}

export function SplitViewWorkspace({
  meeting,
  run,
  roles,
  savingEdits,
  onSaveEdits,
  onResetEdits,
  onSelectExistingRun,
  onGenerateForRole,
  onNotify,
}: SplitViewWorkspaceProps) {
  const effectiveDoc = run.edited_minutes ?? run.generated_minutes;
  const hasEditedVersion = run.edited_minutes !== null;

  const [editMode, setEditMode] = useState(false);
  const [draftDoc, setDraftDoc] = useState<MinutesDocument>(effectiveDoc);
  const [highlightedCodes, setHighlightedCodes] = useState<string[]>([]);
  const [highlightTrigger, setHighlightTrigger] = useState(0);
  const [compareOpen, setCompareOpen] = useState(false);
  const [showMetrics, setShowMetrics] = useState(false);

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
    await onSaveEdits(draftDoc);
    setEditMode(false);
  };

  const handleCancelEdit = () => {
    setDraftDoc(structuredClone(effectiveDoc));
    setEditMode(false);
  };

  const handleResetToAi = async () => {
    await onResetEdits();
    setEditMode(false);
  };

  const handleQuickRoleChange = (targetRoleId: string) => {
    if (targetRoleId === run.role_profile_id) return;
    // Check if we already have a run for this role
    const existing = meeting.runs.find((r) => r.role_profile_id === targetRoleId);
    if (existing) {
      onSelectExistingRun(existing.id);
    } else {
      onGenerateForRole(targetRoleId);
    }
  };

  const metrics = run.metrics ?? {};

  return (
    <div className="flex flex-col h-screen overflow-hidden">
      {/* Workspace Top Bar */}
      <header className="shrink-0 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 px-5 py-3 space-y-2.5">
        <div className="flex items-center justify-between gap-4 flex-wrap">
          {/* Title & Metadata */}
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2 flex-wrap">
              <h2 className="text-base font-bold text-slate-900 dark:text-white truncate max-w-md">
                {meeting.title}
              </h2>
              <span className="rounded-md bg-slate-100 dark:bg-slate-800 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase text-slate-600 dark:text-slate-300">
                .{meeting.source_format}
              </span>
              <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 dark:bg-slate-800 px-2 py-0.5 text-[10px] font-semibold text-slate-600 dark:text-slate-300">
                <Globe className="h-3 w-3" />
                {LANGUAGE_LABELS[meeting.detected_language] ?? meeting.detected_language}
              </span>
              {hasEditedVersion && (
                <span className="rounded-md bg-amber-100 dark:bg-amber-950/70 border border-amber-200 dark:border-amber-800 px-2 py-0.5 text-[10px] font-semibold text-amber-700 dark:text-amber-300">
                  Edytowane ręcznie
                </span>
              )}
              {run.config?.mode === 'baseline' && (
                <span className="inline-flex items-center gap-1 rounded-md bg-purple-100 dark:bg-purple-950/70 px-2 py-0.5 text-[10px] font-semibold text-purple-700 dark:text-purple-300">
                  <Zap className="h-3 w-3" />
                  Baseline (1 prompt)
                </span>
              )}
            </div>
          </div>

          {/* Export Toolbar */}
          <ExportToolbar
            runId={run.id}
            activeDoc={editMode ? draftDoc : effectiveDoc}
            hasEditedVersion={hasEditedVersion}
            onNotify={onNotify}
          />
        </div>

        {/* Second Row: Quick Role Switcher + Compare + Edit Mode + Metrics Toggle */}
        <div className="flex items-center justify-between gap-3 flex-wrap">
          <div className="flex items-center gap-2 flex-wrap">
            {/* Quick Role Switcher */}
            <div className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-200/80 dark:border-indigo-800/80 bg-indigo-50/70 dark:bg-indigo-950/40 px-2.5 py-1">
              <Users className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
              <span className="text-[11px] font-semibold text-indigo-700 dark:text-indigo-300">
                Rola:
              </span>
              <select
                value={run.role_profile_id}
                onChange={(e) => handleQuickRoleChange(e.target.value)}
                aria-label="Przełącz profil roli"
                className="bg-transparent text-xs font-bold text-indigo-900 dark:text-indigo-100 focus:outline-none cursor-pointer pr-1"
              >
                {roles.map((r) => {
                  const cachedRun = meeting.runs.find((mr) => mr.role_profile_id === r.id);
                  return (
                    <option
                      key={r.id}
                      value={r.id}
                      className="bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100"
                    >
                      {r.name} {cachedRun ? '✓ (gotowe)' : '⚡ (generuj z cache)'}
                    </option>
                  );
                })}
              </select>
            </div>

            {/* Existing Role Run Quick Pills */}
            {meeting.runs.length > 1 && (
              <div className="hidden xl:flex items-center gap-1">
                {meeting.runs.slice(0, 4).map((mr) => (
                  <button
                    key={mr.id}
                    type="button"
                    onClick={() => onSelectExistingRun(mr.id)}
                    className={`rounded-lg px-2 py-1 text-[11px] font-medium transition cursor-pointer ${
                      mr.id === run.id
                        ? 'bg-slate-900 text-white dark:bg-white dark:text-slate-900'
                        : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700'
                    }`}
                  >
                    {mr.role_name}
                  </button>
                ))}
              </div>
            )}

            {/* Compare 2 Roles Button */}
            <button
              type="button"
              onClick={() => setCompareOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 px-3 py-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:border-indigo-400 hover:text-indigo-600 dark:hover:text-indigo-400 transition cursor-pointer"
            >
              <GitCompare className="h-3.5 w-3.5" />
              Porównaj 2 role
            </button>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setShowMetrics((v) => !v)}
              className="inline-flex items-center gap-1 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/60 px-2.5 py-1.5 text-xs font-medium text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 transition cursor-pointer"
            >
              <Activity className="h-3.5 w-3.5 text-indigo-500" />
              <span>Metryki</span>
              {showMetrics ? (
                <ChevronUp className="h-3 w-3" />
              ) : (
                <ChevronDown className="h-3 w-3" />
              )}
            </button>

            {hasEditedVersion && !editMode && (
              <button
                type="button"
                onClick={handleResetToAi}
                disabled={savingEdits}
                title="Przywróć wersję wygenerowaną przez AI"
                className="inline-flex items-center gap-1 rounded-xl border border-amber-200 dark:border-amber-800 bg-amber-50/70 dark:bg-amber-950/40 px-2.5 py-1.5 text-xs font-semibold text-amber-700 dark:text-amber-300 hover:bg-amber-100 dark:hover:bg-amber-900/50 transition cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset AI
              </button>
            )}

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
              className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold transition cursor-pointer ${
                editMode
                  ? 'bg-indigo-600 text-white shadow-xs'
                  : 'border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-200 hover:border-indigo-400 hover:text-indigo-600 dark:hover:text-indigo-400'
              }`}
            >
              <Edit3 className="h-3.5 w-3.5" />
              {editMode ? 'Edytujesz...' : 'Edytuj ręcznie'}
            </button>
          </div>
        </div>

        {/* Collapsible Metrics Strip */}
        {showMetrics && (
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/60 px-3.5 py-2 flex items-center flex-wrap gap-x-5 gap-y-1.5 text-[11px] text-slate-600 dark:text-slate-300">
            <span className="inline-flex items-center gap-1 font-mono">
              <Cpu className="h-3.5 w-3.5 text-indigo-500" />
              {run.config?.model_name || run.config?.model_profile || 'qwen3:4b'}
            </span>
            {typeof metrics.total_seconds === 'number' && (
              <span className="inline-flex items-center gap-1 font-mono">
                <Clock className="h-3.5 w-3.5 text-emerald-500" />
                Czas: {formatDuration(metrics.total_seconds)}
              </span>
            )}
            {typeof metrics.llm_calls === 'number' && (
              <span className="font-mono">Wywołania LLM: {metrics.llm_calls}</span>
            )}
            {typeof metrics.chunks_count === 'number' && (
              <span className="font-mono">Chunki: {metrics.chunks_count}</span>
            )}
            {typeof metrics.facts_extracted === 'number' && (
              <span className="font-mono">
                Fakty: {metrics.facts_extracted}
                {typeof metrics.facts_after_dedup === 'number'
                  ? ` → ${metrics.facts_after_dedup} po Reduce`
                  : ''}
              </span>
            )}
            {metrics.cache_hit && (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 dark:bg-emerald-950 px-2 py-0.5 font-semibold text-emerald-700 dark:text-emerald-300">
                <Sparkles className="h-3 w-3" />
                Cache Hit (SQLite)
              </span>
            )}
          </div>
        )}
      </header>

      {/* Main Split-View: Left Minutes, Right Interactive Transcript */}
      <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-slate-200 dark:divide-slate-800 overflow-hidden">
        <div className="lg:col-span-7 min-h-0 h-full overflow-hidden">
          <MinutesPane
            document={editMode ? draftDoc : effectiveDoc}
            utterances={meeting.utterances}
            editMode={editMode}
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
        <div className="lg:col-span-5 min-h-0 h-full overflow-hidden">
          <TranscriptPane
            utterances={meeting.utterances}
            highlightedCodes={highlightedCodes}
            highlightTrigger={highlightTrigger}
            onClearHighlight={() => setHighlightedCodes([])}
            onSelectUtteranceCode={(code) => {
              setHighlightedCodes([code]);
            }}
          />
        </div>
      </div>

      {/* Side-by-side 2-Role Comparison Modal */}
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
