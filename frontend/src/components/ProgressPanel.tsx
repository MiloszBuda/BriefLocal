import { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  Check,
  Clock,
  Cpu,
  Loader2,
  RotateCcw,
  Sparkles,
  X,
} from 'lucide-react';
import type { ProgressEvent } from '../types/api';
import { formatDuration } from '../utils/format';

interface StageDef {
  key: string;
  label: string;
  aliases: string[];
}

const PIPELINE_STAGES: StageDef[] = [
  { key: 'parsing', label: 'Parsing', aliases: ['parse', 'parsing', 'preprocess', 'init'] },
  { key: 'chunking', label: 'Chunking', aliases: ['chunk', 'chunking'] },
  { key: 'map', label: 'Map', aliases: ['map', 'extract', 'extraction', 'map_extract'] },
  { key: 'reduce', label: 'Reduce', aliases: ['reduce', 'reduc', 'dedup', 'embed', 'embeddings', 'deep_scan'] },
  { key: 'scoring', label: 'Scoring', aliases: ['score', 'scoring', 'select', 'selection'] },
  { key: 'synthesis', label: 'Synteza', aliases: ['synth', 'synthesis', 'synteza', 'baseline'] },
  { key: 'verification', label: 'Weryfikacja', aliases: ['verify', 'verification', 'weryfikacja', 'done', 'completed'] },
];

function resolveStageIndex(stage: string): number {
  const normalized = stage.toLowerCase().trim();
  const idx = PIPELINE_STAGES.findIndex(
    (s) => s.key === normalized || s.aliases.some((a) => normalized.includes(a)),
  );
  return idx >= 0 ? idx : 0;
}

interface ProgressPanelProps {
  meetingTitle: string;
  roleName: string;
  modelLabel?: string;
  event: ProgressEvent | null;
  startedAt: number;
  errorMessage?: string | null;
  onCancel: () => void;
  onRetry?: () => void;
}

export function ProgressPanel({
  meetingTitle,
  roleName,
  modelLabel,
  event,
  startedAt,
  errorMessage,
  onCancel,
  onRetry,
}: ProgressPanelProps) {
  const [elapsedSec, setElapsedSec] = useState(0);

  const isFailed = Boolean(errorMessage) || event?.status === 'failed';
  const isCompleted = event?.status === 'completed';

  useEffect(() => {
    if (isFailed || isCompleted) return;
    const tick = () => {
      setElapsedSec(Math.max(0, (Date.now() - startedAt) / 1000));
    };
    tick();
    const timer = window.setInterval(tick, 200);
    return () => window.clearInterval(timer);
  }, [startedAt, isFailed, isCompleted]);

  const currentStageIdx = useMemo(() => {
    if (isCompleted) return PIPELINE_STAGES.length - 1;
    if (!event?.stage) return 0;
    return resolveStageIndex(event.stage);
  }, [event?.stage, isCompleted]);

  const percent = useMemo(() => {
    if (isCompleted) return 100;
    if (!event) return 5;
    return Math.min(100, Math.max(0, Math.round(event.percent)));
  }, [event, isCompleted]);

  return (
    <div className="max-w-3xl mx-auto py-12 px-6">
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm overflow-hidden">
        {/* Top Banner */}
        <div className="px-6 py-5 border-b border-slate-100 dark:border-slate-800 flex items-start justify-between gap-4">
          <div className="min-w-0">
            <div className="flex items-center gap-2 text-xs font-semibold text-indigo-600 dark:text-indigo-400">
              {isFailed ? (
                <AlertCircle className="h-4 w-4 text-rose-500" />
              ) : (
                <Sparkles className="h-4 w-4 animate-pulse" />
              )}
              <span>
                {isFailed
                  ? 'Przetwarzanie zatrzymane z błędem'
                  : isCompleted
                    ? 'Zakończono generowanie'
                    : 'Lokalny pipeline w toku (SSE)'}
              </span>
            </div>
            <h2 className="mt-1 text-lg font-bold text-slate-900 dark:text-white truncate">
              {meetingTitle}
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400 flex items-center gap-2 flex-wrap">
              <span>
                Rola: <strong className="text-slate-700 dark:text-slate-200">{roleName}</strong>
              </span>
              {modelLabel && (
                <>
                  <span>·</span>
                  <span className="inline-flex items-center gap-1 font-mono">
                    <Cpu className="h-3 w-3" />
                    {modelLabel}
                  </span>
                </>
              )}
            </p>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <div className="inline-flex items-center gap-1.5 rounded-xl bg-slate-100 dark:bg-slate-800 px-3 py-1.5 text-xs font-mono font-semibold text-slate-700 dark:text-slate-200">
              <Clock className="h-3.5 w-3.5 text-indigo-500" />
              {formatDuration(elapsedSec)}
            </div>
            <button
              type="button"
              onClick={onCancel}
              className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200 transition cursor-pointer"
              title="Wróć"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        <div className="p-6 space-y-6">
          {/* Stage Stepper */}
          <div className="grid grid-cols-7 gap-1.5">
            {PIPELINE_STAGES.map((st, idx) => {
              const done = isCompleted || idx < currentStageIdx;
              const active = !isCompleted && !isFailed && idx === currentStageIdx;
              const failedHere = isFailed && idx === currentStageIdx;

              return (
                <div key={st.key} className="flex flex-col items-center text-center">
                  <div
                    className={`h-8 w-8 rounded-full flex items-center justify-center text-xs font-bold border-2 transition ${
                      done
                        ? 'bg-emerald-500 border-emerald-500 text-white'
                        : failedHere
                          ? 'bg-rose-500 border-rose-500 text-white'
                          : active
                            ? 'bg-indigo-600 border-indigo-200 dark:border-indigo-900 text-white shadow-sm shadow-indigo-500/40'
                            : 'bg-slate-100 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-400'
                    }`}
                  >
                    {done ? (
                      <Check className="h-4 w-4" />
                    ) : active ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      idx + 1
                    )}
                  </div>
                  <span
                    className={`mt-1.5 text-[11px] font-semibold leading-tight ${
                      active
                        ? 'text-indigo-600 dark:text-indigo-400'
                        : done
                          ? 'text-emerald-600 dark:text-emerald-400'
                          : failedHere
                            ? 'text-rose-600 dark:text-rose-400'
                            : 'text-slate-400 dark:text-slate-500'
                    }`}
                  >
                    {st.label}
                  </span>
                </div>
              );
            })}
          </div>

          {/* Progress Bar & Chunk Counter */}
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-700 dark:text-slate-200">
                {event?.message || 'Inicjalizacja zadania w lokalnym backendzie...'}
              </span>
              <div className="flex items-center gap-2 font-mono font-semibold text-slate-600 dark:text-slate-300">
                {event && event.total > 0 && (
                  <span className="rounded-md bg-indigo-50 dark:bg-indigo-950/60 px-2 py-0.5 text-indigo-700 dark:text-indigo-300">
                    {event.current}/{event.total}
                  </span>
                )}
                <span>{percent}%</span>
              </div>
            </div>
            <div className="h-2.5 w-full rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-300 ${
                  isFailed
                    ? 'bg-rose-500'
                    : isCompleted
                      ? 'bg-emerald-500'
                      : 'bg-gradient-to-r from-indigo-500 via-violet-500 to-indigo-600'
                }`}
                style={{ width: `${percent}%` }}
              />
            </div>
          </div>

          {/* Error Box */}
          {isFailed && (
            <div className="rounded-xl border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/40 p-4 space-y-3">
              <div className="flex items-start gap-2.5 text-rose-700 dark:text-rose-300">
                <AlertCircle className="h-5 w-5 shrink-0 mt-0.5" />
                <div className="text-sm">
                  <p className="font-semibold">Wystąpił błąd podczas generowania minutes</p>
                  <p className="mt-1 text-xs font-mono break-words">
                    {errorMessage || event?.error || 'Nieznany błąd po stronie serwera.'}
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-2 pt-1">
                {onRetry && (
                  <button
                    type="button"
                    onClick={onRetry}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 hover:bg-rose-700 px-3 py-1.5 text-xs font-semibold text-white transition cursor-pointer"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    Spróbuj ponownie
                  </button>
                )}
                <button
                  type="button"
                  onClick={onCancel}
                  className="rounded-lg border border-rose-200 dark:border-rose-800 bg-white dark:bg-slate-900 px-3 py-1.5 text-xs font-semibold text-rose-700 dark:text-rose-300 hover:bg-rose-50 dark:hover:bg-rose-950/60 transition cursor-pointer"
                >
                  Wróć do formularza
                </button>
              </div>
            </div>
          )}

          {!isFailed && (
            <p className="text-center text-xs text-slate-400 dark:text-slate-500">
              Faza ekstrakcji bazowej jest zapisywana w lokalnym cache SQLite — przełączanie ról
              na tym spotkaniu będzie błyskawiczne.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
