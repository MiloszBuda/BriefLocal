import { useEffect, useMemo, useState } from 'react';
import { AlertCircle, Check, Clock, Loader2, RotateCcw, X } from 'lucide-react';
import type { ProgressEvent } from '../types/api';
import { formatDuration } from '../utils/format';

interface StageDef {
  key: string;
  label: string;
  aliases: string[];
}

const TRANSCRIPTION_STAGE: StageDef = {
  key: 'transcribing',
  label: 'Transkrypcja audio',
  aliases: ['transcrib', 'asr', 'whisper', 'audio'],
};

const PIPELINE_STAGES: StageDef[] = [
  { key: 'parsing', label: 'Analiza', aliases: ['parse', 'parsing', 'preprocess', 'init'] },
  { key: 'chunking', label: 'Podział', aliases: ['chunk', 'chunking'] },
  { key: 'map', label: 'Ekstrakcja', aliases: ['map', 'extract', 'extraction', 'map_extract'] },
  {
    key: 'reduce',
    label: 'Redukcja',
    aliases: ['reduce', 'reduc', 'dedup', 'embed', 'embeddings', 'deep_scan'],
  },
  { key: 'scoring', label: 'Ocena', aliases: ['score', 'scoring', 'select', 'selection'] },
  { key: 'synthesis', label: 'Synteza', aliases: ['synth', 'synthesis', 'synteza', 'baseline'] },
  {
    key: 'verification',
    label: 'Weryfikacja',
    aliases: ['verify', 'verification', 'weryfikacja', 'done', 'completed'],
  },
];

function resolveStageIndex(stage: string, stages: StageDef[]): number {
  const normalized = stage.toLowerCase().trim();
  const idx = stages.findIndex(
    (s) => s.key === normalized || s.aliases.some((a) => normalized.includes(a)),
  );
  return idx >= 0 ? idx : 0;
}

interface ProgressPanelProps {
  meetingTitle: string;
  roleName: string;
  modelLabel?: string;
  asrLabel?: string;
  includeTranscription?: boolean;
  event: ProgressEvent | null;
  startedAt: number;
  errorMessage?: string | null;
  sidebarCollapsed?: boolean;
  onCancel: () => void;
  onRetry?: () => void;
}

export function ProgressPanel({
  meetingTitle,
  roleName,
  modelLabel,
  asrLabel,
  includeTranscription = false,
  event,
  startedAt,
  errorMessage,
  sidebarCollapsed,
  onCancel,
  onRetry,
}: ProgressPanelProps) {
  const [elapsedSec, setElapsedSec] = useState(0);

  const isFailed = Boolean(errorMessage) || event?.status === 'failed';
  const isCompleted = event?.status === 'completed';
  const isTranscribingStage = event?.stage?.toLowerCase().includes('transcrib') ?? false;
  const showTranscription = includeTranscription || isTranscribingStage;

  const stages = useMemo(
    () => (showTranscription ? [TRANSCRIPTION_STAGE, ...PIPELINE_STAGES] : PIPELINE_STAGES),
    [showTranscription],
  );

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
    if (isCompleted) return stages.length - 1;
    if (!event?.stage) return 0;
    return resolveStageIndex(event.stage, stages);
  }, [event?.stage, isCompleted, stages]);

  const percent = useMemo(() => {
    if (isCompleted) return 100;
    if (!event) return 5;
    return Math.min(100, Math.max(0, Math.round(event.percent)));
  }, [event, isCompleted]);

  return (
    <div className={`page-shell py-12 ${sidebarCollapsed ? 'pt-14' : ''}`}>
      <div className="editorial-card overflow-hidden">
        {/* Top Banner */}
        <div className="px-6 py-4 border-b border-[var(--border-strong)] flex items-start justify-between gap-4">
          <div className="min-w-0">
            <p className="font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-secondary)]">
              {isFailed
                ? 'Przetwarzanie zatrzymane'
                : isCompleted
                  ? 'Zakończono'
                  : 'Przetwarzanie w toku'}
            </p>
            <h2 className="mt-1 text-lg font-semibold text-[var(--ink)] truncate">
              {meetingTitle}
            </h2>
            <p className="mt-0.5 text-xs text-[var(--ink-secondary)] flex items-center gap-2 flex-wrap">
              <span>{roleName}</span>
              {modelLabel && (
                <>
                  <span className="text-[var(--ink-muted)]">·</span>
                  <span>{modelLabel}</span>
                </>
              )}
              {asrLabel && (
                <>
                  <span className="text-[var(--ink-muted)]">·</span>
                  <span>{asrLabel}</span>
                </>
              )}
            </p>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <div className="inline-flex items-center gap-1.5 rounded-[4px] border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-2.5 py-1 text-xs font-mono text-[var(--ink)]">
              <Clock className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
              {formatDuration(elapsedSec)}
            </div>
            <button
              type="button"
              onClick={onCancel}
              className="btn-editorial-secondary inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium cursor-pointer"
              title={isFailed || isCompleted ? 'Wróć' : 'Anuluj przetwarzanie'}
              aria-label={isFailed || isCompleted ? 'Wróć' : 'Anuluj przetwarzanie'}
            >
              <X className="h-3.5 w-3.5" />
              {!isFailed && !isCompleted && <span className="hidden sm:inline">Anuluj</span>}
            </button>
          </div>
        </div>

        <div className="p-6 space-y-6">
          {/* Stage Stepper */}
          <div
            className={`grid gap-2 ${
              showTranscription
                ? 'grid-cols-2 sm:grid-cols-4 md:grid-cols-8'
                : 'grid-cols-3 sm:grid-cols-4 md:grid-cols-7'
            }`}
          >
            {stages.map((st, idx) => {
              const done = isCompleted || idx < currentStageIdx;
              const active = !isCompleted && !isFailed && idx === currentStageIdx;
              const failedHere = isFailed && idx === currentStageIdx;

              return (
                <div key={st.key} className="flex flex-col items-center text-center">
                  <div
                    className="h-7 w-7 rounded-[4px] flex items-center justify-center font-mono text-[11px] font-semibold border transition"
                    style={
                      done
                        ? {
                            backgroundColor: 'var(--cta-bg)',
                            borderColor: 'var(--cta-bg)',
                            color: 'var(--cta-fg)',
                          }
                        : failedHere
                          ? {
                              backgroundColor: 'var(--danger)',
                              borderColor: 'var(--danger)',
                              color: 'var(--danger-fg)',
                            }
                          : active
                            ? {
                                backgroundColor: 'var(--accent)',
                                borderColor: 'var(--accent)',
                                color: 'var(--accent-fg)',
                              }
                            : {
                                backgroundColor: 'var(--surface-subtle)',
                                borderColor: 'var(--border-strong)',
                                color: 'var(--ink-muted)',
                              }
                    }
                  >
                    {done ? (
                      <Check className="h-3.5 w-3.5" />
                    ) : active ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      idx + 1
                    )}
                  </div>
                  <span
                    className="mt-1.5 text-[10px] font-medium leading-tight"
                    style={{
                      color: active
                        ? 'var(--accent)'
                        : done
                          ? 'var(--ink)'
                          : failedHere
                            ? 'var(--danger)'
                            : 'var(--ink-muted)',
                    }}
                  >
                    {st.label}
                  </span>
                </div>
              );
            })}
          </div>

          {/* Progress Bar */}
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="text-[var(--ink)] font-medium">
                {event?.message || 'Inicjalizacja zadania...'}
              </span>
              <div className="flex items-center gap-2 font-mono text-[11px] text-[var(--ink-secondary)]">
                {event && event.total > 0 && !isTranscribingStage && (
                  <span>
                    {event.current}/{event.total}
                  </span>
                )}
                <span>{percent}%</span>
              </div>
            </div>
            <div className="h-1.5 w-full rounded-[1px] bg-[var(--surface-subtle)] border border-[var(--border-subtle)] overflow-hidden">
              <div
                className="h-full transition-all duration-300"
                style={{
                  width: `${percent}%`,
                  backgroundColor: isFailed
                    ? 'var(--danger)'
                    : isCompleted
                      ? 'var(--cta-bg)'
                      : 'var(--accent)',
                }}
              />
            </div>
          </div>

          {/* Error Box */}
          {isFailed && (
            <div
              className="rounded-[4px] border bg-rose-500/5 p-4 space-y-3"
              style={{ borderColor: 'color-mix(in srgb, var(--danger) 45%, transparent)' }}
            >
              <div className="flex items-start gap-2.5" style={{ color: 'var(--danger)' }}>
                <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                <div className="text-xs">
                  <p className="font-semibold">Wystąpił błąd podczas generowania</p>
                  <p className="mt-1 font-mono break-words text-[var(--ink-secondary)]">
                    {errorMessage || event?.error || 'Nieznany błąd po stronie serwera.'}
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                {onRetry && (
                  <button
                    type="button"
                    onClick={onRetry}
                    className="btn-editorial-primary inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium cursor-pointer"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    Spróbuj ponownie
                  </button>
                )}
                <button
                  type="button"
                  onClick={onCancel}
                  className="btn-editorial-secondary px-3 py-1.5 text-xs font-medium cursor-pointer"
                >
                  Wróć do formularza
                </button>
              </div>
            </div>
          )}

          {!isFailed && (
            <p className="text-xs text-[var(--ink-muted)]">
              {showTranscription
                ? 'Transkrypcja i wyekstrahowane fakty są zapisywane lokalnie — przełączanie ról dla tego spotkania nie powtarza transkrypcji audio.'
                : 'Wyekstrahowane fakty są zapisywane lokalnie — przełączanie ról dla tego spotkania będzie znacznie szybsze.'}
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
