import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { Download, Filter, Loader2, Search, X } from 'lucide-react';
import { apiClient } from '../api/client';
import type { Utterance } from '../types/api';
import {
  formatCitationLabel,
  getSpeakerColor,
  getSpeakerInitials,
} from '../utils/format';

interface TranscriptPaneProps {
  meetingId?: string;
  meetingTitle?: string;
  utterances: Utterance[];
  highlightedCodes: string[];
  highlightTrigger: number;
  onClearHighlight: () => void;
  onSelectUtteranceCode?: (code: string) => void;
  onNotify?: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
}

export const TranscriptPane = memo(function TranscriptPane({
  meetingId,
  meetingTitle,
  utterances,
  highlightedCodes,
  highlightTrigger,
  onClearHighlight,
  onSelectUtteranceCode,
  onNotify,
}: TranscriptPaneProps) {
  const [searchQuery, setSearchQuery] = useState('');
  const [speakerFilter, setSpeakerFilter] = useState<string>('ALL');
  const [exportingFormat, setExportingFormat] = useState<'txt' | 'vtt' | null>(null);
  const itemRefs = useRef<Map<string, HTMLDivElement>>(new Map());
  const lastHandledTriggerRef = useRef<number>(highlightTrigger);

  const handleExportTranscript = async (format: 'txt' | 'vtt') => {
    if (!meetingId || exportingFormat !== null) return;
    setExportingFormat(format);
    const safeSlug = (meetingTitle ?? '')
      .toLowerCase()
      .replace(/[^a-z0-9ąćęłńóśźż]+/gi, '-')
      .replace(/^-+|-+$/g, '')
      .slice(0, 48);

    try {
      await apiClient.exportTranscript(
        meetingId,
        format,
        safeSlug ? `${safeSlug}-transkrypcja` : undefined,
      );
      onNotify?.('success', `Pobrano transkrypcję .${format.toUpperCase()}`);
    } catch (err) {
      onNotify?.(
        'error',
        `Błąd eksportu transkrypcji .${format}`,
        err instanceof Error ? err.message : 'Nie udało się pobrać pliku.',
      );
    } finally {
      setExportingFormat(null);
    }
  };

  const highlightedSet = useMemo(() => new Set(highlightedCodes), [highlightedCodes]);

  const utteranceByCode = useMemo(() => {
    const map = new Map<string, Utterance>();
    for (const u of utterances) {
      map.set(u.utterance_code, u);
    }
    return map;
  }, [utterances]);

  const highlightedLabel = useMemo(
    () =>
      highlightedCodes
        .map((code) => {
          const u = utteranceByCode.get(code);
          return formatCitationLabel(code, u?.start_sec, u?.seq_index);
        })
        .join(', '),
    [highlightedCodes, utteranceByCode],
  );

  const speakers = useMemo(() => {
    const seen = new Set<string>();
    for (const u of utterances) {
      if (u.speaker) seen.add(u.speaker);
    }
    return Array.from(seen);
  }, [utterances]);

  const filteredUtterances = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return utterances.filter((u) => {
      if (speakerFilter !== 'ALL' && u.speaker !== speakerFilter) return false;
      if (!q) return true;
      return (
        u.text.toLowerCase().includes(q) ||
        u.speaker.toLowerCase().includes(q) ||
        u.utterance_code.toLowerCase().includes(q)
      );
    });
  }, [utterances, searchQuery, speakerFilter]);

  // Reset search/filter and auto-scroll ONLY when highlightTrigger explicitly increments
  // from clicking a citation chip in MinutesPane (never on local search/filter/utterance click).
  useEffect(() => {
    if (highlightTrigger === 0 || highlightTrigger === lastHandledTriggerRef.current) {
      return;
    }
    if (highlightedCodes.length === 0) {
      lastHandledTriggerRef.current = highlightTrigger;
      return;
    }

    const firstCode = highlightedCodes[0];
    const isVisible = filteredUtterances.some((u) => u.utterance_code === firstCode);
    if (!isVisible && (searchQuery || speakerFilter !== 'ALL')) {
      setSearchQuery('');
      setSpeakerFilter('ALL');
      // Keep lastHandledTriggerRef untouched so we scroll into view once filters clear
      return;
    }

    lastHandledTriggerRef.current = highlightTrigger;
    const targetEl = itemRefs.current.get(firstCode);
    if (targetEl) {
      targetEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  }, [highlightedCodes, highlightTrigger, filteredUtterances, searchQuery, speakerFilter]);

  const pulseClass =
    highlightTrigger > 0
      ? highlightTrigger % 2 === 1
        ? 'citation-highlight-pulse'
        : 'citation-highlight-pulse-alt'
      : 'citation-highlight-pulse';

  return (
    <div className="flex flex-col h-full bg-[var(--surface-subtle)]">
      {/* Pane Header & Search */}
      <div className="shrink-0 px-4 py-3 border-b border-[var(--border-strong)] bg-[var(--surface)] space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-baseline gap-2">
            <h3 className="font-mono text-[11px] font-semibold uppercase tracking-widest text-[var(--ink-secondary)]">
              Transkrypcja
            </h3>
            <span className="font-mono text-[11px] text-[var(--ink-muted)]">
              {filteredUtterances.length}/{utterances.length}
            </span>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {highlightedCodes.length > 0 && (
              <button
                type="button"
                onClick={onClearHighlight}
                className="citation-chip inline-flex items-center gap-1 px-2 py-0.5 font-mono text-[10px] font-semibold cursor-pointer"
              >
                <span>{highlightedLabel}</span>
                <X className="h-3 w-3" />
              </button>
            )}

            {meetingId && utterances.length > 0 && (
              <div className="inline-flex items-center rounded-[4px] border border-[var(--border-strong)] bg-[var(--surface)] overflow-hidden divide-x divide-[var(--border-strong)]">
                <button
                  type="button"
                  onClick={() => void handleExportTranscript('txt')}
                  disabled={exportingFormat !== null}
                  title="Pobierz transkrypcję jako .txt"
                  className="inline-flex items-center gap-1 px-2 py-0.5 font-mono text-[10px] font-medium text-[var(--ink-secondary)] hover:text-[var(--ink)] hover:bg-[var(--surface-hover)] disabled:opacity-45 transition cursor-pointer"
                >
                  {exportingFormat === 'txt' ? (
                    <Loader2 className="h-2.5 w-2.5 animate-spin" />
                  ) : (
                    <Download className="h-2.5 w-2.5" />
                  )}
                  <span>.txt</span>
                </button>
                <button
                  type="button"
                  onClick={() => void handleExportTranscript('vtt')}
                  disabled={exportingFormat !== null}
                  title="Pobierz transkrypcję z timestampami jako WebVTT (.vtt)"
                  className="inline-flex items-center gap-1 px-2 py-0.5 font-mono text-[10px] font-medium text-[var(--ink-secondary)] hover:text-[var(--ink)] hover:bg-[var(--surface-hover)] disabled:opacity-45 transition cursor-pointer"
                >
                  {exportingFormat === 'vtt' ? (
                    <Loader2 className="h-2.5 w-2.5 animate-spin" />
                  ) : (
                    <Download className="h-2.5 w-2.5" />
                  )}
                  <span>.vtt</span>
                </button>
              </div>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-[var(--ink-muted)]" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Szukaj w transkrypcji lub po mówcy..."
              aria-label="Szukaj w transkrypcji lub po mówcy"
              className="editorial-input w-full pl-8 pr-7 py-1.5 text-xs"
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery('')}
                className="absolute right-2 top-1/2 -translate-y-1/2 text-[var(--ink-muted)] hover:text-[var(--ink)] cursor-pointer"
                aria-label="Wyczyść wyszukiwanie"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          {speakers.length > 1 && (
            <div className="relative shrink-0">
              <Filter className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-[var(--ink-muted)]" />
              <select
                value={speakerFilter}
                onChange={(e) => setSpeakerFilter(e.target.value)}
                aria-label="Filtruj po mówcy"
                className="editorial-input pl-8 pr-5 py-1.5 text-xs font-medium cursor-pointer"
              >
                <option value="ALL">Wszyscy ({speakers.length})</option>
                {speakers.map((sp) => (
                  <option key={sp} value={sp}>
                    {sp}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>
      </div>

      {/* Utterance List */}
      <div className="flex-1 overflow-y-auto p-4 space-y-2">
        {filteredUtterances.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-16 text-center text-[var(--ink-muted)]">
            <p className="text-xs font-medium text-[var(--ink-secondary)]">
              Brak pasujących wypowiedzi
            </p>
            <p className="text-[11px] mt-1">Zmień frazę wyszukiwania lub wyczyść filtr mówcy.</p>
          </div>
        ) : (
          filteredUtterances.map((u) => {
            const isHighlighted = highlightedSet.has(u.utterance_code);
            const colors = getSpeakerColor(u.speaker);
            const timeLabel = formatCitationLabel(u.utterance_code, u.start_sec, u.seq_index);

            return (
              <div
                key={u.utterance_code}
                data-utterance-code={u.utterance_code}
                role={onSelectUtteranceCode ? 'button' : undefined}
                tabIndex={onSelectUtteranceCode ? 0 : undefined}
                ref={(el) => {
                  if (el) {
                    itemRefs.current.set(u.utterance_code, el);
                  } else {
                    itemRefs.current.delete(u.utterance_code);
                  }
                }}
                onClick={() => onSelectUtteranceCode?.(u.utterance_code)}
                onKeyDown={(e) => {
                  if (!onSelectUtteranceCode) return;
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onSelectUtteranceCode(u.utterance_code);
                  }
                }}
                className={`rounded-[4px] border p-3 transition-all duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                  onSelectUtteranceCode ? 'cursor-pointer' : ''
                } ${
                  isHighlighted
                    ? pulseClass
                    : 'border-[var(--border-strong)] bg-[var(--surface)] hover:bg-[var(--surface-hover)]/40'
                }`}
                style={
                  isHighlighted
                    ? {
                        borderColor: 'var(--accent)',
                        backgroundColor: 'var(--surface)',
                        boxShadow: 'inset 3px 0 0 var(--accent)',
                      }
                    : undefined
                }
              >
                <div className="flex items-center justify-between gap-2 mb-1.5">
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className={`h-5 w-5 rounded-[4px] flex items-center justify-center font-mono text-[10px] font-semibold shrink-0 border ${colors.bg} ${colors.text} ${colors.border}`}
                    >
                      {getSpeakerInitials(u.speaker)}
                    </span>
                    <span className="text-xs font-semibold text-[var(--ink)] truncate">
                      {u.speaker}
                    </span>
                  </div>
                  <span
                    className={`font-mono text-[10px] shrink-0 ${
                      isHighlighted
                        ? 'rounded-[4px] px-1.5 py-0.5 font-semibold'
                        : 'text-[var(--ink-muted)]'
                    }`}
                    style={
                      isHighlighted
                        ? {
                            backgroundColor: 'var(--accent)',
                            color: 'var(--accent-fg)',
                          }
                        : undefined
                    }
                  >
                    {timeLabel}
                  </span>
                </div>
                <p className="text-xs leading-relaxed text-[var(--ink-secondary)] whitespace-pre-wrap pl-7">
                  {highlightSearchMatch(u.text, searchQuery)}
                </p>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
});

function highlightSearchMatch(text: string, query: string) {
  const q = query.trim();
  if (!q) return text;
  const escaped = q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const parts = text.split(new RegExp(`(${escaped})`, 'gi'));
  return parts.map((part, idx) =>
    part.toLowerCase() === q.toLowerCase() ? (
      <mark
        key={idx}
        className="rounded-[1px] px-0.5 font-semibold"
        style={{
          backgroundColor: 'rgba(var(--accent-rgb), 0.22)',
          color: 'var(--ink)',
        }}
      >
        {part}
      </mark>
    ) : (
      <span key={idx}>{part}</span>
    ),
  );
}
