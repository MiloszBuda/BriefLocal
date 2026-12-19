import { useEffect, useMemo, useRef, useState } from 'react';
import { Filter, MessageSquareText, Search, Sparkles, X } from 'lucide-react';
import type { Utterance } from '../types/api';
import { formatTimestamp, getSpeakerColor, getSpeakerInitials } from '../utils/format';

interface TranscriptPaneProps {
  utterances: Utterance[];
  highlightedCodes: string[];
  highlightTrigger: number;
  onClearHighlight: () => void;
  onSelectUtteranceCode?: (code: string) => void;
}

export function TranscriptPane({
  utterances,
  highlightedCodes,
  highlightTrigger,
  onClearHighlight,
  onSelectUtteranceCode,
}: TranscriptPaneProps) {
  const [searchQuery, setSearchQuery] = useState('');
  const [speakerFilter, setSpeakerFilter] = useState<string>('ALL');
  const itemRefs = useRef<Map<string, HTMLDivElement>>(new Map());

  const highlightedSet = useMemo(() => new Set(highlightedCodes), [highlightedCodes]);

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

  // Auto-scroll to the first highlighted utterance when citation is clicked
  useEffect(() => {
    if (highlightedCodes.length === 0) return;

    // If search/speaker filter hides the target utterance, reset filter so user sees it
    const firstCode = highlightedCodes[0];
    const isVisible = filteredUtterances.some((u) => u.utterance_code === firstCode);
    if (!isVisible && (searchQuery || speakerFilter !== 'ALL')) {
      setSearchQuery('');
      setSpeakerFilter('ALL');
      return;
    }

    const targetEl = itemRefs.current.get(firstCode);
    if (targetEl) {
      targetEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  }, [highlightedCodes, highlightTrigger, filteredUtterances, searchQuery, speakerFilter]);

  return (
    <div className="flex flex-col h-full bg-slate-50/70 dark:bg-slate-950/60">
      {/* Pane Header & Search */}
      <div className="shrink-0 px-4 py-3 border-b border-slate-200/80 dark:border-slate-800 bg-white/95 dark:bg-slate-900/95 backdrop-blur-xs space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <MessageSquareText className="h-4 w-4 text-indigo-500" />
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Interaktywna transkrypcja
            </h3>
            <span className="rounded-full bg-slate-100 dark:bg-slate-800 px-2 py-0.5 text-[11px] font-semibold text-slate-600 dark:text-slate-300">
              {filteredUtterances.length}/{utterances.length}
            </span>
          </div>

          {highlightedCodes.length > 0 && (
            <button
              type="button"
              onClick={onClearHighlight}
              className="inline-flex items-center gap-1 rounded-full bg-indigo-100 dark:bg-indigo-950/80 border border-indigo-300 dark:border-indigo-700 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700 dark:text-indigo-300 hover:bg-indigo-200/80 dark:hover:bg-indigo-900 transition cursor-pointer"
            >
              <Sparkles className="h-3 w-3" />
              <span>Cytat: {highlightedCodes.join(', ')}</span>
              <X className="h-3 w-3 ml-0.5" />
            </button>
          )}
        </div>

        <div className="flex items-center gap-2">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-slate-400" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Szukaj w transkrypcji, po mówcy lub kodzie (np. U012)..."
              className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 pl-8 pr-7 py-1.5 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:border-indigo-500 focus:bg-white dark:focus:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery('')}
                className="absolute right-2 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-600 cursor-pointer"
                aria-label="Wyczyść wyszukiwanie"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          {speakers.length > 1 && (
            <div className="relative shrink-0">
              <Filter className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-slate-400" />
              <select
                value={speakerFilter}
                onChange={(e) => setSpeakerFilter(e.target.value)}
                aria-label="Filtruj po mówcy"
                className="rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 pl-8 pr-6 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 focus:border-indigo-500 focus:outline-none"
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
      <div className="flex-1 overflow-y-auto px-4 py-3 space-y-2.5">
        {filteredUtterances.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-16 text-center text-slate-400">
            <Search className="h-8 w-8 mb-2 opacity-40" />
            <p className="text-sm font-medium">Brak pasujących wypowiedzi</p>
            <p className="text-xs mt-0.5">Zmień frazę wyszukiwania lub wyczyść filtr mówcy.</p>
          </div>
        ) : (
          filteredUtterances.map((u) => {
            const isHighlighted = highlightedSet.has(u.utterance_code);
            const colors = getSpeakerColor(u.speaker);
            const ts = formatTimestamp(u.start_sec);

            return (
              <div
                key={u.utterance_code}
                ref={(el) => {
                  if (el) {
                    itemRefs.current.set(u.utterance_code, el);
                  } else {
                    itemRefs.current.delete(u.utterance_code);
                  }
                }}
                onClick={() => onSelectUtteranceCode?.(u.utterance_code)}
                className={`group rounded-xl border p-3 transition-all duration-200 ${
                  isHighlighted
                    ? 'border-indigo-500 bg-indigo-50/95 dark:bg-indigo-950/60 ring-2 ring-indigo-500/40 shadow-md citation-highlight-pulse'
                    : 'border-slate-200/80 dark:border-slate-800/90 bg-white dark:bg-slate-900/90 hover:border-slate-300 dark:hover:border-slate-700'
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-1.5">
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className={`h-6 w-6 rounded-full flex items-center justify-center text-[10px] font-bold shrink-0 border ${colors.bg} ${colors.text} ${colors.border}`}
                    >
                      {getSpeakerInitials(u.speaker)}
                    </span>
                    <span className="text-xs font-bold text-slate-900 dark:text-slate-100 truncate">
                      {u.speaker}
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    {ts && (
                      <span className="font-mono text-[11px] text-slate-400 dark:text-slate-500">
                        {ts}
                      </span>
                    )}
                    <span
                      className={`rounded-md px-1.5 py-0.5 font-mono text-[10px] font-bold ${
                        isHighlighted
                          ? 'bg-indigo-600 text-white'
                          : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                      }`}
                    >
                      {u.utterance_code}
                    </span>
                  </div>
                </div>
                <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300 whitespace-pre-wrap pl-8">
                  {highlightSearchMatch(u.text, searchQuery)}
                </p>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}

function highlightSearchMatch(text: string, query: string) {
  const q = query.trim();
  if (!q) return text;
  const escaped = q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const parts = text.split(new RegExp(`(${escaped})`, 'gi'));
  return parts.map((part, idx) =>
    part.toLowerCase() === q.toLowerCase() ? (
      <mark
        key={idx}
        className="rounded bg-amber-200 dark:bg-amber-700/70 px-0.5 text-slate-900 dark:text-white"
      >
        {part}
      </mark>
    ) : (
      <span key={idx}>{part}</span>
    ),
  );
}
