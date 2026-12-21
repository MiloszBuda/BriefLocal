import { useEffect, useMemo, useState } from 'react';
import {
  Clock,
  FolderOpen,
  Loader2,
  Plus,
  RefreshCw,
  Search,
  Trash2,
} from 'lucide-react';
import { apiClient } from '../api/client';
import type { MeetingSummary } from '../types/api';
import { formatDateTime, LANGUAGE_LABELS } from '../utils/format';

interface HistoryPageProps {
  onOpenMeeting: (meetingId: string, preferredRunId?: string) => Promise<void>;
  onNewMeeting: () => void;
  onMeetingDeleted?: (meetingId: string) => void;
  onNotify: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
  sidebarCollapsed: boolean;
}

export function HistoryPage({
  onOpenMeeting,
  onNewMeeting,
  onMeetingDeleted,
  onNotify,
  sidebarCollapsed,
}: HistoryPageProps) {
  const [meetings, setMeetings] = useState<MeetingSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [openingId, setOpeningId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [query, setQuery] = useState('');

  const loadMeetings = async () => {
    setLoading(true);
    try {
      const data = await apiClient.listMeetings();
      setMeetings(data);
    } catch (err) {
      onNotify(
        'error',
        'Nie udało się pobrać historii spotkań',
        err instanceof Error ? err.message : undefined,
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadMeetings();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return meetings;
    return meetings.filter(
      (m) =>
        m.title.toLowerCase().includes(q) ||
        (m.source_filename ?? '').toLowerCase().includes(q) ||
        m.source_format.toLowerCase().includes(q),
    );
  }, [meetings, query]);

  const handleOpen = async (meetingId: string, runId?: string) => {
    setOpeningId(meetingId);
    try {
      await onOpenMeeting(meetingId, runId);
    } finally {
      setOpeningId(null);
    }
  };

  const handleDelete = async (meetingId: string) => {
    setDeletingId(meetingId);
    try {
      await apiClient.deleteMeeting(meetingId);
      setMeetings((prev) => prev.filter((m) => m.id !== meetingId));
      setConfirmDeleteId(null);
      onMeetingDeleted?.(meetingId);
      onNotify('success', 'Usunięto spotkanie');
    } catch (err) {
      onNotify(
        'error',
        'Błąd usuwania spotkania',
        err instanceof Error ? err.message : undefined,
      );
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="h-screen overflow-y-auto">
      <div className={`page-shell py-9 space-y-6 ${sidebarCollapsed ? 'pt-14' : ''}`}>
        <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-[var(--border-strong)] pb-4">
          <div>
            <p className="font-mono text-[11px] font-semibold uppercase tracking-widest text-[var(--ink-secondary)]">
              Archiwum
            </p>
            <h2 className="mt-1 text-2xl font-semibold tracking-tight text-[var(--ink)]">
              Historia
            </h2>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void loadMeetings()}
              disabled={loading}
              className="btn-editorial-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium cursor-pointer"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              Odśwież
            </button>
            <button
              type="button"
              onClick={onNewMeeting}
              className="btn-editorial-primary inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold cursor-pointer"
            >
              <Plus className="h-3.5 w-3.5" />
              Nowe spotkanie
            </button>
          </div>
        </header>

        {/* Search */}
        <div className="relative max-w-md">
          <Search className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-[var(--ink-muted)]" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            aria-label="Szukaj spotkań po tytule lub nazwie pliku"
            placeholder="Szukaj po tytule lub nazwie pliku..."
            className="editorial-input w-full pl-9 pr-3 py-2 text-xs"
          />
        </div>

        {/* Table Card */}
        <div className="editorial-card overflow-hidden">
          {loading ? (
            <div className="flex flex-col items-center justify-center py-20 text-[var(--ink-muted)]">
              <Loader2 className="h-5 w-5 animate-spin mb-2" style={{ color: 'var(--accent)' }} />
              <p className="text-xs">Wczytywanie spotkań...</p>
            </div>
          ) : filtered.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-20 px-6 text-center">
              <p className="text-sm font-semibold text-[var(--ink)]">
                {meetings.length === 0
                  ? 'Brak zapisanych spotkań'
                  : 'Brak spotkań pasujących do wyszukiwania'}
              </p>
              <p className="mt-1 text-xs text-[var(--ink-muted)] max-w-sm">
                {meetings.length === 0
                  ? 'Dodaj pierwszą transkrypcję, aby wygenerować notatki ze spotkania.'
                  : 'Spróbuj użyć innej frazy.'}
              </p>
              {meetings.length === 0 && (
                <button
                  type="button"
                  onClick={onNewMeeting}
                  className="btn-editorial-primary mt-4 inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold cursor-pointer"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Nowe spotkanie
                </button>
              )}
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-[var(--border-strong)] bg-[var(--surface-subtle)] font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)]">
                    <th className="py-3 px-4">Spotkanie</th>
                    <th className="py-3 px-4">Format / Język</th>
                    <th className="py-3 px-4">Wygenerowane role</th>
                    <th className="py-3 px-4">Data</th>
                    <th className="py-3 px-4 text-right">Akcje</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)] text-xs">
                  {filtered.map((m) => (
                    <tr
                      key={m.id}
                      className="hover:bg-[var(--surface-subtle)]/70 transition"
                    >
                      <td className="py-3.5 px-4">
                        <button
                          type="button"
                          onClick={() => void handleOpen(m.id)}
                          className="text-left group cursor-pointer"
                        >
                          <p className="text-sm font-medium text-[var(--ink)] group-hover:underline underline-offset-4">
                            {m.title}
                          </p>
                          {m.source_filename && (
                            <p className="mt-0.5 text-[11px] font-mono text-[var(--ink-muted)] truncate max-w-xs">
                              {m.source_filename}
                            </p>
                          )}
                        </button>
                      </td>
                      <td className="py-3.5 px-4">
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <span className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10px] uppercase text-[var(--ink-secondary)]">
                            .{m.source_format}
                          </span>
                          <span className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--ink-secondary)]">
                            {LANGUAGE_LABELS[m.detected_language] ?? m.detected_language}
                          </span>
                        </div>
                      </td>
                      <td className="py-3.5 px-4">
                        {m.runs && m.runs.length > 0 ? (
                          <div className="flex items-center flex-wrap gap-1.5">
                            {m.runs.map((run) => (
                              <button
                                key={run.id}
                                type="button"
                                onClick={() => void handleOpen(m.id, run.id)}
                                className="rounded-[4px] border border-[var(--border-strong)] bg-[var(--surface)] hover:bg-[var(--cta-bg)] hover:text-[var(--cta-fg)] hover:border-[var(--cta-bg)] px-2 py-0.5 text-[11px] font-medium text-[var(--ink)] transition cursor-pointer"
                              >
                                {run.role_name}
                              </button>
                            ))}
                          </div>
                        ) : (
                          <span className="text-xs text-[var(--ink-muted)]">
                            {typeof m.run_count === 'number' && m.run_count > 0
                              ? `${m.run_count} ${m.run_count === 1 ? 'widok' : 'widoki'}`
                              : 'Brak'}
                          </span>
                        )}
                      </td>
                      <td className="py-3.5 px-4 whitespace-nowrap font-mono text-[11px] text-[var(--ink-muted)]">
                        <span className="inline-flex items-center gap-1.5">
                          <Clock className="h-3 w-3" />
                          {formatDateTime(m.created_at)}
                        </span>
                      </td>
                      <td className="py-3.5 px-4 text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => void handleOpen(m.id)}
                            disabled={openingId === m.id}
                            className="btn-editorial-secondary inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium cursor-pointer"
                          >
                            {openingId === m.id ? (
                              <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            ) : (
                              <FolderOpen className="h-3.5 w-3.5" />
                            )}
                            Otwórz
                          </button>

                          {confirmDeleteId === m.id ? (
                            <div className="inline-flex items-center gap-1">
                              <button
                                type="button"
                                onClick={() => void handleDelete(m.id)}
                                disabled={deletingId === m.id}
                                className="rounded-[4px] bg-rose-700 hover:bg-rose-800 px-2.5 py-1 text-xs font-semibold text-white transition cursor-pointer"
                              >
                                Usuń
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteId(null)}
                                className="btn-editorial-secondary px-2 py-1 text-xs cursor-pointer"
                              >
                                Anuluj
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteId(m.id)}
                              className="p-1.5 text-[var(--ink-muted)] hover:text-[var(--danger)] transition cursor-pointer"
                              title="Usuń spotkanie"
                              aria-label="Usuń spotkanie"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
