import { useEffect, useMemo, useState } from 'react';
import {
  Clock,
  FileText,
  FolderOpen,
  Globe,
  History,
  Loader2,
  PlusCircle,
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
  onNotify: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
}

export function HistoryPage({
  onOpenMeeting,
  onNewMeeting,
  onNotify,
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
      onNotify('success', 'Usunięto spotkanie z lokalnej bazy');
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
      <div className="max-w-6xl mx-auto py-8 px-6 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 text-indigo-600 dark:text-indigo-400 text-xs font-semibold mb-1">
              <History className="h-4 w-4" />
              <span>Lokalna baza SQLite</span>
            </div>
            <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
              Historia spotkań
            </h2>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
              Przeglądaj zapisane transkrypcje, wygenerowane widoki ról i cache ekstrakcji.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void loadMeetings()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-2 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 transition cursor-pointer"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              Odśwież
            </button>
            <button
              type="button"
              onClick={onNewMeeting}
              className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-700 px-3.5 py-2 text-xs font-semibold text-white shadow-xs transition cursor-pointer"
            >
              <PlusCircle className="h-3.5 w-3.5" />
              Nowe spotkanie
            </button>
          </div>
        </div>

        {/* Search */}
        <div className="relative max-w-md">
          <Search className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-slate-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Szukaj spotkania po tytule lub nazwie pliku..."
            className="w-full rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 pl-9 pr-3 py-2.5 text-sm text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
          />
        </div>

        {/* Table Card */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-xs overflow-hidden">
          {loading ? (
            <div className="flex flex-col items-center justify-center py-20 text-slate-400">
              <Loader2 className="h-7 w-7 animate-spin text-indigo-500 mb-2" />
              <p className="text-xs font-medium">Wczytywanie spotkań...</p>
            </div>
          ) : filtered.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-20 px-6 text-center">
              <div className="h-12 w-12 rounded-2xl bg-slate-100 dark:bg-slate-800 flex items-center justify-center text-slate-400 mb-3">
                <FileText className="h-6 w-6" />
              </div>
              <p className="text-sm font-semibold text-slate-700 dark:text-slate-200">
                {meetings.length === 0
                  ? 'Brak zapisanych spotkań'
                  : 'Brak spotkań pasujących do wyszukiwania'}
              </p>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400 max-w-sm">
                {meetings.length === 0
                  ? 'Wgraj pierwszą transkrypcję, aby wygenerować spersonalizowane streszczenie.'
                  : 'Spróbuj użyć innej frazy.'}
              </p>
              {meetings.length === 0 && (
                <button
                  type="button"
                  onClick={onNewMeeting}
                  className="mt-4 inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-700 px-4 py-2 text-xs font-semibold text-white transition cursor-pointer"
                >
                  <PlusCircle className="h-4 w-4" />
                  Rozpocznij pierwsze spotkanie
                </button>
              )}
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/60 text-[11px] font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                    <th className="py-3 px-4">Spotkanie</th>
                    <th className="py-3 px-4">Format / Język</th>
                    <th className="py-3 px-4">Wygenerowane role</th>
                    <th className="py-3 px-4">Data dodania</th>
                    <th className="py-3 px-4 text-right">Akcje</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80 text-sm">
                  {filtered.map((m) => (
                    <tr
                      key={m.id}
                      className="hover:bg-slate-50/80 dark:hover:bg-slate-800/40 transition"
                    >
                      <td className="py-3.5 px-4">
                        <button
                          type="button"
                          onClick={() => void handleOpen(m.id)}
                          className="text-left group cursor-pointer"
                        >
                          <p className="font-semibold text-slate-900 dark:text-white group-hover:text-indigo-600 dark:group-hover:text-indigo-400">
                            {m.title}
                          </p>
                          {m.source_filename && (
                            <p className="text-xs font-mono text-slate-400 truncate max-w-xs">
                              {m.source_filename}
                            </p>
                          )}
                        </button>
                      </td>
                      <td className="py-3.5 px-4">
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <span className="rounded-md bg-slate-100 dark:bg-slate-800 px-2 py-0.5 font-mono text-[11px] font-semibold uppercase text-slate-600 dark:text-slate-300">
                            .{m.source_format}
                          </span>
                          <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 dark:bg-slate-800 px-2 py-0.5 text-[11px] text-slate-600 dark:text-slate-300">
                            <Globe className="h-3 w-3" />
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
                                className="rounded-full bg-indigo-50 dark:bg-indigo-950/60 border border-indigo-200/80 dark:border-indigo-800 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700 dark:text-indigo-300 hover:bg-indigo-600 hover:text-white transition cursor-pointer"
                              >
                                {run.role_name}
                              </button>
                            ))}
                          </div>
                        ) : (
                          <span className="text-xs text-slate-500 dark:text-slate-400">
                            {typeof m.run_count === 'number' && m.run_count > 0
                              ? `${m.run_count} ${m.run_count === 1 ? 'streszczenie' : 'streszczenia'}`
                              : 'Brak streszczeń'}
                          </span>
                        )}
                      </td>
                      <td className="py-3.5 px-4 whitespace-nowrap text-xs text-slate-500 dark:text-slate-400">
                        <span className="inline-flex items-center gap-1.5">
                          <Clock className="h-3.5 w-3.5" />
                          {formatDateTime(m.created_at)}
                        </span>
                      </td>
                      <td className="py-3.5 px-4 text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => void handleOpen(m.id)}
                            disabled={openingId === m.id}
                            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-50 dark:bg-indigo-950/60 hover:bg-indigo-600 text-indigo-700 dark:text-indigo-300 hover:text-white px-3 py-1.5 text-xs font-semibold transition cursor-pointer disabled:opacity-50"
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
                                className="rounded-lg bg-rose-600 hover:bg-rose-700 px-2.5 py-1.5 text-xs font-semibold text-white transition cursor-pointer"
                              >
                                Potwierdź
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteId(null)}
                                className="rounded-lg border border-slate-200 dark:border-slate-700 px-2 py-1.5 text-xs text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
                              >
                                Anuluj
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteId(m.id)}
                              className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/50 transition cursor-pointer"
                              title="Usuń spotkanie"
                            >
                              <Trash2 className="h-4 w-4" />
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
