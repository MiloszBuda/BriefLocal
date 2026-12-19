import { useEffect, useMemo, useState } from 'react';
import {
  ArrowLeftRight,
  CheckCircle2,
  GitCompare,
  Loader2,
  Sparkles,
  Users,
  X,
} from 'lucide-react';
import { apiClient } from '../api/client';
import type {
  BulletItem,
  MeetingDetail,
  MinutesDocument,
  RoleComparisonResponse,
  RoleProfile,
} from '../types/api';
import { formatDateTime, formatScore } from '../utils/format';

interface RoleCompareModalProps {
  open: boolean;
  onClose: () => void;
  meeting: MeetingDetail;
  roles: RoleProfile[];
  currentRunId: string;
  onGenerateSecondRole: (roleId: string) => void;
}

export function RoleCompareModal({
  open,
  onClose,
  meeting,
  roles,
  currentRunId,
  onGenerateSecondRole,
}: RoleCompareModalProps) {
  const [runAId, setRunAId] = useState<string>(currentRunId);
  const [runBId, setRunBId] = useState<string>('');
  const [comparison, setComparison] = useState<RoleComparisonResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [quickRoleId, setQuickRoleId] = useState<string>('');

  // Initialize run A & B whenever modal opens or runs change
  useEffect(() => {
    if (!open) return;
    const runs = meeting.runs ?? [];
    setRunAId(currentRunId || runs[0]?.id || '');
    const other = runs.find((r) => r.id !== (currentRunId || runs[0]?.id));
    setRunBId(other?.id || '');

    const existingRoleIds = new Set(runs.map((r) => r.role_profile_id));
    const missingRole = roles.find((r) => !existingRoleIds.has(r.id)) ?? roles[0];
    setQuickRoleId(missingRole?.id ?? '');
  }, [open, meeting.runs, currentRunId, roles]);

  useEffect(() => {
    if (!open || !runAId || !runBId || runAId === runBId) {
      setComparison(null);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError(null);

    apiClient
      .compareRuns(meeting.id, runAId, runBId)
      .then((res) => {
        if (!cancelled) setComparison(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Nie udało się porównać widoków.');
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [open, meeting.id, runAId, runBId]);

  const sharedCodeSet = useMemo(
    () => new Set(comparison?.shared_utterance_codes ?? []),
    [comparison],
  );
  const onlyAIds = useMemo(
    () => new Set((comparison?.only_a_bullets ?? []).map((b) => b.id)),
    [comparison],
  );
  const onlyBIds = useMemo(
    () => new Set((comparison?.only_b_bullets ?? []).map((b) => b.id)),
    [comparison],
  );

  if (!open) return null;

  const runs = meeting.runs ?? [];
  const hasAtLeastTwoRuns = runs.length >= 2;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 backdrop-blur-xs p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Porównanie 2 ról obok siebie"
    >
      <div className="w-full max-w-6xl h-[88vh] flex flex-col rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-2xl overflow-hidden">
        {/* Header */}
        <div className="shrink-0 px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="h-9 w-9 rounded-xl bg-indigo-50 dark:bg-indigo-950/60 flex items-center justify-center text-indigo-600 dark:text-indigo-400 shrink-0">
              <GitCompare className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <h2 className="text-base font-bold text-slate-900 dark:text-white truncate">
                Porównanie perspektyw 2 ról (Side-by-Side)
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 truncate">
                {meeting.title} · Wspólne ustalenia globalne vs priorytety specyficzne dla roli
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Selector Bar */}
        {hasAtLeastTwoRuns ? (
          <div className="shrink-0 px-5 py-3 bg-slate-50 dark:bg-slate-950/60 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 flex-wrap flex-1">
              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full bg-indigo-500" />
                <select
                  value={runAId}
                  onChange={(e) => setRunAId(e.target.value)}
                  className="rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-800 dark:text-slate-100 focus:border-indigo-500 focus:outline-none"
                >
                  {runs.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.role_name} ({formatDateTime(r.created_at)})
                    </option>
                  ))}
                </select>
              </div>

              <ArrowLeftRight className="h-4 w-4 text-slate-400" />

              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full bg-violet-500" />
                <select
                  value={runBId}
                  onChange={(e) => setRunBId(e.target.value)}
                  className="rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-800 dark:text-slate-100 focus:border-indigo-500 focus:outline-none"
                >
                  {runs.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.role_name} ({formatDateTime(r.created_at)})
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {comparison && (
              <div className="flex items-center gap-2 text-xs">
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 dark:bg-emerald-950/60 border border-emerald-200 dark:border-emerald-800 px-2.5 py-0.5 font-semibold text-emerald-700 dark:text-emerald-300">
                  <CheckCircle2 className="h-3 w-3" />
                  Wspólne cytaty: {comparison.shared_utterance_codes.length}
                </span>
                <span className="inline-flex items-center gap-1 rounded-full bg-indigo-50 dark:bg-indigo-950/60 border border-indigo-200 dark:border-indigo-800 px-2.5 py-0.5 font-semibold text-indigo-700 dark:text-indigo-300">
                  Tylko A: {comparison.only_a_bullets.length}
                </span>
                <span className="inline-flex items-center gap-1 rounded-full bg-violet-50 dark:bg-violet-950/60 border border-violet-200 dark:border-violet-800 px-2.5 py-0.5 font-semibold text-violet-700 dark:text-violet-300">
                  Tylko B: {comparison.only_b_bullets.length}
                </span>
              </div>
            )}
          </div>
        ) : null}

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5">
          {!hasAtLeastTwoRuns ? (
            <div className="max-w-md mx-auto my-12 text-center space-y-4">
              <div className="h-12 w-12 rounded-2xl bg-indigo-50 dark:bg-indigo-950/70 text-indigo-600 dark:text-indigo-400 flex items-center justify-center mx-auto">
                <Users className="h-6 w-6" />
              </div>
              <div>
                <h3 className="text-base font-bold text-slate-900 dark:text-white">
                  Wygeneruj drugą rolę do porównania
                </h3>
                <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                  To spotkanie ma obecnie tylko 1 wygenerowany widok roli. Wybierz drugą rolę —
                  dzięki cache faktów w SQLite generowanie zajmie tylko kilka sekund!
                </p>
              </div>
              <div className="flex items-center gap-2 justify-center">
                <select
                  value={quickRoleId}
                  onChange={(e) => setQuickRoleId(e.target.value)}
                  className="rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-xs font-semibold text-slate-800 dark:text-slate-100"
                >
                  {roles.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.name}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={() => {
                    if (quickRoleId) {
                      onClose();
                      onGenerateSecondRole(quickRoleId);
                    }
                  }}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-700 px-4 py-2 text-xs font-semibold text-white transition cursor-pointer"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  Generuj (z cache)
                </button>
              </div>
            </div>
          ) : runAId === runBId ? (
            <div className="text-center py-16 text-sm text-slate-500 dark:text-slate-400">
              Wybierz dwa różne uruchomienia (A i B), aby zobaczyć porównanie obok siebie.
            </div>
          ) : loading ? (
            <div className="flex flex-col items-center justify-center py-20 text-slate-400">
              <Loader2 className="h-7 w-7 animate-spin text-indigo-500 mb-2" />
              <p className="text-xs font-medium">Ładowanie porównania ról...</p>
            </div>
          ) : error ? (
            <div className="rounded-xl border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/40 p-4 text-sm text-rose-700 dark:text-rose-300">
              {error}
            </div>
          ) : comparison ? (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <CompareColumn
                side="A"
                roleName={comparison.run_a.role_name}
                doc={comparison.run_a.edited_minutes ?? comparison.run_a.generated_minutes}
                uniqueIds={onlyAIds}
                sharedCodes={sharedCodeSet}
              />
              <CompareColumn
                side="B"
                roleName={comparison.run_b.role_name}
                doc={comparison.run_b.edited_minutes ?? comparison.run_b.generated_minutes}
                uniqueIds={onlyBIds}
                sharedCodes={sharedCodeSet}
              />
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}

function CompareColumn({
  side,
  roleName,
  doc,
  uniqueIds,
  sharedCodes,
}: {
  side: 'A' | 'B';
  roleName: string;
  doc: MinutesDocument;
  uniqueIds: Set<string>;
  sharedCodes: Set<string>;
}) {
  const accentHeader =
    side === 'A'
      ? 'border-indigo-200 dark:border-indigo-800/80 bg-indigo-50/70 dark:bg-indigo-950/40 text-indigo-900 dark:text-indigo-200'
      : 'border-violet-200 dark:border-violet-800/80 bg-violet-50/70 dark:bg-violet-950/40 text-violet-900 dark:text-violet-200';

  const uniqueBadge =
    side === 'A'
      ? 'bg-indigo-100 text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300 border-indigo-200 dark:border-indigo-800'
      : 'bg-violet-100 text-violet-700 dark:bg-violet-950 dark:text-violet-300 border-violet-200 dark:border-violet-800';

  const sections: Array<{ title: string; bullets: BulletItem[] }> = [
    { title: `Dla Ciebie (${roleName})`, bullets: doc.for_you },
    { title: 'Decyzje', bullets: doc.decisions },
    { title: 'Zadania (Action Items)', bullets: doc.action_items },
    { title: 'Ryzyka i pytania otwarte', bullets: doc.risks_and_questions },
    { title: 'Pozostałe tematy', bullets: doc.other_topics },
  ];

  return (
    <div className="rounded-2xl border border-slate-200 dark:border-slate-800 overflow-hidden flex flex-col">
      <div className={`px-4 py-3 border-b ${accentHeader}`}>
        <span className="text-[10px] font-bold uppercase tracking-wider opacity-75">
          Perspektywa {side}
        </span>
        <h3 className="text-sm font-bold">{roleName}</h3>
      </div>

      <div className="p-4 space-y-4 bg-white dark:bg-slate-900 flex-1">
        <div className="rounded-xl bg-slate-50 dark:bg-slate-950/60 border border-slate-200/70 dark:border-slate-800 p-3">
          <p className="text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-1">
            Podsumowanie wykonawcze
          </p>
          <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
            {doc.executive_summary}
          </p>
        </div>

        {sections.map((sec) => (
          <div key={sec.title}>
            <h4 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">
              {sec.title} ({sec.bullets.length})
            </h4>
            {sec.bullets.length === 0 ? (
              <p className="text-xs text-slate-400 italic">Brak punktów.</p>
            ) : (
              <div className="space-y-2">
                {sec.bullets.map((b) => {
                  const isUnique = uniqueIds.has(b.id);
                  const isShared =
                    !isUnique &&
                    (b.utterance_codes ?? []).some((code) => sharedCodes.has(code));

                  return (
                    <div
                      key={b.id}
                      className={`rounded-xl border p-2.5 text-xs ${
                        isUnique
                          ? side === 'A'
                            ? 'border-indigo-300 dark:border-indigo-800 bg-indigo-50/40 dark:bg-indigo-950/25'
                            : 'border-violet-300 dark:border-violet-800 bg-violet-50/40 dark:bg-violet-950/25'
                          : isShared
                            ? 'border-emerald-200/80 dark:border-emerald-900/70 bg-emerald-50/25 dark:bg-emerald-950/15'
                            : 'border-slate-200 dark:border-slate-800'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <p className="text-slate-800 dark:text-slate-200 leading-snug">{b.text}</p>
                        {isUnique ? (
                          <span
                            className={`shrink-0 rounded-full border px-1.5 py-0.5 text-[10px] font-semibold ${uniqueBadge}`}
                          >
                            Unikalne {side}
                          </span>
                        ) : isShared ? (
                          <span className="shrink-0 rounded-full border border-emerald-200 dark:border-emerald-800 bg-emerald-50 dark:bg-emerald-950/60 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-700 dark:text-emerald-300">
                            Wspólne
                          </span>
                        ) : null}
                      </div>
                      <div className="mt-1.5 flex items-center justify-between gap-2 text-[10px] font-mono text-slate-400">
                        <span>{(b.utterance_codes ?? []).map((c) => `[${c}]`).join(' ')}</span>
                        <span>
                          G:{formatScore(b.global_importance)} · R:{formatScore(b.role_relevance)}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
