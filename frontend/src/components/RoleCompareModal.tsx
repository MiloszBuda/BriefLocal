import { useEffect, useMemo, useState } from 'react';
import { ArrowLeftRight, Calendar, Loader2, User, X } from 'lucide-react';
import { apiClient } from '../api/client';
import type {
  ActionItem,
  BulletItem,
  MeetingDetail,
  MinutesDocument,
  RoleComparisonResponse,
  RoleProfile,
  Utterance,
} from '../types/api';
import { formatCitationLabel, formatDateTime } from '../utils/format';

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
    if (!open) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [open, onClose]);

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

  const utteranceMap = useMemo(() => {
    const map = new Map<string, Utterance>();
    for (const u of meeting.utterances ?? []) {
      map.set(u.utterance_code, u);
    }
    return map;
  }, [meeting.utterances]);

  if (!open) return null;

  const runs = meeting.runs ?? [];
  const hasAtLeastTwoRuns = runs.length >= 2;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Porównanie 2 ról"
      onClick={onClose}
    >
      <div
        className="editorial-card w-full max-w-6xl h-[88vh] flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="shrink-0 px-5 py-3.5 border-b border-[var(--border-strong)] flex items-center justify-between gap-4">
          <div className="min-w-0">
            <h2 className="text-sm font-semibold text-[var(--ink)] truncate">
              Porównanie ról · {meeting.title}
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Zamknij porównanie"
            className="p-1 text-[var(--ink-muted)] hover:text-[var(--ink)] cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Selector Bar */}
        {hasAtLeastTwoRuns && (
          <div className="shrink-0 px-5 py-3 bg-[var(--surface-subtle)] border-b border-[var(--border-strong)] flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 flex-wrap">
              <select
                value={runAId}
                onChange={(e) => setRunAId(e.target.value)}
                aria-label="Perspektywa A"
                className="editorial-input px-2.5 py-1.5 text-xs font-medium cursor-pointer"
              >
                {runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    A: {r.role_name} ({formatDateTime(r.created_at)})
                  </option>
                ))}
              </select>

              <ArrowLeftRight className="h-3.5 w-3.5 text-[var(--ink-muted)]" />

              <select
                value={runBId}
                onChange={(e) => setRunBId(e.target.value)}
                aria-label="Perspektywa B"
                className="editorial-input px-2.5 py-1.5 text-xs font-medium cursor-pointer"
              >
                {runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    B: {r.role_name} ({formatDateTime(r.created_at)})
                  </option>
                ))}
              </select>
            </div>

            {comparison && (
              <div className="flex items-center gap-3 font-mono text-[11px] text-[var(--ink-secondary)]">
                <span>Wspólne cytaty: {comparison.shared_utterance_codes.length}</span>
                <span>·</span>
                <span>Tylko A: {comparison.only_a_bullets.length}</span>
                <span>·</span>
                <span>Tylko B: {comparison.only_b_bullets.length}</span>
              </div>
            )}
          </div>
        )}

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5 bg-[var(--surface-subtle)]">
          {!hasAtLeastTwoRuns ? (
            <div className="editorial-card max-w-md mx-auto my-12 p-6 text-center space-y-4">
              <div>
                <h3 className="text-sm font-semibold text-[var(--ink)]">
                  Wygeneruj drugą rolę do porównania
                </h3>
                <p className="mt-1 text-xs text-[var(--ink-muted)]">
                  To spotkanie ma obecnie tylko jeden widok roli. Wybierz drugą rolę, aby wygenerować
                  zestawienie obok siebie.
                </p>
              </div>
              <div className="flex items-center gap-2 justify-center">
                <select
                  value={quickRoleId}
                  onChange={(e) => setQuickRoleId(e.target.value)}
                  className="editorial-input px-3 py-1.5 text-xs font-medium"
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
                  className="btn-editorial-primary px-4 py-1.5 text-xs font-semibold cursor-pointer"
                >
                  Generuj
                </button>
              </div>
            </div>
          ) : runAId === runBId ? (
            <div className="text-center py-16 text-xs text-[var(--ink-muted)]">
              Wybierz dwa różne uruchomienia (A i B), aby zobaczyć porównanie obok siebie.
            </div>
          ) : loading ? (
            <div className="flex flex-col items-center justify-center py-20 text-[var(--ink-muted)]">
              <Loader2 className="h-5 w-5 animate-spin mb-2" style={{ color: 'var(--accent)' }} />
              <p className="text-xs">Ładowanie porównania...</p>
            </div>
          ) : error ? (
            <div
              className="editorial-card border-l-2 p-4 text-xs"
              style={{ borderLeftColor: 'var(--danger)', color: 'var(--danger)' }}
            >
              {error}
            </div>
          ) : comparison ? (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <CompareColumn
                side="A"
                roleName={comparison.run_a.role_name}
                doc={comparison.run_a.edited_minutes ?? comparison.run_a.generated_minutes}
                utteranceMap={utteranceMap}
                uniqueIds={onlyAIds}
                sharedCodes={sharedCodeSet}
              />
              <CompareColumn
                side="B"
                roleName={comparison.run_b.role_name}
                doc={comparison.run_b.edited_minutes ?? comparison.run_b.generated_minutes}
                utteranceMap={utteranceMap}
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
  utteranceMap,
  uniqueIds,
  sharedCodes,
}: {
  side: 'A' | 'B';
  roleName: string;
  doc: MinutesDocument;
  utteranceMap: Map<string, Utterance>;
  uniqueIds: Set<string>;
  sharedCodes: Set<string>;
}) {
  const sections: Array<{
    title: string;
    isActionItems?: boolean;
    bullets: Array<BulletItem | ActionItem>;
  }> = [
    { title: `Dla Ciebie · ${roleName}`, bullets: doc.for_you },
    { title: 'Decyzje', bullets: doc.decisions },
    { title: 'Zadania', isActionItems: true, bullets: doc.action_items },
    { title: 'Ryzyka i pytania', bullets: doc.risks_and_questions },
    { title: 'Pozostałe tematy', bullets: doc.other_topics },
  ];

  return (
    <div className="editorial-card overflow-hidden flex flex-col">
      <div className="px-4 py-3 border-b border-[var(--border-strong)] bg-[var(--surface)] flex items-baseline justify-between">
        <h3 className="text-sm font-semibold text-[var(--ink)]">{roleName}</h3>
        <span className="font-mono text-[10px] uppercase tracking-widest text-[var(--ink-muted)]">
          Perspektywa {side}
        </span>
      </div>

      <div className="p-4 space-y-5 bg-[var(--surface)] flex-1">
        <div className="border-b border-[var(--border-subtle)] pb-3">
          <p className="font-mono text-[10px] uppercase tracking-widest text-[var(--ink-muted)] mb-1">
            Podsumowanie
          </p>
          <p className="text-xs leading-relaxed text-[var(--ink)]">{doc.executive_summary}</p>
        </div>

        {sections.map((sec) => (
          <div key={sec.title}>
            <h4 className="font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)] mb-2">
              {sec.title} ({sec.bullets.length})
            </h4>
            {sec.bullets.length === 0 ? (
              <p className="text-xs text-[var(--ink-muted)] italic">Brak punktów.</p>
            ) : (
              <div className="space-y-1.5">
                {sec.bullets.map((b) => {
                  const isUnique = uniqueIds.has(b.id);
                  const bulletCodes =
                    b.source_spans && b.source_spans.length > 0
                      ? b.source_spans.map((s) => s.utterance_code)
                      : (b.utterance_codes ?? []);
                  const isShared =
                    !isUnique && bulletCodes.some((code) => sharedCodes.has(code));
                  const actionItem = sec.isActionItems ? (b as ActionItem) : null;
                  const primaryText = actionItem ? actionItem.task || actionItem.text : b.text;

                  return (
                    <div
                      key={b.id}
                      className="rounded-[4px] border border-[var(--border-subtle)] p-2.5 text-xs"
                      style={
                        isUnique
                          ? {
                              borderLeftWidth: '2px',
                              borderLeftColor: 'var(--accent)',
                              backgroundColor: 'rgba(var(--accent-rgb), 0.05)',
                            }
                          : undefined
                      }
                    >
                      <div className="flex items-start justify-between gap-2">
                        <p className="text-[var(--ink)] leading-snug font-medium">{primaryText}</p>
                        {isUnique ? (
                          <span
                            className="shrink-0 rounded-[4px] px-1.5 py-0.5 font-mono text-[10px] font-medium"
                            style={{
                              backgroundColor: 'rgba(var(--accent-rgb), 0.12)',
                              color: 'var(--accent)',
                            }}
                          >
                            Unikalne {side}
                          </span>
                        ) : isShared ? (
                          <span className="shrink-0 rounded-[4px] border border-[var(--border-strong)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--ink-muted)]">
                            Wspólne
                          </span>
                        ) : null}
                      </div>
                      {actionItem && (
                        <div className="mt-1.5 flex items-center flex-wrap gap-3 text-[11px] text-[var(--ink-secondary)]">
                          <span className="inline-flex items-center gap-1">
                            <User className="h-3 w-3 text-[var(--ink-muted)]" />
                            <span>{actionItem.owner || 'Nieprzypisane'}</span>
                          </span>
                          {actionItem.deadline && (
                            <span className="inline-flex items-center gap-1 font-mono text-[10px]">
                              <Calendar className="h-3 w-3 text-[var(--ink-muted)]" />
                              <span>{actionItem.deadline}</span>
                            </span>
                          )}
                        </div>
                      )}
                      {(() => {
                        const labels =
                          b.source_spans && b.source_spans.length > 0
                            ? b.source_spans.map((s) => {
                                const utt = utteranceMap.get(s.utterance_code);
                                return formatCitationLabel(
                                  s.utterance_code,
                                  s.start_sec ?? utt?.start_sec,
                                  utt?.seq_index,
                                );
                              })
                            : (b.utterance_codes ?? []).map((c) => {
                                const utt = utteranceMap.get(c);
                                return formatCitationLabel(c, utt?.start_sec, utt?.seq_index);
                              });
                        const uniqueLabels = Array.from(new Set(labels));
                        if (uniqueLabels.length === 0) return null;
                        return (
                          <div className="mt-1.5 flex items-center flex-wrap gap-1.5">
                            {uniqueLabels.map((lbl) => (
                              <span
                                key={lbl}
                                className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--ink-muted)]"
                              >
                                {lbl}
                              </span>
                            ))}
                          </div>
                        );
                      })()}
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
