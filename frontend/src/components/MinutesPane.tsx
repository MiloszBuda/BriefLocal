import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  Calendar,
  Plus,
  RotateCcw,
  Save,
  Trash2,
  User,
  X,
} from 'lucide-react';
import type {
  ActionItem,
  BulletItem,
  FactType,
  MinutesDocument,
  Utterance,
} from '../types/api';
import {
  formatCitationLabel,
  formatScore,
  INCLUSION_REASON_LABELS,
  VERIFICATION_LABELS,
} from '../utils/format';

type BulletSectionKey = 'for_you' | 'decisions' | 'risks_and_questions' | 'other_topics';

interface MinutesPaneProps {
  document: MinutesDocument;
  utterances: Utterance[];
  editMode: boolean;
  showDetails: boolean;
  hasEditedVersion: boolean;
  savingEdits: boolean;
  activeHighlightedCodes: string[];
  onChangeDraft: (next: MinutesDocument) => void;
  onSaveEdits: () => void;
  onCancelEdits: () => void;
  onResetToAi: () => void;
  onClickCitations: (codes: string[]) => void;
}

function makeManualBullet(factType: FactType): BulletItem {
  return {
    id: `manual-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    text: '',
    fact_type: factType,
    topic_tags: [],
    utterance_codes: [],
    source_spans: [],
    global_importance: 0,
    role_relevance: 0,
    inclusion_reason: 'manual',
    verification_status: 'unverified',
    verification_note: 'Dodane ręcznie przez użytkownika',
    is_deep_scan: false,
  };
}

function makeManualActionItem(): ActionItem {
  return {
    ...makeManualBullet('action_item'),
    owner: '',
    task: '',
    deadline: '',
  };
}

export function MinutesPane({
  document: doc,
  utterances,
  editMode,
  showDetails,
  hasEditedVersion,
  savingEdits,
  activeHighlightedCodes,
  onChangeDraft,
  onSaveEdits,
  onCancelEdits,
  onResetToAi,
  onClickCitations,
}: MinutesPaneProps) {
  const [expandedScores, setExpandedScores] = useState<Record<string, boolean>>({});
  const activeSet = useMemo(() => new Set(activeHighlightedCodes), [activeHighlightedCodes]);

  const utteranceMap = useMemo(() => {
    const map = new Map<string, Utterance>();
    for (const u of utterances) {
      map.set(u.utterance_code, u);
    }
    return map;
  }, [utterances]);

  const toggleScore = (id: string) => {
    setExpandedScores((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const updateBulletText = (section: BulletSectionKey, id: string, text: string) => {
    onChangeDraft({
      ...doc,
      [section]: doc[section].map((item) => (item.id === id ? { ...item, text } : item)),
    });
  };

  const deleteBullet = (section: BulletSectionKey, id: string) => {
    onChangeDraft({
      ...doc,
      [section]: doc[section].filter((item) => item.id !== id),
    });
  };

  const addBullet = (section: BulletSectionKey, factType: FactType) => {
    onChangeDraft({
      ...doc,
      [section]: [...doc[section], makeManualBullet(factType)],
    });
  };

  const updateActionItem = (
    id: string,
    patch: Partial<Pick<ActionItem, 'owner' | 'task' | 'deadline' | 'text'>>,
  ) => {
    onChangeDraft({
      ...doc,
      action_items: doc.action_items.map((item) => {
        if (item.id !== id) return item;
        const next = { ...item, ...patch };
        if (patch.task !== undefined && patch.text === undefined) {
          next.text = patch.task;
        }
        return next;
      }),
    });
  };

  const deleteActionItem = (id: string) => {
    onChangeDraft({
      ...doc,
      action_items: doc.action_items.filter((item) => item.id !== id),
    });
  };

  const addActionItem = () => {
    onChangeDraft({
      ...doc,
      action_items: [...doc.action_items, makeManualActionItem()],
    });
  };

  return (
    <div className="flex flex-col h-full bg-[var(--surface)]">
      {/* Edit Mode Bar */}
      {editMode && (
        <div className="shrink-0 px-6 py-2.5 bg-[var(--surface-subtle)] border-b border-[var(--border-strong)] flex items-center justify-between gap-3 flex-wrap">
          <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--ink)] font-semibold">
            Tryb edycji dokumentu
          </span>
          <div className="flex items-center gap-2">
            {hasEditedVersion && (
              <button
                type="button"
                onClick={onResetToAi}
                disabled={savingEdits}
                className="btn-editorial-secondary inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Przywróć oryginał
              </button>
            )}
            <button
              type="button"
              onClick={onCancelEdits}
              disabled={savingEdits}
              className="btn-editorial-secondary inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
              Anuluj
            </button>
            <button
              type="button"
              onClick={onSaveEdits}
              disabled={savingEdits}
              className="btn-editorial-primary inline-flex items-center gap-1.5 px-3 py-1 text-xs font-semibold cursor-pointer"
            >
              <Save className="h-3.5 w-3.5" />
              {savingEdits ? 'Zapisywanie...' : 'Zapisz'}
            </button>
          </div>
        </div>
      )}

      {/* Editorial Document Body */}
      <div className="flex-1 overflow-y-auto px-7 py-6 space-y-8">
        {/* Executive Summary */}
        <section>
          <div className="flex items-baseline justify-between border-b border-[var(--border-strong)] pb-2 mb-3">
            <h3 className="font-mono text-[11px] font-semibold uppercase tracking-widest text-[var(--ink-secondary)]">
              Podsumowanie wykonawcze
            </h3>
            <span className="font-mono text-[11px] text-[var(--ink-muted)]">{doc.role_name}</span>
          </div>
          {editMode ? (
            <textarea
              rows={3}
              value={doc.executive_summary}
              onChange={(e) => onChangeDraft({ ...doc, executive_summary: e.target.value })}
              className="editorial-input w-full p-3 text-sm leading-relaxed"
            />
          ) : (
            <p className="text-sm leading-relaxed text-[var(--ink)]">
              {doc.executive_summary || 'Brak podsumowania wykonawczego.'}
            </p>
          )}
        </section>

        {/* For You [Role] */}
        <BulletSection
          title={`Dla Ciebie · ${doc.role_name}`}
          highlightLeft
          items={doc.for_you}
          emptyText="Brak punktów wyróżnionych specjalnie dla tej roli."
          editMode={editMode}
          showDetails={showDetails}
          utteranceMap={utteranceMap}
          activeHighlightedSet={activeSet}
          expandedScores={expandedScores}
          onToggleScore={toggleScore}
          onClickCitations={onClickCitations}
          onEditText={(id, text) => updateBulletText('for_you', id, text)}
          onDelete={(id) => deleteBullet('for_you', id)}
          onAdd={() => addBullet('for_you', 'discussion_point')}
        />

        {/* Decisions */}
        <BulletSection
          title="Decyzje"
          items={doc.decisions}
          emptyText="Nie odnotowano formalnych decyzji."
          editMode={editMode}
          showDetails={showDetails}
          utteranceMap={utteranceMap}
          activeHighlightedSet={activeSet}
          expandedScores={expandedScores}
          onToggleScore={toggleScore}
          onClickCitations={onClickCitations}
          onEditText={(id, text) => updateBulletText('decisions', id, text)}
          onDelete={(id) => deleteBullet('decisions', id)}
          onAdd={() => addBullet('decisions', 'decision')}
        />

        {/* Action Items */}
        <section>
          <div className="flex items-center justify-between border-b border-[var(--border-strong)] pb-2 mb-3">
            <div className="flex items-baseline gap-2.5">
              <h3 className="font-mono text-[11px] font-semibold uppercase tracking-widest text-[var(--ink-secondary)]">
                Zadania
              </h3>
              <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                {doc.action_items.length}
              </span>
            </div>
            {editMode && (
              <button
                type="button"
                onClick={addActionItem}
                className="btn-editorial-secondary inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium cursor-pointer"
              >
                <Plus className="h-3 w-3" />
                Dodaj zadanie
              </button>
            )}
          </div>

          {doc.action_items.length === 0 ? (
            <p className="py-2 text-xs text-[var(--ink-muted)] italic">
              Brak zidentyfikowanych zadań.
            </p>
          ) : (
            <div className="divide-y divide-[var(--border-subtle)] border-b border-[var(--border-subtle)]">
              {doc.action_items.map((item) => {
                const codes = getBulletCodes(item);
                const isSelected = codes.some((c) => activeSet.has(c));
                const scoreOpen = Boolean(expandedScores[item.id]);

                return (
                  <div
                    key={item.id}
                    tabIndex={!editMode && codes.length > 0 ? 0 : undefined}
                    onClick={() => !editMode && codes.length > 0 && onClickCitations(codes)}
                    onKeyDown={(e) => {
                      if (editMode || codes.length === 0 || e.target !== e.currentTarget) return;
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        onClickCitations(codes);
                      }
                    }}
                    className={`py-3 px-2 -mx-2 rounded-[4px] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                      editMode
                        ? ''
                        : isSelected
                          ? 'cursor-pointer'
                          : codes.length > 0
                            ? 'hover:bg-[var(--surface-subtle)] cursor-pointer'
                            : ''
                    }`}
                    style={
                      !editMode && isSelected
                        ? {
                            backgroundColor: 'rgba(var(--accent-rgb), 0.08)',
                            boxShadow: 'inset 2px 0 0 var(--accent)',
                          }
                        : undefined
                    }
                  >
                    {editMode ? (
                      <div className="space-y-2">
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                          <div>
                            <label className="block font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mb-0.5">
                              Właściciel
                            </label>
                            <input
                              type="text"
                              value={item.owner ?? ''}
                              onChange={(e) =>
                                updateActionItem(item.id, { owner: e.target.value })
                              }
                              placeholder="np. Marek"
                              className="editorial-input w-full px-2.5 py-1.5 text-xs"
                            />
                          </div>
                          <div>
                            <label className="block font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mb-0.5">
                              Termin
                            </label>
                            <input
                              type="text"
                              value={item.deadline ?? ''}
                              onChange={(e) =>
                                updateActionItem(item.id, { deadline: e.target.value })
                              }
                              placeholder="np. czwartek 10.10"
                              className="editorial-input w-full px-2.5 py-1.5 text-xs"
                            />
                          </div>
                        </div>
                        <div className="flex items-start gap-2">
                          <div className="flex-1">
                            <label className="block font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mb-0.5">
                              Zadanie
                            </label>
                            <textarea
                              rows={2}
                              value={item.task || item.text}
                              onChange={(e) =>
                                updateActionItem(item.id, {
                                  task: e.target.value,
                                  text: e.target.value,
                                })
                              }
                              placeholder="Opis zadania..."
                              className="editorial-input w-full px-2.5 py-1.5 text-xs"
                            />
                          </div>
                          <button
                            type="button"
                            onClick={() => deleteActionItem(item.id)}
                            className="mt-5 p-1.5 text-[var(--ink-muted)] hover:text-[var(--danger)] cursor-pointer"
                            title="Usuń zadanie"
                            aria-label="Usuń zadanie"
                          >
                            <Trash2 className="h-4 w-4" />
                          </button>
                        </div>
                      </div>
                    ) : (
                      <>
                        <div className="flex items-start justify-between gap-3">
                          <p className="text-sm font-medium text-[var(--ink)] leading-snug">
                            {item.task || item.text}
                          </p>
                          <DiscreetVerificationWarning
                            status={item.verification_status}
                            note={item.verification_note}
                          />
                        </div>

                        <div className="mt-1.5 flex items-center flex-wrap gap-3 text-xs text-[var(--ink-secondary)]">
                          <span className="inline-flex items-center gap-1">
                            <User className="h-3 w-3 text-[var(--ink-muted)]" />
                            <span>{item.owner || 'Nieprzypisane'}</span>
                          </span>
                          {item.deadline && (
                            <span className="inline-flex items-center gap-1 font-mono text-[11px]">
                              <Calendar className="h-3 w-3 text-[var(--ink-muted)]" />
                              <span>{item.deadline}</span>
                            </span>
                          )}
                          {showDetails && item.is_deep_scan && <DeepScanTag />}
                        </div>

                        <BulletMetaFooter
                          bullet={item}
                          utteranceMap={utteranceMap}
                          showDetails={showDetails}
                          scoreOpen={scoreOpen}
                          onToggleScore={() => toggleScore(item.id)}
                          onClickCitations={onClickCitations}
                        />
                      </>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Risks & Open Questions */}
        <BulletSection
          title="Ryzyka i pytania otwarte"
          items={doc.risks_and_questions}
          emptyText="Brak zgłoszonych ryzyk i pytań otwartych."
          editMode={editMode}
          showDetails={showDetails}
          utteranceMap={utteranceMap}
          activeHighlightedSet={activeSet}
          expandedScores={expandedScores}
          onToggleScore={toggleScore}
          onClickCitations={onClickCitations}
          onEditText={(id, text) => updateBulletText('risks_and_questions', id, text)}
          onDelete={(id) => deleteBullet('risks_and_questions', id)}
          onAdd={() => addBullet('risks_and_questions', 'risk')}
        />

        {/* Other Topics */}
        <BulletSection
          title="Pozostałe tematy"
          items={doc.other_topics}
          emptyText="Brak pozostałych wątków pobocznych."
          editMode={editMode}
          showDetails={showDetails}
          utteranceMap={utteranceMap}
          activeHighlightedSet={activeSet}
          expandedScores={expandedScores}
          onToggleScore={toggleScore}
          onClickCitations={onClickCitations}
          onEditText={(id, text) => updateBulletText('other_topics', id, text)}
          onDelete={(id) => deleteBullet('other_topics', id)}
          onAdd={() => addBullet('other_topics', 'discussion_point')}
        />
      </div>
    </div>
  );
}

interface BulletSectionProps {
  title: string;
  highlightLeft?: boolean;
  items: BulletItem[];
  emptyText: string;
  editMode: boolean;
  showDetails: boolean;
  utteranceMap: Map<string, Utterance>;
  activeHighlightedSet: Set<string>;
  expandedScores: Record<string, boolean>;
  onToggleScore: (id: string) => void;
  onClickCitations: (codes: string[]) => void;
  onEditText: (id: string, text: string) => void;
  onDelete: (id: string) => void;
  onAdd: () => void;
}

function BulletSection({
  title,
  highlightLeft,
  items,
  emptyText,
  editMode,
  showDetails,
  utteranceMap,
  activeHighlightedSet,
  expandedScores,
  onToggleScore,
  onClickCitations,
  onEditText,
  onDelete,
  onAdd,
}: BulletSectionProps) {
  return (
    <section>
      <div className="flex items-center justify-between border-b border-[var(--border-strong)] pb-2 mb-3">
        <div className="flex items-baseline gap-2.5">
          <h3 className="font-mono text-[11px] font-semibold uppercase tracking-widest text-[var(--ink-secondary)]">
            {title}
          </h3>
          <span className="font-mono text-[11px] text-[var(--ink-muted)]">{items.length}</span>
        </div>
        {editMode && (
          <button
            type="button"
            onClick={onAdd}
            className="btn-editorial-secondary inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium cursor-pointer"
          >
            <Plus className="h-3 w-3" />
            Dodaj punkt
          </button>
        )}
      </div>

      {items.length === 0 ? (
        <p className="py-2 text-xs text-[var(--ink-muted)] italic">{emptyText}</p>
      ) : (
        <div className="divide-y divide-[var(--border-subtle)] border-b border-[var(--border-subtle)]">
          {items.map((bullet) => {
            const codes = getBulletCodes(bullet);
            const isSelected = codes.some((c) => activeHighlightedSet.has(c));
            const scoreOpen = Boolean(expandedScores[bullet.id]);

            return (
              <div
                key={bullet.id}
                tabIndex={!editMode && codes.length > 0 ? 0 : undefined}
                onClick={() => !editMode && codes.length > 0 && onClickCitations(codes)}
                onKeyDown={(e) => {
                  if (editMode || codes.length === 0 || e.target !== e.currentTarget) return;
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onClickCitations(codes);
                  }
                }}
                className={`py-3 px-2.5 -mx-2.5 rounded-[4px] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                  editMode
                    ? ''
                    : isSelected
                      ? 'cursor-pointer'
                      : codes.length > 0
                        ? 'hover:bg-[var(--surface-subtle)] cursor-pointer'
                        : ''
                }`}
                style={
                  !editMode && isSelected
                    ? {
                        backgroundColor: 'rgba(var(--accent-rgb), 0.08)',
                        boxShadow: 'inset 2px 0 0 var(--accent)',
                      }
                    : !editMode && highlightLeft
                      ? { boxShadow: 'inset 2px 0 0 var(--border-strong)' }
                      : undefined
                }
              >
                {editMode ? (
                  <div className="flex items-start gap-2">
                    <textarea
                      rows={2}
                      value={bullet.text}
                      onChange={(e) => onEditText(bullet.id, e.target.value)}
                      placeholder="Treść punktu..."
                      className="editorial-input flex-1 px-2.5 py-1.5 text-sm"
                    />
                    <button
                      type="button"
                      onClick={() => onDelete(bullet.id)}
                      className="p-1.5 text-[var(--ink-muted)] hover:text-[var(--danger)] cursor-pointer"
                      title="Usuń punkt"
                      aria-label="Usuń punkt"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                ) : (
                  <>
                    <div className="flex items-start justify-between gap-3">
                      <p className="text-sm leading-relaxed text-[var(--ink)]">{bullet.text}</p>
                      <div className="flex items-center gap-1.5 shrink-0">
                        {showDetails && bullet.is_deep_scan && <DeepScanTag />}
                        <DiscreetVerificationWarning
                          status={bullet.verification_status}
                          note={bullet.verification_note}
                        />
                      </div>
                    </div>

                    <BulletMetaFooter
                      bullet={bullet}
                      utteranceMap={utteranceMap}
                      showDetails={showDetails}
                      scoreOpen={scoreOpen}
                      onToggleScore={() => onToggleScore(bullet.id)}
                      onClickCitations={onClickCitations}
                    />
                  </>
                )}
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}

function getBulletCodes(bullet: BulletItem): string[] {
  if (bullet.source_spans && bullet.source_spans.length > 0) {
    return Array.from(new Set(bullet.source_spans.map((s) => s.utterance_code)));
  }
  return bullet.utterance_codes ?? [];
}

function DeepScanTag() {
  return (
    <span
      className="rounded-[4px] border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-[var(--ink-secondary)]"
      title="Wykryte przez głębokie wyszukiwanie pod rolę"
    >
      Deep Scan
    </span>
  );
}

/**
 * Clean editorial document policy:
 * NEVER show green "Potwierdzone" badges.
 * Show a discreet warning tag ONLY when status is 'partial' or 'unsupported'.
 */
function DiscreetVerificationWarning({
  status,
  note,
}: {
  status: BulletItem['verification_status'];
  note: string | null;
}) {
  if (status !== 'partial' && status !== 'unsupported') {
    return null;
  }

  const meta = VERIFICATION_LABELS[status];
  const tooltip = note ? `${meta.label}: ${note}` : meta.description;

  const isUnsupported = status === 'unsupported';

  return (
    <span
      title={tooltip}
      className={`inline-flex items-center gap-1 rounded-[4px] border px-1.5 py-0.5 font-mono text-[10px] font-medium shrink-0 ${
        isUnsupported
          ? 'border-rose-600/40 bg-rose-500/10 text-rose-700 dark:text-rose-300'
          : 'border-amber-600/40 bg-amber-500/10 text-amber-800 dark:text-amber-300'
      }`}
    >
      <AlertTriangle className="h-3 w-3" />
      <span>{meta.short}</span>
    </span>
  );
}

function BulletMetaFooter({
  bullet,
  utteranceMap,
  showDetails,
  scoreOpen,
  onToggleScore,
  onClickCitations,
}: {
  bullet: BulletItem;
  utteranceMap: Map<string, Utterance>;
  showDetails: boolean;
  scoreOpen: boolean;
  onToggleScore: () => void;
  onClickCitations: (codes: string[]) => void;
}) {
  const spans = (() => {
    const raw =
      bullet.source_spans && bullet.source_spans.length > 0
        ? bullet.source_spans.map((s) => {
            const utt = utteranceMap.get(s.utterance_code);
            return {
              code: s.utterance_code,
              label: formatCitationLabel(
                s.utterance_code,
                s.start_sec ?? utt?.start_sec,
                utt?.seq_index,
              ),
              speaker: s.speaker || utt?.speaker || '',
            };
          })
        : (bullet.utterance_codes ?? []).map((code) => {
            const utt = utteranceMap.get(code);
            return {
              code,
              label: formatCitationLabel(code, utt?.start_sec, utt?.seq_index),
              speaker: utt?.speaker || '',
            };
          });

    const seen = new Set<string>();
    const deduped: typeof raw = [];
    for (const item of raw) {
      if (!seen.has(item.code)) {
        seen.add(item.code);
        deduped.push(item);
      }
    }
    return deduped;
  })();

  const hasWarningNote =
    Boolean(bullet.verification_note) &&
    (bullet.verification_status === 'partial' || bullet.verification_status === 'unsupported');

  const hasScores = showDetails && (bullet.global_importance > 0 || bullet.role_relevance > 0);

  if (spans.length === 0 && !hasScores && !hasWarningNote) {
    return null;
  }

  return (
    <div className="mt-2 space-y-2">
      <div className="flex items-center justify-between gap-2 flex-wrap">
        {/* Clickable Citation Chips — clean timestamp only (or #N if no timestamp) */}
        <div className="flex items-center flex-wrap gap-1.5">
          {spans.map((span) => {
            const detailSuffix = showDetails ? ` · ${span.code}` : '';
            const tooltip = span.speaker
              ? `Przejdź do wypowiedzi ${span.label} (${span.speaker})${detailSuffix}`
              : `Przejdź do wypowiedzi ${span.label}${detailSuffix}`;
            return (
              <button
                key={span.code}
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onClickCitations([span.code]);
                }}
                title={tooltip}
                className="citation-chip inline-flex items-center gap-1 px-1.5 py-0.5 font-mono text-[10px] font-semibold cursor-pointer"
              >
                <span>{span.label}</span>
              </button>
            );
          })}
        </div>

        {/* Score Pill — ONLY visible when Szczegóły is toggled ON */}
        {hasScores && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onToggleScore();
            }}
            className="rounded-[4px] border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-2 py-0.5 font-mono text-[10px] text-[var(--ink-secondary)] hover:text-[var(--ink)] transition cursor-pointer"
            title="Rozwiń szczegóły oceny"
          >
            G: {formatScore(bullet.global_importance)} · R: {formatScore(bullet.role_relevance)}
          </button>
        )}
      </div>

      {/* Expandable Score Breakdown (when Szczegóły ON & clicked) OR warning verification note */}
      {((showDetails && scoreOpen) || hasWarningNote) && (
        <div className="rounded-[4px] bg-[var(--surface-subtle)] border border-[var(--border-subtle)] p-2.5 text-[11px] space-y-2">
          {showDetails && scoreOpen && (
            <div className="grid grid-cols-2 gap-3">
              <div>
                <div className="flex justify-between text-[var(--ink-muted)] mb-1">
                  <span>Ważność globalna</span>
                  <span className="font-mono font-semibold text-[var(--ink)]">
                    {Math.round(bullet.global_importance * 100)}%
                  </span>
                </div>
                <div className="h-1 bg-[var(--border-subtle)] overflow-hidden">
                  <div
                    className="h-full"
                    style={{
                      width: `${Math.min(100, Math.round(bullet.global_importance * 100))}%`,
                      backgroundColor: 'var(--ink)',
                    }}
                  />
                </div>
              </div>
              <div>
                <div className="flex justify-between text-[var(--ink-muted)] mb-1">
                  <span>Dopasowanie do roli</span>
                  <span className="font-mono font-semibold text-[var(--ink)]">
                    {Math.round(bullet.role_relevance * 100)}%
                  </span>
                </div>
                <div className="h-1 bg-[var(--border-subtle)] overflow-hidden">
                  <div
                    className="h-full"
                    style={{
                      width: `${Math.min(100, Math.round(bullet.role_relevance * 100))}%`,
                      backgroundColor: 'var(--accent)',
                    }}
                  />
                </div>
              </div>
              <div className="col-span-2 flex items-center justify-between text-[var(--ink-muted)]">
                <span>
                  Źródło:{' '}
                  <strong className="text-[var(--ink)]">
                    {INCLUSION_REASON_LABELS[bullet.inclusion_reason] ?? bullet.inclusion_reason}
                  </strong>
                </span>
                {bullet.topic_tags.length > 0 && (
                  <span className="truncate font-mono text-[10px]">
                    {bullet.topic_tags.join(', ')}
                  </span>
                )}
              </div>
            </div>
          )}

          {bullet.verification_note && ((showDetails && scoreOpen) || hasWarningNote) && (
            <p className="text-[var(--ink-secondary)] leading-snug">
              <span className="font-semibold text-[var(--ink)]">Uwaga:</span>{' '}
              {bullet.verification_note}
            </p>
          )}
        </div>
      )}
    </div>
  );
}
