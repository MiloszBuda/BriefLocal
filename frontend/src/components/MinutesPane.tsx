import { useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  Calendar,
  CheckCircle2,
  CheckSquare,
  Compass,
  Gavel,
  HelpCircle,
  Info,
  Layers,
  Plus,
  RotateCcw,
  Save,
  SearchCode,
  ShieldAlert,
  Sparkles,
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
  formatScore,
  formatTimestamp,
  INCLUSION_REASON_LABELS,
  VERIFICATION_LABELS,
} from '../utils/format';

type BulletSectionKey = 'for_you' | 'decisions' | 'risks_and_questions' | 'other_topics';

interface MinutesPaneProps {
  document: MinutesDocument;
  utterances: Utterance[];
  editMode: boolean;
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
  const activeSet = new Set(activeHighlightedCodes);

  const utteranceMap = new Map<string, Utterance>();
  for (const u of utterances) {
    utteranceMap.set(u.utterance_code, u);
  }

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
    <div className="flex flex-col h-full bg-white dark:bg-slate-900">
      {/* Edit Mode Action Bar */}
      {editMode && (
        <div className="shrink-0 px-5 py-2.5 bg-indigo-50 dark:bg-indigo-950/60 border-b border-indigo-200 dark:border-indigo-800/80 flex items-center justify-between gap-3 flex-wrap">
          <div className="flex items-center gap-2 text-xs font-semibold text-indigo-800 dark:text-indigo-200">
            <Sparkles className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
            <span>Tryb ręcznej edycji — zmiany zapisywane są w bazie SQLite</span>
          </div>
          <div className="flex items-center gap-2">
            {hasEditedVersion && (
              <button
                type="button"
                onClick={onResetToAi}
                disabled={savingEdits}
                className="inline-flex items-center gap-1 rounded-lg border border-amber-300 dark:border-amber-700 bg-white dark:bg-slate-900 px-2.5 py-1.5 text-xs font-semibold text-amber-700 dark:text-amber-300 hover:bg-amber-50 dark:hover:bg-amber-950/50 transition cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Przywróć wersję AI
              </button>
            )}
            <button
              type="button"
              onClick={onCancelEdits}
              disabled={savingEdits}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-2.5 py-1.5 text-xs font-semibold text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 transition cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
              Anuluj
            </button>
            <button
              type="button"
              onClick={onSaveEdits}
              disabled={savingEdits}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-700 px-3 py-1.5 text-xs font-semibold text-white shadow-xs transition cursor-pointer disabled:opacity-50"
            >
              <Save className="h-3.5 w-3.5" />
              {savingEdits ? 'Zapisywanie...' : 'Zapisz zmiany'}
            </button>
          </div>
        </div>
      )}

      {/* Scrollable Minutes Content */}
      <div className="flex-1 overflow-y-auto px-6 py-5 space-y-6">
        {/* 1. Executive Summary */}
        <section className="rounded-2xl border border-slate-200/90 dark:border-slate-800 bg-gradient-to-br from-slate-50/90 to-white dark:from-slate-800/50 dark:to-slate-900 p-4">
          <div className="flex items-center gap-2 mb-2">
            <Compass className="h-4 w-4 text-indigo-500" />
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
              1. Podsumowanie wykonawcze
            </h3>
          </div>
          {editMode ? (
            <textarea
              rows={3}
              value={doc.executive_summary}
              onChange={(e) => onChangeDraft({ ...doc, executive_summary: e.target.value })}
              className="w-full rounded-xl border border-indigo-300 dark:border-indigo-700 bg-white dark:bg-slate-950 p-2.5 text-sm leading-relaxed text-slate-800 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500/30"
            />
          ) : (
            <p className="text-sm leading-relaxed text-slate-700 dark:text-slate-300">
              {doc.executive_summary || 'Brak podsumowania wykonawczego.'}
            </p>
          )}
        </section>

        {/* 2. For You [Role] */}
        <BulletSection
          number={2}
          title={`Dla Ciebie (${doc.role_name})`}
          accent="indigo"
          icon={Sparkles}
          items={doc.for_you}
          emptyText="Brak punktów wyróżnionych specjalnie dla tej roli."
          editMode={editMode}
          utteranceMap={utteranceMap}
          activeHighlightedSet={activeSet}
          expandedScores={expandedScores}
          onToggleScore={toggleScore}
          onClickCitations={onClickCitations}
          onEditText={(id, text) => updateBulletText('for_you', id, text)}
          onDelete={(id) => deleteBullet('for_you', id)}
          onAdd={() => addBullet('for_you', 'discussion_point')}
        />

        {/* 3. Decisions */}
        <BulletSection
          number={3}
          title="Decyzje"
          accent="emerald"
          icon={Gavel}
          items={doc.decisions}
          emptyText="Nie odnotowano formalnych decyzji."
          editMode={editMode}
          utteranceMap={utteranceMap}
          activeHighlightedSet={activeSet}
          expandedScores={expandedScores}
          onToggleScore={toggleScore}
          onClickCitations={onClickCitations}
          onEditText={(id, text) => updateBulletText('decisions', id, text)}
          onDelete={(id) => deleteBullet('decisions', id)}
          onAdd={() => addBullet('decisions', 'decision')}
        />

        {/* 4. Action Items */}
        <section>
          <div className="flex items-center justify-between gap-2 mb-3">
            <div className="flex items-center gap-2">
              <CheckSquare className="h-4 w-4 text-blue-500" />
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
                4. Zadania (Action Items)
              </h3>
              <span className="rounded-full bg-slate-100 dark:bg-slate-800 px-2 py-0.5 text-[11px] font-semibold text-slate-600 dark:text-slate-300">
                {doc.action_items.length}
              </span>
            </div>
            {editMode && (
              <button
                type="button"
                onClick={addActionItem}
                className="inline-flex items-center gap-1 rounded-lg bg-indigo-50 dark:bg-indigo-950/60 px-2.5 py-1 text-xs font-semibold text-indigo-700 dark:text-indigo-300 hover:bg-indigo-100 dark:hover:bg-indigo-900 transition cursor-pointer"
              >
                <Plus className="h-3.5 w-3.5" />
                Dodaj zadanie
              </button>
            )}
          </div>

          {doc.action_items.length === 0 ? (
            <p className="rounded-xl border border-dashed border-slate-200 dark:border-slate-800 px-4 py-3 text-xs text-slate-400 italic">
              Brak zidentyfikowanych zadań do wykonania.
            </p>
          ) : (
            <div className="space-y-2.5">
              {doc.action_items.map((item) => {
                const codes = getBulletCodes(item);
                const isSelected = codes.some((c) => activeSet.has(c));
                const scoreOpen = Boolean(expandedScores[item.id]);

                return (
                  <div
                    key={item.id}
                    onClick={() => !editMode && codes.length > 0 && onClickCitations(codes)}
                    className={`rounded-xl border p-3.5 transition ${
                      editMode
                        ? 'border-indigo-200 dark:border-indigo-800 bg-indigo-50/20 dark:bg-indigo-950/20'
                        : isSelected
                          ? 'border-indigo-500 bg-indigo-50/50 dark:bg-indigo-950/40 ring-1 ring-indigo-500/30 cursor-pointer'
                          : 'border-slate-200/90 dark:border-slate-800 bg-white dark:bg-slate-900/80 hover:border-indigo-300 dark:hover:border-indigo-700 cursor-pointer'
                    }`}
                  >
                    {editMode ? (
                      <div className="space-y-2">
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                          <div>
                            <label className="block text-[10px] font-semibold uppercase text-slate-500 mb-0.5">
                              Właściciel (Kto)
                            </label>
                            <input
                              type="text"
                              value={item.owner ?? ''}
                              onChange={(e) =>
                                updateActionItem(item.id, { owner: e.target.value })
                              }
                              placeholder="np. Marek"
                              className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-xs text-slate-900 dark:text-slate-100 focus:border-indigo-500 focus:outline-none"
                            />
                          </div>
                          <div>
                            <label className="block text-[10px] font-semibold uppercase text-slate-500 mb-0.5">
                              Termin (Kiedy)
                            </label>
                            <input
                              type="text"
                              value={item.deadline ?? ''}
                              onChange={(e) =>
                                updateActionItem(item.id, { deadline: e.target.value })
                              }
                              placeholder="np. czwartek 10.10"
                              className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-xs text-slate-900 dark:text-slate-100 focus:border-indigo-500 focus:outline-none"
                            />
                          </div>
                        </div>
                        <div className="flex items-start gap-2">
                          <div className="flex-1">
                            <label className="block text-[10px] font-semibold uppercase text-slate-500 mb-0.5">
                              Zadanie (Co)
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
                              className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-xs text-slate-900 dark:text-slate-100 focus:border-indigo-500 focus:outline-none"
                            />
                          </div>
                          <button
                            type="button"
                            onClick={() => deleteActionItem(item.id)}
                            className="mt-5 rounded-lg p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/60 cursor-pointer"
                            title="Usuń zadanie"
                          >
                            <Trash2 className="h-4 w-4" />
                          </button>
                        </div>
                      </div>
                    ) : (
                      <>
                        <div className="flex items-start justify-between gap-2">
                          <p className="text-sm font-medium text-slate-900 dark:text-slate-100 leading-snug">
                            {item.task || item.text}
                          </p>
                          <VerificationBadge
                            status={item.verification_status}
                            note={item.verification_note}
                          />
                        </div>
                        <div className="mt-2 flex items-center flex-wrap gap-2 text-xs">
                          <span className="inline-flex items-center gap-1 rounded-md bg-blue-50 dark:bg-blue-950/50 border border-blue-200/70 dark:border-blue-800/70 px-2 py-0.5 font-medium text-blue-700 dark:text-blue-300">
                            <User className="h-3 w-3" />
                            {item.owner || 'Nieprzypisane'}
                          </span>
                          {item.deadline && (
                            <span className="inline-flex items-center gap-1 rounded-md bg-amber-50 dark:bg-amber-950/50 border border-amber-200/70 dark:border-amber-800/70 px-2 py-0.5 font-medium text-amber-700 dark:text-amber-300">
                              <Calendar className="h-3 w-3" />
                              {item.deadline}
                            </span>
                          )}
                          {item.is_deep_scan && <DeepScanPill />}
                        </div>
                        <BulletMetaFooter
                          bullet={item}
                          utteranceMap={utteranceMap}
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

        {/* 5. Risks & Open Questions */}
        <BulletSection
          number={5}
          title="Ryzyka i pytania otwarte"
          accent="amber"
          icon={AlertTriangle}
          items={doc.risks_and_questions}
          emptyText="Brak zgłoszonych ryzyk i pytań otwartych."
          editMode={editMode}
          utteranceMap={utteranceMap}
          activeHighlightedSet={activeSet}
          expandedScores={expandedScores}
          onToggleScore={toggleScore}
          onClickCitations={onClickCitations}
          onEditText={(id, text) => updateBulletText('risks_and_questions', id, text)}
          onDelete={(id) => deleteBullet('risks_and_questions', id)}
          onAdd={() => addBullet('risks_and_questions', 'risk')}
        />

        {/* 6. Other Topics */}
        <BulletSection
          number={6}
          title="Pozostałe tematy"
          accent="slate"
          icon={Layers}
          items={doc.other_topics}
          emptyText="Brak pozostałych wątków pobocznych."
          editMode={editMode}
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
  number: number;
  title: string;
  accent: 'indigo' | 'emerald' | 'amber' | 'slate';
  icon: typeof Sparkles;
  items: BulletItem[];
  emptyText: string;
  editMode: boolean;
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
  number,
  title,
  accent,
  icon: Icon,
  items,
  emptyText,
  editMode,
  utteranceMap,
  activeHighlightedSet,
  expandedScores,
  onToggleScore,
  onClickCitations,
  onEditText,
  onDelete,
  onAdd,
}: BulletSectionProps) {
  const iconColor =
    accent === 'indigo'
      ? 'text-indigo-500'
      : accent === 'emerald'
        ? 'text-emerald-500'
        : accent === 'amber'
          ? 'text-amber-500'
          : 'text-slate-500';

  const cardAccentBorder =
    accent === 'indigo'
      ? 'border-l-4 border-l-indigo-500'
      : accent === 'emerald'
        ? 'border-l-4 border-l-emerald-500'
        : accent === 'amber'
          ? 'border-l-4 border-l-amber-500'
          : '';

  return (
    <section>
      <div className="flex items-center justify-between gap-2 mb-3">
        <div className="flex items-center gap-2">
          <Icon className={`h-4 w-4 ${iconColor}`} />
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
            {number}. {title}
          </h3>
          <span className="rounded-full bg-slate-100 dark:bg-slate-800 px-2 py-0.5 text-[11px] font-semibold text-slate-600 dark:text-slate-300">
            {items.length}
          </span>
        </div>
        {editMode && (
          <button
            type="button"
            onClick={onAdd}
            className="inline-flex items-center gap-1 rounded-lg bg-indigo-50 dark:bg-indigo-950/60 px-2.5 py-1 text-xs font-semibold text-indigo-700 dark:text-indigo-300 hover:bg-indigo-100 dark:hover:bg-indigo-900 transition cursor-pointer"
          >
            <Plus className="h-3.5 w-3.5" />
            Dodaj punkt
          </button>
        )}
      </div>

      {items.length === 0 ? (
        <p className="rounded-xl border border-dashed border-slate-200 dark:border-slate-800 px-4 py-3 text-xs text-slate-400 italic">
          {emptyText}
        </p>
      ) : (
        <div className="space-y-2.5">
          {items.map((bullet) => {
            const codes = getBulletCodes(bullet);
            const isSelected = codes.some((c) => activeHighlightedSet.has(c));
            const scoreOpen = Boolean(expandedScores[bullet.id]);

            return (
              <div
                key={bullet.id}
                onClick={() => !editMode && codes.length > 0 && onClickCitations(codes)}
                className={`group rounded-xl border p-3.5 transition ${cardAccentBorder} ${
                  editMode
                    ? 'border-indigo-200 dark:border-indigo-800 bg-indigo-50/20 dark:bg-indigo-950/20'
                    : isSelected
                      ? 'border-indigo-500 bg-indigo-50/50 dark:bg-indigo-950/40 ring-1 ring-indigo-500/30 cursor-pointer'
                      : 'border-slate-200/90 dark:border-slate-800 bg-white dark:bg-slate-900/80 hover:border-indigo-300 dark:hover:border-indigo-700 cursor-pointer'
                }`}
              >
                {editMode ? (
                  <div className="flex items-start gap-2">
                    <textarea
                      rows={2}
                      value={bullet.text}
                      onChange={(e) => onEditText(bullet.id, e.target.value)}
                      placeholder="Treść punktu..."
                      className="flex-1 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-sm text-slate-900 dark:text-slate-100 focus:border-indigo-500 focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => onDelete(bullet.id)}
                      className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/60 cursor-pointer"
                      title="Usuń punkt"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                ) : (
                  <>
                    <div className="flex items-start justify-between gap-3">
                      <p className="text-sm leading-relaxed text-slate-800 dark:text-slate-100">
                        {bullet.text}
                      </p>
                      <div className="flex items-center gap-1.5 shrink-0">
                        {bullet.is_deep_scan && <DeepScanPill />}
                        <VerificationBadge
                          status={bullet.verification_status}
                          note={bullet.verification_note}
                        />
                      </div>
                    </div>

                    <BulletMetaFooter
                      bullet={bullet}
                      utteranceMap={utteranceMap}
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

function DeepScanPill() {
  return (
    <span
      className="inline-flex items-center gap-1 rounded-full bg-violet-100 dark:bg-violet-950/70 border border-violet-200 dark:border-violet-800 px-2 py-0.5 text-[10px] font-bold text-violet-700 dark:text-violet-300"
      title="Wykryte przez Role Deep Scan jako niszowy wątek ważny dla tej roli"
    >
      <SearchCode className="h-3 w-3" />
      Deep Scan
    </span>
  );
}

function VerificationBadge({
  status,
  note,
}: {
  status: BulletItem['verification_status'];
  note: string | null;
}) {
  const meta = VERIFICATION_LABELS[status] ?? VERIFICATION_LABELS.unverified;
  const tooltip = note ? `${meta.label}: ${note}` : meta.description;

  if (status === 'supported') {
    return (
      <span
        title={tooltip}
        className="inline-flex items-center gap-1 rounded-full bg-emerald-50 dark:bg-emerald-950/60 border border-emerald-200 dark:border-emerald-800/80 px-2 py-0.5 text-[10px] font-semibold text-emerald-700 dark:text-emerald-300 shrink-0"
      >
        <CheckCircle2 className="h-3 w-3" />
        {meta.short}
      </span>
    );
  }
  if (status === 'partial') {
    return (
      <span
        title={tooltip}
        className="inline-flex items-center gap-1 rounded-full bg-amber-50 dark:bg-amber-950/60 border border-amber-200 dark:border-amber-800/80 px-2 py-0.5 text-[10px] font-semibold text-amber-700 dark:text-amber-300 shrink-0"
      >
        <HelpCircle className="h-3 w-3" />
        {meta.short}
      </span>
    );
  }
  if (status === 'unsupported') {
    return (
      <span
        title={tooltip}
        className="inline-flex items-center gap-1 rounded-full bg-rose-50 dark:bg-rose-950/60 border border-rose-200 dark:border-rose-800/80 px-2 py-0.5 text-[10px] font-semibold text-rose-700 dark:text-rose-300 shrink-0"
      >
        <ShieldAlert className="h-3 w-3" />
        {meta.short}
      </span>
    );
  }
  return (
    <span
      title={tooltip}
      className="inline-flex items-center gap-1 rounded-full bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 px-2 py-0.5 text-[10px] font-medium text-slate-500 dark:text-slate-400 shrink-0"
    >
      <Info className="h-3 w-3" />
      {meta.short}
    </span>
  );
}

function BulletMetaFooter({
  bullet,
  utteranceMap,
  scoreOpen,
  onToggleScore,
  onClickCitations,
}: {
  bullet: BulletItem;
  utteranceMap: Map<string, Utterance>;
  scoreOpen: boolean;
  onToggleScore: () => void;
  onClickCitations: (codes: string[]) => void;
}) {
  const spans =
    bullet.source_spans && bullet.source_spans.length > 0
      ? bullet.source_spans.map((s) => ({
          code: s.utterance_code,
          ts: formatTimestamp(s.start_sec ?? utteranceMap.get(s.utterance_code)?.start_sec),
          speaker: s.speaker || utteranceMap.get(s.utterance_code)?.speaker || '',
        }))
      : (bullet.utterance_codes ?? []).map((code) => ({
          code,
          ts: formatTimestamp(utteranceMap.get(code)?.start_sec),
          speaker: utteranceMap.get(code)?.speaker || '',
        }));

  return (
    <div className="mt-2.5 space-y-2">
      <div className="flex items-center justify-between gap-2 flex-wrap">
        {/* Clickable Citation Chips */}
        <div className="flex items-center flex-wrap gap-1.5">
          {spans.map((span) => (
            <button
              key={span.code}
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onClickCitations([span.code]);
              }}
              title={
                span.speaker
                  ? `Przejdź do wypowiedzi ${span.code} (${span.speaker})`
                  : `Przejdź do wypowiedzi ${span.code}`
              }
              className="inline-flex items-center gap-1 rounded-md border border-indigo-200/80 dark:border-indigo-800/80 bg-indigo-50/70 dark:bg-indigo-950/50 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-700 dark:text-indigo-300 hover:bg-indigo-600 hover:text-white hover:border-indigo-600 transition cursor-pointer"
            >
              <span>[{span.code}]</span>
              {span.ts && <span className="opacity-75 font-normal">{span.ts}</span>}
            </button>
          ))}
        </div>

        {/* Score Pill Toggle */}
        {(bullet.global_importance > 0 || bullet.role_relevance > 0) && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onToggleScore();
            }}
            className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/80 px-2 py-0.5 text-[10px] font-mono font-medium text-slate-600 dark:text-slate-300 hover:border-indigo-400 hover:text-indigo-600 dark:hover:text-indigo-300 transition cursor-pointer"
            title="Pokaż szczegóły scoringu"
          >
            <BarChart3 className="h-3 w-3 text-indigo-500" />
            <span>
              Global: {formatScore(bullet.global_importance)} | Rola:{' '}
              {formatScore(bullet.role_relevance)}
            </span>
          </button>
        )}
      </div>

      {/* Expandable Score Breakdown & Verification Note */}
      {(scoreOpen || (bullet.verification_status !== 'supported' && bullet.verification_note)) && (
        <div className="rounded-lg bg-slate-50 dark:bg-slate-950/60 border border-slate-200/70 dark:border-slate-800 p-2.5 text-[11px] space-y-1.5">
          {scoreOpen && (
            <div className="grid grid-cols-2 gap-3">
              <div>
                <div className="flex justify-between text-slate-500 dark:text-slate-400 mb-0.5">
                  <span>Ważność globalna</span>
                  <span className="font-mono font-semibold text-slate-700 dark:text-slate-200">
                    {Math.round(bullet.global_importance * 100)}%
                  </span>
                </div>
                <div className="h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-emerald-500"
                    style={{ width: `${Math.min(100, Math.round(bullet.global_importance * 100))}%` }}
                  />
                </div>
              </div>
              <div>
                <div className="flex justify-between text-slate-500 dark:text-slate-400 mb-0.5">
                  <span>Dopasowanie do roli</span>
                  <span className="font-mono font-semibold text-slate-700 dark:text-slate-200">
                    {Math.round(bullet.role_relevance * 100)}%
                  </span>
                </div>
                <div className="h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-indigo-500"
                    style={{ width: `${Math.min(100, Math.round(bullet.role_relevance * 100))}%` }}
                  />
                </div>
              </div>
              <div className="col-span-2 flex items-center justify-between text-slate-500 dark:text-slate-400">
                <span>
                  Źródło selekcji:{' '}
                  <strong className="text-slate-700 dark:text-slate-200">
                    {INCLUSION_REASON_LABELS[bullet.inclusion_reason] ?? bullet.inclusion_reason}
                  </strong>
                </span>
                {bullet.topic_tags.length > 0 && (
                  <span className="truncate">Tagi: {bullet.topic_tags.join(', ')}</span>
                )}
              </div>
            </div>
          )}

          {bullet.verification_note &&
            (scoreOpen ||
              bullet.verification_status === 'partial' ||
              bullet.verification_status === 'unsupported') && (
              <p className="text-slate-600 dark:text-slate-300 leading-snug">
                <span className="font-semibold">Notatka weryfikacji:</span>{' '}
                {bullet.verification_note}
              </p>
            )}
        </div>
      )}
    </div>
  );
}
