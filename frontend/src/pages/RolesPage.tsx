import { useEffect, useState, type FormEvent } from 'react';
import {
  Copy,
  Plus,
  RotateCcw,
  Save,
  Shield,
  Sliders,
  Trash2,
  Users,
} from 'lucide-react';
import { apiClient } from '../api/client';
import { TagInput } from '../components/TagInput';
import type {
  DetailLevel,
  FactType,
  RoleProfile,
  RoleProfilePayload,
} from '../types/api';
import { DETAIL_LEVEL_LABELS, FACT_TYPE_LABELS } from '../utils/format';

const ALL_FACT_TYPES: FactType[] = [
  'decision',
  'action_item',
  'risk',
  'open_question',
  'metric',
  'discussion_point',
];

const EMPTY_FORM: RoleProfilePayload = {
  name: '',
  focus_topics: [],
  deprioritize: [],
  always_include: ['decision', 'action_item', 'risk'],
  detail_level: 'medium',
  max_bullets: 12,
};

interface RolesPageProps {
  roles: RoleProfile[];
  onRolesChanged: (next: RoleProfile[]) => void;
  onNotify: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
}

export function RolesPage({ roles, onRolesChanged, onNotify }: RolesPageProps) {
  const [selectedId, setSelectedId] = useState<string | 'NEW'>(roles[0]?.id ?? 'NEW');
  const [form, setForm] = useState<RoleProfilePayload>(EMPTY_FORM);
  const [saving, setSaving] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [deleting, setDeleting] = useState(false);

  const selectedRole =
    selectedId === 'NEW' ? null : roles.find((r) => r.id === selectedId) ?? null;

  useEffect(() => {
    if (selectedId === 'NEW') {
      return;
    }
    const found = roles.find((r) => r.id === selectedId);
    if (found) {
      setForm({
        name: found.name,
        focus_topics: [...found.focus_topics],
        deprioritize: [...found.deprioritize],
        always_include: [...found.always_include],
        detail_level: found.detail_level,
        max_bullets: found.max_bullets,
      });
    } else if (roles.length > 0) {
      setSelectedId(roles[0].id);
    }
  }, [selectedId, roles]);

  const startNewRole = () => {
    setSelectedId('NEW');
    setForm({ ...EMPTY_FORM });
  };

  const duplicateSelected = () => {
    if (!selectedRole) return;
    setSelectedId('NEW');
    setForm({
      name: `${selectedRole.name} (kopia)`,
      focus_topics: [...selectedRole.focus_topics],
      deprioritize: [...selectedRole.deprioritize],
      always_include: [...selectedRole.always_include],
      detail_level: selectedRole.detail_level,
      max_bullets: selectedRole.max_bullets,
    });
  };

  const toggleAlwaysInclude = (ft: FactType) => {
    setForm((prev) => {
      const exists = prev.always_include.includes(ft);
      return {
        ...prev,
        always_include: exists
          ? prev.always_include.filter((item) => item !== ft)
          : [...prev.always_include, ft],
      };
    });
  };

  const handleSave = async (e: FormEvent) => {
    e.preventDefault();
    if (!form.name.trim()) {
      onNotify('error', 'Podaj nazwę profilu roli');
      return;
    }
    if (form.focus_topics.length === 0) {
      onNotify('error', 'Dodaj przynajmniej jeden temat w polu Fokus roli');
      return;
    }

    setSaving(true);
    try {
      const payload: RoleProfilePayload = {
        ...form,
        name: form.name.trim(),
      };

      if (selectedId === 'NEW') {
        const created = await apiClient.createRole(payload);
        const refreshed = await apiClient.listRoles();
        onRolesChanged(refreshed);
        setSelectedId(created.id);
        onNotify('success', `Utworzono profil roli „${created.name}”`);
      } else {
        const updated = await apiClient.updateRole(selectedId, payload);
        const refreshed = await apiClient.listRoles();
        onRolesChanged(refreshed);
        onNotify('success', `Zapisano zmiany w profilu „${updated.name}”`);
      }
    } catch (err) {
      onNotify(
        'error',
        'Nie udało się zapisać profilu roli',
        err instanceof Error ? err.message : undefined,
      );
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async () => {
    if (!selectedRole) return;
    setDeleting(true);
    try {
      await apiClient.deleteRole(selectedRole.id);
      const refreshed = await apiClient.listRoles();
      onRolesChanged(refreshed);
      setSelectedId(refreshed[0]?.id ?? 'NEW');
      onNotify('success', `Usunięto rolę „${selectedRole.name}”`);
    } catch (err) {
      onNotify(
        'error',
        'Nie udało się usunąć roli',
        err instanceof Error ? err.message : undefined,
      );
    } finally {
      setDeleting(false);
    }
  };

  const handleResetPresets = async () => {
    setResetting(true);
    try {
      const refreshed = await apiClient.resetRolePresets();
      onRolesChanged(refreshed);
      if (selectedId !== 'NEW' && !refreshed.some((r) => r.id === selectedId)) {
        setSelectedId(refreshed[0]?.id ?? 'NEW');
      }
      onNotify('success', 'Przywrócono 5 domyślnych presetów ról');
    } catch (err) {
      onNotify(
        'error',
        'Błąd przywracania presetów',
        err instanceof Error ? err.message : undefined,
      );
    } finally {
      setResetting(false);
    }
  };

  return (
    <div className="h-screen overflow-y-auto">
      <div className="max-w-6xl mx-auto py-8 px-6 space-y-6">
        {/* Header */}
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 text-indigo-600 dark:text-indigo-400 text-xs font-semibold mb-1">
              <Users className="h-4 w-4" />
              <span>Personalizacja scoringu i selekcji</span>
            </div>
            <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
              Profile ról
            </h2>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
              Konfiguruj wbudowane 5 presetów lub twórz własne role decydujące o wagach tematów,
              puli gwarantowanej i szczegółowości.
            </p>
          </div>
          <div className="flex items-center gap-2 flex-wrap">
            <button
              type="button"
              onClick={() => void handleResetPresets()}
              disabled={resetting}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-2 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 transition cursor-pointer disabled:opacity-50"
            >
              <RotateCcw className={`h-3.5 w-3.5 ${resetting ? 'animate-spin' : ''}`} />
              Przywróć presety
            </button>
            <button
              type="button"
              onClick={startNewRole}
              className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-700 px-3.5 py-2 text-xs font-semibold text-white shadow-xs transition cursor-pointer"
            >
              <Plus className="h-3.5 w-3.5" />
              Nowa rola
            </button>
          </div>
        </div>

        {/* Two Column Master-Detail */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Role List */}
          <div className="lg:col-span-4 space-y-2">
            {roles.map((role) => {
              const active = selectedId === role.id;
              return (
                <button
                  key={role.id}
                  type="button"
                  onClick={() => setSelectedId(role.id)}
                  className={`w-full text-left rounded-2xl border p-4 transition cursor-pointer ${
                    active
                      ? 'border-indigo-500 bg-indigo-50/70 dark:bg-indigo-950/40 ring-1 ring-indigo-500/30 shadow-xs'
                      : 'border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:border-slate-300 dark:hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-bold text-slate-900 dark:text-white truncate">
                      {role.name}
                    </span>
                    {role.is_preset ? (
                      <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 dark:bg-slate-800 px-1.5 py-0.5 text-[10px] font-semibold text-slate-600 dark:text-slate-300 shrink-0">
                        <Shield className="h-2.5 w-2.5" />
                        Preset
                      </span>
                    ) : (
                      <span className="rounded-md bg-indigo-100 dark:bg-indigo-950 px-1.5 py-0.5 text-[10px] font-semibold text-indigo-700 dark:text-indigo-300 shrink-0">
                        Własna
                      </span>
                    )}
                  </div>
                  <p className="mt-1.5 text-xs text-slate-500 dark:text-slate-400 line-clamp-2">
                    {role.focus_topics.join(' · ')}
                  </p>
                  <div className="mt-2.5 flex items-center gap-2 text-[11px] text-slate-400">
                    <span>Poziom: {DETAIL_LEVEL_LABELS[role.detail_level]}</span>
                    <span>·</span>
                    <span>Max: {role.max_bullets} pkt</span>
                  </div>
                </button>
              );
            })}

            {selectedId === 'NEW' && (
              <div className="rounded-2xl border border-dashed border-indigo-400 bg-indigo-50/50 dark:bg-indigo-950/30 p-4 text-xs font-semibold text-indigo-700 dark:text-indigo-300">
                + Tworzenie nowego profilu roli...
              </div>
            )}
          </div>

          {/* Editor Form */}
          <form
            onSubmit={handleSave}
            className="lg:col-span-8 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 shadow-xs space-y-5"
          >
            <div className="flex items-center justify-between gap-3 pb-4 border-b border-slate-100 dark:border-slate-800">
              <div className="flex items-center gap-2">
                <Sliders className="h-4 w-4 text-indigo-500" />
                <h3 className="text-base font-bold text-slate-900 dark:text-white">
                  {selectedId === 'NEW'
                    ? 'Nowy profil roli'
                    : `Edycja: ${selectedRole?.name ?? ''}`}
                </h3>
              </div>

              {selectedRole && (
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={duplicateSelected}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-700 px-2.5 py-1.5 text-xs font-medium text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 transition cursor-pointer"
                  >
                    <Copy className="h-3.5 w-3.5" />
                    Duplikuj
                  </button>
                  {!selectedRole.is_preset && (
                    <button
                      type="button"
                      onClick={() => void handleDelete()}
                      disabled={deleting}
                      className="inline-flex items-center gap-1 rounded-lg border border-rose-200 dark:border-rose-900 px-2.5 py-1.5 text-xs font-medium text-rose-600 dark:text-rose-400 hover:bg-rose-50 dark:hover:bg-rose-950/50 transition cursor-pointer"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                      Usuń
                    </button>
                  )}
                </div>
              )}
            </div>

            {/* Name */}
            <div>
              <label
                htmlFor="role-name"
                className="block text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400 mb-1.5"
              >
                Nazwa roli
              </label>
              <input
                id="role-name"
                type="text"
                required
                value={form.name}
                onChange={(e) => setForm({ ...form, name: e.target.value })}
                placeholder="np. Security Architect / QA Lead"
                className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-950 px-3.5 py-2.5 text-sm font-medium text-slate-900 dark:text-slate-100 focus:border-indigo-500 focus:bg-white dark:focus:bg-slate-950 focus:outline-none focus:ring-2 focus:ring-indigo-500/25"
              />
            </div>

            {/* Focus Topics */}
            <TagInput
              label="Tematy priorytetowe (focus_topics)"
              helperText="Embeddingi bge-m3 oraz scorer LLM premiują fakty powiązane z tymi tematami."
              tags={form.focus_topics}
              onChange={(focus_topics) => setForm({ ...form, focus_topics })}
              placeholder="np. architektura, API, wydajność, budżet..."
              variant="indigo"
            />

            {/* Deprioritize */}
            <TagInput
              label="Tematy obniżające wagę (deprioritize)"
              helperText="Tematy mniej istotne dla tej roli (obniżają role_relevance, nie usuwają globalnych decyzji)."
              tags={form.deprioritize}
              onChange={(deprioritize) => setForm({ ...form, deprioritize })}
              placeholder="np. mikroszczegóły CI, szczegóły sprzedażowe..."
              variant="slate"
            />

            {/* Always Include Checkboxes */}
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400">
                Pula gwarantowana globalnie (always_include)
              </label>
              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400 mb-2.5">
                Typy faktów o wysokiej ważności globalnej, które zawsze pojawią się w minutes mimo
                personalizacji.
              </p>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {ALL_FACT_TYPES.map((ft) => {
                  const checked = form.always_include.includes(ft);
                  return (
                    <label
                      key={ft}
                      className={`flex items-center gap-2 rounded-xl border px-3 py-2 text-xs font-medium transition cursor-pointer ${
                        checked
                          ? 'border-indigo-500 bg-indigo-50/70 dark:bg-indigo-950/50 text-indigo-800 dark:text-indigo-200'
                          : 'border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400 hover:bg-slate-50 dark:hover:bg-slate-800/60'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleAlwaysInclude(ft)}
                        className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                      />
                      <span>{FACT_TYPE_LABELS[ft]}</span>
                    </label>
                  );
                })}
              </div>
            </div>

            {/* Detail Level & Max Bullets */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2 border-t border-slate-100 dark:border-slate-800">
              <div>
                <label className="block text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400 mb-2">
                  Poziom szczegółowości
                </label>
                <div className="grid grid-cols-3 gap-1.5">
                  {(['low', 'medium', 'high'] as DetailLevel[]).map((lvl) => (
                    <button
                      key={lvl}
                      type="button"
                      onClick={() => setForm({ ...form, detail_level: lvl })}
                      className={`rounded-xl border px-2.5 py-2 text-xs font-semibold transition cursor-pointer ${
                        form.detail_level === lvl
                          ? 'border-indigo-500 bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300'
                          : 'border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400'
                      }`}
                    >
                      {lvl === 'low' ? 'Niski' : lvl === 'medium' ? 'Średni' : 'Wysoki'}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between mb-2">
                  <label
                    htmlFor="max-bullets"
                    className="text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400"
                  >
                    Limit punktów (max_bullets)
                  </label>
                  <span className="rounded-md bg-indigo-50 dark:bg-indigo-950 px-2 py-0.5 font-mono text-xs font-bold text-indigo-700 dark:text-indigo-300">
                    {form.max_bullets}
                  </span>
                </div>
                <input
                  id="max-bullets"
                  type="range"
                  min={5}
                  max={25}
                  value={form.max_bullets}
                  onChange={(e) => setForm({ ...form, max_bullets: Number(e.target.value) })}
                  className="w-full accent-indigo-600 cursor-pointer"
                />
                <div className="flex justify-between text-[10px] text-slate-400 mt-0.5">
                  <span>5 (Executive)</span>
                  <span>14 (Standard)</span>
                  <span>25 (Pełny)</span>
                </div>
              </div>
            </div>

            <div className="flex justify-end pt-3 border-t border-slate-100 dark:border-slate-800">
              <button
                type="submit"
                disabled={saving}
                className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 hover:bg-indigo-700 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition cursor-pointer disabled:opacity-50"
              >
                <Save className="h-4 w-4" />
                {saving
                  ? 'Zapisywanie...'
                  : selectedId === 'NEW'
                    ? 'Utwórz rolę'
                    : 'Zapisz zmiany'}
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}
