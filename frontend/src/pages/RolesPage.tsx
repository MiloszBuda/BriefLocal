import { useEffect, useState, type FormEvent } from 'react';
import { Copy, Plus, RotateCcw, Save, Trash2 } from 'lucide-react';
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
  sidebarCollapsed: boolean;
}

export function RolesPage({
  roles,
  onRolesChanged,
  onNotify,
  sidebarCollapsed,
}: RolesPageProps) {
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
      onNotify('error', 'Dodaj przynajmniej jeden temat priorytetowy');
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
        onNotify('success', `Utworzono profil „${created.name}”`);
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
      onNotify('success', 'Przywrócono domyślne profile ról');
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
      <div className={`page-shell py-9 space-y-6 ${sidebarCollapsed ? 'pt-14' : ''}`}>
        {/* Header */}
        <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-[var(--border-strong)] pb-4">
          <div>
            <p className="font-mono text-[11px] font-semibold uppercase tracking-widest text-[var(--ink-secondary)]">
              Personalizacja
            </p>
            <h2 className="mt-1 text-2xl font-semibold tracking-tight text-[var(--ink)]">
              Profile ról
            </h2>
          </div>
          <div className="flex items-center gap-2 flex-wrap">
            <button
              type="button"
              onClick={() => void handleResetPresets()}
              disabled={resetting}
              className="btn-editorial-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium cursor-pointer"
            >
              <RotateCcw className={`h-3.5 w-3.5 ${resetting ? 'animate-spin' : ''}`} />
              Przywróć domyślne
            </button>
            <button
              type="button"
              onClick={startNewRole}
              className="btn-editorial-primary inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold cursor-pointer"
            >
              <Plus className="h-3.5 w-3.5" />
              Nowa rola
            </button>
          </div>
        </header>

        {/* Master-Detail */}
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
                  className="editorial-card w-full text-left p-3.5 transition cursor-pointer hover:bg-[var(--surface-hover)]/40"
                  style={
                    active
                      ? {
                          borderLeftWidth: '3px',
                          borderLeftColor: 'var(--accent)',
                        }
                      : undefined
                  }
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-[var(--ink)] truncate">
                      {role.name}
                    </span>
                    <span className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10px] uppercase text-[var(--ink-muted)] shrink-0">
                      {role.is_preset ? 'Preset' : 'Własna'}
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs text-[var(--ink-secondary)] line-clamp-2">
                    {role.focus_topics.join(' · ')}
                  </p>
                  <div className="mt-2 font-mono text-[10px] text-[var(--ink-muted)]">
                    {DETAIL_LEVEL_LABELS[role.detail_level]} · max {role.max_bullets} pkt
                  </div>
                </button>
              );
            })}

            {selectedId === 'NEW' && (
              <div
                className="editorial-card border-dashed p-3.5 text-xs font-medium text-[var(--ink)]"
                style={{ borderLeftWidth: '3px', borderLeftColor: 'var(--accent)' }}
              >
                + Nowy profil roli
              </div>
            )}
          </div>

          {/* Editor Form */}
          <form onSubmit={handleSave} className="lg:col-span-8 editorial-card p-6 space-y-5">
            <div className="flex items-center justify-between gap-3 pb-4 border-b border-[var(--border-subtle)]">
              <h3 className="text-sm font-semibold uppercase tracking-wider text-[var(--ink)]">
                {selectedId === 'NEW'
                  ? 'Nowy profil roli'
                  : `Edycja: ${selectedRole?.name ?? ''}`}
              </h3>

              {selectedRole && (
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={duplicateSelected}
                    className="btn-editorial-secondary inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium cursor-pointer"
                  >
                    <Copy className="h-3.5 w-3.5" />
                    Duplikuj
                  </button>
                  {!selectedRole.is_preset && (
                    <button
                      type="button"
                      onClick={() => void handleDelete()}
                      disabled={deleting}
                      className="btn-editorial-secondary inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-rose-700 dark:text-rose-400 cursor-pointer"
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
                className="block font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)] mb-1.5"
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
                className="editorial-input w-full px-3 py-2 text-sm font-medium"
              />
            </div>

            {/* Focus Topics */}
            <TagInput
              label="Tematy priorytetowe"
              helperText="Fakty powiązane z tymi tematami są wyróżniane w podsumowaniu dla tej roli."
              tags={form.focus_topics}
              onChange={(focus_topics) => setForm({ ...form, focus_topics })}
              placeholder="np. architektura, API, wydajność, budżet..."
              variant="accent"
            />

            {/* Deprioritize */}
            <TagInput
              label="Tematy o niższym priorytecie"
              helperText="Wątki mniej istotne dla tej roli — ograniczane na rzecz priorytetów."
              tags={form.deprioritize}
              onChange={(deprioritize) => setForm({ ...form, deprioritize })}
              placeholder="np. mikroszczegóły CI, szczegóły sprzedażowe..."
              variant="neutral"
            />

            {/* Always Include */}
            <div>
              <label className="block font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)]">
                Zawsze uwzględniaj
              </label>
              <p className="mt-0.5 text-xs text-[var(--ink-muted)] mb-2.5">
                Kategorie ustaleń o wysokiej wadze globalnej, które pozostają widoczne niezależnie od
                roli.
              </p>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {ALL_FACT_TYPES.map((ft) => {
                  const checked = form.always_include.includes(ft);
                  return (
                    <label
                      key={ft}
                      className={`flex items-center gap-2 rounded-[4px] border px-3 py-2 text-xs font-medium transition cursor-pointer ${
                        checked
                          ? 'border-[var(--ink)] bg-[var(--surface-subtle)] text-[var(--ink)]'
                          : 'border-[var(--border-strong)] bg-[var(--surface)] text-[var(--ink-secondary)] hover:bg-[var(--surface-subtle)]'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleAlwaysInclude(ft)}
                        className="rounded-[1px] cursor-pointer"
                        style={{ accentColor: 'var(--accent)' }}
                      />
                      <span>{FACT_TYPE_LABELS[ft]}</span>
                    </label>
                  );
                })}
              </div>
            </div>

            {/* Detail Level & Max Bullets */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-4 border-t border-[var(--border-subtle)]">
              <div>
                <label className="block font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)] mb-2">
                  Poziom szczegółowości
                </label>
                <div className="grid grid-cols-3 gap-1.5">
                  {(['low', 'medium', 'high'] as DetailLevel[]).map((lvl) => (
                    <button
                      key={lvl}
                      type="button"
                      onClick={() => setForm({ ...form, detail_level: lvl })}
                      className={`rounded-[4px] border px-2.5 py-1.5 text-xs font-medium transition cursor-pointer ${
                        form.detail_level === lvl
                          ? 'bg-[var(--cta-bg)] text-[var(--cta-fg)] border-[var(--cta-bg)]'
                          : 'bg-[var(--surface)] text-[var(--ink-secondary)] border-[var(--border-strong)] hover:bg-[var(--surface-hover)]'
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
                    className="font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)]"
                  >
                    Maksymalna liczba punktów
                  </label>
                  <span className="font-mono text-xs font-semibold text-[var(--ink)]">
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
                  className="w-full cursor-pointer"
                  style={{ accentColor: 'var(--accent)' }}
                />
                <div className="flex justify-between font-mono text-[10px] text-[var(--ink-muted)] mt-0.5">
                  <span>5</span>
                  <span>14</span>
                  <span>25</span>
                </div>
              </div>
            </div>

            <div className="flex justify-end pt-4 border-t border-[var(--border-subtle)]">
              <button
                type="submit"
                disabled={saving}
                className="btn-editorial-primary inline-flex items-center gap-1.5 px-5 py-2 text-xs font-semibold cursor-pointer"
              >
                <Save className="h-3.5 w-3.5" />
                {saving
                  ? 'Zapisywanie...'
                  : selectedId === 'NEW'
                    ? 'Utwórz rolę'
                    : 'Zapisz'}
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}
