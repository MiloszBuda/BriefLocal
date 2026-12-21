import { useEffect, useMemo, useState, type FormEvent } from 'react';
import { Edit3, Loader2, Plus, Save, Search, Trash2, X } from 'lucide-react';
import { apiClient } from '../api/client';
import type { GlossaryTerm, GlossaryTermPayload } from '../types/api';

const CATEGORIES = [
  'general',
  'tech',
  'product',
  'business',
  'client',
  'organization',
];

const CATEGORY_LABELS: Record<string, string> = {
  general: 'Ogólne',
  tech: 'Technologia / IT',
  product: 'Produkt',
  business: 'Biznes / Finanse',
  client: 'Klient / Projekt',
  organization: 'Organizacja / Zespół',
};

const EMPTY_TERM: GlossaryTermPayload = {
  term: '',
  expansion: '',
  category: 'tech',
  notes: '',
};

interface GlossaryPageProps {
  onNotify: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
  sidebarCollapsed: boolean;
}

export function GlossaryPage({ onNotify, sidebarCollapsed }: GlossaryPageProps) {
  const [terms, setTerms] = useState<GlossaryTerm[]>([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState('');
  const [editingId, setEditingId] = useState<string | null>(null);
  const [form, setForm] = useState<GlossaryTermPayload>(EMPTY_TERM);
  const [saving, setSaving] = useState(false);

  const loadTerms = async () => {
    setLoading(true);
    try {
      const data = await apiClient.listGlossary();
      setTerms(data);
    } catch (err) {
      onNotify(
        'error',
        'Nie udało się pobrać słowniczka',
        err instanceof Error ? err.message : undefined,
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadTerms();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return terms;
    return terms.filter(
      (t) =>
        t.term.toLowerCase().includes(q) ||
        t.expansion.toLowerCase().includes(q) ||
        t.category.toLowerCase().includes(q) ||
        t.notes.toLowerCase().includes(q),
    );
  }, [terms, search]);

  const startEdit = (term: GlossaryTerm) => {
    setEditingId(term.id);
    setForm({
      term: term.term,
      expansion: term.expansion,
      category: term.category || 'general',
      notes: term.notes || '',
    });
  };

  const resetForm = () => {
    setEditingId(null);
    setForm(EMPTY_TERM);
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!form.term.trim() || !form.expansion.trim()) {
      onNotify('error', 'Uzupełnij skrót/termin oraz jego rozwinięcie');
      return;
    }

    setSaving(true);
    try {
      const payload: GlossaryTermPayload = {
        term: form.term.trim(),
        expansion: form.expansion.trim(),
        category: form.category.trim() || 'general',
        notes: form.notes.trim(),
      };

      if (editingId) {
        const updated = await apiClient.updateGlossaryTerm(editingId, payload);
        setTerms((prev) => prev.map((t) => (t.id === updated.id ? updated : t)));
        onNotify('success', `Zaktualizowano termin „${updated.term}”`);
      } else {
        const created = await apiClient.createGlossaryTerm(payload);
        setTerms((prev) => [created, ...prev]);
        onNotify('success', `Dodano termin „${created.term}”`);
      }
      resetForm();
    } catch (err) {
      onNotify(
        'error',
        'Błąd zapisu terminu',
        err instanceof Error ? err.message : undefined,
      );
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async (term: GlossaryTerm) => {
    try {
      await apiClient.deleteGlossaryTerm(term.id);
      setTerms((prev) => prev.filter((t) => t.id !== term.id));
      if (editingId === term.id) resetForm();
      onNotify('success', `Usunięto termin „${term.term}”`);
    } catch (err) {
      onNotify(
        'error',
        'Nie udało się usunąć terminu',
        err instanceof Error ? err.message : undefined,
      );
    }
  };

  return (
    <div className="h-screen overflow-y-auto">
      <div className={`page-shell py-9 space-y-6 ${sidebarCollapsed ? 'pt-14' : ''}`}>
        <header className="border-b border-[var(--border-strong)] pb-4">
          <p className="font-mono text-[11px] font-semibold uppercase tracking-widest text-[var(--ink-secondary)]">
            Kontekst domenowy
          </p>
          <h2 className="mt-1 text-2xl font-semibold tracking-tight text-[var(--ink)]">
            Słowniczek
          </h2>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Form */}
          <form onSubmit={handleSubmit} className="lg:col-span-4 h-fit editorial-card p-5 space-y-4">
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--ink)]">
                {editingId ? 'Edytuj termin' : 'Nowy termin'}
              </h3>
              {editingId && (
                <button
                  type="button"
                  onClick={resetForm}
                  className="inline-flex items-center gap-1 text-xs text-[var(--ink-muted)] hover:text-[var(--ink)] cursor-pointer"
                >
                  <X className="h-3.5 w-3.5" />
                  Anuluj
                </button>
              )}
            </div>

            <div>
              <label
                htmlFor="glossary-term"
                className="block font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)] mb-1"
              >
                Termin / Skrót
              </label>
              <input
                id="glossary-term"
                type="text"
                required
                value={form.term}
                onChange={(e) => setForm({ ...form, term: e.target.value })}
                placeholder="np. SLA, BLIK, FinPay"
                className="editorial-input w-full px-3 py-2 text-xs"
              />
            </div>

            <div>
              <label
                htmlFor="glossary-expansion"
                className="block font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)] mb-1"
              >
                Rozwinięcie / Znaczenie
              </label>
              <input
                id="glossary-expansion"
                type="text"
                required
                value={form.expansion}
                onChange={(e) => setForm({ ...form, expansion: e.target.value })}
                placeholder="np. Service Level Agreement"
                className="editorial-input w-full px-3 py-2 text-xs"
              />
            </div>

            <div>
              <label
                htmlFor="glossary-category"
                className="block font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)] mb-1"
              >
                Kategoria
              </label>
              <select
                id="glossary-category"
                value={form.category}
                onChange={(e) => setForm({ ...form, category: e.target.value })}
                className="editorial-input w-full px-3 py-2 text-xs cursor-pointer"
              >
                {CATEGORIES.map((cat) => (
                  <option key={cat} value={cat}>
                    {CATEGORY_LABELS[cat] ?? cat}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="glossary-notes"
                className="block font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)] mb-1"
              >
                Notatki (opcjonalnie)
              </label>
              <textarea
                id="glossary-notes"
                rows={3}
                value={form.notes}
                onChange={(e) => setForm({ ...form, notes: e.target.value })}
                placeholder="Dodatkowy kontekst..."
                className="editorial-input w-full px-3 py-2 text-xs resize-none"
              />
            </div>

            <button
              type="submit"
              disabled={saving}
              className="btn-editorial-primary w-full inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-semibold cursor-pointer"
            >
              {editingId ? <Save className="h-3.5 w-3.5" /> : <Plus className="h-3.5 w-3.5" />}
              {saving ? 'Zapisywanie...' : editingId ? 'Zapisz' : 'Dodaj termin'}
            </button>
          </form>

          {/* List */}
          <div className="lg:col-span-8 space-y-3">
            <div className="relative">
              <Search className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-[var(--ink-muted)]" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                aria-label="Filtruj terminy, rozwinięcia lub kategorie"
                placeholder="Filtruj terminy, rozwinięcia lub kategorie..."
                className="editorial-input w-full pl-9 pr-3 py-2 text-xs"
              />
            </div>

            <div className="editorial-card overflow-hidden">
              {loading ? (
                <div className="flex flex-col items-center justify-center py-16 text-[var(--ink-muted)]">
                  <Loader2 className="h-5 w-5 animate-spin mb-2" style={{ color: 'var(--accent)' }} />
                  <p className="text-xs">Ładowanie słowniczka...</p>
                </div>
              ) : filtered.length === 0 ? (
                <div className="py-16 px-6 text-center">
                  <p className="text-sm font-medium text-[var(--ink)]">
                    {terms.length === 0
                      ? 'Słowniczek jest pusty'
                      : 'Brak pasujących terminów'}
                  </p>
                  <p className="mt-1 text-xs text-[var(--ink-muted)]">
                    Dodaj skróty firmowe i techniczne w formularzu obok.
                  </p>
                </div>
              ) : (
                <div className="divide-y divide-[var(--border-subtle)]">
                  {filtered.map((item) => (
                    <div
                      key={item.id}
                      className="p-4 flex items-start justify-between gap-4 hover:bg-[var(--surface-subtle)]/70 transition"
                      style={
                        editingId === item.id
                          ? {
                              borderLeftWidth: '3px',
                              borderLeftColor: 'var(--accent)',
                              backgroundColor: 'rgba(var(--accent-rgb), 0.05)',
                            }
                          : undefined
                      }
                    >
                      <div className="min-w-0 space-y-1">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="font-mono text-sm font-semibold text-[var(--ink)]">
                            {item.term}
                          </span>
                          <span className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--ink-muted)]">
                            {CATEGORY_LABELS[item.category] ?? item.category}
                          </span>
                        </div>
                        <p className="text-xs text-[var(--ink-secondary)]">{item.expansion}</p>
                        {item.notes && (
                          <p className="text-[11px] text-[var(--ink-muted)]">{item.notes}</p>
                        )}
                      </div>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          onClick={() => startEdit(item)}
                          className="p-1.5 text-[var(--ink-muted)] hover:text-[var(--ink)] transition cursor-pointer"
                          title="Edytuj termin"
                          aria-label="Edytuj termin"
                        >
                          <Edit3 className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleDelete(item)}
                          className="p-1.5 text-[var(--ink-muted)] hover:text-[var(--danger)] transition cursor-pointer"
                          title="Usuń termin"
                          aria-label="Usuń termin"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
