import { useEffect, useMemo, useState, type FormEvent } from 'react';
import {
  BookOpen,
  Edit3,
  Loader2,
  Plus,
  Save,
  Search,
  Tag,
  Trash2,
  X,
} from 'lucide-react';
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
}

export function GlossaryPage({ onNotify }: GlossaryPageProps) {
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
        onNotify('success', `Dodano termin „${created.term}” do słowniczka`);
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
      <div className="max-w-6xl mx-auto py-8 px-6 space-y-6">
        <div>
          <div className="flex items-center gap-2 text-indigo-600 dark:text-indigo-400 text-xs font-semibold mb-1">
            <BookOpen className="h-4 w-4" />
            <span>Kontekst domenowy dla etapu Map</span>
          </div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Słowniczek domenowy
          </h2>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Zdefiniuj akronimy, nazwy systemów i projektów — model LLM używa ich automatycznie
            podczas ekstrakcji faktów, aby ograniczyć halucynacje.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Form */}
          <form
            onSubmit={handleSubmit}
            className="lg:col-span-4 h-fit rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 shadow-xs space-y-4"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                {editingId ? 'Edytuj termin' : 'Dodaj nowy termin'}
              </h3>
              {editingId && (
                <button
                  type="button"
                  onClick={resetForm}
                  className="inline-flex items-center gap-1 text-xs text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 cursor-pointer"
                >
                  <X className="h-3.5 w-3.5" />
                  Anuluj
                </button>
              )}
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-1">
                Termin / Skrót
              </label>
              <input
                type="text"
                required
                value={form.term}
                onChange={(e) => setForm({ ...form, term: e.target.value })}
                placeholder="np. SLA, BLIK, FinPay, K8s"
                className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-slate-100 focus:border-indigo-500 focus:bg-white dark:focus:bg-slate-950 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-1">
                Rozwinięcie / Znaczenie
              </label>
              <input
                type="text"
                required
                value={form.expansion}
                onChange={(e) => setForm({ ...form, expansion: e.target.value })}
                placeholder="np. Service Level Agreement (gwarantowana dostępność)"
                className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-slate-100 focus:border-indigo-500 focus:bg-white dark:focus:bg-slate-950 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-1">
                Kategoria
              </label>
              <select
                value={form.category}
                onChange={(e) => setForm({ ...form, category: e.target.value })}
                className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-slate-100 focus:border-indigo-500 focus:outline-none"
              >
                {CATEGORIES.map((cat) => (
                  <option key={cat} value={cat}>
                    {CATEGORY_LABELS[cat] ?? cat}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-1">
                Notatki (opcjonalnie)
              </label>
              <textarea
                rows={3}
                value={form.notes}
                onChange={(e) => setForm({ ...form, notes: e.target.value })}
                placeholder="Dodatkowy kontekst dla modelu LLM..."
                className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-slate-100 focus:border-indigo-500 focus:bg-white dark:focus:bg-slate-950 focus:outline-none resize-none"
              />
            </div>

            <button
              type="submit"
              disabled={saving}
              className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 hover:bg-indigo-700 px-4 py-2.5 text-sm font-semibold text-white shadow-xs transition cursor-pointer disabled:opacity-50"
            >
              {editingId ? <Save className="h-4 w-4" /> : <Plus className="h-4 w-4" />}
              {saving ? 'Zapisywanie...' : editingId ? 'Zapisz zmiany' : 'Dodaj do słowniczka'}
            </button>
          </form>

          {/* Table */}
          <div className="lg:col-span-8 space-y-3">
            <div className="relative">
              <Search className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-slate-400" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filtruj terminy, rozwinięcia lub kategorie..."
                className="w-full rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 pl-9 pr-3 py-2.5 text-sm text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-xs overflow-hidden">
              {loading ? (
                <div className="flex flex-col items-center justify-center py-16 text-slate-400">
                  <Loader2 className="h-6 w-6 animate-spin text-indigo-500 mb-2" />
                  <p className="text-xs">Ładowanie słowniczka...</p>
                </div>
              ) : filtered.length === 0 ? (
                <div className="py-16 px-6 text-center text-slate-400">
                  <BookOpen className="h-8 w-8 mx-auto mb-2 opacity-40" />
                  <p className="text-sm font-medium text-slate-600 dark:text-slate-300">
                    {terms.length === 0
                      ? 'Słowniczek jest jeszcze pusty'
                      : 'Brak pasujących terminów'}
                  </p>
                  <p className="mt-1 text-xs">
                    Dodaj skróty firmowe i techniczne po lewej stronie.
                  </p>
                </div>
              ) : (
                <div className="divide-y divide-slate-100 dark:divide-slate-800/80">
                  {filtered.map((item) => (
                    <div
                      key={item.id}
                      className={`p-4 flex items-start justify-between gap-4 hover:bg-slate-50/80 dark:hover:bg-slate-800/40 transition ${
                        editingId === item.id ? 'bg-indigo-50/50 dark:bg-indigo-950/30' : ''
                      }`}
                    >
                      <div className="min-w-0 space-y-1">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="font-mono text-sm font-bold text-indigo-700 dark:text-indigo-300">
                            {item.term}
                          </span>
                          <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 dark:bg-slate-800 px-2 py-0.5 text-[10px] font-semibold text-slate-600 dark:text-slate-300">
                            <Tag className="h-2.5 w-2.5" />
                            {CATEGORY_LABELS[item.category] ?? item.category}
                          </span>
                        </div>
                        <p className="text-sm text-slate-800 dark:text-slate-200">
                          {item.expansion}
                        </p>
                        {item.notes && (
                          <p className="text-xs text-slate-500 dark:text-slate-400">{item.notes}</p>
                        )}
                      </div>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          onClick={() => startEdit(item)}
                          className="rounded-lg p-1.5 text-slate-400 hover:bg-indigo-50 hover:text-indigo-600 dark:hover:bg-indigo-950/60 dark:hover:text-indigo-300 transition cursor-pointer"
                          title="Edytuj termin"
                        >
                          <Edit3 className="h-4 w-4" />
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleDelete(item)}
                          className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/50 transition cursor-pointer"
                          title="Usuń termin"
                        >
                          <Trash2 className="h-4 w-4" />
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
