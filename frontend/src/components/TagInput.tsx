import { useState, type KeyboardEvent } from 'react';
import { Plus, X } from 'lucide-react';

interface TagInputProps {
  label: string;
  helperText?: string;
  tags: string[];
  onChange: (next: string[]) => void;
  placeholder?: string;
  variant?: 'indigo' | 'slate';
}

export function TagInput({
  label,
  helperText,
  tags,
  onChange,
  placeholder = 'Wpisz temat i naciśnij Enter...',
  variant = 'indigo',
}: TagInputProps) {
  const [draft, setDraft] = useState('');

  const addTag = (raw: string) => {
    const pieces = raw
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    if (pieces.length === 0) return;

    const existingLower = new Set(tags.map((t) => t.toLowerCase()));
    const merged = [...tags];
    for (const p of pieces) {
      if (!existingLower.has(p.toLowerCase())) {
        merged.push(p);
        existingLower.add(p.toLowerCase());
      }
    }
    onChange(merged);
    setDraft('');
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' || e.key === ',') {
      e.preventDefault();
      addTag(draft);
    } else if (e.key === 'Backspace' && draft === '' && tags.length > 0) {
      onChange(tags.slice(0, -1));
    }
  };

  const removeTag = (index: number) => {
    onChange(tags.filter((_, i) => i !== index));
  };

  const chipStyle =
    variant === 'indigo'
      ? 'bg-indigo-50 text-indigo-700 border-indigo-200 dark:bg-indigo-950/60 dark:text-indigo-300 dark:border-indigo-800'
      : 'bg-slate-100 text-slate-700 border-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:border-slate-700';

  return (
    <div>
      <label className="block text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400">
        {label}
      </label>
      {helperText && (
        <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">{helperText}</p>
      )}
      <div className="mt-2 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-2 focus-within:ring-2 focus-within:ring-indigo-500/40 focus-within:border-indigo-500 transition">
        <div className="flex flex-wrap gap-1.5 mb-1.5">
          {tags.map((tag, idx) => (
            <span
              key={`${tag}-${idx}`}
              className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs font-medium ${chipStyle}`}
            >
              {tag}
              <button
                type="button"
                onClick={() => removeTag(idx)}
                className="rounded-full p-0.5 hover:bg-black/10 dark:hover:bg-white/10"
                aria-label={`Usuń tag ${tag}`}
              >
                <X className="h-3 w-3" />
              </button>
            </span>
          ))}
        </div>
        <div className="flex items-center gap-2">
          <input
            type="text"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={placeholder}
            className="flex-1 bg-transparent px-1.5 py-1 text-sm text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none"
          />
          <button
            type="button"
            onClick={() => addTag(draft)}
            disabled={!draft.trim()}
            className="inline-flex items-center gap-1 rounded-lg bg-slate-100 dark:bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-200 dark:hover:bg-slate-700 disabled:opacity-40"
          >
            <Plus className="h-3.5 w-3.5" />
            Dodaj
          </button>
        </div>
      </div>
    </div>
  );
}
