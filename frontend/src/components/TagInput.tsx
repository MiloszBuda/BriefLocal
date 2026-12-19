import { useState, type KeyboardEvent } from 'react';
import { Plus, X } from 'lucide-react';

interface TagInputProps {
  label: string;
  helperText?: string;
  tags: string[];
  onChange: (next: string[]) => void;
  placeholder?: string;
  variant?: 'accent' | 'neutral';
}

export function TagInput({
  label,
  helperText,
  tags,
  onChange,
  placeholder = 'Wpisz temat i naciśnij Enter...',
  variant = 'accent',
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

  return (
    <div>
      <label className="block font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)]">
        {label}
      </label>
      {helperText && <p className="mt-0.5 text-xs text-[var(--ink-muted)]">{helperText}</p>}
      <div className="mt-2 rounded-[2px] border border-[var(--border-strong)] bg-[var(--surface)] p-2 focus-within:border-[var(--accent)] transition">
        {tags.length > 0 && (
          <div className="flex flex-wrap gap-1.5 mb-2">
            {tags.map((tag, idx) => (
              <span
                key={`${tag}-${idx}`}
                className="inline-flex items-center gap-1 rounded-[2px] border px-2 py-0.5 text-xs font-medium"
                style={
                  variant === 'accent'
                    ? {
                        backgroundColor: 'rgba(var(--accent-rgb), 0.10)',
                        borderColor: 'rgba(var(--accent-rgb), 0.32)',
                        color: 'var(--ink)',
                      }
                    : {
                        backgroundColor: 'var(--surface-subtle)',
                        borderColor: 'var(--border-strong)',
                        color: 'var(--ink-secondary)',
                      }
                }
              >
                {tag}
                <button
                  type="button"
                  onClick={() => removeTag(idx)}
                  className="p-0.5 text-[var(--ink-muted)] hover:text-[var(--ink)] cursor-pointer"
                  aria-label={`Usuń tag ${tag}`}
                >
                  <X className="h-3 w-3" />
                </button>
              </span>
            ))}
          </div>
        )}
        <div className="flex items-center gap-2">
          <input
            type="text"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={placeholder}
            className="flex-1 bg-transparent px-1 py-1 text-xs text-[var(--ink)] placeholder:text-[var(--ink-muted)] focus:outline-none"
          />
          <button
            type="button"
            onClick={() => addTag(draft)}
            disabled={!draft.trim()}
            className="btn-editorial-secondary inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium cursor-pointer"
          >
            <Plus className="h-3 w-3" />
            Dodaj
          </button>
        </div>
      </div>
    </div>
  );
}
