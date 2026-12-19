import type {
  DetailLevel,
  FactType,
  InclusionReason,
  ModelProfile,
  VerificationStatus,
} from '../types/api';

export function formatTimestamp(sec: number | null | undefined): string {
  if (sec === null || sec === undefined || Number.isNaN(sec)) return '';
  const totalSeconds = Math.max(0, Math.floor(sec));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  const mm = String(minutes).padStart(2, '0');
  const ss = String(seconds).padStart(2, '0');
  if (hours > 0) {
    return `${String(hours).padStart(2, '0')}:${mm}:${ss}`;
  }
  return `${mm}:${ss}`;
}

/**
 * Formats a user-facing citation chip cleanly as timestamp only (e.g. `03:25`),
 * falling back to `#8` derived from sequence index when no timestamp is present.
 * Never exposes raw internal `U008` prefixes.
 */
export function formatCitationLabel(
  code: string,
  startSec?: number | null,
  seqIndex?: number | null,
): string {
  const ts = formatTimestamp(startSec);
  if (ts) return ts;
  if (seqIndex !== null && seqIndex !== undefined && seqIndex >= 0) {
    return `#${seqIndex + 1}`;
  }
  const match = code.match(/\d+/);
  if (match) {
    return `#${Number.parseInt(match[0], 10)}`;
  }
  return '#';
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return new Intl.DateTimeFormat('pl-PL', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  }).format(date);
}

export function formatDuration(seconds: number): string {
  if (seconds < 60) {
    return `${seconds.toFixed(1)}s`;
  }
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins}m ${secs}s`;
}

export function formatScore(score: number | undefined | null): string {
  if (score === undefined || score === null || Number.isNaN(score)) return '0.00';
  return score.toFixed(2);
}

/**
 * Maps technical model profiles to clean, human-readable short labels
 * without raw HuggingFace paths or VRAM jargon.
 */
const SHORT_MODEL_LABELS: Record<string, string> = {
  fast_4gb: 'Qwen3 4B · Szybki',
  polish_7b: 'Bielik 7B · Polski',
  quality_8b: 'Qwen3 8B · Dokładny',
};

export function getShortModelLabel(profile: Pick<ModelProfile, 'id' | 'label' | 'model_name'>): string {
  if (SHORT_MODEL_LABELS[profile.id]) {
    return SHORT_MODEL_LABELS[profile.id];
  }
  if (profile.label) {
    return profile.label
      .replace(/\s*\(?\d+\s*GB\)?/gi, '')
      .replace(/hf\.co\/[^\s)]+/gi, '')
      .trim();
  }
  const cleanName = (profile.model_name || profile.id)
    .replace(/^hf\.co\/[^/]+\//i, '')
    .replace(/-GGUF.*$/i, '')
    .trim();
  return cleanName || profile.id;
}

export function getShortModelLabelById(
  profileId: string | null | undefined,
  profiles?: ModelProfile[],
): string {
  if (!profileId) return 'Qwen3 4B · Szybki';
  if (SHORT_MODEL_LABELS[profileId]) return SHORT_MODEL_LABELS[profileId];
  const found = profiles?.find((p) => p.id === profileId || p.model_name === profileId);
  if (found) return getShortModelLabel(found);
  return profileId
    .replace(/^hf\.co\/[^/]+\//i, '')
    .replace(/-GGUF.*$/i, '')
    .trim();
}

/* Muted Swiss editorial speaker badge tones (no neon SaaS colors) */
const SPEAKER_PALETTE = [
  {
    bg: 'bg-stone-200/80 dark:bg-zinc-800',
    text: 'text-stone-800 dark:text-zinc-200',
    border: 'border-stone-400/50 dark:border-zinc-700',
  },
  {
    bg: 'bg-amber-100/80 dark:bg-amber-950/60',
    text: 'text-amber-900 dark:text-amber-200',
    border: 'border-amber-400/50 dark:border-amber-800/70',
  },
  {
    bg: 'bg-slate-200/80 dark:bg-slate-800',
    text: 'text-slate-800 dark:text-slate-200',
    border: 'border-slate-400/50 dark:border-slate-700',
  },
  {
    bg: 'bg-rose-100/70 dark:bg-rose-950/50',
    text: 'text-rose-900 dark:text-rose-200',
    border: 'border-rose-400/45 dark:border-rose-800/70',
  },
  {
    bg: 'bg-orange-100/75 dark:bg-orange-950/50',
    text: 'text-orange-900 dark:text-orange-200',
    border: 'border-orange-400/45 dark:border-orange-800/70',
  },
  {
    bg: 'bg-zinc-200/80 dark:bg-zinc-800',
    text: 'text-zinc-800 dark:text-zinc-200',
    border: 'border-zinc-400/50 dark:border-zinc-700',
  },
];

export function getSpeakerColor(speaker: string) {
  let hash = 0;
  for (let i = 0; i < speaker.length; i++) {
    hash = (hash * 31 + speaker.charCodeAt(i)) >>> 0;
  }
  return SPEAKER_PALETTE[hash % SPEAKER_PALETTE.length];
}

export function getSpeakerInitials(speaker: string): string {
  const cleaned = speaker.trim();
  if (!cleaned) return '?';
  const parts = cleaned.split(/\s+/);
  if (parts.length >= 2) {
    return `${parts[0][0]}${parts[1][0]}`.toUpperCase();
  }
  return cleaned.slice(0, 2).toUpperCase();
}

export const FACT_TYPE_LABELS: Record<FactType, string> = {
  decision: 'Decyzja',
  action_item: 'Zadanie',
  risk: 'Ryzyko',
  open_question: 'Pytanie otwarte',
  metric: 'Metryka / KPI',
  discussion_point: 'Wątek merytoryczny',
};

export const DETAIL_LEVEL_LABELS: Record<DetailLevel, string> = {
  low: 'Zwięzły',
  medium: 'Zbalansowany',
  high: 'Szczegółowy',
};

export const INCLUSION_REASON_LABELS: Record<InclusionReason, string> = {
  global_quota: 'Pula globalna',
  role_quota: 'Dopasowanie do roli',
  both: 'Globalna + Rola',
  manual: 'Dodane ręcznie',
};

export const VERIFICATION_LABELS: Record<
  VerificationStatus,
  { label: string; short: string; description: string }
> = {
  supported: {
    label: 'Potwierdzone',
    short: 'Potwierdzone',
    description: 'Treść punktu ma bezpośrednie pokrycie w cytowanych wypowiedziach.',
  },
  partial: {
    label: 'Częściowo potwierdzone',
    short: 'Częściowe',
    description: 'Część szczegółów wymaga weryfikacji w transkrypcji źródłowej.',
  },
  unsupported: {
    label: 'Wymaga sprawdzenia',
    short: 'Niepotwierdzone',
    description: 'Brak jednoznacznego potwierdzenia w cytowanych wypowiedziach.',
  },
  unverified: {
    label: 'Niezweryfikowane',
    short: 'Bez weryfikacji',
    description: 'Weryfikacja była wyłączona lub punkt został dodany ręcznie.',
  },
};

export const LANGUAGE_LABELS: Record<string, string> = {
  pl: 'Polski',
  en: 'Angielski',
  mixed: 'PL / EN',
  auto: 'Auto',
};
