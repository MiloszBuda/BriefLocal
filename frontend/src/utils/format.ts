import type {
  DetailLevel,
  FactType,
  InclusionReason,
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

const SPEAKER_PALETTE = [
  {
    bg: 'bg-indigo-100 dark:bg-indigo-950/70',
    text: 'text-indigo-700 dark:text-indigo-300',
    border: 'border-indigo-200 dark:border-indigo-800/70',
    dot: 'bg-indigo-500',
  },
  {
    bg: 'bg-emerald-100 dark:bg-emerald-950/70',
    text: 'text-emerald-700 dark:text-emerald-300',
    border: 'border-emerald-200 dark:border-emerald-800/70',
    dot: 'bg-emerald-500',
  },
  {
    bg: 'bg-amber-100 dark:bg-amber-950/70',
    text: 'text-amber-700 dark:text-amber-300',
    border: 'border-amber-200 dark:border-amber-800/70',
    dot: 'bg-amber-500',
  },
  {
    bg: 'bg-rose-100 dark:bg-rose-950/70',
    text: 'text-rose-700 dark:text-rose-300',
    border: 'border-rose-200 dark:border-rose-800/70',
    dot: 'bg-rose-500',
  },
  {
    bg: 'bg-cyan-100 dark:bg-cyan-950/70',
    text: 'text-cyan-700 dark:text-cyan-300',
    border: 'border-cyan-200 dark:border-cyan-800/70',
    dot: 'bg-cyan-500',
  },
  {
    bg: 'bg-violet-100 dark:bg-violet-950/70',
    text: 'text-violet-700 dark:text-violet-300',
    border: 'border-violet-200 dark:border-violet-800/70',
    dot: 'bg-violet-500',
  },
  {
    bg: 'bg-teal-100 dark:bg-teal-950/70',
    text: 'text-teal-700 dark:text-teal-300',
    border: 'border-teal-200 dark:border-teal-800/70',
    dot: 'bg-teal-500',
  },
  {
    bg: 'bg-orange-100 dark:bg-orange-950/70',
    text: 'text-orange-700 dark:text-orange-300',
    border: 'border-orange-200 dark:border-orange-800/70',
    dot: 'bg-orange-500',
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
  low: 'Zwięzły (Executive)',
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
    short: 'Bez weryf. LLM',
    description: 'Weryfikacja LLM była wyłączona lub punkt został dodany ręcznie.',
  },
};

export const LANGUAGE_LABELS: Record<string, string> = {
  pl: 'Polski',
  en: 'Angielski',
  mixed: 'Mieszany (PL/EN)',
  auto: 'Automatyczny (jak transkrypcja)',
};
