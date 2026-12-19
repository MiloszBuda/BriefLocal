import {
  BookOpen,
  Cpu,
  FileText,
  History,
  Lock,
  Moon,
  PlusCircle,
  RefreshCw,
  ShieldCheck,
  Sun,
  Users,
} from 'lucide-react';
import type { HealthResponse } from '../types/api';

export type NavTab = 'workspace' | 'history' | 'roles' | 'glossary';

interface SidebarProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  onNewMeeting: () => void;
  hasActiveMeeting: boolean;
  activeMeetingTitle?: string;
  health: HealthResponse | null;
  healthLoading: boolean;
  onRefreshHealth: () => void;
  onOpenStatusModal: () => void;
  darkMode: boolean;
  onToggleDarkMode: () => void;
}

export function Sidebar({
  activeTab,
  onSelectTab,
  onNewMeeting,
  hasActiveMeeting,
  activeMeetingTitle,
  health,
  healthLoading,
  onRefreshHealth,
  onOpenStatusModal,
  darkMode,
  onToggleDarkMode,
}: SidebarProps) {
  const navItems: Array<{ id: NavTab; label: string; icon: typeof FileText; badge?: string }> = [
    {
      id: 'workspace',
      label: hasActiveMeeting ? 'Aktywne spotkanie' : 'Nowe spotkanie',
      icon: FileText,
    },
    { id: 'history', label: 'Historia spotkań', icon: History },
    { id: 'roles', label: 'Profile ról', icon: Users },
    { id: 'glossary', label: 'Słowniczek', icon: BookOpen },
  ];

  const ollamaOnline = Boolean(health?.ollama_reachable);
  const installedCount = health?.installed_models?.length ?? 0;

  return (
    <aside className="w-64 shrink-0 border-r border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900/95 flex flex-col justify-between select-none">
      <div>
        {/* Brand */}
        <div className="px-5 pt-5 pb-4 border-b border-slate-100 dark:border-slate-800/80">
          <div className="flex items-center gap-2.5">
            <div className="h-9 w-9 rounded-xl bg-gradient-to-br from-indigo-600 to-violet-600 flex items-center justify-center shadow-sm shadow-indigo-500/20">
              <FileText className="h-5 w-5 text-white" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-1.5">
                <h1 className="text-base font-bold tracking-tight text-slate-900 dark:text-white truncate">
                  BriefLocal
                </h1>
                <span className="rounded-md bg-indigo-50 dark:bg-indigo-950/70 px-1.5 py-0.5 text-[10px] font-semibold text-indigo-600 dark:text-indigo-300 border border-indigo-200/70 dark:border-indigo-800/60">
                  v1
                </span>
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 truncate">
                Streszczenia pod Twoją rolę
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onNewMeeting}
            className="mt-4 w-full inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 hover:bg-indigo-700 active:bg-indigo-800 px-3.5 py-2.5 text-sm font-semibold text-white shadow-sm shadow-indigo-600/20 transition cursor-pointer"
          >
            <PlusCircle className="h-4 w-4" />
            Nowe spotkanie
          </button>
        </div>

        {/* Navigation */}
        <nav className="p-3 space-y-1" aria-label="Nawigacja główna">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                className={`w-full flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition cursor-pointer ${
                  active
                    ? 'bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300 shadow-xs'
                    : 'text-slate-600 hover:bg-slate-100/80 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800/70 dark:hover:text-slate-100'
                }`}
              >
                <Icon
                  className={`h-4 w-4 shrink-0 ${
                    active ? 'text-indigo-600 dark:text-indigo-400' : 'text-slate-400'
                  }`}
                />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Active Meeting Pill */}
        {hasActiveMeeting && activeMeetingTitle && (
          <div className="mx-3 mt-2 rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/90 dark:bg-slate-800/50 p-3">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Otwarte spotkanie
            </p>
            <button
              type="button"
              onClick={() => onSelectTab('workspace')}
              className="mt-1 text-left text-xs font-semibold text-slate-800 dark:text-slate-200 hover:text-indigo-600 dark:hover:text-indigo-400 line-clamp-2 cursor-pointer"
            >
              {activeMeetingTitle}
            </button>
          </div>
        )}
      </div>

      {/* Bottom Status Stack */}
      <div className="p-3 space-y-2.5 border-t border-slate-100 dark:border-slate-800/80">
        {/* 100% Local / Offline indicator */}
        <div className="rounded-xl border border-emerald-200/80 dark:border-emerald-900/60 bg-emerald-50/70 dark:bg-emerald-950/30 px-3 py-2.5">
          <div className="flex items-center gap-2 text-emerald-700 dark:text-emerald-300">
            <ShieldCheck className="h-4 w-4 shrink-0" />
            <span className="text-xs font-semibold">100% Lokalnie / Offline</span>
          </div>
          <p className="mt-1 flex items-center gap-1 text-[11px] text-emerald-700/80 dark:text-emerald-400/80">
            <Lock className="h-3 w-3 shrink-0" />
            <span>Tylko 127.0.0.1 · Zero chmury</span>
          </p>
        </div>

        {/* Ollama Status Card */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-800/40 p-2.5">
          <div className="flex items-center justify-between gap-2">
            <button
              type="button"
              onClick={onOpenStatusModal}
              className="flex items-center gap-2 text-left min-w-0 flex-1 cursor-pointer group"
            >
              <span
                className={`h-2.5 w-2.5 rounded-full shrink-0 ${
                  ollamaOnline
                    ? 'bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.65)]'
                    : 'bg-rose-500'
                }`}
              />
              <div className="min-w-0">
                <p className="text-xs font-semibold text-slate-800 dark:text-slate-200 group-hover:text-indigo-600 dark:group-hover:text-indigo-400 truncate">
                  {ollamaOnline ? 'Ollama aktywna' : 'Ollama niedostępna'}
                </p>
                <p className="text-[11px] text-slate-500 dark:text-slate-400 truncate">
                  {ollamaOnline
                    ? `${installedCount} ${installedCount === 1 ? 'model' : 'modeli'} lokalnie`
                    : 'Sprawdź usługę 11434'}
                </p>
              </div>
            </button>
            <button
              type="button"
              onClick={onRefreshHealth}
              disabled={healthLoading}
              title="Odśwież status Ollamy"
              className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-200/70 dark:hover:bg-slate-700/70 transition cursor-pointer disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${healthLoading ? 'animate-spin' : ''}`} />
            </button>
          </div>
          {ollamaOnline && health?.default_model && (
            <button
              type="button"
              onClick={onOpenStatusModal}
              className="mt-2 w-full flex items-center gap-1.5 rounded-lg bg-white dark:bg-slate-900/80 border border-slate-200/70 dark:border-slate-700/70 px-2 py-1 text-[11px] text-slate-600 dark:text-slate-300 hover:border-indigo-400 transition cursor-pointer"
            >
              <Cpu className="h-3 w-3 text-indigo-500 shrink-0" />
              <span className="font-mono truncate">{health.default_model}</span>
            </button>
          )}
        </div>

        {/* Theme Switcher */}
        <button
          type="button"
          onClick={onToggleDarkMode}
          className="w-full flex items-center justify-between rounded-xl border border-slate-200 dark:border-slate-800 px-3 py-2 text-xs font-medium text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 transition cursor-pointer"
        >
          <span className="flex items-center gap-2">
            {darkMode ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4 text-indigo-500" />}
            {darkMode ? 'Tryb jasny' : 'Tryb ciemny'}
          </span>
          <span className="text-[10px] uppercase tracking-wider text-slate-400">
            {darkMode ? 'Dark' : 'Light'}
          </span>
        </button>
      </div>
    </aside>
  );
}
