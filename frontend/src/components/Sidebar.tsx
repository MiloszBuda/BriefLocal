import {
  BookOpen,
  FileText,
  History,
  Loader2,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  Settings,
  Sun,
  Users,
} from 'lucide-react';

export type NavTab = 'workspace' | 'history' | 'roles' | 'glossary' | 'settings';

interface SidebarProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  onNewMeeting: () => void;
  hasActiveMeeting: boolean;
  activeMeetingTitle?: string;
  hasRunningJob?: boolean;
  runningJobTitle?: string;
  darkMode: boolean;
  onToggleDarkMode: () => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
}

export function Sidebar({
  activeTab,
  onSelectTab,
  onNewMeeting,
  hasActiveMeeting,
  activeMeetingTitle,
  hasRunningJob = false,
  runningJobTitle,
  darkMode,
  onToggleDarkMode,
  collapsed,
  onToggleCollapse,
}: SidebarProps) {
  const navItems: Array<{ id: Exclude<NavTab, 'workspace' | 'settings'>; label: string; icon: typeof History }> = [
    { id: 'history', label: 'Historia', icon: History },
    { id: 'roles', label: 'Profile ról', icon: Users },
    { id: 'glossary', label: 'Słowniczek', icon: BookOpen },
  ];

  if (collapsed) {
    return (
      <button
        type="button"
        onClick={onToggleCollapse}
        title="Pokaż panel boczny"
        aria-label="Pokaż panel boczny"
        className="fixed top-3 left-3 z-40 h-9 w-9 flex items-center justify-center rounded-[4px] border border-[var(--border-strong)] bg-[var(--surface)] text-[var(--ink)] hover:bg-[var(--surface-hover)] transition cursor-pointer"
      >
        <PanelLeftOpen className="h-4 w-4" />
      </button>
    );
  }

  const isNewMeetingActive = activeTab === 'workspace' && !hasActiveMeeting && !hasRunningJob;
  const isActiveMeetingOpen = activeTab === 'workspace' && hasActiveMeeting && !hasRunningJob;

  return (
    <aside className="relative z-10 w-60 shrink-0 h-screen sidebar-surface flex flex-col justify-between select-none">
      {/* Top: Frosted Brand Bar + Frosted Navigation Pills */}
      <div className="flex flex-col min-h-0 overflow-y-auto p-3 space-y-3">
        {/* Frosted Header Bar */}
        <div className="px-3 h-11 sidebar-frosted-header flex items-center justify-between">
          <button
            type="button"
            onClick={onNewMeeting}
            className="flex items-center gap-2.5 text-left cursor-pointer group min-w-0"
          >
            <span
              className="h-5 w-5 rounded-[4px] flex items-center justify-center shrink-0"
              style={{ backgroundColor: 'var(--cta-bg)', color: 'var(--cta-fg)' }}
            >
              <span
                className="block h-1.5 w-1.5 rounded-[1px]"
                style={{ backgroundColor: 'var(--accent)' }}
              />
            </span>
            <span className="text-sm font-semibold tracking-tight text-[var(--ink)] truncate">
              BriefLocal
            </span>
          </button>

          <button
            type="button"
            onClick={onToggleCollapse}
            title="Ukryj panel boczny"
            aria-label="Ukryj panel boczny"
            className="h-7 w-7 flex items-center justify-center rounded-[4px] text-[var(--ink-secondary)] hover:text-[var(--ink)] hover:bg-[var(--surface-hover)]/70 transition cursor-pointer"
          >
            <PanelLeftClose className="h-4 w-4" />
          </button>
        </div>

        {/* Navigation */}
        <nav className="space-y-1.5" aria-label="Nawigacja główna">
          {/* Nowe spotkanie */}
          <button
            type="button"
            onClick={onNewMeeting}
            className={`w-full flex items-center gap-2.5 px-3 py-2 text-xs rounded-[4px] cursor-pointer ${
              isNewMeetingActive
                ? 'sidebar-pill-active text-[var(--ink)] font-semibold'
                : 'sidebar-pill text-[var(--ink)] font-medium'
            }`}
          >
            <Plus
              className="h-3.5 w-3.5 shrink-0"
              style={isNewMeetingActive ? { color: 'var(--accent)' } : undefined}
            />
            <span className="truncate">Nowe spotkanie</span>
          </button>

          {/* Running background job entry */}
          {hasRunningJob && (
            <button
              type="button"
              onClick={() => onSelectTab('workspace')}
              title={runningJobTitle ? `Przetwarzanie: ${runningJobTitle}` : 'Przetwarzanie w toku'}
              className={`w-full flex items-center gap-2.5 pl-5 pr-3 py-2 text-xs rounded-[4px] cursor-pointer ${
                activeTab === 'workspace'
                  ? 'sidebar-pill-active text-[var(--ink)] font-semibold'
                  : 'sidebar-pill text-[var(--ink)] font-medium'
              }`}
            >
              <Loader2
                className="h-3.5 w-3.5 shrink-0 animate-spin"
                style={{ color: 'var(--accent)' }}
              />
              <span className="truncate">{runningJobTitle || 'Przetwarzanie...'}</span>
            </button>
          )}

          {/* Active meeting quick entry when open */}
          {!hasRunningJob && hasActiveMeeting && activeMeetingTitle && (
            <button
              type="button"
              onClick={() => onSelectTab('workspace')}
              title={activeMeetingTitle}
              className={`w-full flex items-center gap-2.5 pl-5 pr-3 py-2 text-xs rounded-[4px] cursor-pointer ${
                isActiveMeetingOpen
                  ? 'sidebar-pill-active text-[var(--ink)] font-semibold'
                  : 'sidebar-pill text-[var(--ink-secondary)] hover:text-[var(--ink)] font-medium'
              }`}
            >
              <FileText
                className="h-3.5 w-3.5 shrink-0"
                style={isActiveMeetingOpen ? { color: 'var(--accent)' } : undefined}
              />
              <span className="truncate">{activeMeetingTitle}</span>
            </button>
          )}

          <div className="my-2" />

          {navItems.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                className={`w-full flex items-center gap-2.5 px-3 py-2 text-xs rounded-[4px] cursor-pointer ${
                  active
                    ? 'sidebar-pill-active text-[var(--ink)] font-semibold'
                    : 'sidebar-pill text-[var(--ink)] font-medium'
                }`}
              >
                <Icon
                  className="h-3.5 w-3.5 shrink-0"
                  style={active ? { color: 'var(--accent)' } : undefined}
                />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Bottom: Frosted Settings + Theme Mode Toggle */}
      <div className="p-3 space-y-1.5">
        <button
          type="button"
          onClick={() => onSelectTab('settings')}
          className={`w-full flex items-center gap-2.5 px-3 py-2 text-xs rounded-[4px] cursor-pointer ${
            activeTab === 'settings'
              ? 'sidebar-pill-active text-[var(--ink)] font-semibold'
              : 'sidebar-pill text-[var(--ink)] font-medium'
          }`}
        >
          <Settings
            className="h-3.5 w-3.5 shrink-0"
            style={activeTab === 'settings' ? { color: 'var(--accent)' } : undefined}
          />
          <span className="truncate">Ustawienia</span>
        </button>

        <button
          type="button"
          onClick={onToggleDarkMode}
          className="sidebar-pill w-full flex items-center justify-between px-3 py-2 text-xs font-medium text-[var(--ink)] cursor-pointer"
        >
          <span className="flex items-center gap-2.5">
            {darkMode ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
            <span>{darkMode ? 'Tryb jasny' : 'Tryb ciemny'}</span>
          </span>
          <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
            {darkMode ? 'Ciemny' : 'Jasny'}
          </span>
        </button>
      </div>
    </aside>
  );
}
