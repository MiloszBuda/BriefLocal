import {
  BookOpen,
  FileText,
  History,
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
        className="fixed top-3 left-3 z-40 h-9 w-9 flex items-center justify-center rounded-[2px] border border-[var(--border-strong)] bg-[var(--surface)] text-[var(--ink)] hover:bg-[var(--surface-hover)] transition cursor-pointer"
      >
        <PanelLeftOpen className="h-4 w-4" />
      </button>
    );
  }

  const isNewMeetingActive = activeTab === 'workspace' && !hasActiveMeeting;
  const isActiveMeetingOpen = activeTab === 'workspace' && hasActiveMeeting;

  return (
    <aside className="relative z-10 w-60 shrink-0 h-screen sidebar-surface flex flex-col justify-between select-none">
      {/* Top: Brand + Primary Navigation */}
      <div className="flex flex-col min-h-0 overflow-y-auto">
        {/* Header */}
        <div className="px-4 h-14 flex items-center justify-between border-b border-[var(--border-strong)]">
          <button
            type="button"
            onClick={onNewMeeting}
            className="flex items-center gap-2.5 text-left cursor-pointer group min-w-0"
          >
            <span
              className="h-5 w-5 rounded-[2px] flex items-center justify-center shrink-0"
              style={{ backgroundColor: 'var(--cta-bg)', color: 'var(--cta-fg)' }}
            >
              <span
                className="block h-1.5 w-1.5"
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
            className="h-7 w-7 flex items-center justify-center rounded-[2px] text-[var(--ink-secondary)] hover:text-[var(--ink)] hover:bg-[var(--surface)]/70 transition cursor-pointer"
          >
            <PanelLeftClose className="h-4 w-4" />
          </button>
        </div>

        {/* Navigation */}
        <nav className="p-3 space-y-1" aria-label="Nawigacja główna">
          {/* Nowe spotkanie */}
          <button
            type="button"
            onClick={onNewMeeting}
            className={`w-full flex items-center gap-2.5 px-3 py-2 text-xs font-medium rounded-[2px] border transition cursor-pointer ${
              isNewMeetingActive
                ? 'bg-[var(--surface)] border-[var(--border-strong)] border-l-2 border-l-[var(--accent)] text-[var(--ink)] font-semibold'
                : 'border-transparent text-[var(--ink)] hover:bg-[var(--surface)]/75'
            }`}
          >
            <Plus
              className="h-3.5 w-3.5 shrink-0"
              style={isNewMeetingActive ? { color: 'var(--accent)' } : undefined}
            />
            <span className="truncate">Nowe spotkanie</span>
          </button>

          {/* Active meeting quick entry when open */}
          {hasActiveMeeting && activeMeetingTitle && (
            <button
              type="button"
              onClick={() => onSelectTab('workspace')}
              title={activeMeetingTitle}
              className={`w-full flex items-center gap-2.5 pl-6 pr-3 py-2 text-xs rounded-[2px] border transition cursor-pointer ${
                isActiveMeetingOpen
                  ? 'bg-[var(--surface)] border-[var(--border-strong)] border-l-2 border-l-[var(--accent)] text-[var(--ink)] font-semibold'
                  : 'border-transparent text-[var(--ink-secondary)] hover:text-[var(--ink)] hover:bg-[var(--surface)]/75'
              }`}
            >
              <FileText
                className="h-3.5 w-3.5 shrink-0"
                style={isActiveMeetingOpen ? { color: 'var(--accent)' } : undefined}
              />
              <span className="truncate">{activeMeetingTitle}</span>
            </button>
          )}

          <div className="my-2 border-t border-[var(--border-subtle)]" />

          {navItems.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                className={`w-full flex items-center gap-2.5 px-3 py-2 text-xs font-medium rounded-[2px] border transition cursor-pointer ${
                  active
                    ? 'bg-[var(--surface)] border-[var(--border-strong)] border-l-2 border-l-[var(--accent)] text-[var(--ink)] font-semibold'
                    : 'border-transparent text-[var(--ink)] hover:bg-[var(--surface)]/75'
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

      {/* Bottom: Minimal Settings + Theme Mode Toggle */}
      <div className="p-3 border-t border-[var(--border-strong)] space-y-1">
        <button
          type="button"
          onClick={() => onSelectTab('settings')}
          className={`w-full flex items-center gap-2.5 px-3 py-2 text-xs font-medium rounded-[2px] border transition cursor-pointer ${
            activeTab === 'settings'
              ? 'bg-[var(--surface)] border-[var(--border-strong)] border-l-2 border-l-[var(--accent)] text-[var(--ink)] font-semibold'
              : 'border-transparent text-[var(--ink)] hover:bg-[var(--surface)]/75'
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
          className="w-full flex items-center justify-between px-3 py-2 text-xs font-medium rounded-[2px] border border-transparent text-[var(--ink)] hover:bg-[var(--surface)]/75 transition cursor-pointer"
        >
          <span className="flex items-center gap-2.5">
            {darkMode ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
            <span>{darkMode ? 'Tryb jasny' : 'Tryb ciemny'}</span>
          </span>
          <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
            {darkMode ? 'Ciemny' : 'Jasny'}
          </span>
        </button>
      </div>
    </aside>
  );
}
