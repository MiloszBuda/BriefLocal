import { useCallback, useEffect, useState } from 'react';
import { apiClient } from './api/client';
import { Sidebar, type NavTab } from './components/Sidebar';
import { StatusModal } from './components/StatusModal';
import { ToastContainer, type ToastMessage } from './components/Toast';
import { GlossaryPage } from './pages/GlossaryPage';
import { HistoryPage } from './pages/HistoryPage';
import { RolesPage } from './pages/RolesPage';
import { WorkspacePage } from './pages/WorkspacePage';
import type {
  HealthResponse,
  MeetingDetail,
  MinutesRunDetail,
  ModelsConfigResponse,
  RoleProfile,
} from './types/api';

const FALLBACK_ROLES: RoleProfile[] = [
  {
    id: 'preset-pm',
    name: 'Product Manager',
    is_preset: true,
    focus_topics: ['roadmapa', 'priorytety', 'wymagania użytkownika', 'scope', 'terminy wydań', 'feedback klientów'],
    deprioritize: ['niskopoziomowe szczegóły kodu/CI'],
    always_include: ['decision', 'action_item', 'risk'],
    detail_level: 'medium',
    max_bullets: 14,
    updated_at: null,
  },
  {
    id: 'preset-dev',
    name: 'Software Developer',
    is_preset: true,
    focus_topics: ['architektura', 'API', 'dług techniczny', 'bugi', 'wymagania techniczne', 'środowiska/deployment', 'estymacje'],
    deprioritize: ['szczegóły sprzedażowe i budżetowe'],
    always_include: ['decision', 'action_item', 'risk'],
    detail_level: 'high',
    max_bullets: 14,
    updated_at: null,
  },
  {
    id: 'preset-em',
    name: 'Engineering Manager',
    is_preset: true,
    focus_topics: ['zasoby/staffing', 'ryzyka dostaw', 'zależności między zespołami', 'velocity', 'blokery', 'procesy i terminy'],
    deprioritize: ['mikroszczegóły implementacyjne'],
    always_include: ['decision', 'action_item', 'risk'],
    detail_level: 'medium',
    max_bullets: 12,
    updated_at: null,
  },
  {
    id: 'preset-sales',
    name: 'Sprzedaż / Account Manager',
    is_preset: true,
    focus_topics: ['wymagania klienta', 'budżet', 'terminy wdrożenia', 'obiekcje', 'konkurencja', 'upsell', 'ustalenia kontraktowe'],
    deprioritize: ['wewnętrzny refactoring i dług techniczny'],
    always_include: ['decision', 'action_item'],
    detail_level: 'medium',
    max_bullets: 12,
    updated_at: null,
  },
  {
    id: 'preset-exec',
    name: 'Zarząd / Executive',
    is_preset: true,
    focus_topics: ['cele strategiczne', 'budżet/ROI', 'kluczowe ryzyka biznesowe', 'główne kamienie milowe', 'decyzje wysokiego poziomu'],
    deprioritize: ['szczegóły techniczne i operacyjne detale zadań'],
    always_include: ['decision', 'risk'],
    detail_level: 'low',
    max_bullets: 10,
    updated_at: null,
  },
];

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('workspace');
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem('brieflocal-theme');
      if (saved) return saved === 'dark';
      return window.matchMedia?.('(prefers-color-scheme: dark)').matches ?? false;
    } catch {
      return false;
    }
  });

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(false);
  const [modelsConfig, setModelsConfig] = useState<ModelsConfigResponse | null>(null);
  const [roles, setRoles] = useState<RoleProfile[]>(FALLBACK_ROLES);
  const [statusModalOpen, setStatusModalOpen] = useState(false);

  const [activeMeeting, setActiveMeeting] = useState<MeetingDetail | null>(null);
  const [activeRun, setActiveRun] = useState<MinutesRunDetail | null>(null);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    try {
      localStorage.setItem('brieflocal-theme', darkMode ? 'dark' : 'light');
    } catch {
      // ignore storage errors
    }
  }, [darkMode]);

  const notify = useCallback(
    (type: ToastMessage['type'], title: string, description?: string) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      setToasts((prev) => [...prev.slice(-3), { id, type, title, description }]);
      window.setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 4500);
    },
    [],
  );

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const refreshSystemStatus = useCallback(async () => {
    setHealthLoading(true);
    try {
      const [h, m] = await Promise.all([
        apiClient.getHealth(),
        apiClient.getModelsConfig().catch(() => null),
      ]);
      setHealth(h);
      if (m) setModelsConfig(m);
    } catch {
      setHealth({
        status: 'offline',
        ollama_reachable: false,
        installed_models: [],
        default_model: 'qwen3:4b',
        embedding_model: 'bge-m3',
      });
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const loadRoles = useCallback(async () => {
    try {
      const data = await apiClient.listRoles();
      if (data.length > 0) setRoles(data);
    } catch {
      // Keep fallback presets if backend is unreachable
    }
  }, []);

  useEffect(() => {
    void refreshSystemStatus();
    void loadRoles();
  }, [refreshSystemStatus, loadRoles]);

  const handleNewMeeting = () => {
    setActiveMeeting(null);
    setActiveRun(null);
    setActiveTab('workspace');
  };

  const handleOpenMeeting = async (meetingId: string, preferredRunId?: string) => {
    try {
      const detail = await apiClient.getMeeting(meetingId);
      const targetRunId = preferredRunId ?? detail.runs?.[0]?.id;
      if (targetRunId) {
        const runDetail = await apiClient.getRun(targetRunId);
        setActiveMeeting(detail);
        setActiveRun(runDetail);
        setActiveTab('workspace');
      } else {
        setActiveMeeting(detail);
        setActiveRun(null);
        setActiveTab('workspace');
        notify(
          'info',
          'Spotkanie nie ma jeszcze wygenerowanych minutes',
          'Wgraj ponownie lub wygeneruj streszczenie dla wybranej roli.',
        );
      }
    } catch (err) {
      notify(
        'error',
        'Nie udało się otworzyć spotkania',
        err instanceof Error ? err.message : undefined,
      );
    }
  };

  return (
    <div className="min-h-screen flex bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onNewMeeting={handleNewMeeting}
        hasActiveMeeting={Boolean(activeMeeting && activeRun)}
        activeMeetingTitle={activeMeeting?.title}
        health={health}
        healthLoading={healthLoading}
        onRefreshHealth={() => void refreshSystemStatus()}
        onOpenStatusModal={() => setStatusModalOpen(true)}
        darkMode={darkMode}
        onToggleDarkMode={() => setDarkMode((d) => !d)}
      />

      <main className="flex-1 min-w-0 overflow-hidden">
        {activeTab === 'workspace' && (
          <WorkspacePage
            roles={roles}
            modelProfiles={modelsConfig?.profiles ?? []}
            installedModels={health?.installed_models ?? modelsConfig?.installed_models ?? []}
            ollamaReachable={Boolean(health?.ollama_reachable)}
            activeMeeting={activeMeeting}
            activeRun={activeRun}
            onUpdateActive={(meeting, run) => {
              setActiveMeeting(meeting);
              setActiveRun(run);
            }}
            onNotify={notify}
          />
        )}

        {activeTab === 'history' && (
          <HistoryPage
            onOpenMeeting={handleOpenMeeting}
            onNewMeeting={handleNewMeeting}
            onNotify={notify}
          />
        )}

        {activeTab === 'roles' && (
          <RolesPage roles={roles} onRolesChanged={setRoles} onNotify={notify} />
        )}

        {activeTab === 'glossary' && <GlossaryPage onNotify={notify} />}
      </main>

      <StatusModal
        open={statusModalOpen}
        onClose={() => setStatusModalOpen(false)}
        health={health}
        modelsConfig={modelsConfig}
        loading={healthLoading}
        onRefresh={() => void refreshSystemStatus()}
      />

      <ToastContainer toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}

export default App;
