import { useCallback, useEffect, useState } from 'react';
import { apiClient } from './api/client';
import { HalftoneBackdrop } from './components/HalftoneBackdrop';
import { Sidebar, type NavTab } from './components/Sidebar';
import { ToastContainer, type ToastMessage } from './components/Toast';
import { ASR_PROFILE_STORAGE_KEY, getStoredAsrProfile } from './components/UploadPanel';
import { GlossaryPage } from './pages/GlossaryPage';
import { HistoryPage } from './pages/HistoryPage';
import { RolesPage } from './pages/RolesPage';
import { SettingsPage } from './pages/SettingsPage';
import { WorkspacePage } from './pages/WorkspacePage';
import {
  applyPaletteToRoot,
  DEFAULT_DARK_PALETTE,
  DEFAULT_LIGHT_PALETTE,
  getDarkPalette,
  getLightPalette,
  STORAGE_KEYS,
  type DarkPaletteId,
  type LightPaletteId,
} from './themes/palettes';
import type {
  ASRProfileId,
  HardwareOverride,
  HardwareStatusResponse,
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
    focus_topics: [
      'roadmapa',
      'priorytety',
      'wymagania użytkownika',
      'scope',
      'terminy wydań',
      'feedback klientów',
    ],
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
    focus_topics: [
      'architektura',
      'API',
      'dług techniczny',
      'bugi',
      'wymagania techniczne',
      'środowiska/deployment',
      'estymacje',
    ],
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
    focus_topics: [
      'zasoby/staffing',
      'ryzyka dostaw',
      'zależności między zespołami',
      'velocity',
      'blokery',
      'procesy i terminy',
    ],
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
    focus_topics: [
      'wymagania klienta',
      'budżet',
      'terminy wdrożenia',
      'obiekcje',
      'konkurencja',
      'upsell',
      'ustalenia kontraktowe',
    ],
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
    focus_topics: [
      'cele strategiczne',
      'budżet/ROI',
      'kluczowe ryzyka biznesowe',
      'główne kamienie milowe',
      'decyzje wysokiego poziomu',
    ],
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
      const saved = localStorage.getItem(STORAGE_KEYS.theme);
      if (saved === 'dark') return true;
      if (saved === 'light') return false;
      return window.matchMedia?.('(prefers-color-scheme: dark)').matches ?? false;
    } catch {
      return false;
    }
  });

  const [lightPaletteId, setLightPaletteId] = useState<LightPaletteId>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEYS.lightPalette);
      return getLightPalette(saved).id as LightPaletteId;
    } catch {
      return DEFAULT_LIGHT_PALETTE;
    }
  });

  const [darkPaletteId, setDarkPaletteId] = useState<DarkPaletteId>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEYS.darkPalette);
      return getDarkPalette(saved).id as DarkPaletteId;
    } catch {
      return DEFAULT_DARK_PALETTE;
    }
  });

  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() => {
    try {
      return localStorage.getItem(STORAGE_KEYS.sidebarCollapsed) === 'true';
    } catch {
      return false;
    }
  });

  const [defaultAsrProfile, setDefaultAsrProfile] = useState<ASRProfileId>(() =>
    getStoredAsrProfile(),
  );

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(false);
  const [modelsConfig, setModelsConfig] = useState<ModelsConfigResponse | null>(null);
  const [hardwareStatus, setHardwareStatus] = useState<HardwareStatusResponse | null>(null);
  const [hardwareLoading, setHardwareLoading] = useState(false);
  const [hardwareUpdating, setHardwareUpdating] = useState(false);
  const [roles, setRoles] = useState<RoleProfile[]>(FALLBACK_ROLES);

  const [activeMeeting, setActiveMeeting] = useState<MeetingDetail | null>(null);
  const [activeRun, setActiveRun] = useState<MinutesRunDetail | null>(null);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);

  const activePalette = darkMode
    ? getDarkPalette(darkPaletteId)
    : getLightPalette(lightPaletteId);

  // Apply active halftone palette and persist preferences
  useEffect(() => {
    applyPaletteToRoot(activePalette);
    try {
      localStorage.setItem(STORAGE_KEYS.theme, darkMode ? 'dark' : 'light');
      localStorage.setItem(STORAGE_KEYS.lightPalette, lightPaletteId);
      localStorage.setItem(STORAGE_KEYS.darkPalette, darkPaletteId);
    } catch {
      // ignore storage errors
    }
  }, [activePalette, darkMode, lightPaletteId, darkPaletteId]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEYS.sidebarCollapsed, String(sidebarCollapsed));
    } catch {
      // ignore storage errors
    }
  }, [sidebarCollapsed]);

  useEffect(() => {
    try {
      localStorage.setItem(ASR_PROFILE_STORAGE_KEY, defaultAsrProfile);
    } catch {
      // ignore storage errors
    }
  }, [defaultAsrProfile]);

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
      const [h, m, hw] = await Promise.all([
        apiClient.getHealth(),
        apiClient.getModelsConfig().catch(() => null),
        apiClient.getHardwareStatus().catch(() => null),
      ]);
      setHealth(h);
      if (m) setModelsConfig(m);
      if (hw) setHardwareStatus(hw);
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

  const loadHardwareStatus = useCallback(async () => {
    setHardwareLoading(true);
    try {
      const status = await apiClient.getHardwareStatus();
      setHardwareStatus(status);
    } catch {
      // Keep existing state if backend is unreachable
    } finally {
      setHardwareLoading(false);
    }
  }, []);

  const handleRefreshHardware = useCallback(async () => {
    setHardwareLoading(true);
    try {
      const status = await apiClient.refreshHardwareStatus();
      setHardwareStatus(status);
      notify(
        'info',
        'Zaktualizowano profil sprzętowy',
        `Aktywny profil: ${status.tuning.label}`,
      );
    } catch (err) {
      notify(
        'error',
        'Nie udało się wykryć sprzętu',
        err instanceof Error ? err.message : undefined,
      );
    } finally {
      setHardwareLoading(false);
    }
  }, [notify]);

  const handleUpdateHardwareOverride = useCallback(
    async (override: HardwareOverride) => {
      setHardwareUpdating(true);
      try {
        const status = await apiClient.setHardwareOverride(override);
        setHardwareStatus(status);
        notify(
          'success',
          override === 'auto'
            ? `Przywrócono tryb automatyczny (${status.tuning.label})`
            : `Zapisano profil sprzętowy: ${status.tuning.label}`,
          `Kontekst: ${status.tuning.chat_num_ctx} tok · Chunk: ${status.tuning.chunk_target_tokens} tok · Embeddingi: ${
            status.tuning.embed_num_gpu === 0 ? 'CPU' : 'GPU'
          }`,
        );
      } catch (err) {
        notify(
          'error',
          'Nie udało się zapisać profilu sprzętowego',
          err instanceof Error ? err.message : undefined,
        );
      } finally {
        setHardwareUpdating(false);
      }
    },
    [notify],
  );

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
          'Spotkanie nie ma jeszcze wygenerowanych notatek',
          'Wybierz rolę, aby wygenerować streszczenie.',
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

  const handleSelectLightPalette = (id: LightPaletteId) => {
    setLightPaletteId(id);
    setDarkMode(false);
  };

  const handleSelectDarkPalette = (id: DarkPaletteId) => {
    setDarkPaletteId(id);
    setDarkMode(true);
  };

  return (
    <div className="relative min-h-screen flex text-[var(--ink)]">
      {/* Shared viewport-anchored continuous halftone backdrop: crisp on sidebar, strongly blurred on main */}
      <HalftoneBackdrop palette={activePalette} sidebarWidthPx={sidebarCollapsed ? 0 : 240} />

      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onNewMeeting={handleNewMeeting}
        hasActiveMeeting={Boolean(activeMeeting)}
        activeMeetingTitle={activeMeeting?.title}
        darkMode={darkMode}
        onToggleDarkMode={() => setDarkMode((d) => !d)}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
      />

      {/* Main workspace with blurred, desaturated veil over the exact same gradient */}
      <main className="relative z-10 flex-1 min-w-0 h-screen overflow-hidden workspace-veil">
        {activeTab === 'workspace' && (
          <WorkspacePage
            roles={roles}
            modelProfiles={modelsConfig?.profiles ?? []}
            ollamaReachable={health === null ? true : Boolean(health.ollama_reachable)}
            defaultAsrProfile={defaultAsrProfile}
            activeMeeting={activeMeeting}
            activeRun={activeRun}
            sidebarCollapsed={sidebarCollapsed}
            onOpenSettings={() => setActiveTab('settings')}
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
            sidebarCollapsed={sidebarCollapsed}
          />
        )}

        {activeTab === 'roles' && (
          <RolesPage
            roles={roles}
            onRolesChanged={setRoles}
            onNotify={notify}
            sidebarCollapsed={sidebarCollapsed}
          />
        )}

        {activeTab === 'glossary' && (
          <GlossaryPage onNotify={notify} sidebarCollapsed={sidebarCollapsed} />
        )}

        {activeTab === 'settings' && (
          <SettingsPage
            darkMode={darkMode}
            onSetDarkMode={setDarkMode}
            lightPaletteId={lightPaletteId}
            darkPaletteId={darkPaletteId}
            onSelectLightPalette={handleSelectLightPalette}
            onSelectDarkPalette={handleSelectDarkPalette}
            health={health}
            modelsConfig={modelsConfig}
            healthLoading={healthLoading}
            onRefreshHealth={() => void refreshSystemStatus()}
            hardwareStatus={hardwareStatus}
            hardwareLoading={hardwareLoading}
            hardwareUpdating={hardwareUpdating}
            onLoadHardware={() => void loadHardwareStatus()}
            onRefreshHardware={() => void handleRefreshHardware()}
            onSelectHardwareOverride={(override) => void handleUpdateHardwareOverride(override)}
            defaultAsrProfile={defaultAsrProfile}
            onSelectDefaultAsrProfile={setDefaultAsrProfile}
            onNotify={notify}
            sidebarCollapsed={sidebarCollapsed}
          />
        )}
      </main>

      <ToastContainer toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}

export default App;
