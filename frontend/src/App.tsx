import { useCallback, useEffect, useRef, useState } from 'react';
import { apiClient } from './api/client';
import { HalftoneBackdrop } from './components/HalftoneBackdrop';
import { Sidebar, type NavTab } from './components/Sidebar';
import { ToastContainer, type ToastMessage } from './components/Toast';
import {
  ASR_PROFILE_STORAGE_KEY,
  getStoredAsrProfile,
  type UploadAndGenerateData,
} from './components/UploadPanel';
import { GlossaryPage } from './pages/GlossaryPage';
import { HistoryPage } from './pages/HistoryPage';
import { RolesPage } from './pages/RolesPage';
import { SettingsPage } from './pages/SettingsPage';
import { WorkspacePage, type ActiveJobState } from './pages/WorkspacePage';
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
  ASRStatusResponse,
  GenerateMinutesRequest,
  HardwareOverride,
  HardwareStatusResponse,
  HealthResponse,
  MeetingDetail,
  MinutesRunDetail,
  ModelsConfigResponse,
  PipelineConfig,
  RoleProfile,
} from './types/api';
import { getShortModelLabelById } from './utils/format';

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

function isAbortError(err: unknown): boolean {
  return (
    (err instanceof DOMException && err.name === 'AbortError') ||
    (err instanceof Error && err.name === 'AbortError')
  );
}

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
    if (typeof window !== 'undefined' && window.innerWidth < 768) {
      return true;
    }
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
  const [asrStatus, setAsrStatus] = useState<ASRStatusResponse | null>(null);
  const [roles, setRoles] = useState<RoleProfile[]>(FALLBACK_ROLES);

  const [activeMeeting, setActiveMeeting] = useState<MeetingDetail | null>(null);
  const [activeRun, setActiveRun] = useState<MinutesRunDetail | null>(null);
  const [hasDirtyEdits, setHasDirtyEdits] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [jobState, setJobState] = useState<ActiveJobState | null>(null);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);

  const sseUnsubRef = useRef<(() => void) | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const jobSeqRef = useRef(0);
  const jobStateRef = useRef<ActiveJobState | null>(null);
  jobStateRef.current = jobState;

  const activePalette = darkMode
    ? getDarkPalette(darkPaletteId)
    : getLightPalette(lightPaletteId);

  const backendReachable = health === null ? true : health.status !== 'offline';
  const ollamaReachable = health === null ? true : backendReachable && Boolean(health.ollama_reachable);

  const isJobRunning =
    Boolean(jobState) &&
    !jobState?.error &&
    jobState?.event?.status !== 'completed' &&
    jobState?.event?.status !== 'failed' &&
    jobState?.event?.status !== 'cancelled';

  // Auto-collapse sidebar on narrow screens (< 768px)
  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const mql = window.matchMedia('(max-width: 767px)');
    const handleChange = (e: MediaQueryListEvent) => {
      if (e.matches) {
        setSidebarCollapsed(true);
      }
    };
    mql.addEventListener('change', handleChange);
    return () => mql.removeEventListener('change', handleChange);
  }, []);

  // Clean up active SSE / fetch requests on App unmount
  useEffect(() => {
    return () => {
      jobSeqRef.current += 1;
      abortControllerRef.current?.abort();
      sseUnsubRef.current?.();
    };
  }, []);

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
    if (typeof window !== 'undefined' && window.innerWidth < 768) return;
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

  const loadRoles = useCallback(async () => {
    try {
      const data = await apiClient.listRoles();
      if (data.length > 0) setRoles(data);
    } catch {
      // Keep fallback presets if backend is unreachable
    }
  }, []);

  const refreshSystemStatus = useCallback(async () => {
    setHealthLoading(true);
    try {
      const [h, m, hw, asr] = await Promise.all([
        apiClient.getHealth(),
        apiClient.getModelsConfig().catch(() => null),
        apiClient.getHardwareStatus().catch(() => null),
        apiClient.getAsrStatus().catch(() => null),
      ]);
      setHealth(h);
      if (m) setModelsConfig(m);
      if (hw) setHardwareStatus(hw);
      if (asr) setAsrStatus(asr);
      void loadRoles();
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
  }, [loadRoles]);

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

  useEffect(() => {
    void refreshSystemStatus();
  }, [refreshSystemStatus]);

  // --- Lifted Generation & SSE Lifecycle ---
  const abortAndClearActiveJob = useCallback(
    (notifyCancel: boolean) => {
      const current = jobStateRef.current;
      const activeJobId = current?.jobId ?? null;
      const wasRunning =
        Boolean(current) &&
        !current?.error &&
        current?.event?.status !== 'completed' &&
        current?.event?.status !== 'failed' &&
        current?.event?.status !== 'cancelled';

      jobSeqRef.current += 1;
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
      sseUnsubRef.current?.();
      sseUnsubRef.current = null;
      setSubmitting(false);
      setJobState(null);

      if (activeJobId && wasRunning) {
        void apiClient.cancelJob(activeJobId).catch(() => {
          // Best-effort backend cancel
        });
      }
      if (notifyCancel && wasRunning) {
        notify('info', 'Anulowano przetwarzanie');
      }
    },
    [notify],
  );

  const startGenerationJob = useCallback(
    async (meeting: MeetingDetail, genConfig: GenerateMinutesRequest) => {
      const seq = ++jobSeqRef.current;
      abortControllerRef.current?.abort();
      sseUnsubRef.current?.();
      sseUnsubRef.current = null;
      const controller = new AbortController();
      abortControllerRef.current = controller;

      const roleObj = roles.find((r) => r.id === genConfig.role_profile_id);
      const shortModel = getShortModelLabelById(
        genConfig.model_profile || genConfig.model_name,
        modelsConfig?.profiles ?? [],
      );

      setJobState({
        jobId: null,
        meeting,
        meetingTitle: meeting.title,
        isAudio: false,
        request: genConfig,
        roleName: roleObj?.name ?? genConfig.role_profile_id,
        modelLabel: shortModel,
        startedAt: Date.now(),
        event: {
          stage: 'parsing',
          message: 'Uruchamianie zadania...',
          current: 0,
          total: 0,
          percent: 4,
          status: 'running',
        },
        error: null,
      });

      try {
        const { job_id } = await apiClient.generateMinutes(
          meeting.id,
          genConfig,
          controller.signal,
        );
        if (jobSeqRef.current !== seq) return;

        setJobState((prev) => (prev ? { ...prev, jobId: job_id } : prev));

        sseUnsubRef.current = apiClient.subscribeJobEvents(job_id, {
          onEvent: async (ev) => {
            if (jobSeqRef.current !== seq) return;
            setJobState((prev) =>
              prev ? { ...prev, event: ev, error: ev.error ?? null } : prev,
            );

            if (ev.status === 'completed' && ev.run_id) {
              try {
                const [freshMeeting, runDetail] = await Promise.all([
                  apiClient.getMeeting(ev.meeting_id || meeting.id),
                  apiClient.getRun(ev.run_id),
                ]);
                if (jobSeqRef.current !== seq) return;
                sseUnsubRef.current = null;
                setJobState(null);
                setActiveMeeting(freshMeeting);
                setActiveRun(runDetail);
                notify(
                  'success',
                  'Wygenerowano streszczenie',
                  `Rola: ${runDetail.role_name}`,
                );
              } catch (fetchErr) {
                if (jobSeqRef.current !== seq) return;
                setJobState((prev) =>
                  prev
                    ? {
                        ...prev,
                        error:
                          fetchErr instanceof Error
                            ? fetchErr.message
                            : 'Nie udało się pobrać gotowego streszczenia.',
                      }
                    : prev,
                );
              }
            } else if (ev.status === 'failed') {
              notify('error', 'Generowanie nie powiodło się', ev.error ?? undefined);
            } else if (ev.status === 'cancelled') {
              sseUnsubRef.current = null;
              setJobState(null);
              notify('info', 'Zadanie zostało anulowane');
            }
          },
          onError: (err) => {
            if (jobSeqRef.current !== seq) return;
            setJobState((prev) => (prev ? { ...prev, error: err.message } : prev));
          },
        });
      } catch (err) {
        if (jobSeqRef.current !== seq || isAbortError(err)) return;
        const msg = err instanceof Error ? err.message : 'Nie udało się uruchomić generowania.';
        setJobState((prev) => (prev ? { ...prev, error: msg } : prev));
        notify('error', 'Błąd uruchomienia generowania', msg);
      }
    },
    [roles, modelsConfig, notify],
  );

  const startAudioGenerationJob = useCallback(
    async (data: UploadAndGenerateData) => {
      if (!data.file) return;
      const seq = ++jobSeqRef.current;
      abortControllerRef.current?.abort();
      sseUnsubRef.current?.();
      sseUnsubRef.current = null;
      const controller = new AbortController();
      abortControllerRef.current = controller;

      const genConfig = data.generateConfig;
      const roleObj = roles.find((r) => r.id === genConfig.role_profile_id);
      const shortModel = getShortModelLabelById(
        genConfig.model_profile || genConfig.model_name,
        modelsConfig?.profiles ?? [],
      );
      const asrLabel =
        data.asrProfile === 'large-v3-turbo' ? 'Whisper Turbo' : 'Whisper Small';

      setJobState({
        jobId: null,
        meeting: null,
        meetingTitle: data.title,
        isAudio: true,
        asrLabel,
        audioUploadData: data,
        request: genConfig,
        roleName: roleObj?.name ?? genConfig.role_profile_id,
        modelLabel: shortModel,
        startedAt: Date.now(),
        event: {
          stage: 'transcribing',
          message: 'Przesyłanie pliku audio (0%)...',
          current: 0,
          total: 100,
          percent: 1,
          status: 'running',
        },
        error: null,
      });

      try {
        const { job_id } = await apiClient.createMeetingFromAudio({
          file: data.file,
          title: data.title,
          adhocGlossary: data.adhocGlossary,
          asrProfile: data.asrProfile,
          generateConfig: genConfig,
          signal: controller.signal,
          onUploadProgress: (uploadPct) => {
            if (jobSeqRef.current !== seq) return;
            setJobState((prev) =>
              prev && prev.jobId === null
                ? {
                    ...prev,
                    event: {
                      stage: 'transcribing',
                      message:
                        uploadPct < 100
                          ? `Przesyłanie pliku audio (${uploadPct}%)...`
                          : 'Plik przesłany — uruchamianie transkrypcji audio...',
                      current: uploadPct,
                      total: 100,
                      percent: Math.max(1, Math.round(uploadPct * 0.15)),
                      status: 'running',
                    },
                  }
                : prev,
            );
          },
        });
        if (jobSeqRef.current !== seq) return;

        setJobState((prev) => (prev ? { ...prev, jobId: job_id } : prev));

        sseUnsubRef.current = apiClient.subscribeJobEvents(job_id, {
          onEvent: async (ev) => {
            if (jobSeqRef.current !== seq) return;
            setJobState((prev) =>
              prev ? { ...prev, event: ev, error: ev.error ?? null } : prev,
            );

            if (ev.status === 'completed' && ev.run_id) {
              try {
                let freshMeeting: MeetingDetail;
                let runDetail: MinutesRunDetail;

                if (ev.meeting_id) {
                  [freshMeeting, runDetail] = await Promise.all([
                    apiClient.getMeeting(ev.meeting_id),
                    apiClient.getRun(ev.run_id),
                  ]);
                } else {
                  runDetail = await apiClient.getRun(ev.run_id);
                  freshMeeting = await apiClient.getMeeting(runDetail.meeting_id);
                }
                if (jobSeqRef.current !== seq) return;

                sseUnsubRef.current = null;
                setJobState(null);
                setActiveMeeting(freshMeeting);
                setActiveRun(runDetail);
                notify(
                  'success',
                  'Wygenerowano transkrypcję i streszczenie',
                  `Rola: ${runDetail.role_name}`,
                );
              } catch (fetchErr) {
                if (jobSeqRef.current !== seq) return;
                setJobState((prev) =>
                  prev
                    ? {
                        ...prev,
                        error:
                          fetchErr instanceof Error
                            ? fetchErr.message
                            : 'Nie udało się pobrać gotowego streszczenia.',
                      }
                    : prev,
                );
              }
            } else if (ev.status === 'failed') {
              notify('error', 'Przetwarzanie audio nie powiodło się', ev.error ?? undefined);
            } else if (ev.status === 'cancelled') {
              sseUnsubRef.current = null;
              setJobState(null);
              notify('info', 'Zadanie zostało anulowane');
            }
          },
          onError: (err) => {
            if (jobSeqRef.current !== seq) return;
            setJobState((prev) => (prev ? { ...prev, error: err.message } : prev));
          },
        });
      } catch (err) {
        if (jobSeqRef.current !== seq || isAbortError(err)) return;
        const msg =
          err instanceof Error ? err.message : 'Nie udało się przesłać pliku audio/wideo.';
        setJobState((prev) => (prev ? { ...prev, error: msg } : prev));
        notify('error', 'Błąd przesyłania pliku audio', msg);
      }
    },
    [roles, modelsConfig, notify],
  );

  const handleUploadAndGenerate = useCallback(
    async (data: UploadAndGenerateData) => {
      if (data.mode === 'file' && data.isAudio && data.file) {
        await startAudioGenerationJob(data);
        return;
      }

      const seq = ++jobSeqRef.current;
      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      setSubmitting(true);
      try {
        const uploadedMeeting = await apiClient.uploadMeeting({
          file: data.mode === 'file' ? data.file : null,
          text: data.mode === 'paste' ? data.text : undefined,
          title: data.title,
          adhocGlossary: data.adhocGlossary,
          signal: controller.signal,
        });
        if (jobSeqRef.current !== seq) return;
        setSubmitting(false);
        await startGenerationJob(uploadedMeeting, data.generateConfig);
      } catch (err) {
        if (jobSeqRef.current !== seq || isAbortError(err)) return;
        setSubmitting(false);
        notify(
          'error',
          'Błąd przesyłania transkrypcji',
          err instanceof Error ? err.message : 'Sprawdź format pliku lub połączenie z backendem.',
        );
      }
    },
    [startAudioGenerationJob, startGenerationJob, notify],
  );

  const handleStartGenerateForRole = useCallback(
    async (meeting: MeetingDetail, roleId: string, baseConfig?: PipelineConfig) => {
      const cfg = baseConfig ?? {
        model_profile: 'fast_4gb',
        output_language: 'auto' as const,
        enable_deep_scan: false,
        enable_llm_verification: true,
        strict_verification: false,
        enable_llm_scoring: true,
        enable_embeddings: true,
        force_reextract: false,
        mode: 'pipeline' as const,
      };
      await startGenerationJob(meeting, {
        ...cfg,
        role_profile_id: roleId,
        force_reextract: false,
      });
    },
    [startGenerationJob],
  );

  const handleRetryJob = useCallback(() => {
    const current = jobStateRef.current;
    if (!current) return;
    if (current.isAudio && current.audioUploadData) {
      void startAudioGenerationJob(current.audioUploadData);
    } else if (current.meeting) {
      void startGenerationJob(current.meeting, current.request);
    }
  }, [startAudioGenerationJob, startGenerationJob]);

  // --- Dirty Edits & Navigation Guards ---
  const confirmDiscardDirtyEdits = useCallback(() => {
    if (!hasDirtyEdits) return true;
    return window.confirm(
      'Masz niezapisane zmiany w edytowanym streszczeniu. Czy na pewno chcesz opuścić widok i odrzucić zmiany?',
    );
  }, [hasDirtyEdits]);

  const handleSelectTab = (nextTab: NavTab) => {
    if (nextTab === activeTab) return;
    if (activeTab === 'workspace' && !confirmDiscardDirtyEdits()) {
      return;
    }
    if (activeTab === 'workspace') {
      setHasDirtyEdits(false);
    }
    setActiveTab(nextTab);
  };

  const handleNewMeeting = () => {
    if (!confirmDiscardDirtyEdits()) return;
    if (isJobRunning) {
      const confirmed = window.confirm(
        'Trwa generowanie streszczenia. Czy na pewno chcesz anulować bieżące zadanie i rozpocząć nowe spotkanie?',
      );
      if (!confirmed) return;
      abortAndClearActiveJob(true);
    } else if (jobState) {
      abortAndClearActiveJob(false);
    }
    setHasDirtyEdits(false);
    setActiveMeeting(null);
    setActiveRun(null);
    setActiveTab('workspace');
  };

  const handleOpenMeeting = async (meetingId: string, preferredRunId?: string) => {
    if (!confirmDiscardDirtyEdits()) return;
    try {
      const detail = await apiClient.getMeeting(meetingId);
      const targetRunId = preferredRunId ?? detail.runs?.[0]?.id;
      if (targetRunId) {
        const runDetail = await apiClient.getRun(targetRunId);
        setHasDirtyEdits(false);
        setActiveMeeting(detail);
        setActiveRun(runDetail);
        setActiveTab('workspace');
      } else {
        setHasDirtyEdits(false);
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

  const handleMeetingDeleted = useCallback((deletedId: string) => {
    setActiveMeeting((prev) => {
      if (prev?.id === deletedId) {
        setActiveRun(null);
        setHasDirtyEdits(false);
        return null;
      }
      return prev;
    });
  }, []);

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
        onSelectTab={handleSelectTab}
        onNewMeeting={handleNewMeeting}
        hasActiveMeeting={Boolean(activeMeeting)}
        activeMeetingTitle={activeMeeting?.title}
        hasRunningJob={isJobRunning}
        runningJobTitle={jobState?.meetingTitle}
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
            backendReachable={backendReachable}
            ollamaReachable={ollamaReachable}
            defaultAsrProfile={defaultAsrProfile}
            recommendedSpeedMode={hardwareStatus?.tuning.recommended_speed_mode}
            asrStatus={asrStatus}
            activeMeeting={activeMeeting}
            activeRun={activeRun}
            jobState={jobState}
            submitting={submitting}
            sidebarCollapsed={sidebarCollapsed}
            onOpenSettings={() => handleSelectTab('settings')}
            onUpdateActive={(meeting, run) => {
              setActiveMeeting(meeting);
              setActiveRun(run);
            }}
            onStartUploadAndGenerate={handleUploadAndGenerate}
            onStartGenerateForRole={handleStartGenerateForRole}
            onCancelJob={() => abortAndClearActiveJob(true)}
            onRetryJob={handleRetryJob}
            onDirtyChange={setHasDirtyEdits}
            onNotify={notify}
          />
        )}

        {activeTab === 'history' && (
          <HistoryPage
            onOpenMeeting={handleOpenMeeting}
            onNewMeeting={handleNewMeeting}
            onMeetingDeleted={handleMeetingDeleted}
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
            backendReachable={backendReachable}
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
            initialAsrStatus={asrStatus}
            onAsrStatusChange={setAsrStatus}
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
