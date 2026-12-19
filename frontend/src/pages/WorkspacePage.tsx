import { useEffect, useRef, useState } from 'react';
import { Sparkles } from 'lucide-react';
import { apiClient } from '../api/client';
import { ProgressPanel } from '../components/ProgressPanel';
import { SplitViewWorkspace } from '../components/SplitViewWorkspace';
import { TranscriptPane } from '../components/TranscriptPane';
import { UploadPanel, type UploadAndGenerateData } from '../components/UploadPanel';
import type {
  GenerateMinutesRequest,
  MeetingDetail,
  MinutesDocument,
  MinutesRunDetail,
  ModelProfile,
  ProgressEvent,
  RoleProfile,
} from '../types/api';

interface WorkspacePageProps {
  roles: RoleProfile[];
  modelProfiles: ModelProfile[];
  installedModels: string[];
  ollamaReachable: boolean;
  activeMeeting: MeetingDetail | null;
  activeRun: MinutesRunDetail | null;
  onUpdateActive: (meeting: MeetingDetail | null, run: MinutesRunDetail | null) => void;
  onNotify: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
}

export function WorkspacePage({
  roles,
  modelProfiles,
  installedModels,
  ollamaReachable,
  activeMeeting,
  activeRun,
  onUpdateActive,
  onNotify,
}: WorkspacePageProps) {
  const [submitting, setSubmitting] = useState(false);
  const [savingEdits, setSavingEdits] = useState(false);

  // Active job / SSE progress state
  const [jobState, setJobState] = useState<{
    meeting: MeetingDetail;
    request: GenerateMinutesRequest;
    roleName: string;
    modelLabel: string;
    startedAt: number;
    event: ProgressEvent | null;
    error: string | null;
  } | null>(null);

  const sseUnsubRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    return () => {
      sseUnsubRef.current?.();
    };
  }, []);

  const startGenerationJob = async (
    meeting: MeetingDetail,
    genConfig: GenerateMinutesRequest,
  ) => {
    sseUnsubRef.current?.();

    const roleObj = roles.find((r) => r.id === genConfig.role_profile_id);
    const modelObj = modelProfiles.find((m) => m.id === genConfig.model_profile);

    setJobState({
      meeting,
      request: genConfig,
      roleName: roleObj?.name ?? genConfig.role_profile_id,
      modelLabel: modelObj?.label ?? genConfig.model_name ?? genConfig.model_profile,
      startedAt: Date.now(),
      event: {
        stage: 'parsing',
        message: 'Uruchamianie zadania w lokalnym backendzie...',
        current: 0,
        total: 0,
        percent: 4,
        status: 'running',
      },
      error: null,
    });

    try {
      const { job_id } = await apiClient.generateMinutes(meeting.id, genConfig);

      sseUnsubRef.current = apiClient.subscribeJobEvents(job_id, {
        onEvent: async (ev) => {
          setJobState((prev) => (prev ? { ...prev, event: ev, error: ev.error ?? null } : prev));

          if (ev.status === 'completed' && ev.run_id) {
            try {
              const [freshMeeting, runDetail] = await Promise.all([
                apiClient.getMeeting(meeting.id),
                apiClient.getRun(ev.run_id),
              ]);
              setJobState(null);
              onUpdateActive(freshMeeting, runDetail);
              onNotify(
                'success',
                'Wygenerowano streszczenie',
                `Rola: ${runDetail.role_name} · Gotowe do przeglądu i eksportu.`,
              );
            } catch (fetchErr) {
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
            onNotify('error', 'Generowanie nie powiodło się', ev.error ?? undefined);
          }
        },
        onError: (err) => {
          setJobState((prev) => (prev ? { ...prev, error: err.message } : prev));
        },
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Nie udało się uruchomić generowania.';
      setJobState((prev) => (prev ? { ...prev, error: msg } : prev));
      onNotify('error', 'Błąd uruchomienia generowania', msg);
    }
  };

  const handleUploadAndGenerate = async (data: UploadAndGenerateData) => {
    setSubmitting(true);
    try {
      const uploadedMeeting = await apiClient.uploadMeeting({
        file: data.mode === 'file' ? data.file : null,
        text: data.mode === 'paste' ? data.text : undefined,
        title: data.title,
        adhocGlossary: data.adhocGlossary,
      });
      setSubmitting(false);
      await startGenerationJob(uploadedMeeting, data.generateConfig);
    } catch (err) {
      setSubmitting(false);
      onNotify(
        'error',
        'Błąd przesyłania transkrypcji',
        err instanceof Error ? err.message : 'Sprawdź format pliku lub połączenie z backendem.',
      );
    }
  };

  const handleSelectExistingRun = async (runId: string) => {
    if (!activeMeeting) return;
    try {
      const runDetail = await apiClient.getRun(runId);
      onUpdateActive(activeMeeting, runDetail);
    } catch (err) {
      onNotify(
        'error',
        'Nie udało się wczytać widoku roli',
        err instanceof Error ? err.message : undefined,
      );
    }
  };

  const handleGenerateForRole = async (roleId: string) => {
    if (!activeMeeting) return;
    const baseConfig = activeRun?.config ?? {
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

    await startGenerationJob(activeMeeting, {
      ...baseConfig,
      role_profile_id: roleId,
      force_reextract: false,
    });
  };

  const handleSaveEdits = async (doc: MinutesDocument) => {
    if (!activeMeeting || !activeRun) return;
    setSavingEdits(true);
    try {
      const updatedRun = await apiClient.saveEditedMinutes(activeRun.id, doc);
      onUpdateActive(activeMeeting, updatedRun);
      onNotify('success', 'Zapisano zmiany w SQLite', 'Eksport będzie korzystał z edytowanej wersji.');
    } catch (err) {
      onNotify(
        'error',
        'Błąd zapisu edycji',
        err instanceof Error ? err.message : undefined,
      );
    } finally {
      setSavingEdits(false);
    }
  };

  const handleResetEdits = async () => {
    if (!activeMeeting || !activeRun) return;
    setSavingEdits(true);
    try {
      const resetRun = await apiClient.resetEditedMinutes(activeRun.id);
      onUpdateActive(activeMeeting, resetRun);
      onNotify('info', 'Przywrócono wersję wygenerowaną przez AI');
    } catch (err) {
      onNotify(
        'error',
        'Nie udało się przywrócić wersji AI',
        err instanceof Error ? err.message : undefined,
      );
    } finally {
      setSavingEdits(false);
    }
  };

  // 1. Live SSE Progress View
  if (jobState) {
    return (
      <div className="h-screen overflow-y-auto">
        <ProgressPanel
          meetingTitle={jobState.meeting.title}
          roleName={jobState.roleName}
          modelLabel={jobState.modelLabel}
          event={jobState.event}
          startedAt={jobState.startedAt}
          errorMessage={jobState.error}
          onCancel={() => {
            sseUnsubRef.current?.();
            setJobState(null);
          }}
          onRetry={() => startGenerationJob(jobState.meeting, jobState.request)}
        />
      </div>
    );
  }

  // 2. Active Meeting Split-View Workspace
  if (activeMeeting && activeRun) {
    return (
      <SplitViewWorkspace
        meeting={activeMeeting}
        run={activeRun}
        roles={roles}
        savingEdits={savingEdits}
        onSaveEdits={handleSaveEdits}
        onResetEdits={handleResetEdits}
        onSelectExistingRun={handleSelectExistingRun}
        onGenerateForRole={handleGenerateForRole}
        onNotify={onNotify}
      />
    );
  }

  // 2b. Uploaded Meeting without generated runs yet
  if (activeMeeting && !activeRun) {
    return (
      <div className="h-screen grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-slate-200 dark:divide-slate-800 overflow-hidden">
        <div className="lg:col-span-6 flex items-center justify-center p-8 bg-white dark:bg-slate-900">
          <div className="max-w-md w-full space-y-4 text-center">
            <div className="h-12 w-12 rounded-2xl bg-indigo-50 dark:bg-indigo-950/70 text-indigo-600 dark:text-indigo-400 flex items-center justify-center mx-auto">
              <Sparkles className="h-6 w-6" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-slate-900 dark:text-white">
                {activeMeeting.title}
              </h2>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                Transkrypcja została zapisana ({activeMeeting.utterances.length} wypowiedzi), ale
                nie wygenerowano jeszcze żadnego widoku roli. Wybierz rolę, aby rozpocząć:
              </p>
            </div>
            <div className="flex flex-wrap justify-center gap-2 pt-2">
              {roles.map((r) => (
                <button
                  key={r.id}
                  type="button"
                  onClick={() => void handleGenerateForRole(r.id)}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-200 dark:border-indigo-800 bg-indigo-50/70 dark:bg-indigo-950/50 hover:bg-indigo-600 hover:text-white px-3.5 py-2 text-xs font-semibold text-indigo-700 dark:text-indigo-300 transition cursor-pointer"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  {r.name}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => onUpdateActive(null, null)}
              className="text-xs text-slate-400 hover:text-slate-600 dark:hover:text-slate-200 underline cursor-pointer"
            >
              Wróć do wgrywania nowego spotkania
            </button>
          </div>
        </div>
        <div className="lg:col-span-6 min-h-0 h-full overflow-hidden">
          <TranscriptPane
            utterances={activeMeeting.utterances}
            highlightedCodes={[]}
            highlightTrigger={0}
            onClearHighlight={() => {}}
          />
        </div>
      </div>
    );
  }

  // 3. New Meeting Upload & Generation Panel
  return (
    <div className="h-screen overflow-y-auto">
      <UploadPanel
        roles={roles}
        modelProfiles={modelProfiles}
        installedModels={installedModels}
        ollamaReachable={ollamaReachable}
        submitting={submitting}
        onSubmit={handleUploadAndGenerate}
      />
    </div>
  );
}
