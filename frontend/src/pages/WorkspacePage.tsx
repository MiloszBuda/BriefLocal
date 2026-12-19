import { useEffect, useRef, useState } from 'react';
import { apiClient } from '../api/client';
import { ProgressPanel } from '../components/ProgressPanel';
import { SplitViewWorkspace } from '../components/SplitViewWorkspace';
import { TranscriptPane } from '../components/TranscriptPane';
import { UploadPanel, type UploadAndGenerateData } from '../components/UploadPanel';
import type {
  ASRProfileId,
  GenerateMinutesRequest,
  MeetingDetail,
  MinutesDocument,
  MinutesRunDetail,
  ModelProfile,
  ProgressEvent,
  RoleProfile,
} from '../types/api';
import { getShortModelLabelById } from '../utils/format';

interface WorkspacePageProps {
  roles: RoleProfile[];
  modelProfiles: ModelProfile[];
  ollamaReachable: boolean;
  defaultAsrProfile: ASRProfileId;
  activeMeeting: MeetingDetail | null;
  activeRun: MinutesRunDetail | null;
  sidebarCollapsed: boolean;
  onOpenSettings: () => void;
  onUpdateActive: (meeting: MeetingDetail | null, run: MinutesRunDetail | null) => void;
  onNotify: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
}

export function WorkspacePage({
  roles,
  modelProfiles,
  ollamaReachable,
  defaultAsrProfile,
  activeMeeting,
  activeRun,
  sidebarCollapsed,
  onOpenSettings,
  onUpdateActive,
  onNotify,
}: WorkspacePageProps) {
  const [submitting, setSubmitting] = useState(false);
  const [savingEdits, setSavingEdits] = useState(false);

  // Active job / SSE progress state
  const [jobState, setJobState] = useState<{
    meeting: MeetingDetail | null;
    meetingTitle: string;
    isAudio: boolean;
    asrLabel?: string;
    audioUploadData?: UploadAndGenerateData;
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
    const shortModel = getShortModelLabelById(
      genConfig.model_profile || genConfig.model_name,
      modelProfiles,
    );

    setJobState({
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
      const { job_id } = await apiClient.generateMinutes(meeting.id, genConfig);

      sseUnsubRef.current = apiClient.subscribeJobEvents(job_id, {
        onEvent: async (ev) => {
          setJobState((prev) => (prev ? { ...prev, event: ev, error: ev.error ?? null } : prev));

          if (ev.status === 'completed' && ev.run_id) {
            try {
              const [freshMeeting, runDetail] = await Promise.all([
                apiClient.getMeeting(ev.meeting_id || meeting.id),
                apiClient.getRun(ev.run_id),
              ]);
              setJobState(null);
              onUpdateActive(freshMeeting, runDetail);
              onNotify(
                'success',
                'Wygenerowano streszczenie',
                `Rola: ${runDetail.role_name}`,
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

  const startAudioGenerationJob = async (data: UploadAndGenerateData) => {
    if (!data.file) return;
    sseUnsubRef.current?.();

    const genConfig = data.generateConfig;
    const roleObj = roles.find((r) => r.id === genConfig.role_profile_id);
    const shortModel = getShortModelLabelById(
      genConfig.model_profile || genConfig.model_name,
      modelProfiles,
    );
    const asrLabel =
      data.asrProfile === 'large-v3-turbo' ? 'Whisper Turbo' : 'Whisper Small';

    setJobState({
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
        message: 'Przesyłanie pliku i uruchamianie transkrypcji audio...',
        current: 0,
        total: 0,
        percent: 2,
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
      });

      sseUnsubRef.current = apiClient.subscribeJobEvents(job_id, {
        onEvent: async (ev) => {
          setJobState((prev) => (prev ? { ...prev, event: ev, error: ev.error ?? null } : prev));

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

              setJobState(null);
              onUpdateActive(freshMeeting, runDetail);
              onNotify(
                'success',
                'Wygenerowano transkrypcję i streszczenie',
                `Rola: ${runDetail.role_name}`,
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
            onNotify('error', 'Przetwarzanie audio nie powiodło się', ev.error ?? undefined);
          }
        },
        onError: (err) => {
          setJobState((prev) => (prev ? { ...prev, error: err.message } : prev));
        },
      });
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : 'Nie udało się przesłać pliku audio/wideo.';
      setJobState((prev) => (prev ? { ...prev, error: msg } : prev));
      onNotify('error', 'Błąd przesyłania pliku audio', msg);
    }
  };

  const handleUploadAndGenerate = async (data: UploadAndGenerateData) => {
    if (data.mode === 'file' && data.isAudio && data.file) {
      await startAudioGenerationJob(data);
      return;
    }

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
      onNotify('success', 'Zapisano zmiany', 'Eksport uwzględni edytowaną wersję.');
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
      onNotify('info', 'Przywrócono wersję oryginalną');
    } catch (err) {
      onNotify(
        'error',
        'Nie udało się przywrócić wersji oryginalnej',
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
          meetingTitle={jobState.meetingTitle}
          roleName={jobState.roleName}
          modelLabel={jobState.modelLabel}
          asrLabel={jobState.asrLabel}
          includeTranscription={jobState.isAudio}
          event={jobState.event}
          startedAt={jobState.startedAt}
          errorMessage={jobState.error}
          sidebarCollapsed={sidebarCollapsed}
          onCancel={() => {
            sseUnsubRef.current?.();
            setJobState(null);
          }}
          onRetry={() => {
            if (jobState.isAudio && jobState.audioUploadData) {
              void startAudioGenerationJob(jobState.audioUploadData);
            } else if (jobState.meeting) {
              void startGenerationJob(jobState.meeting, jobState.request);
            }
          }}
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
        modelProfiles={modelProfiles}
        savingEdits={savingEdits}
        sidebarCollapsed={sidebarCollapsed}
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
      <div className="h-screen grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-[var(--border-strong)] overflow-hidden">
        <div
          className={`lg:col-span-6 flex items-center justify-center p-8 bg-[var(--surface)] ${
            sidebarCollapsed ? 'pl-16' : ''
          }`}
        >
          <div className="max-w-md w-full space-y-5">
            <div>
              <p className="font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-secondary)]">
                Zapisana transkrypcja · {activeMeeting.utterances.length} wypowiedzi
              </p>
              <h2 className="mt-1 text-xl font-semibold text-[var(--ink)]">
                {activeMeeting.title}
              </h2>
              <p className="mt-1.5 text-xs text-[var(--ink-secondary)]">
                Wybierz rolę, aby wygenerować streszczenie:
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              {roles.map((r) => (
                <button
                  key={r.id}
                  type="button"
                  onClick={() => void handleGenerateForRole(r.id)}
                  className="btn-editorial-secondary px-3 py-1.5 text-xs font-medium cursor-pointer"
                >
                  {r.name}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => onUpdateActive(null, null)}
              className="text-xs text-[var(--ink-muted)] hover:text-[var(--ink)] underline underline-offset-4 cursor-pointer"
            >
              Wróć do nowego spotkania
            </button>
          </div>
        </div>
        <div className="lg:col-span-6 min-h-0 h-full overflow-hidden">
          <TranscriptPane
            meetingId={activeMeeting.id}
            meetingTitle={activeMeeting.title}
            utterances={activeMeeting.utterances}
            highlightedCodes={[]}
            highlightTrigger={0}
            onClearHighlight={() => {}}
            onNotify={onNotify}
          />
        </div>
      </div>
    );
  }

  // 3. New Meeting Composer
  return (
    <div className="h-screen overflow-y-auto">
      <UploadPanel
        roles={roles}
        modelProfiles={modelProfiles}
        ollamaReachable={ollamaReachable}
        submitting={submitting}
        sidebarCollapsed={sidebarCollapsed}
        defaultAsrProfile={defaultAsrProfile}
        onOpenSettings={onOpenSettings}
        onSubmit={handleUploadAndGenerate}
      />
    </div>
  );
}
