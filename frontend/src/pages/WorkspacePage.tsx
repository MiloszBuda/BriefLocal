import { useState } from 'react';
import { apiClient } from '../api/client';
import { ProgressPanel } from '../components/ProgressPanel';
import { SplitViewWorkspace } from '../components/SplitViewWorkspace';
import { TranscriptPane } from '../components/TranscriptPane';
import { UploadPanel, type UploadAndGenerateData } from '../components/UploadPanel';
import type {
  ASRProfileId,
  ASRStatusResponse,
  GenerateMinutesRequest,
  MeetingDetail,
  MinutesDocument,
  MinutesRunDetail,
  ModelProfile,
  PipelineConfig,
  ProgressEvent,
  RoleProfile,
  SpeedMode,
} from '../types/api';

export interface ActiveJobState {
  jobId: string | null;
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
}

interface WorkspacePageProps {
  roles: RoleProfile[];
  modelProfiles: ModelProfile[];
  backendReachable: boolean;
  ollamaReachable: boolean;
  defaultAsrProfile: ASRProfileId;
  recommendedSpeedMode?: SpeedMode;
  asrStatus: ASRStatusResponse | null;
  activeMeeting: MeetingDetail | null;
  activeRun: MinutesRunDetail | null;
  jobState: ActiveJobState | null;
  submitting: boolean;
  sidebarCollapsed: boolean;
  onOpenSettings: () => void;
  onUpdateActive: (meeting: MeetingDetail | null, run: MinutesRunDetail | null) => void;
  onStartUploadAndGenerate: (data: UploadAndGenerateData) => Promise<void>;
  onStartGenerateForRole: (
    meeting: MeetingDetail,
    roleId: string,
    baseConfig?: PipelineConfig,
  ) => Promise<void>;
  onCancelJob: () => void;
  onRetryJob: () => void;
  onDirtyChange: (dirty: boolean) => void;
  onNotify: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
}

export function WorkspacePage({
  roles,
  modelProfiles,
  backendReachable,
  ollamaReachable,
  defaultAsrProfile,
  recommendedSpeedMode,
  asrStatus,
  activeMeeting,
  activeRun,
  jobState,
  submitting,
  sidebarCollapsed,
  onOpenSettings,
  onUpdateActive,
  onStartUploadAndGenerate,
  onStartGenerateForRole,
  onCancelJob,
  onRetryJob,
  onDirtyChange,
  onNotify,
}: WorkspacePageProps) {
  const [savingEdits, setSavingEdits] = useState(false);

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
    await onStartGenerateForRole(activeMeeting, roleId, activeRun?.config);
  };

  const handleSaveEdits = async (doc: MinutesDocument): Promise<boolean> => {
    if (!activeMeeting || !activeRun) return false;
    setSavingEdits(true);
    try {
      const updatedRun = await apiClient.saveEditedMinutes(activeRun.id, doc);
      onUpdateActive(activeMeeting, updatedRun);
      onNotify('success', 'Zapisano zmiany', 'Eksport uwzględni edytowaną wersję.');
      return true;
    } catch (err) {
      onNotify(
        'error',
        'Błąd zapisu edycji',
        err instanceof Error ? err.message : undefined,
      );
      return false;
    } finally {
      setSavingEdits(false);
    }
  };

  const handleResetEdits = async (): Promise<boolean> => {
    if (!activeMeeting || !activeRun) return false;
    setSavingEdits(true);
    try {
      const resetRun = await apiClient.resetEditedMinutes(activeRun.id);
      onUpdateActive(activeMeeting, resetRun);
      onNotify('info', 'Przywrócono wersję oryginalną');
      return true;
    } catch (err) {
      onNotify(
        'error',
        'Nie udało się przywrócić wersji oryginalnej',
        err instanceof Error ? err.message : undefined,
      );
      return false;
    } finally {
      setSavingEdits(false);
    }
  };

  // 1. Live SSE Progress View (managed in App.tsx so tab switches never drop progress or leak SSE)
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
          onCancel={onCancelJob}
          onRetry={onRetryJob}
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
        onDirtyChange={onDirtyChange}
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
        backendReachable={backendReachable}
        ollamaReachable={ollamaReachable}
        submitting={submitting}
        sidebarCollapsed={sidebarCollapsed}
        defaultAsrProfile={defaultAsrProfile}
        recommendedSpeedMode={recommendedSpeedMode}
        asrStatus={asrStatus}
        onOpenSettings={onOpenSettings}
        onNotify={onNotify}
        onSubmit={(data) => void onStartUploadAndGenerate(data)}
      />
    </div>
  );
}
