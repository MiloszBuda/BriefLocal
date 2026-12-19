import type {
  AdhocGlossaryEntry,
  GenerateJobResponse,
  GenerateMinutesRequest,
  GlossaryTerm,
  GlossaryTermPayload,
  HealthResponse,
  MeetingDetail,
  MeetingSummary,
  MinutesDocument,
  MinutesRunDetail,
  ModelsConfigResponse,
  ProgressEvent,
  RoleComparisonResponse,
  RoleProfile,
  RoleProfilePayload,
} from '../types/api';

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail || `HTTP ${status}`);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errBody = await response.json();
      if (typeof errBody?.detail === 'string') {
        detail = errBody.detail;
      } else if (Array.isArray(errBody?.detail)) {
        detail = errBody.detail
          .map((item: { msg?: string; loc?: string[] }) =>
            item.loc ? `${item.loc.join('.')}: ${item.msg}` : item.msg,
          )
          .join('; ');
      } else if (errBody?.message) {
        detail = errBody.message;
      }
    } catch {
      try {
        const text = await response.text();
        if (text) detail = text.slice(0, 240);
      } catch {
        // ignore fallback read failure
      }
    }
    throw new ApiError(response.status, detail);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

export const apiClient = {
  // Health & Models
  getHealth(): Promise<HealthResponse> {
    return request<HealthResponse>('/api/health');
  },

  getModelsConfig(): Promise<ModelsConfigResponse> {
    return request<ModelsConfigResponse>('/api/config/models');
  },

  // Roles CRUD
  listRoles(): Promise<RoleProfile[]> {
    return request<RoleProfile[]>('/api/roles');
  },

  createRole(payload: RoleProfilePayload): Promise<RoleProfile> {
    return request<RoleProfile>('/api/roles', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  updateRole(id: string, payload: RoleProfilePayload): Promise<RoleProfile> {
    return request<RoleProfile>(`/api/roles/${encodeURIComponent(id)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    });
  },

  deleteRole(id: string): Promise<void> {
    return request<void>(`/api/roles/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
  },

  resetRolePresets(): Promise<RoleProfile[]> {
    return request<RoleProfile[]>('/api/roles/reset-presets', {
      method: 'POST',
    });
  },

  // Glossary CRUD
  listGlossary(): Promise<GlossaryTerm[]> {
    return request<GlossaryTerm[]>('/api/glossary');
  },

  createGlossaryTerm(payload: GlossaryTermPayload): Promise<GlossaryTerm> {
    return request<GlossaryTerm>('/api/glossary', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  updateGlossaryTerm(id: string, payload: GlossaryTermPayload): Promise<GlossaryTerm> {
    return request<GlossaryTerm>(`/api/glossary/${encodeURIComponent(id)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    });
  },

  deleteGlossaryTerm(id: string): Promise<void> {
    return request<void>(`/api/glossary/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
  },

  // Meetings
  listMeetings(): Promise<MeetingSummary[]> {
    return request<MeetingSummary[]>('/api/meetings');
  },

  getMeeting(id: string): Promise<MeetingDetail> {
    return request<MeetingDetail>(`/api/meetings/${encodeURIComponent(id)}`);
  },

  deleteMeeting(id: string): Promise<void> {
    return request<void>(`/api/meetings/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
  },

  uploadMeeting(params: {
    file?: File | null;
    text?: string;
    title: string;
    adhocGlossary?: AdhocGlossaryEntry[];
  }): Promise<MeetingDetail> {
    const formData = new FormData();
    if (params.file) {
      formData.append('file', params.file);
    } else if (params.text !== undefined) {
      formData.append('text', params.text);
    }
    formData.append('title', params.title.trim() || 'Spotkanie bez tytułu');
    const cleanGlossary = (params.adhocGlossary ?? []).filter(
      (entry) => entry.term.trim().length > 0 && entry.expansion.trim().length > 0,
    );
    formData.append('adhoc_glossary', JSON.stringify(cleanGlossary));

    return request<MeetingDetail>('/api/meetings/upload', {
      method: 'POST',
      body: formData,
    });
  },

  // Generation & SSE
  generateMinutes(
    meetingId: string,
    payload: GenerateMinutesRequest,
  ): Promise<GenerateJobResponse> {
    return request<GenerateJobResponse>(
      `/api/meetings/${encodeURIComponent(meetingId)}/generate`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
    );
  },

  subscribeJobEvents(
    jobId: string,
    handlers: {
      onEvent: (event: ProgressEvent) => void;
      onError?: (err: Error) => void;
    },
  ): () => void {
    const url = `/api/jobs/${encodeURIComponent(jobId)}/events`;
    const eventSource = new EventSource(url);
    let closedByTerminalState = false;

    const handlePayload = (rawData: string) => {
      try {
        const parsed = JSON.parse(rawData) as ProgressEvent;
        handlers.onEvent(parsed);
        if (parsed.status === 'completed' || parsed.status === 'failed') {
          closedByTerminalState = true;
          eventSource.close();
        }
      } catch {
        // Ignore non-JSON heartbeat pings
      }
    };

    eventSource.onmessage = (ev) => {
      handlePayload(ev.data);
    };

    // Also listen for named events in case backend emits `event: progress` / `done` / `error`
    eventSource.addEventListener('progress', (ev) => {
      handlePayload((ev as MessageEvent).data);
    });
    eventSource.addEventListener('completed', (ev) => {
      handlePayload((ev as MessageEvent).data);
    });
    eventSource.addEventListener('failed', (ev) => {
      handlePayload((ev as MessageEvent).data);
    });

    eventSource.onerror = () => {
      if (!closedByTerminalState) {
        eventSource.close();
        handlers.onError?.(
          new Error('Połączenie strumienia postępu (SSE) zostało przerwane.'),
        );
      }
    };

    return () => {
      closedByTerminalState = true;
      eventSource.close();
    };
  },

  // Runs & Edits
  getRun(runId: string): Promise<MinutesRunDetail> {
    return request<MinutesRunDetail>(`/api/runs/${encodeURIComponent(runId)}`);
  },

  saveEditedMinutes(runId: string, document: MinutesDocument): Promise<MinutesRunDetail> {
    return request<MinutesRunDetail>(`/api/runs/${encodeURIComponent(runId)}/edited`, {
      method: 'PUT',
      body: JSON.stringify(document),
    });
  },

  resetEditedMinutes(runId: string): Promise<MinutesRunDetail> {
    return request<MinutesRunDetail>(`/api/runs/${encodeURIComponent(runId)}/edited`, {
      method: 'DELETE',
    });
  },

  // Compare 2 Roles
  compareRuns(
    meetingId: string,
    runAId: string,
    runBId: string,
  ): Promise<RoleComparisonResponse> {
    const qs = new URLSearchParams({ run_a: runAId, run_b: runBId }).toString();
    return request<RoleComparisonResponse>(
      `/api/meetings/${encodeURIComponent(meetingId)}/compare?${qs}`,
    );
  },

  // Export
  getExportUrl(
    runId: string,
    format: 'md' | 'docx' | 'json',
    useEdited = true,
  ): string {
    const qs = new URLSearchParams({
      format,
      use_edited: String(useEdited),
    }).toString();
    return `/api/runs/${encodeURIComponent(runId)}/export?${qs}`;
  },

  async downloadExport(
    runId: string,
    format: 'md' | 'docx' | 'json',
    useEdited = true,
    fallbackFilename?: string,
  ): Promise<void> {
    const url = this.getExportUrl(runId, format, useEdited);
    const response = await fetch(url);
    if (!response.ok) {
      throw new ApiError(response.status, `Eksport nie powiódł się (HTTP ${response.status})`);
    }

    const blob = await response.blob();
    const disposition = response.headers.get('Content-Disposition') ?? '';
    const filenameMatch = disposition.match(/filename\*?=(?:UTF-8''|"?)([^";\n]+)/i);
    const filename = filenameMatch
      ? decodeURIComponent(filenameMatch[1].replace(/"/g, ''))
      : `${fallbackFilename || `minutes-${runId.slice(0, 8)}`}.${format}`;

    const blobUrl = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = blobUrl;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(blobUrl);
  },
};
