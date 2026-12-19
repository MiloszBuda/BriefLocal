import type {
  ASRDownloadResponse,
  ASRProfileId,
  ASRStatusResponse,
  AdhocGlossaryEntry,
  GenerateJobResponse,
  GenerateMinutesRequest,
  GlossaryTerm,
  GlossaryTermPayload,
  HardwareOverride,
  HardwareStatusResponse,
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

interface TauriInternals {
  invoke?: <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
}

let cachedApiBaseUrl: string | null = null;
let apiBaseUrlPromise: Promise<string> | null = null;

export function isTauriDesktop(): boolean {
  return typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window;
}

/**
 * Resolves the API base URL once:
 * - In Tauri v2 desktop mode, invokes `get_backend_url` (e.g. `http://127.0.0.1:54321`)
 *   and returns `${url}/api`.
 * - In regular web / Vite dev mode, returns `'/api'`.
 */
export function getApiBaseUrl(): Promise<string> {
  if (cachedApiBaseUrl !== null) {
    return Promise.resolve(cachedApiBaseUrl);
  }
  if (!apiBaseUrlPromise) {
    apiBaseUrlPromise = (async () => {
      if (isTauriDesktop()) {
        try {
          const internals = (window as unknown as { __TAURI_INTERNALS__?: TauriInternals })
            .__TAURI_INTERNALS__;
          if (internals && typeof internals.invoke === 'function') {
            const backendOrigin = await internals.invoke<string>('get_backend_url');
            if (typeof backendOrigin === 'string' && backendOrigin.trim().length > 0) {
              const trimmed = backendOrigin.trim().replace(/\/+$/, '');
              cachedApiBaseUrl = trimmed.endsWith('/api') ? trimmed : `${trimmed}/api`;
              return cachedApiBaseUrl;
            }
          }
        } catch {
          // Fall back cleanly to relative '/api' if Tauri invoke is unavailable
        }
      }
      cachedApiBaseUrl = '/api';
      return cachedApiBaseUrl;
    })();
  }
  return apiBaseUrlPromise;
}

async function resolveApiPath(path: string): Promise<string> {
  const base = await getApiBaseUrl();
  const suffix = path.startsWith('/api/')
    ? path.slice(4)
    : path === '/api'
      ? ''
      : path.startsWith('/')
        ? path
        : `/${path}`;
  return `${base}${suffix}`;
}

async function triggerBlobDownload(response: Response, fallbackFilename: string): Promise<void> {
  const blob = await response.blob();
  const disposition = response.headers.get('Content-Disposition') ?? '';
  const filenameMatch = disposition.match(/filename\*?=(?:UTF-8''|"?)([^";\n]+)/i);
  const filename = filenameMatch
    ? decodeURIComponent(filenameMatch[1].replace(/"/g, ''))
    : fallbackFilename;

  const blobUrl = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = blobUrl;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(blobUrl);
}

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
  const url = await resolveApiPath(path);
  const method = (init?.method ?? 'GET').toUpperCase();
  const hasJsonBody =
    init?.body !== undefined &&
    init?.body !== null &&
    !(init.body instanceof FormData) &&
    method !== 'GET' &&
    method !== 'HEAD';

  let fetchInit: RequestInit | undefined = init;
  if (hasJsonBody || init?.headers !== undefined) {
    const headers = new Headers(init?.headers);
    if (hasJsonBody && !headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }
    fetchInit = {
      ...init,
      headers,
    };
  }

  const response = await fetch(url, fetchInit);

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

  // Hardware Detection & Adaptive Profile
  getHardwareStatus(): Promise<HardwareStatusResponse> {
    return request<HardwareStatusResponse>('/api/hardware');
  },

  setHardwareOverride(override: HardwareOverride): Promise<HardwareStatusResponse> {
    return request<HardwareStatusResponse>('/api/hardware', {
      method: 'PUT',
      body: JSON.stringify({ override }),
    });
  },

  refreshHardwareStatus(): Promise<HardwareStatusResponse> {
    return request<HardwareStatusResponse>('/api/hardware/refresh', {
      method: 'POST',
    });
  },

  // Local ASR (Whisper)
  getAsrStatus(): Promise<ASRStatusResponse> {
    return request<ASRStatusResponse>('/api/asr/status');
  },

  downloadAsrModel(profile: ASRProfileId): Promise<ASRDownloadResponse> {
    return request<ASRDownloadResponse>('/api/asr/download', {
      method: 'POST',
      body: JSON.stringify({ profile }),
    });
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

  createMeetingFromAudio(params: {
    file: File;
    title?: string;
    adhocGlossary?: AdhocGlossaryEntry[];
    asrProfile: ASRProfileId;
    generateConfig: GenerateMinutesRequest;
  }): Promise<GenerateJobResponse> {
    const formData = new FormData();
    formData.append('file', params.file);
    if (params.title && params.title.trim()) {
      formData.append('title', params.title.trim());
    }
    const cleanGlossary = (params.adhocGlossary ?? []).filter(
      (entry) => entry.term.trim().length > 0 && entry.expansion.trim().length > 0,
    );
    formData.append('adhoc_glossary', JSON.stringify(cleanGlossary));
    formData.append('asr_profile', params.asrProfile);
    formData.append('config_json', JSON.stringify(params.generateConfig));

    return request<GenerateJobResponse>('/api/meetings/from-audio', {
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
    let eventSource: EventSource | null = null;
    let closedByTerminalState = false;
    let unsubscribed = false;

    const connect = (baseUrl: string) => {
      if (unsubscribed) return;
      const url = `${baseUrl}/jobs/${encodeURIComponent(jobId)}/events`;
      const es = new EventSource(url);
      eventSource = es;

      const handlePayload = (rawData: string) => {
        if (unsubscribed) return;
        try {
          const parsed = JSON.parse(rawData) as ProgressEvent;
          handlers.onEvent(parsed);
          if (parsed.status === 'completed' || parsed.status === 'failed') {
            closedByTerminalState = true;
            es.close();
          }
        } catch {
          // Ignore non-JSON heartbeat pings
        }
      };

      es.onmessage = (ev) => {
        handlePayload(ev.data);
      };

      // Also listen for named events in case backend emits `event: progress` / `done` / `error`
      es.addEventListener('progress', (ev) => {
        handlePayload((ev as MessageEvent).data);
      });
      es.addEventListener('completed', (ev) => {
        handlePayload((ev as MessageEvent).data);
      });
      es.addEventListener('failed', (ev) => {
        handlePayload((ev as MessageEvent).data);
      });

      es.onerror = () => {
        if (!closedByTerminalState && !unsubscribed) {
          es.close();
          handlers.onError?.(
            new Error('Połączenie strumienia postępu (SSE) zostało przerwane.'),
          );
        }
      };
    };

    if (cachedApiBaseUrl !== null) {
      connect(cachedApiBaseUrl);
    } else {
      void getApiBaseUrl().then(connect);
    }

    return () => {
      unsubscribed = true;
      closedByTerminalState = true;
      eventSource?.close();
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
    const base = cachedApiBaseUrl ?? '/api';
    return `${base}/runs/${encodeURIComponent(runId)}/export?${qs}`;
  },

  async downloadExport(
    runId: string,
    format: 'md' | 'docx' | 'json',
    useEdited = true,
    fallbackFilename?: string,
  ): Promise<void> {
    const qs = new URLSearchParams({
      format,
      use_edited: String(useEdited),
    }).toString();
    const url = await resolveApiPath(`/api/runs/${encodeURIComponent(runId)}/export?${qs}`);
    const response = await fetch(url);
    if (!response.ok) {
      throw new ApiError(response.status, `Eksport nie powiódł się (HTTP ${response.status})`);
    }

    await triggerBlobDownload(
      response,
      `${fallbackFilename || `minutes-${runId.slice(0, 8)}`}.${format}`,
    );
  },

  async exportTranscript(
    meetingId: string,
    format: 'txt' | 'vtt',
    fallbackFilename?: string,
  ): Promise<void> {
    const qs = new URLSearchParams({ format }).toString();
    const url = await resolveApiPath(
      `/api/meetings/${encodeURIComponent(meetingId)}/transcript/export?${qs}`,
    );
    const response = await fetch(url);
    if (!response.ok) {
      throw new ApiError(
        response.status,
        `Eksport transkrypcji nie powiódł się (HTTP ${response.status})`,
      );
    }

    await triggerBlobDownload(
      response,
      `${fallbackFilename || `transcript-${meetingId.slice(0, 8)}`}.${format}`,
    );
  },
};
