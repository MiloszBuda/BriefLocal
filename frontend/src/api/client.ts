import type {
  ASRDownloadResponse,
  ASRProfileId,
  ASRStatusResponse,
  AdhocGlossaryEntry,
  CancelJobResponse,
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

const AUTH_TOKEN_HEADER = 'X-BriefLocal-Token';
const MAX_SSE_RECONNECT_ATTEMPTS = 3;
const SSE_RECONNECT_BASE_DELAY_MS = 800;

let cachedApiBaseUrl: string | null = null;
let apiBaseUrlPromise: Promise<string> | null = null;

let cachedAuthToken: string | null = null;
let authTokenPromise: Promise<string | null> | null = null;

export function isTauriDesktop(): boolean {
  return typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window;
}

function getTauriInvoke(): TauriInternals['invoke'] | null {
  if (!isTauriDesktop()) return null;
  const internals = (window as unknown as { __TAURI_INTERNALS__?: TauriInternals })
    .__TAURI_INTERNALS__;
  return internals && typeof internals.invoke === 'function' ? internals.invoke : null;
}

/**
 * Resolves the API base URL:
 * - In Tauri v2 desktop mode, invokes `get_backend_url` (e.g. `http://127.0.0.1:54321`)
 *   and returns `${url}/api`. Transient failures do NOT poison the cache.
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
          const invoke = getTauriInvoke();
          if (invoke) {
            const backendOrigin = await invoke<string>('get_backend_url');
            if (typeof backendOrigin === 'string' && backendOrigin.trim().length > 0) {
              const trimmed = backendOrigin.trim().replace(/\/+$/, '');
              cachedApiBaseUrl = trimmed.endsWith('/api') ? trimmed : `${trimmed}/api`;
              return cachedApiBaseUrl;
            }
          }
        } catch {
          // Transient Tauri IPC failure — do NOT permanently cache '/api'
        }
        apiBaseUrlPromise = null;
        return '/api';
      }
      cachedApiBaseUrl = '/api';
      return cachedApiBaseUrl;
    })();
  }
  return apiBaseUrlPromise;
}

/**
 * Reads optional per-launch backend auth token in Tauri desktop mode.
 * Returns null (no-op) in standard web mode. Transient IPC failures are not cached.
 */
export function getBackendAuthToken(): Promise<string | null> {
  if (!isTauriDesktop()) {
    return Promise.resolve(null);
  }
  if (cachedAuthToken !== null) {
    return Promise.resolve(cachedAuthToken);
  }
  if (!authTokenPromise) {
    authTokenPromise = (async () => {
      try {
        const invoke = getTauriInvoke();
        if (invoke) {
          const token = await invoke<string | null>('get_backend_token');
          if (typeof token === 'string' && token.trim().length > 0) {
            cachedAuthToken = token.trim();
            return cachedAuthToken;
          }
        }
      } catch {
        // Transient failure or command unavailable — allow retry on next request
      }
      authTokenPromise = null;
      return null;
    })();
  }
  return authTokenPromise;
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

/**
 * Parses a download filename from a `Content-Disposition` header.
 * Prioritizes RFC 5987 `filename*=UTF-8''...` over legacy ASCII `filename="..."`,
 * safely decoding percent-encoded UTF-8 sequences (e.g. Polish diacritics).
 */
export function parseContentDispositionFilename(
  disposition: string,
  fallbackFilename: string,
): string {
  if (!disposition) return fallbackFilename;

  // 1. Prefer RFC 5987 extended parameter: filename*=UTF-8''<percent-encoded>
  const extMatch = disposition.match(/filename\*\s*=\s*(?:UTF-8|utf-8)'[^']*'([^;\r\n]+)/i);
  if (extMatch && extMatch[1]) {
    const raw = extMatch[1].trim().replace(/^"(.*)"$/, '$1');
    try {
      const decoded = decodeURIComponent(raw).replace(/[/\\]+/g, '_').trim();
      if (decoded) return decoded;
    } catch {
      const cleaned = raw.replace(/[/\\]+/g, '_').trim();
      if (cleaned) return cleaned;
    }
  }

  // 2. Fallback to quoted or unquoted ASCII filename=
  const quotedMatch = disposition.match(/(?:^|;\s*)filename\s*=\s*"([^"\r\n]+)"/i);
  const plainMatch = quotedMatch
    ? quotedMatch
    : disposition.match(/(?:^|;\s*)filename\s*=\s*([^;\r\n]+)/i);

  if (plainMatch && plainMatch[1]) {
    const raw = plainMatch[1].trim().replace(/^"(.*)"$/, '$1');
    try {
      const decoded = decodeURIComponent(raw).replace(/[/\\]+/g, '_').trim();
      if (decoded) return decoded;
    } catch {
      const cleaned = raw.replace(/[/\\]+/g, '_').trim();
      if (cleaned) return cleaned;
    }
  }

  return fallbackFilename;
}

async function triggerBlobDownload(response: Response, fallbackFilename: string): Promise<void> {
  const blob = await response.blob();
  const disposition = response.headers.get('Content-Disposition') ?? '';
  const filename = parseContentDispositionFilename(disposition, fallbackFilename);

  const blobUrl = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = blobUrl;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => {
    URL.revokeObjectURL(blobUrl);
  }, 1000);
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

function parseErrorDetailFromText(statusText: string, rawText: string): string {
  if (!rawText) return statusText;
  try {
    const errBody = JSON.parse(rawText);
    if (typeof errBody?.detail === 'string') {
      return errBody.detail;
    }
    if (Array.isArray(errBody?.detail)) {
      return errBody.detail
        .map((item: { msg?: string; loc?: string[] }) =>
          item.loc ? `${item.loc.join('.')}: ${item.msg}` : item.msg,
        )
        .join('; ');
    }
    if (errBody?.message) {
      return String(errBody.message);
    }
  } catch {
    return rawText.slice(0, 240);
  }
  return statusText;
}

async function buildAuthHeaders(existing?: HeadersInit): Promise<Headers> {
  const headers = new Headers(existing);
  const token = await getBackendAuthToken();
  if (token) {
    headers.set(AUTH_TOKEN_HEADER, token);
  }
  return headers;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const [url, token] = await Promise.all([resolveApiPath(path), getBackendAuthToken()]);
  const method = (init?.method ?? 'GET').toUpperCase();
  const hasJsonBody =
    init?.body !== undefined &&
    init?.body !== null &&
    !(init.body instanceof FormData) &&
    method !== 'GET' &&
    method !== 'HEAD';

  let fetchInit: RequestInit | undefined = init;
  if (hasJsonBody || init?.headers !== undefined || token) {
    const headers = new Headers(init?.headers);
    if (hasJsonBody && !headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }
    if (token) {
      headers.set(AUTH_TOKEN_HEADER, token);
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
      const rawText = await response.text();
      detail = parseErrorDetailFromText(response.statusText, rawText);
    } catch {
      // ignore fallback read failure
    }
    throw new ApiError(response.status, detail);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

async function uploadFormWithProgress<T>(
  path: string,
  formData: FormData,
  options?: {
    signal?: AbortSignal;
    onUploadProgress?: (percent: number, loaded: number, total: number) => void;
  },
): Promise<T> {
  const [url, token] = await Promise.all([resolveApiPath(path), getBackendAuthToken()]);

  return new Promise<T>((resolve, reject) => {
    if (options?.signal?.aborted) {
      reject(new DOMException('Przesyłanie zostało anulowane.', 'AbortError'));
      return;
    }

    const xhr = new XMLHttpRequest();
    xhr.open('POST', url, true);
    if (token) {
      xhr.setRequestHeader(AUTH_TOKEN_HEADER, token);
    }

    const onAbort = () => {
      xhr.abort();
    };
    options?.signal?.addEventListener('abort', onAbort, { once: true });

    const cleanup = () => {
      options?.signal?.removeEventListener('abort', onAbort);
    };

    xhr.upload.onprogress = (ev) => {
      if (!options?.onUploadProgress) return;
      if (ev.lengthComputable && ev.total > 0) {
        const pct = Math.min(100, Math.max(0, Math.round((ev.loaded / ev.total) * 100)));
        options.onUploadProgress(pct, ev.loaded, ev.total);
      }
    };

    xhr.onload = () => {
      cleanup();
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as T);
        } catch {
          reject(new ApiError(xhr.status, 'Nieprawidłowa odpowiedź JSON z serwera.'));
        }
      } else {
        const detail = parseErrorDetailFromText(
          xhr.statusText || `HTTP ${xhr.status}`,
          xhr.responseText || '',
        );
        reject(new ApiError(xhr.status, detail));
      }
    };

    xhr.onerror = () => {
      cleanup();
      reject(new Error('Błąd sieci podczas przesyłania pliku.'));
    };

    xhr.onabort = () => {
      cleanup();
      reject(new DOMException('Przesyłanie zostało anulowane.', 'AbortError'));
    };

    xhr.send(formData);
  });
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
    signal?: AbortSignal;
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
      signal: params.signal,
    });
  },

  createMeetingFromAudio(params: {
    file: File;
    title?: string;
    adhocGlossary?: AdhocGlossaryEntry[];
    asrProfile: ASRProfileId;
    generateConfig: GenerateMinutesRequest;
    signal?: AbortSignal;
    onUploadProgress?: (percent: number, loaded: number, total: number) => void;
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

    return uploadFormWithProgress<GenerateJobResponse>('/api/meetings/from-audio', formData, {
      signal: params.signal,
      onUploadProgress: params.onUploadProgress,
    });
  },

  // Generation, Cancellation & SSE
  generateMinutes(
    meetingId: string,
    payload: GenerateMinutesRequest,
    signal?: AbortSignal,
  ): Promise<GenerateJobResponse> {
    return request<GenerateJobResponse>(
      `/api/meetings/${encodeURIComponent(meetingId)}/generate`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
        signal,
      },
    );
  },

  cancelJob(jobId: string): Promise<CancelJobResponse> {
    return request<CancelJobResponse>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
    });
  },

  subscribeJobEvents(
    jobId: string,
    handlers: {
      onEvent: (event: ProgressEvent) => void;
      onError?: (err: Error) => void;
    },
  ): () => void {
    let eventSource: EventSource | null = null;
    let reconnectTimer: number | null = null;
    let reconnectAttempts = 0;
    let closedByTerminalState = false;
    let unsubscribed = false;

    const clearReconnectTimer = () => {
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
    };

    const connect = (baseUrl: string, token: string | null) => {
      if (unsubscribed || closedByTerminalState) return;
      const basePath = `${baseUrl}/jobs/${encodeURIComponent(jobId)}/events`;
      const url = token ? `${basePath}?token=${encodeURIComponent(token)}` : basePath;
      const es = new EventSource(url);
      eventSource = es;

      const handlePayload = (rawData: string) => {
        if (unsubscribed) return;
        reconnectAttempts = 0;
        try {
          const parsed = JSON.parse(rawData) as ProgressEvent;
          handlers.onEvent(parsed);
          if (
            parsed.status === 'completed' ||
            parsed.status === 'failed' ||
            parsed.status === 'cancelled'
          ) {
            closedByTerminalState = true;
            clearReconnectTimer();
            es.close();
          }
        } catch {
          // Ignore non-JSON heartbeat pings
        }
      };

      es.onopen = () => {
        reconnectAttempts = 0;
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
      es.addEventListener('cancelled', (ev) => {
        handlePayload((ev as MessageEvent).data);
      });

      es.onerror = () => {
        if (closedByTerminalState || unsubscribed) return;
        es.close();
        eventSource = null;

        if (reconnectAttempts < MAX_SSE_RECONNECT_ATTEMPTS) {
          const delayMs = SSE_RECONNECT_BASE_DELAY_MS * Math.pow(2, reconnectAttempts);
          reconnectAttempts += 1;
          clearReconnectTimer();
          reconnectTimer = window.setTimeout(() => {
            reconnectTimer = null;
            if (!closedByTerminalState && !unsubscribed) {
              void Promise.all([getApiBaseUrl(), getBackendAuthToken()]).then(([nextBase, nextTok]) =>
                connect(nextBase, nextTok),
              );
            }
          }, delayMs);
          return;
        }

        handlers.onError?.(
          new Error('Połączenie strumienia postępu (SSE) zostało przerwane.'),
        );
      };
    };

    void Promise.all([getApiBaseUrl(), getBackendAuthToken()]).then(([baseUrl, token]) => {
      connect(baseUrl, token);
    });

    return () => {
      unsubscribed = true;
      closedByTerminalState = true;
      clearReconnectTimer();
      eventSource?.close();
      eventSource = null;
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
    const [url, headers] = await Promise.all([
      resolveApiPath(`/api/runs/${encodeURIComponent(runId)}/export?${qs}`),
      buildAuthHeaders(),
    ]);
    const response = await fetch(url, { headers });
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
    const [url, headers] = await Promise.all([
      resolveApiPath(`/api/meetings/${encodeURIComponent(meetingId)}/transcript/export?${qs}`),
      buildAuthHeaders(),
    ]);
    const response = await fetch(url, { headers });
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
