import { useCallback, useEffect, useRef, useState } from 'react';
import { Check, Download, Loader2, Mic, Moon, RefreshCw, Server, Sun } from 'lucide-react';
import { apiClient } from '../api/client';
import { drawHalftonePattern } from '../components/HalftoneBackdrop';
import {
  DARK_PALETTES,
  LIGHT_PALETTES,
  type DarkPaletteId,
  type HalftonePalette,
  type LightPaletteId,
} from '../themes/palettes';
import type {
  ASRProfileId,
  ASRProfileInfo,
  ASRStatusResponse,
  HealthResponse,
  ModelsConfigResponse,
} from '../types/api';
import { getShortModelLabel } from '../utils/format';

const FALLBACK_ASR_PROFILES: ASRProfileInfo[] = [
  {
    id: 'small',
    label: 'Whisper Small · Szybki',
    model_name: 'small',
    size_hint: '~500 MB',
    downloaded: false,
  },
  {
    id: 'large-v3-turbo',
    label: 'Whisper Turbo · Dokładny',
    model_name: 'large-v3-turbo',
    size_hint: '~1.6 GB',
    downloaded: false,
  },
];

interface SettingsPageProps {
  darkMode: boolean;
  onSetDarkMode: (dark: boolean) => void;
  lightPaletteId: LightPaletteId;
  darkPaletteId: DarkPaletteId;
  onSelectLightPalette: (id: LightPaletteId) => void;
  onSelectDarkPalette: (id: DarkPaletteId) => void;
  health: HealthResponse | null;
  modelsConfig: ModelsConfigResponse | null;
  healthLoading: boolean;
  onRefreshHealth: () => void;
  defaultAsrProfile: ASRProfileId;
  onSelectDefaultAsrProfile: (profile: ASRProfileId) => void;
  onNotify: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
  sidebarCollapsed: boolean;
}

export function SettingsPage({
  darkMode,
  onSetDarkMode,
  lightPaletteId,
  darkPaletteId,
  onSelectLightPalette,
  onSelectDarkPalette,
  health,
  modelsConfig,
  healthLoading,
  onRefreshHealth,
  defaultAsrProfile,
  onSelectDefaultAsrProfile,
  onNotify,
  sidebarCollapsed,
}: SettingsPageProps) {
  const installedList = health?.installed_models ?? modelsConfig?.installed_models ?? [];
  const installedSet = new Set(installedList);
  const ollamaOnline = Boolean(health?.ollama_reachable);

  const [asrStatus, setAsrStatus] = useState<ASRStatusResponse | null>(null);
  const [asrLoading, setAsrLoading] = useState(false);
  const [requestingDownload, setRequestingDownload] = useState<ASRProfileId | null>(null);
  const prevDownloadingRef = useRef<ASRProfileId | null>(null);

  const refreshAsrStatus = useCallback(
    async (silent = false) => {
      if (!silent) setAsrLoading(true);
      try {
        const status = await apiClient.getAsrStatus();
        const prevDownloading = prevDownloadingRef.current;
        prevDownloadingRef.current = status.downloading_profile;
        setAsrStatus(status);

        if (prevDownloading && status.downloading_profile === null) {
          if (status.download_error) {
            onNotify(
              'error',
              'Pobieranie modelu Whisper nie powiodło się',
              status.download_error,
            );
          } else {
            const finishedProfile = status.profiles.find((p) => p.id === prevDownloading);
            if (finishedProfile?.downloaded) {
              onNotify(
                'success',
                `Pobrano model ${finishedProfile.label}`,
                'Model jest zapisany w lokalnym cache i gotowy do pracy offline.',
              );
            }
          }
        }
      } catch {
        setAsrStatus((prev) => prev ?? null);
      } finally {
        if (!silent) setAsrLoading(false);
      }
    },
    [onNotify],
  );

  useEffect(() => {
    void refreshAsrStatus();
  }, [refreshAsrStatus]);

  // Poll cleanly only while a Whisper model download is in progress
  useEffect(() => {
    if (!asrStatus?.downloading_profile) return;
    const timer = window.setInterval(() => {
      void refreshAsrStatus(true);
    }, 2000);
    return () => window.clearInterval(timer);
  }, [asrStatus?.downloading_profile, refreshAsrStatus]);

  const handleDownloadAsrModel = async (profile: ASRProfileId) => {
    setRequestingDownload(profile);
    try {
      const res = await apiClient.downloadAsrModel(profile);
      if (res.downloaded) {
        onNotify('info', 'Model jest już pobrany lokalnie');
      } else {
        prevDownloadingRef.current = profile;
        onNotify(
          'info',
          'Rozpoczęto pobieranie modelu Whisper',
          'Po zakończeniu transkrypcja audio będzie działać w 100% offline.',
        );
      }
      await refreshAsrStatus(true);
    } catch (err) {
      onNotify(
        'error',
        'Nie udało się uruchomić pobierania modelu',
        err instanceof Error ? err.message : undefined,
      );
    } finally {
      setRequestingDownload(null);
    }
  };

  const asrProfiles =
    asrStatus && asrStatus.profiles.length > 0 ? asrStatus.profiles : FALLBACK_ASR_PROFILES;
  const activeDeviceLabel = asrStatus?.active_device
    ? asrStatus.active_device.toUpperCase()
    : '—';

  return (
    <div className="h-screen overflow-y-auto">
      <div className={`page-shell py-9 space-y-8 ${sidebarCollapsed ? 'pt-14' : ''}`}>
        {/* Page Header */}
        <header className="border-b border-[var(--border-strong)] pb-4">
          <p className="font-mono text-[11px] font-semibold uppercase tracking-widest text-[var(--ink-secondary)]">
            Konfiguracja
          </p>
          <h2 className="mt-1 text-2xl font-semibold tracking-tight text-[var(--ink)]">
            Ustawienia
          </h2>
        </header>

        {/* Section 1: Wygląd */}
        <section className="editorial-card p-6 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-[var(--border-subtle)]">
            <div>
              <h3 className="text-sm font-semibold uppercase tracking-wider text-[var(--ink)]">
                Wygląd i palety
              </h3>
              <p className="mt-0.5 text-xs text-[var(--ink-muted)]">
                Wybierz tryb kolorystyczny oraz ciągły gradient rastrowy (halftone) tła.
              </p>
            </div>

            {/* Light / Dark segmented switcher */}
            <div className="inline-flex rounded-[4px] border border-[var(--border-strong)] bg-[var(--surface-subtle)] p-0.5 self-start sm:self-auto">
              <button
                type="button"
                onClick={() => onSetDarkMode(false)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-[3px] transition cursor-pointer ${
                  !darkMode
                    ? 'bg-[var(--cta-bg)] text-[var(--cta-fg)]'
                    : 'text-[var(--ink-secondary)] hover:text-[var(--ink)]'
                }`}
              >
                <Sun className="h-3.5 w-3.5" />
                Jasny
              </button>
              <button
                type="button"
                onClick={() => onSetDarkMode(true)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-[3px] transition cursor-pointer ${
                  darkMode
                    ? 'bg-[var(--cta-bg)] text-[var(--cta-fg)]'
                    : 'text-[var(--ink-secondary)] hover:text-[var(--ink)]'
                }`}
              >
                <Moon className="h-3.5 w-3.5" />
                Ciemny
              </button>
            </div>
          </div>

          {/* Light Palettes Grid */}
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <h4 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
                Palety jasne
              </h4>
              {!darkMode && (
                <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                  Aktywny tryb
                </span>
              )}
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              {LIGHT_PALETTES.map((palette) => (
                <PaletteCard
                  key={palette.id}
                  palette={palette}
                  selected={lightPaletteId === palette.id}
                  activeNow={!darkMode && lightPaletteId === palette.id}
                  onSelect={() => onSelectLightPalette(palette.id as LightPaletteId)}
                />
              ))}
            </div>
          </div>

          {/* Dark Palettes Grid */}
          <div className="space-y-3 pt-2 border-t border-[var(--border-subtle)]">
            <div className="flex items-center justify-between">
              <h4 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
                Palety ciemne
              </h4>
              {darkMode && (
                <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                  Aktywny tryb
                </span>
              )}
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              {DARK_PALETTES.map((palette) => (
                <PaletteCard
                  key={palette.id}
                  palette={palette}
                  selected={darkPaletteId === palette.id}
                  activeNow={darkMode && darkPaletteId === palette.id}
                  onSelect={() => onSelectDarkPalette(palette.id as DarkPaletteId)}
                />
              ))}
            </div>
          </div>
        </section>

        {/* Section 2: Środowisko lokalne (Ollama) */}
        <section className="editorial-card p-6 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-[var(--border-subtle)]">
            <div className="flex items-center gap-2.5">
              <Server className="h-4 w-4 text-[var(--ink-secondary)]" />
              <div>
                <h3 className="text-sm font-semibold uppercase tracking-wider text-[var(--ink)]">
                  Środowisko lokalne (Ollama)
                </h3>
                <p className="text-xs text-[var(--ink-muted)]">
                  Połączenie z lokalnym serwerem inferencji i dostępne modele.
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={onRefreshHealth}
              disabled={healthLoading}
              className="btn-editorial-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium self-start sm:self-auto cursor-pointer"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${healthLoading ? 'animate-spin' : ''}`} />
              Odśwież
            </button>
          </div>

          {/* Connection Summary Grid */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] p-3">
              <p className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Status połączenia
              </p>
              <p className="mt-1 text-sm font-semibold text-[var(--ink)]">
                {ollamaOnline ? 'Połączono' : 'Niedostępna'}
              </p>
            </div>

            <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] p-3">
              <p className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Adres lokalny
              </p>
              <p className="mt-1 font-mono text-xs font-medium text-[var(--ink)]">
                127.0.0.1:11434
              </p>
            </div>

            <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] p-3">
              <p className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Domyślny model LLM
              </p>
              <p className="mt-1 font-mono text-xs font-medium text-[var(--ink)] truncate">
                {health?.default_model ?? '—'}
              </p>
            </div>

            <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] p-3">
              <p className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Model embeddingów
              </p>
              <p className="mt-1 font-mono text-xs font-medium text-[var(--ink)] truncate">
                {health?.embedding_model ?? modelsConfig?.embedding_model ?? 'bge-m3'}
              </p>
            </div>
          </div>

          {/* Configured Profiles Table */}
          {modelsConfig && modelsConfig.profiles.length > 0 && (
            <div className="space-y-2">
              <h4 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
                Skonfigurowane profile
              </h4>
              <div className="overflow-x-auto border border-[var(--border-strong)] rounded-[4px]">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-[var(--border-strong)] bg-[var(--surface-subtle)] font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                      <th className="py-2.5 px-3">Profil</th>
                      <th className="py-2.5 px-3">Identyfikator Ollama</th>
                      <th className="py-2.5 px-3 text-right">Dostępność</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]">
                    {modelsConfig.profiles.map((profile) => {
                      const isPresent = Array.from(installedSet).some(
                        (m) => m === profile.model_name || m.startsWith(`${profile.model_name}:`),
                      );
                      return (
                        <tr key={profile.id} className="bg-[var(--surface)]">
                          <td className="py-2.5 px-3 font-medium text-[var(--ink)] whitespace-nowrap">
                            {getShortModelLabel(profile)}
                          </td>
                          <td className="py-2.5 px-3 font-mono text-[11px] text-[var(--ink-secondary)] break-all">
                            {profile.model_name}
                          </td>
                          <td className="py-2.5 px-3 text-right whitespace-nowrap">
                            <span
                              className={`inline-block rounded-[4px] border px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider ${
                                isPresent
                                  ? 'border-[var(--border-strong)] bg-[var(--surface-subtle)] text-[var(--ink)]'
                                  : 'border-amber-600/40 bg-amber-500/10 text-amber-800 dark:text-amber-300'
                              }`}
                            >
                              {isPresent ? 'Zainstalowany' : 'Brak'}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Installed Models List */}
          <div className="space-y-2">
            <h4 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
              Zainstalowane modele w Ollamie ({installedList.length})
            </h4>
            {installedList.length === 0 ? (
              <p className="rounded-[4px] border border-dashed border-[var(--border-strong)] px-3.5 py-3 text-xs text-[var(--ink-muted)]">
                {ollamaOnline
                  ? 'Brak wykrytych modeli lokalnych. Pobierz model poleceniem ollama pull.'
                  : 'Nie wykryto uruchomionej usługi Ollama pod adresem 127.0.0.1:11434.'}
              </p>
            ) : (
              <div className="flex flex-wrap gap-1.5">
                {installedList.map((modelName) => (
                  <span
                    key={modelName}
                    className="rounded-[4px] border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-2.5 py-1 font-mono text-[11px] text-[var(--ink)] break-all"
                  >
                    {modelName}
                  </span>
                ))}
              </div>
            )}
          </div>
        </section>

        {/* Section 3: Transkrypcja audio (Whisper) */}
        <section className="editorial-card p-6 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-[var(--border-subtle)]">
            <div className="flex items-center gap-2.5">
              <Mic className="h-4 w-4 text-[var(--ink-secondary)]" />
              <div>
                <h3 className="text-sm font-semibold uppercase tracking-wider text-[var(--ink)]">
                  Transkrypcja audio (Whisper)
                </h3>
                <p className="text-xs text-[var(--ink-muted)]">
                  Lokalny silnik faster-whisper dla plików audio i wideo (.mp3, .wav, .m4a, .mp4, .webm).
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={() => void refreshAsrStatus()}
              disabled={asrLoading}
              className="btn-editorial-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium self-start sm:self-auto cursor-pointer"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${asrLoading ? 'animate-spin' : ''}`} />
              Odśwież
            </button>
          </div>

          {/* Default ASR Profile Selector */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h4 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
                Domyślny profil transkrypcji
              </h4>
              <p className="mt-0.5 text-xs text-[var(--ink-muted)]">
                Używany automatycznie przy przesyłaniu nagrań (można zmienić w oknie Opcje).
              </p>
            </div>

            <div className="inline-flex rounded-[4px] border border-[var(--border-strong)] bg-[var(--surface-subtle)] p-0.5 self-start sm:self-auto">
              {(
                [
                  { id: 'small', label: 'Whisper Small · Szybki' },
                  { id: 'large-v3-turbo', label: 'Whisper Turbo · Dokładny' },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => onSelectDefaultAsrProfile(opt.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-[3px] transition cursor-pointer ${
                    defaultAsrProfile === opt.id
                      ? 'bg-[var(--cta-bg)] text-[var(--cta-fg)]'
                      : 'text-[var(--ink-secondary)] hover:text-[var(--ink)]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {/* ASR Environment Summary Grid */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] p-3">
              <p className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Status silnika
              </p>
              <p className="mt-1 text-sm font-semibold text-[var(--ink)]">
                {asrStatus === null
                  ? 'Sprawdzanie...'
                  : asrStatus.available
                    ? 'Dostępny'
                    : 'Niedostępny'}
              </p>
            </div>

            <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] p-3">
              <p className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Aktywne urządzenie
              </p>
              <p className="mt-1 font-mono text-xs font-medium text-[var(--ink)]">
                {activeDeviceLabel}
              </p>
            </div>

            <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] p-3">
              <p className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Katalog cache modeli
              </p>
              <p
                className="mt-1 font-mono text-xs font-medium text-[var(--ink)] truncate"
                title={asrStatus?.cache_dir ?? undefined}
              >
                {asrStatus?.cache_dir || '—'}
              </p>
            </div>
          </div>

          {asrStatus?.download_error && (
            <div className="rounded-[4px] border border-rose-600/40 bg-rose-500/5 px-3.5 py-2.5 text-xs text-rose-700 dark:text-rose-300">
              <span className="font-semibold">Błąd pobierania modelu: </span>
              <span className="font-mono break-words">{asrStatus.download_error}</span>
            </div>
          )}

          {/* Whisper Models Table */}
          <div className="space-y-2">
            <h4 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
              Lokalne modele Whisper
            </h4>
            <div className="overflow-x-auto border border-[var(--border-strong)] rounded-[4px]">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-[var(--border-strong)] bg-[var(--surface-subtle)] font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                    <th className="py-2.5 px-3">Profil</th>
                    <th className="py-2.5 px-3">Model</th>
                    <th className="py-2.5 px-3">Rozmiar</th>
                    <th className="py-2.5 px-3">Status</th>
                    <th className="py-2.5 px-3 text-right">Akcja</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]">
                  {asrProfiles.map((profile) => {
                    const isDownloading =
                      asrStatus?.downloading_profile === profile.id ||
                      requestingDownload === profile.id;
                    const anotherDownloading =
                      (asrStatus?.downloading_profile !== null &&
                        asrStatus?.downloading_profile !== undefined &&
                        asrStatus.downloading_profile !== profile.id) ||
                      (requestingDownload !== null && requestingDownload !== profile.id);

                    return (
                      <tr key={profile.id} className="bg-[var(--surface)]">
                        <td className="py-2.5 px-3 font-medium text-[var(--ink)] whitespace-nowrap">
                          {profile.label}
                        </td>
                        <td className="py-2.5 px-3 font-mono text-[11px] text-[var(--ink-secondary)]">
                          {profile.model_name}
                        </td>
                        <td className="py-2.5 px-3 font-mono text-[11px] text-[var(--ink-muted)] whitespace-nowrap">
                          {profile.size_hint}
                        </td>
                        <td className="py-2.5 px-3 whitespace-nowrap">
                          {isDownloading ? (
                            <span
                              className="inline-flex items-center gap-1.5 rounded-[4px] border px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider"
                              style={{
                                borderColor: 'var(--accent)',
                                color: 'var(--accent)',
                                backgroundColor: 'rgba(var(--accent-rgb), 0.08)',
                              }}
                            >
                              <Loader2 className="h-3 w-3 animate-spin" />
                              Pobieranie…
                            </span>
                          ) : (
                            <span
                              className={`inline-block rounded-[4px] border px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider ${
                                profile.downloaded
                                  ? 'border-[var(--border-strong)] bg-[var(--surface-subtle)] text-[var(--ink)]'
                                  : 'border-amber-600/40 bg-amber-500/10 text-amber-800 dark:text-amber-300'
                              }`}
                            >
                              {profile.downloaded ? 'Pobrany' : 'Niepobrany'}
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 px-3 text-right whitespace-nowrap">
                          {profile.downloaded ? (
                            <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                              Gotowy offline
                            </span>
                          ) : (
                            <button
                              type="button"
                              onClick={() => void handleDownloadAsrModel(profile.id)}
                              disabled={
                                isDownloading ||
                                anotherDownloading ||
                                asrStatus?.available === false
                              }
                              className="btn-editorial-secondary inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium cursor-pointer"
                            >
                              {isDownloading ? (
                                <Loader2 className="h-3 w-3 animate-spin" />
                              ) : (
                                <Download className="h-3 w-3" />
                              )}
                              Pobierz model
                            </button>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}

interface PaletteCardProps {
  palette: HalftonePalette;
  selected: boolean;
  activeNow: boolean;
  onSelect: () => void;
}

function PaletteCard({ palette, selected, activeNow, onSelect }: PaletteCardProps) {
  const previewCanvasRef = useRef<HTMLCanvasElement>(null);
  const blurredPreviewCanvasRef = useRef<HTMLCanvasElement>(null);
  const isLight = palette.mode === 'light';
  const cardSurface = isLight ? '#FFFFFF' : '#1A1A1F';
  const cardBorder = isLight ? 'rgba(26,24,22,0.12)' : 'rgba(255,255,255,0.12)';
  const dividerColor = isLight ? 'rgba(26,24,22,0.22)' : 'rgba(255,255,255,0.18)';
  const pillFill = isLight ? 'rgba(255,255,255,0.78)' : 'rgba(16,16,21,0.72)';
  const cardText = isLight ? '#161514' : '#F4F3F0';

  useEffect(() => {
    const width = 220;
    const height = 84;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const drawOpts = {
      spacing: 2.6,
      minRadius: 0.18,
      maxRadius: 0.9,
      dotAlpha: palette.mode === 'light' ? 0.92 : 0.68,
    };

    const canvas = previewCanvasRef.current;
    if (canvas) {
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        drawHalftonePattern(ctx, width, height, palette, drawOpts);
      }
    }

    const blurCanvas = blurredPreviewCanvasRef.current;
    if (blurCanvas) {
      blurCanvas.width = Math.floor(width * dpr);
      blurCanvas.height = Math.floor(height * dpr);
      const bctx = blurCanvas.getContext('2d');
      if (bctx) {
        if (canvas) {
          bctx.setTransform(1, 0, 0, 1, 0, 0);
          bctx.drawImage(canvas, 0, 0);
        } else {
          bctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          drawHalftonePattern(bctx, width, height, palette, drawOpts);
        }
      }
    }
  }, [palette]);

  return (
    <button
      type="button"
      onClick={onSelect}
      className="group text-left rounded-[4px] border bg-[var(--surface)] overflow-hidden transition cursor-pointer focus:outline-none"
      style={{
        borderColor: activeNow
          ? 'var(--accent)'
          : selected
            ? 'var(--ink)'
            : 'var(--border-strong)',
        boxShadow: activeNow ? '0 0 0 1px var(--accent)' : undefined,
      }}
    >
      {/* Live miniature continuous halftone dot-gradient + matte card preview */}
      <div
        className="relative h-20 w-full overflow-hidden border-b border-[var(--border-subtle)]"
        style={{ backgroundColor: palette.base }}
      >
        <canvas
          ref={previewCanvasRef}
          aria-hidden="true"
          className="absolute inset-0 w-full h-full block pointer-events-none"
          style={{ filter: 'blur(0.35px)' }}
        />
        <div className="absolute inset-0 flex">
          {/* Left: softly blurred sidebar strip with subtle soothing scrim + frosted mini pills */}
          <div
            className="w-[32%] h-full border-r p-1.5 flex flex-col justify-between"
            style={{
              background: palette.sidebarScrim,
              borderColor: dividerColor,
            }}
          >
            <div className="space-y-1">
              <div
                className="h-2.5 w-full rounded-[2px] px-1 flex items-center"
                style={{ backgroundColor: pillFill, border: `1px solid ${cardBorder}` }}
              >
                <span
                  className="block h-1 w-3/4 rounded-[1px]"
                  style={{ backgroundColor: cardText, opacity: 0.85 }}
                />
              </div>
              <div
                className="h-2 w-full rounded-[2px] px-1 flex items-center"
                style={{ backgroundColor: pillFill, border: `1px solid ${cardBorder}` }}
              >
                <span
                  className="block h-0.5 w-1/2 rounded-[1px]"
                  style={{ backgroundColor: cardText, opacity: 0.45 }}
                />
              </div>
            </div>
            <div
              className="h-2 w-full rounded-[2px]"
              style={{
                backgroundColor: cardSurface,
                border: `1px solid ${cardBorder}`,
                borderLeft: `2px solid ${palette.accent}`,
              }}
            />
          </div>

          {/* Right: dot-preserving softly blurred continuous workspace + opaque matte card */}
          <div className="relative flex-1 h-full overflow-hidden p-2.5 flex items-center justify-center">
            <canvas
              ref={blurredPreviewCanvasRef}
              aria-hidden="true"
              className="absolute top-0 bottom-0 h-full block pointer-events-none"
              style={{
                left: '-47%',
                width: '147%',
                filter: isLight
                  ? 'blur(1.2px) saturate(0.95)'
                  : 'blur(1.2px) saturate(0.76)',
              }}
            />
            <div
              className="absolute inset-0 pointer-events-none"
              style={{ backgroundColor: palette.canvasVeil }}
            />
            <div
              className="relative z-10 w-full h-full rounded-[3px] p-2 flex flex-col justify-between"
              style={{
                backgroundColor: cardSurface,
                border: `1px solid ${cardBorder}`,
              }}
            >
              <div className="space-y-1">
                <div
                  className="h-1.5 w-2/3 rounded-[1px]"
                  style={{ backgroundColor: cardText, opacity: 0.78 }}
                />
                <div
                  className="h-1 w-4/5 rounded-[1px]"
                  style={{ backgroundColor: cardText, opacity: 0.28 }}
                />
              </div>
              <div className="flex items-center justify-between">
                <span
                  className="inline-block h-2 w-5 rounded-[1px]"
                  style={{ backgroundColor: palette.accent }}
                />
                <span
                  className="inline-block h-2 w-7 rounded-[1px]"
                  style={{ backgroundColor: cardText }}
                />
              </div>
            </div>
          </div>
        </div>

        {/* Active check corner badge */}
        {selected && (
          <span
            className="absolute top-1.5 right-1.5 z-20 h-4 w-4 rounded-[3px] flex items-center justify-center"
            style={{
              backgroundColor: activeNow ? palette.accent : cardText,
              color: activeNow ? (isLight ? '#FFFFFF' : '#151518') : cardSurface,
            }}
          >
            <Check className="h-2.5 w-2.5" strokeWidth={3} />
          </span>
        )}
      </div>

      {/* Label & Swatch */}
      <div className="p-2.5 space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-semibold text-[var(--ink)] truncate">{palette.name}</span>
          <span className="flex items-center gap-1 shrink-0">
            <span
              className="h-2.5 w-2.5 rounded-[1px] border border-black/15"
              style={{ backgroundColor: palette.base }}
              title={`Tło ${palette.base}`}
            />
            <span
              className="h-2.5 w-2.5 rounded-full border border-black/15"
              style={{ backgroundColor: palette.dotColor }}
              title={`Kropki ${palette.dotColor}`}
            />
          </span>
        </div>
        <p className="text-[11px] text-[var(--ink-muted)] leading-snug line-clamp-1">
          {palette.subtitle}
        </p>
      </div>
    </button>
  );
}
