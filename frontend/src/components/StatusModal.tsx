import { CheckCircle2, Cpu, RefreshCw, ShieldCheck, X, XCircle } from 'lucide-react';
import type { HealthResponse, ModelsConfigResponse } from '../types/api';

interface StatusModalProps {
  open: boolean;
  onClose: () => void;
  health: HealthResponse | null;
  modelsConfig: ModelsConfigResponse | null;
  loading: boolean;
  onRefresh: () => void;
}

export function StatusModal({
  open,
  onClose,
  health,
  modelsConfig,
  loading,
  onRefresh,
}: StatusModalProps) {
  if (!open) return null;

  const installed = new Set(health?.installed_models ?? modelsConfig?.installed_models ?? []);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 backdrop-blur-xs p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Status lokalnej instancji Ollama"
    >
      <div className="w-full max-w-lg rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-5 py-4 border-b border-slate-200 dark:border-slate-800">
          <div className="flex items-center gap-2.5">
            <Cpu className="h-5 w-5 text-indigo-600 dark:text-indigo-400" />
            <h2 className="text-base font-bold text-slate-900 dark:text-white">
              Status środowiska lokalnego (Ollama)
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-5 space-y-4 max-h-[75vh] overflow-y-auto">
          <div className="flex items-center justify-between rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/50 p-3.5">
            <div className="flex items-center gap-3">
              {health?.ollama_reachable ? (
                <CheckCircle2 className="h-6 w-6 text-emerald-500" />
              ) : (
                <XCircle className="h-6 w-6 text-rose-500" />
              )}
              <div>
                <p className="text-sm font-semibold text-slate-900 dark:text-white">
                  {health?.ollama_reachable
                    ? 'Połączono z lokalną Ollamą (127.0.0.1:11434)'
                    : 'Brak połączenia z lokalną Ollamą'}
                </p>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Domyślny LLM: <span className="font-mono">{health?.default_model ?? '—'}</span> ·
                  Embeddingi: <span className="font-mono">{health?.embedding_model ?? 'bge-m3'}</span>
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={onRefresh}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              Odśwież
            </button>
          </div>

          <div className="rounded-xl border border-emerald-200/80 dark:border-emerald-900/60 bg-emerald-50/70 dark:bg-emerald-950/30 p-3 text-xs text-emerald-800 dark:text-emerald-300 flex items-start gap-2.5">
            <ShieldCheck className="h-4 w-4 shrink-0 mt-0.5" />
            <span>
              Tryb <strong>100% Offline</strong>: transkrypcje, baza SQLite oraz inferencja LLM i
              embeddingów nigdy nie opuszczają tego komputera. Brak zewnętrznych fontów, CDN i
              telemetrii.
            </span>
          </div>

          {modelsConfig && modelsConfig.profiles.length > 0 && (
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">
                Skonfigurowane profile modeli
              </h3>
              <div className="space-y-2">
                {modelsConfig.profiles.map((profile) => {
                  const isPresent = Array.from(installed).some(
                    (m) => m === profile.model_name || m.startsWith(`${profile.model_name}:`),
                  );
                  return (
                    <div
                      key={profile.id}
                      className="flex items-start justify-between gap-3 rounded-xl border border-slate-200 dark:border-slate-800 p-3"
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-sm font-semibold text-slate-900 dark:text-white">
                            {profile.label}
                          </span>
                          <span className="rounded-md bg-slate-100 dark:bg-slate-800 px-1.5 py-0.5 text-[11px] font-medium text-slate-600 dark:text-slate-300">
                            {profile.vram_hint}
                          </span>
                        </div>
                        <p className="mt-0.5 font-mono text-xs text-slate-500 dark:text-slate-400 break-all">
                          {profile.model_name}
                        </p>
                        {profile.description && (
                          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                            {profile.description}
                          </p>
                        )}
                      </div>
                      <span
                        className={`shrink-0 rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                          isPresent
                            ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-950/70 dark:text-emerald-300'
                            : 'bg-amber-100 text-amber-700 dark:bg-amber-950/70 dark:text-amber-300'
                        }`}
                      >
                        {isPresent ? 'Zainstalowany' : 'Brak w Ollamie'}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">
              Wszystkie wykryte modele ({installed.size})
            </h3>
            {installed.size === 0 ? (
              <p className="text-xs text-slate-500 dark:text-slate-400 italic">
                Brak wykrytych modeli lub Ollama nie odpowiada.
              </p>
            ) : (
              <div className="flex flex-wrap gap-1.5">
                {Array.from(installed).map((modelName) => (
                  <span
                    key={modelName}
                    className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2.5 py-1 font-mono text-xs text-slate-700 dark:text-slate-200 break-all"
                  >
                    {modelName}
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
