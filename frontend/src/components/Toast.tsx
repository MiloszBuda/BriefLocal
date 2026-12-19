import { AlertCircle, Check, Info, X } from 'lucide-react';

export interface ToastMessage {
  id: string;
  type: 'success' | 'error' | 'info';
  title: string;
  description?: string;
}

interface ToastContainerProps {
  toasts: ToastMessage[];
  onDismiss: (id: string) => void;
}

export function ToastContainer({ toasts, onDismiss }: ToastContainerProps) {
  if (toasts.length === 0) return null;

  return (
    <div
      className="fixed bottom-5 right-5 z-50 flex flex-col gap-2 max-w-sm w-full pointer-events-none"
      aria-live="polite"
    >
      {toasts.map((toast) => {
        const Icon =
          toast.type === 'success' ? Check : toast.type === 'error' ? AlertCircle : Info;

        const leftColor =
          toast.type === 'error'
            ? '#B91C1C'
            : toast.type === 'success'
              ? 'var(--ink)'
              : 'var(--accent)';

        return (
          <div
            key={toast.id}
            className="editorial-card pointer-events-auto flex items-start gap-2.5 px-3.5 py-3 shadow-lg"
            style={{ borderLeftWidth: '3px', borderLeftColor: leftColor }}
          >
            <Icon
              className="h-4 w-4 shrink-0 mt-0.5"
              style={{ color: leftColor }}
            />
            <div className="flex-1 min-w-0">
              <p className="text-xs font-semibold text-[var(--ink)] leading-snug">{toast.title}</p>
              {toast.description && (
                <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)] break-words">
                  {toast.description}
                </p>
              )}
            </div>
            <button
              type="button"
              onClick={() => onDismiss(toast.id)}
              className="p-0.5 text-[var(--ink-muted)] hover:text-[var(--ink)] cursor-pointer"
              aria-label="Zamknij powiadomienie"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
