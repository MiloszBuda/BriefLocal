import { useEffect, useRef, useState } from 'react';
import { AlertTriangle, Check, Copy, Download } from 'lucide-react';
import { apiClient } from '../api/client';
import type { MinutesDocument } from '../types/api';
import { minutesToMarkdown } from '../utils/markdown';

interface ExportToolbarProps {
  runId: string;
  activeDoc: MinutesDocument;
  hasEditedVersion: boolean;
  hasUnsavedEdits?: boolean;
  onNotify: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
}

export function ExportToolbar({
  runId,
  activeDoc,
  hasEditedVersion,
  hasUnsavedEdits = false,
  onNotify,
}: ExportToolbarProps) {
  const [downloading, setDownloading] = useState<'md' | 'docx' | 'json' | null>(null);
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const safeSlug = activeDoc.meeting_title
    .toLowerCase()
    .replace(/[^a-z0-9ąćęłńóśźż]+/gi, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48);

  const handleDownload = async (format: 'md' | 'docx' | 'json') => {
    setDownloading(format);
    try {
      await apiClient.downloadExport(
        runId,
        format,
        hasEditedVersion,
        `${safeSlug || 'minutes'}-${activeDoc.role_name.toLowerCase().replace(/\s+/g, '-')}`,
      );
      onNotify(
        hasUnsavedEdits ? 'info' : 'success',
        `Pobrano plik .${format.toUpperCase()}`,
        hasUnsavedEdits
          ? 'Wyeksportowano ostatnią zapisaną wersję z serwera (niezapisane zmiany z edytora nie zostały uwzględnione).'
          : hasEditedVersion
            ? 'Wyeksportowano wersję po ręcznej edycji.'
            : undefined,
      );
    } catch (err) {
      onNotify(
        'error',
        `Błąd eksportu .${format}`,
        err instanceof Error ? err.message : 'Nie udało się pobrać pliku.',
      );
    } finally {
      setDownloading(null);
    }
  };

  const handleCopyMarkdown = async () => {
    try {
      const md = minutesToMarkdown(activeDoc);
      await navigator.clipboard.writeText(md);
      setCopied(true);
      onNotify(
        'success',
        'Skopiowano do schowka',
        hasUnsavedEdits
          ? 'Skopiowano bieżący szkic z edytora.'
          : hasEditedVersion
            ? 'Uwzględniono ręczne poprawki.'
            : undefined,
      );
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        copyTimerRef.current = null;
        setCopied(false);
      }, 2000);
    } catch {
      onNotify('error', 'Nie udało się skopiować do schowka');
    }
  };

  const serverExportNote = hasUnsavedEdits
    ? ' (eksportuje ostatnią zapisaną wersję z serwera)'
    : '';

  return (
    <div className="flex items-center gap-1.5 flex-wrap">
      {hasUnsavedEdits && (
        <span
          title="Eksport plików (MD/DOCX/JSON) pobiera ostatnią zapisaną wersję z serwera. Zapisz zmiany przed eksportem lub użyj Kopiuj."
          className="inline-flex items-center gap-1 rounded-[4px] border border-amber-600/40 bg-amber-500/10 px-1.5 py-1 font-mono text-[10px] font-medium text-amber-800 dark:text-amber-300"
        >
          <AlertTriangle className="h-3 w-3 shrink-0" />
          <span>Niezapisane</span>
        </span>
      )}

      <div className="inline-flex items-center rounded-[4px] border border-[var(--border-strong)] bg-[var(--surface)] overflow-hidden divide-x divide-[var(--border-strong)]">
        <button
          type="button"
          onClick={() => void handleDownload('md')}
          disabled={downloading !== null}
          className="px-2.5 py-1.5 font-mono text-[11px] font-medium text-[var(--ink)] hover:bg-[var(--surface-hover)] disabled:opacity-45 transition cursor-pointer"
          title={`Pobierz Markdown (.md)${serverExportNote}`}
        >
          MD
        </button>
        <button
          type="button"
          onClick={() => void handleDownload('docx')}
          disabled={downloading !== null}
          className="px-2.5 py-1.5 font-mono text-[11px] font-medium text-[var(--ink)] hover:bg-[var(--surface-hover)] disabled:opacity-45 transition cursor-pointer"
          title={`Pobierz Word (.docx)${serverExportNote}`}
        >
          DOCX
        </button>
        <button
          type="button"
          onClick={() => void handleDownload('json')}
          disabled={downloading !== null}
          className="px-2.5 py-1.5 font-mono text-[11px] font-medium text-[var(--ink)] hover:bg-[var(--surface-hover)] disabled:opacity-45 transition cursor-pointer"
          title={`Pobierz JSON (.json)${serverExportNote}`}
        >
          JSON
        </button>
      </div>

      <button
        type="button"
        onClick={() => void handleCopyMarkdown()}
        className="btn-editorial-secondary inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium cursor-pointer"
        title="Kopiuj notatki jako Markdown"
      >
        {copied ? (
          <Check className="h-3.5 w-3.5" style={{ color: 'var(--accent)' }} />
        ) : (
          <Copy className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
        )}
        <span>{copied ? 'Skopiowano' : 'Kopiuj'}</span>
      </button>

      {downloading && (
        <Download
          className="h-3.5 w-3.5 animate-bounce"
          style={{ color: 'var(--accent)' }}
          aria-label="Pobieranie"
        />
      )}
    </div>
  );
}
