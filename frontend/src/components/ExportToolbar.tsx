import { useState } from 'react';
import { Check, Copy, Download, FileCode, FileText, FileType } from 'lucide-react';
import { apiClient } from '../api/client';
import type { MinutesDocument } from '../types/api';
import { minutesToMarkdown } from '../utils/markdown';

interface ExportToolbarProps {
  runId: string;
  activeDoc: MinutesDocument;
  hasEditedVersion: boolean;
  onNotify: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
}

export function ExportToolbar({
  runId,
  activeDoc,
  hasEditedVersion,
  onNotify,
}: ExportToolbarProps) {
  const [downloading, setDownloading] = useState<'md' | 'docx' | 'json' | null>(null);
  const [copied, setCopied] = useState(false);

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
        'success',
        `Pobrano plik .${format.toUpperCase()}`,
        hasEditedVersion ? 'Wyeksportowano wersję po ręcznej edycji.' : undefined,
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
        'Skopiowano Markdown do schowka',
        hasEditedVersion ? 'Uwzględniono Twoje ręczne poprawki.' : undefined,
      );
      setTimeout(() => setCopied(false), 2000);
    } catch {
      onNotify('error', 'Nie udało się skopiować do schowka');
    }
  };

  return (
    <div className="flex items-center gap-1.5 flex-wrap">
      <button
        type="button"
        onClick={handleCopyMarkdown}
        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-700 transition cursor-pointer"
        title="Kopiuj minutes jako Markdown"
      >
        {copied ? (
          <Check className="h-3.5 w-3.5 text-emerald-500" />
        ) : (
          <Copy className="h-3.5 w-3.5 text-slate-500" />
        )}
        <span>{copied ? 'Skopiowano' : 'Kopiuj MD'}</span>
      </button>

      <div className="inline-flex items-center rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 overflow-hidden divide-x divide-slate-200 dark:divide-slate-700">
        <button
          type="button"
          onClick={() => handleDownload('md')}
          disabled={downloading !== null}
          className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-700 disabled:opacity-50 transition cursor-pointer"
          title="Pobierz Markdown (.md)"
        >
          <FileText className="h-3.5 w-3.5 text-indigo-500" />
          <span>.MD</span>
        </button>
        <button
          type="button"
          onClick={() => handleDownload('docx')}
          disabled={downloading !== null}
          className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-700 disabled:opacity-50 transition cursor-pointer"
          title="Pobierz Microsoft Word (.docx)"
        >
          <FileType className="h-3.5 w-3.5 text-blue-500" />
          <span>.DOCX</span>
        </button>
        <button
          type="button"
          onClick={() => handleDownload('json')}
          disabled={downloading !== null}
          className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-700 disabled:opacity-50 transition cursor-pointer"
          title="Pobierz strukturę JSON z metrykami (.json)"
        >
          <FileCode className="h-3.5 w-3.5 text-amber-500" />
          <span>.JSON</span>
        </button>
      </div>
      {downloading && (
        <Download className="h-3.5 w-3.5 text-indigo-500 animate-bounce" aria-label="Pobieranie" />
      )}
    </div>
  );
}
