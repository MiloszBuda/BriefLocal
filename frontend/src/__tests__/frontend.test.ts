import { beforeEach, describe, expect, it } from 'vitest';
import { parseContentDispositionFilename } from '../api/client';
import {
  getSpeedModeConfig,
  getStoredSpeedMode,
  isAudioFile,
  normalizeSpeedMode,
  SPEED_MODE_STORAGE_KEY,
  validateUploadFile,
} from '../components/UploadPanel';
import type { MinutesDocument } from '../types/api';
import { formatCitationLabel } from '../utils/format';
import { minutesToMarkdown } from '../utils/markdown';

describe('Citation label formatting', () => {
  it('formats timestamps as MM:SS and HH:MM:SS without exposing raw U-codes', () => {
    expect(formatCitationLabel('U015', 850, 14)).toBe('14:10');
    expect(formatCitationLabel('U001', 0, 0)).toBe('00:00');
    expect(formatCitationLabel('U120', 3725, 119)).toBe('01:02:05');
  });

  it('falls back to #N when timestamp is missing', () => {
    expect(formatCitationLabel('U008', null, 7)).toBe('#8');
    expect(formatCitationLabel('U008', undefined, undefined)).toBe('#8');
    expect(formatCitationLabel('U0042')).toBe('#42');
  });

  it('renders [14:10] and [#8] citation chips in exported Markdown without duplicates', () => {
    const doc: MinutesDocument = {
      meeting_title: 'Przegląd Q4',
      role_name: 'Product Manager',
      output_language: 'pl',
      executive_summary: 'Podsumowanie spotkania.',
      for_you: [
        {
          id: 'b1',
          text: 'Wdrożenie BLIK One-Click do 25 października.',
          fact_type: 'decision',
          topic_tags: ['roadmapa'],
          utterance_codes: ['U015', 'U015'],
          source_spans: [
            {
              utterance_code: 'U015',
              speaker: 'Anna',
              start_sec: 850,
              end_sec: 870,
              start_char: 0,
              end_char: 40,
              quote: 'Wdrożenie BLIK One-Click',
            },
            {
              utterance_code: 'U015',
              speaker: 'Anna',
              start_sec: 850,
              end_sec: 870,
              start_char: 0,
              end_char: 40,
              quote: 'Wdrożenie BLIK One-Click',
            },
          ],
          global_importance: 0.9,
          role_relevance: 0.95,
          inclusion_reason: 'both',
          verification_status: 'supported',
          verification_note: null,
          is_deep_scan: false,
        },
      ],
      decisions: [
        {
          id: 'b2',
          text: 'Potwierdzono budżet infrastruktury.',
          fact_type: 'decision',
          topic_tags: [],
          utterance_codes: ['U008'],
          source_spans: [],
          global_importance: 0.85,
          role_relevance: 0.7,
          inclusion_reason: 'global_quota',
          verification_status: 'supported',
          verification_note: null,
          is_deep_scan: false,
        },
      ],
      action_items: [],
      risks_and_questions: [],
      other_topics: [],
    };

    const md = minutesToMarkdown(doc);
    expect(md).toContain('[14:10]');
    expect(md).toContain('[#8]');
    expect(md).not.toContain('[14:10] [14:10]');
    expect(md).not.toContain('U015');
    expect(md).not.toContain('U008');
  });
});

describe('Content-Disposition RFC 5987 filename parsing', () => {
  it('prioritizes filename*=UTF-8 over ASCII filename= for Polish diacritics', () => {
    const header =
      "attachment; filename=\"podsumowanie_q4.docx\"; filename*=UTF-8''Podsumowanie_za_kwarta%C5%82_%C5%BC%C3%B3%C5%82%C4%87.docx";
    expect(parseContentDispositionFilename(header, 'fallback.docx')).toBe(
      'Podsumowanie_za_kwartał_żółć.docx',
    );
  });

  it('handles filename*=UTF-8 when placed before ASCII filename=', () => {
    const header =
      "attachment; filename*=utf-8''Spotkanie_%C5%82%C3%B3d%C5%BA.md; filename=\"spotkanie.md\"";
    expect(parseContentDispositionFilename(header, 'fallback.md')).toBe('Spotkanie_łódź.md');
  });

  it('falls back safely when percent-encoding is malformed', () => {
    const header = "attachment; filename*=UTF-8''broken%E0%A4%A.docx";
    expect(() => parseContentDispositionFilename(header, 'fallback.docx')).not.toThrow();
    expect(parseContentDispositionFilename(header, 'fallback.docx')).toBe('broken%E0%A4%A.docx');
  });

  it('parses quoted ASCII filename= and falls back cleanly on empty header', () => {
    expect(
      parseContentDispositionFilename('attachment; filename="minutes-pm.json"', 'fallback.json'),
    ).toBe('minutes-pm.json');
    expect(parseContentDispositionFilename('', 'fallback.md')).toBe('fallback.md');
  });
});

describe('Upload file extension & 0-byte validation', () => {
  it('accepts valid transcript and audio files with non-zero size', () => {
    const vtt = validateUploadFile({ name: 'sync_q4.vtt', size: 2048, type: 'text/vtt' });
    expect(vtt).toEqual({ valid: true, isAudio: false });

    const mp3 = validateUploadFile({ name: 'nagranie.MP3', size: 5_000_000, type: 'audio/mpeg' });
    expect(mp3).toEqual({ valid: true, isAudio: true });
    expect(isAudioFile({ name: 'nagranie.MP3', type: 'audio/mpeg' })).toBe(true);
    expect(isAudioFile({ name: 'sync_q4.vtt', type: 'text/vtt' })).toBe(false);
  });

  it('rejects 0-byte files', () => {
    const emptyTxt = validateUploadFile({ name: 'empty.txt', size: 0, type: 'text/plain' });
    expect(emptyTxt.valid).toBe(false);
    expect(emptyTxt.error).toContain('0 B');

    const emptyWav = validateUploadFile({ name: 'empty.wav', size: 0, type: 'audio/wav' });
    expect(emptyWav.valid).toBe(false);
    expect(emptyWav.isAudio).toBe(true);
  });

  it('rejects unsupported extensions and files without extensions', () => {
    const pdf = validateUploadFile({ name: 'slides.pdf', size: 1024, type: 'application/pdf' });
    expect(pdf.valid).toBe(false);
    expect(pdf.error).toContain('Nieobsługiwany format');

    const noExt = validateUploadFile({ name: 'transcript', size: 512, type: '' });
    expect(noExt.valid).toBe(false);
  });

  it('rejects oversized files exceeding backend limits', () => {
    const hugeTxt = validateUploadFile({
      name: 'huge.txt',
      size: 26 * 1024 * 1024,
      type: 'text/plain',
    });
    expect(hugeTxt.valid).toBe(false);

    const hugeMp4 = validateUploadFile({
      name: 'huge.mp4',
      size: 1025 * 1024 * 1024,
      type: 'video/mp4',
    });
    expect(hugeMp4.valid).toBe(false);
  });
});

describe('SpeedMode mapping (fast | thorough)', () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it('normalizes backend speed modes and migrates legacy accurate -> thorough', () => {
    expect(normalizeSpeedMode('fast')).toBe('fast');
    expect(normalizeSpeedMode('thorough')).toBe('thorough');
    expect(normalizeSpeedMode('accurate')).toBe('thorough');
    expect(normalizeSpeedMode('unknown', 'thorough')).toBe('thorough');
    expect(normalizeSpeedMode(null, 'fast')).toBe('fast');
  });

  it('maps fast and thorough to expected pipeline config toggles', () => {
    expect(getSpeedModeConfig('fast')).toEqual({
      fastSynthesis: true,
      enableLlmScoring: false,
      enableLlmVerification: false,
      strictVerification: false,
      selectiveLlmVerification: true,
    });
    expect(getSpeedModeConfig('thorough')).toEqual({
      fastSynthesis: true,
      enableLlmScoring: true,
      enableLlmVerification: true,
      strictVerification: false,
      selectiveLlmVerification: true,
    });
  });

  it('uses hardware recommended speed mode when nothing is saved, otherwise respects storage', () => {
    expect(getStoredSpeedMode('thorough')).toBe('thorough');
    expect(getStoredSpeedMode('fast')).toBe('fast');

    localStorage.setItem(SPEED_MODE_STORAGE_KEY, 'accurate');
    expect(getStoredSpeedMode('fast')).toBe('thorough');

    localStorage.setItem(SPEED_MODE_STORAGE_KEY, 'fast');
    expect(getStoredSpeedMode('thorough')).toBe('fast');
  });
});
