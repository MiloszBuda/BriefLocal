import type { BulletItem, MinutesDocument } from '../types/api';
import { formatCitationLabel } from './format';

function formatCitations(bullet: BulletItem): string {
  if (bullet.source_spans && bullet.source_spans.length > 0) {
    const chips: string[] = [];
    const seen = new Set<string>();
    for (const span of bullet.source_spans) {
      const label = formatCitationLabel(span.utterance_code, span.start_sec);
      if (!seen.has(label)) {
        seen.add(label);
        chips.push(`[${label}]`);
      }
    }
    return chips.length > 0 ? ` ${chips.join(' ')}` : '';
  }
  if (bullet.utterance_codes && bullet.utterance_codes.length > 0) {
    const chips: string[] = [];
    const seen = new Set<string>();
    for (const code of bullet.utterance_codes) {
      const label = formatCitationLabel(code);
      if (!seen.has(label)) {
        seen.add(label);
        chips.push(`[${label}]`);
      }
    }
    return chips.length > 0 ? ` ${chips.join(' ')}` : '';
  }
  return '';
}

export function minutesToMarkdown(doc: MinutesDocument): string {
  const isEn = doc.output_language === 'en';
  const lines: string[] = [];

  lines.push(`# ${doc.meeting_title}`);
  lines.push(
    isEn
      ? `**Role perspective:** ${doc.role_name}`
      : `**Perspektywa roli:** ${doc.role_name}`,
  );
  lines.push('');

  lines.push(isEn ? '## Executive Summary' : '## Podsumowanie wykonawcze');
  lines.push(doc.executive_summary || '—');
  lines.push('');

  lines.push(
    isEn ? `## For You (${doc.role_name})` : `## Dla Ciebie (${doc.role_name})`,
  );
  if (doc.for_you.length === 0) {
    lines.push(isEn ? '_No role-specific highlights._' : '_Brak wyróżnionych punktów dla roli._');
  } else {
    for (const b of doc.for_you) {
      lines.push(`- ${b.text}${formatCitations(b)}`);
    }
  }
  lines.push('');

  lines.push(isEn ? '## Decisions' : '## Decyzje');
  if (doc.decisions.length === 0) {
    lines.push(isEn ? '_No formal decisions recorded._' : '_Brak formalnych decyzji._');
  } else {
    for (const b of doc.decisions) {
      lines.push(`- ${b.text}${formatCitations(b)}`);
    }
  }
  lines.push('');

  lines.push(isEn ? '## Action Items' : '## Zadania (Action Items)');
  if (doc.action_items.length === 0) {
    lines.push(isEn ? '_No action items._' : '_Brak przypisanych zadań._');
  } else {
    lines.push(
      isEn
        ? '| Owner | Task | Deadline | Citations |'
        : '| Właściciel | Zadanie | Termin | Cytowania |',
    );
    lines.push('| --- | --- | --- | --- |');
    for (const item of doc.action_items) {
      const owner = (item.owner || '—').replace(/\|/g, '\\|');
      const task = (item.task || item.text || '—').replace(/\|/g, '\\|');
      const deadline = (item.deadline || '—').replace(/\|/g, '\\|');
      const cites = formatCitations(item).trim() || '—';
      lines.push(`| ${owner} | ${task} | ${deadline} | ${cites} |`);
    }
  }
  lines.push('');

  lines.push(isEn ? '## Risks & Open Questions' : '## Ryzyka i pytania otwarte');
  if (doc.risks_and_questions.length === 0) {
    lines.push(isEn ? '_None identified._' : '_Brak zidentyfikowanych ryzyk i pytań._');
  } else {
    for (const b of doc.risks_and_questions) {
      lines.push(`- ${b.text}${formatCitations(b)}`);
    }
  }
  lines.push('');

  lines.push(isEn ? '## Other Topics' : '## Pozostałe tematy');
  if (doc.other_topics.length === 0) {
    lines.push(isEn ? '_None._' : '_Brak dodatkowych tematów._');
  } else {
    for (const b of doc.other_topics) {
      lines.push(`- ${b.text}${formatCitations(b)}`);
    }
  }
  lines.push('');

  return lines.join('\n');
}
