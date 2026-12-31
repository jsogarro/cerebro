import type { RefObject } from 'react';
import { ArrowUp, Quote, X } from 'lucide-react';
import type { ReportCitationHandle, ReportFinding } from '@/api/runs';
import { Button } from '@/components/ui/button';
import type { ActiveCitationState, CitationActivationInput } from './useCitedPassageController';

interface ReportFindingItemProps {
  finding: ReportFinding;
  findingIndex: number;
  activeKey: string | null;
  activeExpired: boolean;
  canResolveCitation: (citation: ReportCitationHandle) => boolean;
  registerButton: (key: string, node: HTMLButtonElement | null) => void;
  onActivate: (input: CitationActivationInput) => void;
}

export function ReportFindingItem({
  finding,
  findingIndex,
  activeKey,
  activeExpired,
  canResolveCitation,
  registerButton,
  onActivate,
}: ReportFindingItemProps) {
  return (
    <li
      data-finding-id={finding.findingId}
      className="border-b border-border/60 pb-5 last:border-b-0"
    >
      <p className="whitespace-pre-wrap text-[1.02rem] leading-8">
        <span className="mr-2 font-mono text-xs text-muted-foreground">
          {String(findingIndex + 1).padStart(2, '0')}
        </span>
        {finding.text}
      </p>
      {finding.citations.length > 0 ? (
        <fieldset className="m-0 mt-3 flex min-w-0 flex-wrap gap-2 border-0 p-0">
          <legend className="sr-only">Citations for finding {findingIndex + 1}</legend>
          {finding.citations.map((citation, citationIndex) => {
            const key = `${finding.findingId}:${citation.handle}:${citationIndex}`;
            if (!canResolveCitation(citation)) {
              return (
                <span
                  key={key}
                  className="inline-flex items-center rounded border border-border px-2.5 py-1 text-xs text-muted-foreground"
                >
                  {citation.sourceRef} (unavailable)
                </span>
              );
            }
            const isSelected = activeKey === key && !activeExpired;
            return (
              <button
                key={key}
                ref={(node) => registerButton(key, node)}
                type="button"
                className="run-cite-btn"
                aria-expanded={isSelected}
                onClick={(event) =>
                  onActivate({ key, finding, citation, buttonEl: event.currentTarget })
                }
              >
                <span aria-hidden="true" className="run-cite-idx">
                  {citationIndex + 1}
                </span>
                Inspect citation: {citation.sourceRef}
              </button>
            );
          })}
        </fieldset>
      ) : null}
      {finding.unresolvedRefs.length > 0 ? (
        <ul className="mt-2 space-y-1 text-xs text-muted-foreground">
          {finding.unresolvedRefs.map((ref, refIndex) => (
            <li key={`${finding.findingId}-unresolved-${refIndex}`}>
              Unresolved reference: {ref.ref} ({ref.reason})
            </li>
          ))}
        </ul>
      ) : null}
    </li>
  );
}

function CitedExcerptBody({ active }: { active: ActiveCitationState }) {
  if (active.status === 'loading') {
    return (
      <p className="mt-3 text-sm text-muted-foreground" role="status">
        Loading verified cited passage…
      </p>
    );
  }
  if (active.status === 'available' && active.excerpt !== null) {
    return (
      <div className="mt-3 space-y-3">
        <blockquote className="run-evidence-excerpt">
          <Quote aria-hidden="true" className="h-4 w-4 flex-shrink-0" />
          <span>{active.excerpt}</span>
        </blockquote>
        <dl className="run-evidence-meta">
          <div>
            <dt>Locator</dt>
            <dd>{active.locator ?? 'Not recorded'}</dd>
          </div>
          <div>
            <dt>Content hash</dt>
            <dd className="font-mono">{active.contentSha256 ?? 'Not recorded'}</dd>
          </div>
          <div>
            <dt>Excerpt hash</dt>
            <dd className="font-mono">{active.excerptSha256 ?? 'Not recorded'}</dd>
          </div>
        </dl>
      </div>
    );
  }
  return (
    <p className="mt-3 text-sm text-muted-foreground" role="status">
      {active.reason ?? 'Cited passage is unavailable.'}
    </p>
  );
}

interface CitedExcerptDrawerProps {
  active: ActiveCitationState;
  regionRef: RefObject<HTMLElement | null>;
  onReturn: () => void;
  onClose: () => void;
}

export function CitedExcerptDrawer({
  active,
  regionRef,
  onReturn,
  onClose,
}: CitedExcerptDrawerProps) {
  return (
    <section
      ref={regionRef}
      tabIndex={-1}
      aria-label="Cited passage excerpt"
      className="mt-6 rounded-md border border-border bg-muted/30 p-4 focus:outline-none focus:ring-2 focus:ring-ring"
      onKeyDown={(event) => {
        if (event.key === 'Escape') {
          event.preventDefault();
          onClose();
        }
      }}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="workbench-kicker">Cited passage</p>
          <h5 className="mt-1 font-editorial text-lg">{active.citation.sourceRef}</h5>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button type="button" variant="ghost" size="sm" className="gap-1.5" onClick={onReturn}>
            <ArrowUp aria-hidden="true" className="h-4 w-4" />
            Return to citation
          </Button>
          <Button type="button" variant="outline" size="sm" className="gap-1.5" onClick={onClose}>
            <X aria-hidden="true" className="h-4 w-4" />
            Close excerpt
          </Button>
        </div>
      </div>
      <CitedExcerptBody active={active} />
    </section>
  );
}
