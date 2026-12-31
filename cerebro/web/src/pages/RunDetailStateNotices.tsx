import { RotateCcw } from 'lucide-react';
import type { PresentationState } from '@/api/workbench';
import { WorkbenchStateNotice } from '@/components/runs/WorkbenchStateNotice';
import { describeQueryError } from '@/components/runs/format';
import { Button } from '@/components/ui/button';
import type { HasPresentation, QueryLike } from './runDetailViewModel';

export function RetryNotice({
  tone,
  kicker,
  heading,
  message,
  issues,
  onRetry,
}: {
  tone: 'loading' | 'empty' | 'unavailable' | 'malformed';
  kicker: string;
  heading: string;
  message?: string | null;
  issues?: readonly string[];
  onRetry?: () => void;
}) {
  return (
    <div>
      <WorkbenchStateNotice
        headingLevel={4}
        tone={tone}
        kicker={kicker}
        heading={heading}
        message={message}
        issues={issues}
      />
      {onRetry ? (
        <Button variant="outline" size="sm" className="mt-3 gap-2" onClick={onRetry}>
          <RotateCcw aria-hidden="true" className="h-4 w-4" />
          Retry {kicker.toLowerCase()}
        </Button>
      ) : null}
    </div>
  );
}

function renderCollectionNotice(params: {
  label: string;
  state: PresentationState;
  query: QueryLike<HasPresentation>;
  retry: () => void;
}) {
  const { label, state, query, retry } = params;
  const lower = label.toLowerCase();
  const isEvidence = label === 'Evidence';
  switch (state) {
    case 'loading':
      return <RetryNotice tone="loading" kicker={label} heading={`Loading ${lower}`} />;
    case 'unavailable':
      return (
        <RetryNotice
          tone="unavailable"
          kicker={label}
          heading={`${label} ${isEvidence ? 'is' : 'are'} unavailable`}
          message={query.isError ? describeQueryError(query.error) : `No ${lower} response was received.`}
          onRetry={retry}
        />
      );
    case 'malformed':
      return (
        <RetryNotice
          tone="malformed"
          kicker={label}
          heading={`The ${lower} response could not be interpreted`}
          message={query.data?.presentation.message}
          issues={query.data?.presentation.issues}
          onRetry={retry}
        />
      );
    case 'empty':
      return (
        <RetryNotice
          tone="empty"
          kicker={label}
          heading={`No ${lower} ${isEvidence ? 'has' : 'have'} been recorded`}
          message={query.data?.presentation.message}
        />
      );
    case 'ready':
    case 'partial':
      return null;
  }
}

export function CollectionStateNotice({
  label,
  state,
  query,
  retry,
  className,
}: {
  label: string;
  state: PresentationState;
  query: QueryLike<HasPresentation>;
  retry: () => void;
  className?: string;
}) {
  const content = renderCollectionNotice({ label, state, query, retry });
  if (content === null) return null;
  return className ? <div className={className}>{content}</div> : content;
}
