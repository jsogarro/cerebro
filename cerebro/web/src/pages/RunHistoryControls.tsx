import type { MouseEvent } from 'react';
import { FileClock, RefreshCw } from 'lucide-react';
import type { CollectionContract } from '@/api/workbench';
import type { RunRecord } from '@/api/runs';
import { WorkbenchStateNotice } from '@/components/runs/WorkbenchStateNotice';
import { describeQueryError } from '@/components/runs/format';
import { Button } from '@/components/ui/button';
import { historySummaryText, loadMoreButtonLabel } from './runsHistoryHelpers';

export interface LedgerStatusFallbackProps {
  isPending: boolean;
  isError: boolean;
  isFetching: boolean;
  error: unknown;
  contract: CollectionContract<RunRecord> | undefined;
  onRetry: () => void;
}

export function LedgerStatusFallback({
  isPending,
  isError,
  isFetching,
  error,
  contract,
  onRetry,
}: LedgerStatusFallbackProps) {
  if (isPending) {
    return (
      <WorkbenchStateNotice
        tone="loading"
        kicker="Ledger status"
        heading="Loading the run ledger"
        message="Fetching run states, timings, evaluations, and costs."
      />
    );
  }
  if (isError) {
    return (
      <div className="space-y-4">
        <WorkbenchStateNotice
          announcementRole="alert"
          tone="unavailable"
          icon={FileClock}
          kicker="Ledger status"
          heading="Run ledger is unavailable"
          message={`${describeQueryError(error)} No run history has been substituted.`}
        />
        <Button
          type="button"
          variant="outline"
          disabled={isFetching}
          onClick={onRetry}
          className="min-h-11 w-full sm:w-auto"
        >
          <RefreshCw
            aria-hidden="true"
            className={isFetching ? 'h-4 w-4 animate-spin' : 'h-4 w-4'}
          />
          {isFetching ? 'Retrying run ledger…' : 'Retry run ledger'}
        </Button>
      </div>
    );
  }
  if (contract === undefined) {
    return (
      <WorkbenchStateNotice
        tone="unavailable"
        icon={FileClock}
        kicker="Ledger status"
        heading="Run ledger is unavailable"
        message="No response was received for the run ledger."
      />
    );
  }
  if (contract.presentation.state === 'malformed') {
    return (
      <WorkbenchStateNotice
        tone="malformed"
        kicker="Ledger status"
        heading="The run ledger response could not be interpreted"
        message={contract.presentation.message}
        issues={contract.presentation.issues}
      />
    );
  }
  return (
    <WorkbenchStateNotice
      tone="empty"
      icon={FileClock}
      kicker="Ledger status"
      heading="No run history has been loaded"
      message={
        contract.presentation.message ??
        'This route is ready for the run service. States, timings, evaluations, and costs will remain unreported until a response establishes their values and origins.'
      }
    />
  );
}

export interface RunHistoryControlsProps {
  visibleCount: number;
  hasNextCursor: boolean;
  isLoadingMore: boolean;
  loadMoreError: string | null;
  missingCursorNotice: boolean;
  loadMoreErrorId: string;
  onLoadMore: (fromKeyboard: boolean) => void;
}

export function RunHistoryControls({
  visibleCount,
  hasNextCursor,
  isLoadingMore,
  loadMoreError,
  missingCursorNotice,
  loadMoreErrorId,
  onLoadMore,
}: RunHistoryControlsProps) {
  const hasError = loadMoreError !== null;
  const buttonText = loadMoreButtonLabel(isLoadingMore, hasError);

  return (
    <div className="flex flex-col items-start gap-3 border-t border-border pt-4">
      <p className="text-sm text-muted-foreground">
        {historySummaryText(visibleCount, hasNextCursor)}
      </p>
      {hasError ? (
        <p
          id={loadMoreErrorId}
          role="alert"
          className="max-w-prose text-sm leading-6 workbench-status-failed"
        >
          Could not load older runs: {loadMoreError}
        </p>
      ) : null}
      {missingCursorNotice ? (
        <p
          id={loadMoreErrorId}
          role="alert"
          className="max-w-prose text-sm leading-6 workbench-status-failed"
        >
          More runs were reported on the server, but no next cursor was provided.
        </p>
      ) : null}
      {hasNextCursor ? (
        <Button
          type="button"
          variant="outline"
          disabled={isLoadingMore}
          aria-describedby={hasError ? loadMoreErrorId : undefined}
          onClick={(event?: MouseEvent<HTMLButtonElement>) => {
            onLoadMore((event?.detail ?? 0) === 0);
          }}
          className="min-h-11 w-full sm:w-auto"
        >
          <RefreshCw
            aria-hidden="true"
            className={isLoadingMore ? 'h-4 w-4 animate-spin' : 'h-4 w-4'}
          />
          {buttonText}
        </Button>
      ) : null}
    </div>
  );
}
