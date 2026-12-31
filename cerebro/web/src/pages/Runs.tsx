import { useEffect, useRef } from 'react';
import { useRuns } from '@/api/runs';
import { IssuesBanner } from '@/components/runs/IssuesBanner';
import { RunLedgerCards, RunLedgerTable } from '@/components/runs/RunLedgerRecord';
import { LedgerStatusFallback, RunHistoryControls } from './RunHistoryControls';
import { useRunsHistory } from './useRunsHistory';

function RunLedgerIntro() {
  return (
    <div className="workbench-page-intro">
      <p className="workbench-kicker">Observe and reopen research</p>
      <h2
        id="run-ledger-heading"
        className="font-editorial text-3xl tracking-[-0.025em] md:text-4xl"
      >
        Run ledger
      </h2>
      <p className="workbench-lede">
        Scan execution state and reopen prior work without losing its workflow version, source
        provenance, evaluation, or operating context.
      </p>
    </div>
  );
}

export function Runs() {
  const query = useRuns();
  const contract = query.data;
  const ledgerContainerRef = useRef<HTMLDivElement>(null);
  const {
    isRenderableLedger,
    allIssues,
    visibleRuns,
    cancellingRunId,
    cancellationError,
    handleCancel,
    showHistoryControls,
    hasNextCursor,
    isLoadingMore,
    loadMoreError,
    missingCursorNotice,
    loadMoreErrorId,
    pendingFocusRunId,
    clearPendingFocusRunId,
    handleLoadMore,
    lifecycleAnnouncer,
  } = useRunsHistory(contract);
  const showLedger = isRenderableLedger && !query.isPending && !query.isError;

  useEffect(() => {
    if (!pendingFocusRunId || !ledgerContainerRef.current) return;
    const links = Array.from(
      ledgerContainerRef.current.querySelectorAll<HTMLAnchorElement>('a[data-run-reopen-id]'),
    ).filter((link) => link.dataset.runReopenId === pendingFocusRunId);
    if (links.length === 0) return;
    const visibleLink = links.find((link) => link.offsetParent !== null) ?? links[0];
    visibleLink.focus();
    clearPendingFocusRunId();
  }, [clearPendingFocusRunId, pendingFocusRunId, visibleRuns]);

  return (
    <section aria-labelledby="run-ledger-heading" className="workbench-page">
      <RunLedgerIntro />

      <div className="workbench-rule" />

      {showLedger ? (
        <div ref={ledgerContainerRef} className="space-y-4">
          {allIssues.length > 0 ? (
            <IssuesBanner
              heading="Some run fields could not be interpreted."
              issues={allIssues}
            />
          ) : null}
          <RunLedgerTable
            runs={visibleRuns}
            cancellingRunId={cancellingRunId}
            cancellationPending={cancellingRunId !== null}
            cancellationError={cancellationError}
            onCancel={(run) => void handleCancel(run)}
          />
          <RunLedgerCards
            runs={visibleRuns}
            cancellingRunId={cancellingRunId}
            cancellationPending={cancellingRunId !== null}
            cancellationError={cancellationError}
            onCancel={(run) => void handleCancel(run)}
          />
          {showHistoryControls ? (
            <RunHistoryControls
              visibleCount={visibleRuns.length}
              hasNextCursor={hasNextCursor}
              isLoadingMore={isLoadingMore}
              loadMoreError={loadMoreError}
              missingCursorNotice={missingCursorNotice}
              loadMoreErrorId={loadMoreErrorId}
              onLoadMore={(fromKeyboard) => void handleLoadMore(fromKeyboard)}
            />
          ) : null}
        </div>
      ) : (
        <LedgerStatusFallback
          isPending={query.isPending}
          isError={query.isError}
          isFetching={query.isFetching}
          error={query.error}
          contract={contract}
          onRetry={() => void query.refetch()}
        />
      )}
      <p ref={lifecycleAnnouncer} className="sr-only" role="status" aria-atomic="true" />
    </section>
  );
}
