import { Ban } from 'lucide-react';
import type { RunRecord, useCancelRun, useRun } from '@/api/runs';
import { lifecycleSemantics, type PresentationState } from '@/api/workbench';
import { IssuesBanner } from '@/components/runs/IssuesBanner';
import { RunOperationalLedger } from '@/components/runs/RunOperationalLedger';
import { StatusBadge } from '@/components/runs/StatusBadge';
import { describeQueryError, formatTimestamp } from '@/components/runs/format';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { RunCostJournalSummary, RunOutcomeNotice } from './RunDetailNotices';
import { RetryNotice } from './RunDetailStateNotices';

const modeLabel: Record<string, string> = {
  fixture: 'Fixture',
  live: 'Live',
  unknown: 'Unknown mode',
};

function RunOverviewBody({
  run,
  runState,
  runIssues,
  cancelMutation,
  cancelError,
  onCancel,
  onRecover,
}: {
  run: RunRecord;
  runState: PresentationState;
  runIssues: readonly string[];
  cancelMutation: ReturnType<typeof useCancelRun>;
  cancelError: string | null;
  onCancel: () => Promise<void>;
  onRecover: () => void;
}) {
  return (
    <div className="space-y-5">
      {runState === 'partial' ? (
        <IssuesBanner heading="Some run fields could not be interpreted." issues={runIssues} />
      ) : null}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <StatusBadge semantics={lifecycleSemantics[run.status]} rawValue={run.rawStatus} />
          <Badge variant="outline">
            {modeLabel[run.mode] ?? run.mode}
            {run.rawMode ? ` (reported as "${run.rawMode}")` : ''}
          </Badge>
          {run.mode === 'fixture' ? (
            <span className="workbench-provenance workbench-provenance-fixture">
              Controlled fixture context
            </span>
          ) : null}
        </div>
        {run.status === 'pending' || run.status === 'running' ? (
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="gap-1.5"
            disabled={cancelMutation.isPending}
            onClick={() => void onCancel()}
          >
            <Ban aria-hidden="true" className="h-4 w-4" />
            {cancelMutation.isPending ? 'Cancelling…' : 'Cancel run'}
          </Button>
        ) : null}
      </div>
      {cancelError ? <p role="alert" className="text-sm text-destructive">{cancelError}</p> : null}
      <dl className="run-overview-grid">
        <div><dt>Run ID</dt><dd className="font-mono">{run.id}</dd></div>
        <div><dt>Workflow / version</dt><dd>{run.workflowId} <span className="font-mono text-xs">v{run.workflowVersion}</span></dd></div>
        <div><dt>Mode</dt><dd>{modeLabel[run.mode] ?? run.mode}</dd></div>
        <div><dt>Created</dt><dd>{formatTimestamp(run.createdAt)}</dd></div>
        <div><dt>Started</dt><dd>{formatTimestamp(run.startedAt)}</dd></div>
        <div><dt>Updated</dt><dd>{formatTimestamp(run.updatedAt)}</dd></div>
        <div><dt>Completed</dt><dd>{formatTimestamp(run.completedAt)}</dd></div>
      </dl>
      {run.warnings.length > 0 ? (
        <div>
          <p className="workbench-kicker">Warnings</p>
          <ul className="workbench-status-warning mt-2 list-disc space-y-1 pl-5 text-sm leading-6">
            {run.warnings.map((warning) => <li key={warning}>{warning}</li>)}
          </ul>
        </div>
      ) : null}
      {run.terminalOutcomeCode ? (
        <RunOutcomeNotice outcomeCode={run.terminalOutcomeCode} onRecover={onRecover} />
      ) : null}
      {run.failureSummary ? (
        <div>
          <p className="workbench-kicker">Failure summary</p>
          <p className="workbench-status-failed mt-2 text-sm leading-6">{run.failureSummary}</p>
        </div>
      ) : null}
    </div>
  );
}

export function RunOverviewSection({
  run,
  runState,
  runQuery,
  cancelMutation,
  cancelError,
  onCancel,
  onRecover,
}: {
  run: RunRecord | null;
  runState: PresentationState;
  runQuery: ReturnType<typeof useRun>;
  cancelMutation: ReturnType<typeof useCancelRun>;
  cancelError: string | null;
  onCancel: () => Promise<void>;
  onRecover: () => void;
}) {
  const retryRun = () => void runQuery.refetch();
  const hasRecord = runState !== 'loading' && runState !== 'unavailable' && runState !== 'malformed';
  return (
    <section aria-labelledby="run-overview-heading">
      <h3 id="run-overview-heading" className="font-editorial text-xl">Run overview and configuration</h3>
      <div className="mt-3">
        {runState === 'loading' ? (
          <RetryNotice tone="loading" kicker="Run overview" heading="Loading the run" message="Fetching run state, objective, configuration, and operational provenance." />
        ) : null}
        {runState === 'unavailable' ? (
          <RetryNotice
            tone="unavailable"
            kicker="Run overview"
            heading="This run is unavailable"
            message={runQuery.isError ? describeQueryError(runQuery.error) : 'No response was received for this run.'}
            onRetry={retryRun}
          />
        ) : null}
        {runState === 'malformed' ? (
          <RetryNotice
            tone="malformed"
            kicker="Run overview"
            heading="The run response could not be interpreted"
            message={runQuery.data?.presentation.message}
            issues={runQuery.data?.presentation.issues}
            onRetry={retryRun}
          />
        ) : null}
        {hasRecord && run === null ? (
          <RetryNotice tone="unavailable" kicker="Run overview" heading="This run is unavailable" message="No run record was returned." onRetry={retryRun} />
        ) : null}
        {hasRecord && run !== null ? (
          <RunOverviewBody
            run={run}
            runState={runState}
            runIssues={runQuery.data?.presentation.issues ?? []}
            cancelMutation={cancelMutation}
            cancelError={cancelError}
            onCancel={onCancel}
            onRecover={onRecover}
          />
        ) : null}
      </div>
    </section>
  );
}

export function RunOperationsSection({ run }: { run: RunRecord | null }) {
  return (
    <section aria-labelledby="run-operations-heading">
      <p className="workbench-kicker">Operational provenance</p>
      <h3 id="run-operations-heading" className="mt-1 font-editorial text-2xl">Provider and cost ledger</h3>
      <p className="mt-2 max-w-2xl text-sm leading-6 text-muted-foreground">
        Every value is labeled measured, fixture-derived, or unavailable. Missing values are never interpreted as zero.
      </p>
      <div className="mt-4">
        {run ? (
          <>
            {run.costSummary ? <RunCostJournalSummary costSummary={run.costSummary} /> : null}
            <RunOperationalLedger run={run} />
          </>
        ) : (
          <RetryNotice
            tone="unavailable"
            kicker="Operational ledger"
            heading="Operational provenance is unavailable"
            message="A valid run overview is required before operational values can be inspected."
          />
        )}
      </div>
    </section>
  );
}
