import {
  AlertTriangle,
  CheckCircle2,
  CircleDashed,
  Loader2,
  RefreshCw,
  XCircle,
} from 'lucide-react';
import { Link } from 'react-router-dom';
import type { PresentationContract } from '@/api/workbench';
import { Button } from '@/components/ui/button';
import type { PreflightCheck, SubmissionRecovery } from './runSetupPreflight';

function PreflightRow({ check }: { check: PreflightCheck }) {
  const Icon = check.passed ? CheckCircle2 : XCircle;
  return (
    <li className="flex gap-3 border-t py-3 first:border-t-0">
      <Icon
        aria-hidden="true"
        className={
          check.passed
            ? 'mt-0.5 h-5 w-5 flex-none text-[hsl(var(--status-success))]'
            : 'mt-0.5 h-5 w-5 flex-none text-destructive'
        }
      />
      <div>
        <p className="text-sm font-semibold">
          {check.passed ? 'Ready' : 'Blocked'} — {check.label}
        </p>
        <p className="mt-0.5 text-xs leading-5 text-muted-foreground">{check.detail}</p>
      </div>
    </li>
  );
}

function SubmissionRecoveryAlert({
  recovery,
  onRefreshCatalog,
  isRefreshingCatalog,
}: {
  recovery: SubmissionRecovery;
  onRefreshCatalog?: () => void;
  isRefreshingCatalog: boolean;
}) {
  const hasActions = recovery.suggestRefreshCatalog || recovery.suggestRunHistory;
  return (
    <div role="alert" className="mt-4 border-l-2 border-destructive bg-destructive/5 p-3">
      <p className="text-sm font-semibold">Run submission failed</p>
      <p className="mt-1 text-xs leading-5 text-muted-foreground">
        {recovery.summary} {recovery.actionGuidance}
      </p>
      {hasActions ? (
        <div className="mt-2.5 flex flex-wrap gap-2">
          {recovery.suggestRefreshCatalog && onRefreshCatalog ? (
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={isRefreshingCatalog}
              onClick={onRefreshCatalog}
            >
              Refresh catalog
            </Button>
          ) : null}
          {recovery.suggestRunHistory ? (
            <Button asChild type="button" variant="outline" size="sm">
              <Link to="/app/runs">Open run history</Link>
            </Button>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

function MalformedSubmissionAlert({
  malformedSubmission,
}: {
  malformedSubmission: PresentationContract;
}) {
  return (
    <div role="alert" className="mt-4 border-l-2 border-destructive bg-destructive/5 p-3">
      <p className="text-sm font-semibold">Run was not created</p>
      <p className="mt-1 text-xs leading-5 text-muted-foreground">
        {malformedSubmission.message ?? 'The service did not return a valid run identifier.'}{' '}
        Retrying unchanged reuses the same idempotency key so a run is not submitted twice.
      </p>
      <div className="mt-2.5">
        <Button asChild type="button" variant="outline" size="sm">
          <Link to="/app/runs">Open run history</Link>
        </Button>
      </div>
    </div>
  );
}

function PreflightSubmitFooter({
  preflightReady,
  isPending,
}: {
  preflightReady: boolean;
  isPending: boolean;
}) {
  const idleSubmitLabel = preflightReady ? 'Start live run' : 'Resolve blocked checks';
  return (
    <div className="mt-5">
      <Button
        type="submit"
        disabled={!preflightReady || isPending}
        className="min-h-11 w-full whitespace-normal"
      >
        {isPending ? (
          <>
            <Loader2 aria-hidden="true" className="h-4 w-4 animate-spin" />
            Submitting live run…
          </>
        ) : (
          idleSubmitLabel
        )}
      </Button>
      <p className="mt-2 flex items-start gap-1.5 text-xs leading-5 text-muted-foreground">
        <CircleDashed aria-hidden="true" className="mt-0.5 h-3.5 w-3.5 flex-none" />
        Cost, latency, provider, model, and evaluation remain unavailable until the run service
        reports them.
      </p>
      <p className="sr-only" role="status" aria-atomic="true">
        {isPending ? 'Submitting live run.' : ''}
      </p>
    </div>
  );
}

function RefreshReadinessButton({
  isRefreshingCatalog,
  onRefreshCatalog,
}: {
  isRefreshingCatalog: boolean;
  onRefreshCatalog: () => void;
}) {
  return (
    <div className="mt-3">
      <Button
        type="button"
        variant="outline"
        size="sm"
        disabled={isRefreshingCatalog}
        onClick={onRefreshCatalog}
        className="w-full"
      >
        <RefreshCw
          aria-hidden="true"
          className={isRefreshingCatalog ? 'h-3.5 w-3.5 animate-spin' : 'h-3.5 w-3.5'}
        />
        {isRefreshingCatalog ? 'Refreshing readiness…' : 'Refresh readiness'}
      </Button>
    </div>
  );
}

export function ControlledRunPreflightPanel({
  checks,
  preflightReady,
  providerBlocked,
  onRefreshCatalog,
  isRefreshingCatalog,
  submissionRecovery,
  malformedSubmission,
  isPending,
}: {
  checks: readonly PreflightCheck[];
  preflightReady: boolean;
  providerBlocked: boolean;
  onRefreshCatalog?: () => void;
  isRefreshingCatalog: boolean;
  submissionRecovery: SubmissionRecovery | null;
  malformedSubmission: PresentationContract | null;
  isPending: boolean;
}) {
  return (
    <aside aria-labelledby="preflight-heading" className="bg-muted/20 p-4 sm:p-6">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="workbench-kicker">Preflight</p>
          <h4 id="preflight-heading" className="font-editorial mt-1 text-xl">
            {preflightReady ? 'Ready to submit' : 'Start is blocked'}
          </h4>
        </div>
        {preflightReady ? (
          <CheckCircle2
            aria-label="Preflight ready"
            className="h-6 w-6 text-[hsl(var(--status-success))]"
          />
        ) : (
          <AlertTriangle
            aria-label="Preflight blocked"
            className="h-6 w-6 text-[hsl(var(--status-warning))]"
          />
        )}
      </div>
      <ul className="mt-3">
        {checks.map((check) => (
          <PreflightRow key={check.id} check={check} />
        ))}
      </ul>
      {providerBlocked && onRefreshCatalog ? (
        <RefreshReadinessButton
          isRefreshingCatalog={isRefreshingCatalog}
          onRefreshCatalog={onRefreshCatalog}
        />
      ) : null}
      {submissionRecovery ? (
        <SubmissionRecoveryAlert
          recovery={submissionRecovery}
          onRefreshCatalog={onRefreshCatalog}
          isRefreshingCatalog={isRefreshingCatalog}
        />
      ) : null}
      {malformedSubmission ? (
        <MalformedSubmissionAlert malformedSubmission={malformedSubmission} />
      ) : null}
      <PreflightSubmitFooter preflightReady={preflightReady} isPending={isPending} />
    </aside>
  );
}
