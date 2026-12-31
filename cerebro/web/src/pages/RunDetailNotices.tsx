import { RefreshCw } from 'lucide-react';
import {
  describeRunCostSummary,
  describeTerminalOutcome,
  POST_TERMINAL_EVAL_MAX_ROUNDS,
  type EvaluationDeliveryState,
  type RunCostPresentation,
  type RunCostSummary,
  type TerminalOutcomeCode,
} from '@/api/runs';
import { Button } from '@/components/ui/button';

export function RunOutcomeNotice({
  outcomeCode,
  onRecover,
}: {
  outcomeCode: TerminalOutcomeCode;
  onRecover?: () => void;
}) {
  const outcome = describeTerminalOutcome(outcomeCode);
  if (outcomeCode === 'COMPLETED') return null;
  const containerClass = outcome.isFailure
    ? 'workbench-status-failed space-y-2'
    : 'workbench-status-warning space-y-2';
  const badgeClass = outcome.isFailure
    ? 'wb-badge wb-badge--critical'
    : 'wb-badge wb-badge--muted';
  return (
    <div role={outcome.isFailure ? 'alert' : 'status'} className={containerClass}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="workbench-kicker">Run outcome · {outcomeCode}</p>
        <span className={badgeClass}>{outcome.title}</span>
      </div>
      <p className="text-sm leading-6">{outcome.guidance}</p>
      {outcome.actionLabel && onRecover ? (
        <Button type="button" variant="outline" size="sm" onClick={onRecover}>
          {outcome.actionLabel}
        </Button>
      ) : null}
    </div>
  );
}

function resolveCostBadgeClass(view: RunCostPresentation): string {
  if (view.isPending) return 'wb-badge wb-badge--caution';
  if (view.isUnknown) return 'wb-badge wb-badge--critical';
  if (view.isAbsent) return 'wb-badge wb-badge--muted';
  return 'wb-badge wb-badge--positive';
}

export function RunCostJournalSummary({ costSummary }: { costSummary: RunCostSummary }) {
  const view = describeRunCostSummary(costSummary);
  return (
    <section
      aria-label="Recorded cost journal"
      className="mb-5 rounded-md border border-border bg-card/50 p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="workbench-kicker">Lifetime cost journal</p>
          <p className="mt-1 font-editorial text-xl">{view.amountText}</p>
        </div>
        <span className={resolveCostBadgeClass(view)}>{view.label}</span>
      </div>
      <p className="mt-2 text-sm leading-6 text-muted-foreground">{view.detail}</p>
      <dl className="mt-3 flex flex-wrap gap-x-6 gap-y-2 text-xs text-muted-foreground">
        <div>
          <dt className="inline font-semibold text-foreground">Total calls </dt>
          <dd className="inline">{costSummary.totalCalls}</dd>
        </div>
        <div>
          <dt className="inline font-semibold text-foreground">Settled known </dt>
          <dd className="inline">{costSummary.knownCalls}</dd>
        </div>
        <div>
          <dt className="inline font-semibold text-foreground">Open </dt>
          <dd className="inline">{costSummary.openCalls}</dd>
        </div>
        <div>
          <dt className="inline font-semibold text-foreground">Unknown </dt>
          <dd className="inline">{costSummary.unknownCalls}</dd>
        </div>
        {costSummary.releasedUnsentCalls > 0 ? (
          <div>
            <dt className="inline font-semibold text-foreground">Released unsent </dt>
            <dd className="inline">{costSummary.releasedUnsentCalls}</dd>
          </div>
        ) : null}
      </dl>
    </section>
  );
}

function RefreshEvaluationsButton({
  isRefreshing,
  onRefresh,
}: {
  isRefreshing: boolean;
  onRefresh?: () => void;
}) {
  if (!onRefresh) return null;
  const iconClass = isRefreshing ? 'h-4 w-4 animate-spin' : 'h-4 w-4';
  return (
    <Button
      type="button"
      variant="outline"
      size="sm"
      className="gap-1.5"
      disabled={isRefreshing}
      onClick={onRefresh}
    >
      <RefreshCw aria-hidden="true" className={iconClass} />
      Refresh evaluations
    </Button>
  );
}

function DeliveryNoticeCard({
  role,
  className,
  badgeClass,
  badgeLabel,
  body,
  isRefreshing,
  onRefresh,
}: {
  role: 'status' | 'alert';
  className: string;
  badgeClass: string;
  badgeLabel: string;
  body: string;
  isRefreshing: boolean;
  onRefresh?: () => void;
}) {
  return (
    <div role={role} className={className}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="workbench-kicker">Evaluation delivery</p>
        <span className={badgeClass}>{badgeLabel}</span>
      </div>
      <p className="text-sm leading-6">{body}</p>
      <RefreshEvaluationsButton isRefreshing={isRefreshing} onRefresh={onRefresh} />
    </div>
  );
}

export function EvaluationDeliveryNotice({
  deliveryState,
  awaitingPostTerminalEval,
  pollExhausted,
  pollRounds,
  isRefreshing,
  onRefresh,
}: {
  deliveryState: EvaluationDeliveryState | null;
  awaitingPostTerminalEval: boolean;
  pollExhausted: boolean;
  pollRounds: number;
  isRefreshing: boolean;
  onRefresh?: () => void;
}) {
  if (deliveryState === 'disabled') {
    return (
      <div role="status" className="mb-4 rounded-md border border-border bg-muted/30 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="workbench-kicker">Evaluation delivery</p>
          <span className="wb-badge wb-badge--muted">Disabled · Unexamined</span>
        </div>
        <p className="mt-2 text-sm leading-6 text-muted-foreground">
          Automated evaluation is disabled for this run. Claims remain unexamined by automated
          evaluators and should be judged manually against the cited passages.
        </p>
      </div>
    );
  }
  if (deliveryState === 'failed') {
    return (
      <DeliveryNoticeCard
        role="alert"
        className="workbench-status-failed mb-4 space-y-2"
        badgeClass="wb-badge wb-badge--critical"
        badgeLabel="Delivery failed"
        body="Automated evaluation delivery failed. Claims remain unexamined by automated evaluators."
        isRefreshing={isRefreshing}
        onRefresh={onRefresh}
      />
    );
  }
  if (deliveryState === 'queued' || (awaitingPostTerminalEval && pollExhausted)) {
    const maxRounds = String(POST_TERMINAL_EVAL_MAX_ROUNDS);
    const body = pollExhausted
      ? `Automated evaluation is still queued after ${maxRounds} automatic checks over 60 seconds. Use manual refresh to check for late verdicts.`
      : `Automated evaluation is queued and pending delivery (check ${String(pollRounds)} of ${maxRounds}). Claims are not yet assessed.`;
    return (
      <DeliveryNoticeCard
        role="status"
        className="workbench-status-warning mb-4 space-y-2"
        badgeClass="wb-badge wb-badge--caution"
        badgeLabel={pollExhausted ? 'Queued · Auto-refresh paused' : 'Queued'}
        body={body}
        isRefreshing={isRefreshing}
        onRefresh={onRefresh}
      />
    );
  }
  return null;
}
