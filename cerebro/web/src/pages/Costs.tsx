import { AlertTriangle, DollarSign, RefreshCw, ShieldAlert } from 'lucide-react';
import { Link } from 'react-router-dom';
import { useCostsOverview } from '@/api/costs';
import { IssuesBanner } from '@/components/runs/IssuesBanner';
import { WorkbenchStateNotice } from '@/components/runs/WorkbenchStateNotice';
import { describeQueryError, formatTimestamp } from '@/components/runs/format';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';

function formatUsd(raw: string): string {
  const numeric = Number(raw);
  if (!Number.isFinite(numeric)) return `$${raw}`;
  if (numeric > 0 && numeric < 0.01) return `$${numeric.toFixed(4)}`;
  return `$${numeric.toFixed(2)}`;
}

function formatTokens(count: number): string {
  return count.toLocaleString('en-US');
}

export function Costs() {
  const query = useCostsOverview();
  const contract = query.data;

  if (query.isPending) {
    return (
      <section aria-labelledby="costs-heading" className="space-y-6">
        <h2 id="costs-heading" className="text-2xl font-bold tracking-tight">
          Daily Spend &amp; Budget Cap
        </h2>
        <WorkbenchStateNotice
          tone="loading"
          kicker="Spend journal"
          heading="Loading organization spend"
          message="Reading settled and unsettled reservations from the durable call journal."
        />
      </section>
    );
  }

  if (query.isError) {
    return (
      <section aria-labelledby="costs-heading" className="space-y-6">
        <h2 id="costs-heading" className="text-2xl font-bold tracking-tight">
          Daily Spend &amp; Budget Cap
        </h2>
        <div className="space-y-4">
          <WorkbenchStateNotice
            announcementRole="alert"
            tone="unavailable"
            icon={DollarSign}
            kicker="Spend journal"
            heading="Spend ledger is unavailable"
            message={`${describeQueryError(query.error)} No spend figures have been substituted.`}
          />
          <Button
            type="button"
            variant="outline"
            disabled={query.isFetching}
            onClick={() => void query.refetch()}
          >
            <RefreshCw
              aria-hidden="true"
              className={query.isFetching ? 'mr-2 h-4 w-4 animate-spin' : 'mr-2 h-4 w-4'}
            />
            {query.isFetching ? 'Retrying…' : 'Retry spend ledger'}
          </Button>
        </div>
      </section>
    );
  }

  if (!contract || contract.value === null) {
    return (
      <section aria-labelledby="costs-heading" className="space-y-6">
        <h2 id="costs-heading" className="text-2xl font-bold tracking-tight">
          Daily Spend &amp; Budget Cap
        </h2>
        <WorkbenchStateNotice
          tone="malformed"
          kicker="Spend journal"
          heading="Spend ledger response could not be interpreted"
          message="The server returned an unexpected spend payload."
          issues={contract?.issues}
        />
      </section>
    );
  }

  const overview = contract.value;
  const pctUsed = overview.capExceeded
    ? 100
    : Math.min(Math.max(overview.utilizationRatio * 100, 0), 100);
  const thresholdPct = Math.round(overview.alertThresholdRatio * 100);
  const totalCalls = overview.knownCalls + overview.unknownCalls + overview.openCalls;

  return (
    <section aria-labelledby="costs-heading" className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 id="costs-heading" className="text-2xl font-bold tracking-tight">
            Daily Spend &amp; Budget Cap
          </h2>
          <p className="text-sm text-muted-foreground">
            UTC window: {formatTimestamp(overview.windowStart)} – {formatTimestamp(overview.windowEnd)}
          </p>
        </div>
        <div className="flex items-center gap-2">
          {overview.capExceeded ? (
            <Badge variant="destructive">Daily Cap Reached</Badge>
          ) : overview.alertTriggered ? (
            <Badge variant="secondary">Alert Threshold Reached</Badge>
          ) : (
            <Badge variant="outline">Within Daily Cap</Badge>
          )}
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={query.isFetching}
            onClick={() => void query.refetch()}
          >
            <RefreshCw
              aria-hidden="true"
              className={query.isFetching ? 'mr-2 h-4 w-4 animate-spin' : 'mr-2 h-4 w-4'}
            />
            Refresh
          </Button>
        </div>
      </div>

      {contract.issues.length > 0 ? (
        <IssuesBanner
          heading="Some run spend rows could not be interpreted."
          issues={contract.issues}
        />
      ) : null}

      {overview.capExceeded ? (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-lg border border-destructive/40 bg-destructive/10 p-4 text-sm"
        >
          <ShieldAlert aria-hidden="true" className="mt-0.5 h-5 w-5 flex-shrink-0 text-destructive" />
          <div>
            <p className="font-semibold text-destructive">Daily spend cap reached</p>
            <p className="text-muted-foreground">
              Counted spend ({formatUsd(overview.totalCountedCostUsd)}) has reached the daily limit of{' '}
              {formatUsd(overview.dailyBudgetLimitUsd)}. New run launches and model reservations are refused until the next UTC day.
            </p>
          </div>
        </div>
      ) : overview.alertTriggered ? (
        <div
          role="status"
          className="flex items-start gap-3 rounded-lg border border-amber-500/40 bg-amber-500/10 p-4 text-sm"
        >
          <AlertTriangle aria-hidden="true" className="mt-0.5 h-5 w-5 flex-shrink-0 text-amber-600 dark:text-amber-400" />
          <div>
            <p className="font-semibold">Daily budget alert threshold reached ({thresholdPct}%)</p>
            <p className="text-muted-foreground">
              Counted spend ({formatUsd(overview.totalCountedCostUsd)}) exceeded the alert threshold of{' '}
              {formatUsd(overview.alertThresholdUsd)}.
            </p>
          </div>
        </div>
      ) : null}

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Counted Against Daily Cap</CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {formatUsd(overview.totalCountedCostUsd)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground tabular-nums">
            of {formatUsd(overview.dailyBudgetLimitUsd)} limit ({pctUsed.toFixed(1)}%)
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Settled Provider Spend</CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {formatUsd(overview.settledCostUsd)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground tabular-nums">
            {overview.knownCalls} settled call{overview.knownCalls === 1 ? '' : 's'} ·{' '}
            {formatTokens(overview.settledTokens)} tokens
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Unsettled &amp; Unknown Reserved</CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {formatUsd(overview.unsettledCostUsd)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground tabular-nums">
            Unknown: {formatUsd(overview.unknownCostUsd)} ({overview.unknownCalls}) · Open:{' '}
            {formatUsd(overview.openReservedCostUsd)} ({overview.openCalls})
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Remaining Daily Headroom</CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {formatUsd(overview.remainingBudgetUsd)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            Alerts: {overview.alertEnabled ? `on (${thresholdPct}%)` : 'off'} · Optimizer:{' '}
            {overview.costOptimizationEnabled ? 'enabled' : 'disabled'}
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-base">Daily Cap Utilization</CardTitle>
          <CardDescription>
            Both settled spend and unsettled/unknown reservations count conservatively toward the daily cap. Released unsent reservations ({overview.releasedUnsentCalls}) count as $0.00.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-2">
          <div
            role="progressbar"
            aria-label="Daily spend cap utilization"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(pctUsed)}
            className="h-3 w-full overflow-hidden rounded-full bg-muted"
          >
            <div
              className={
                overview.capExceeded
                  ? 'h-full bg-destructive transition-all'
                  : overview.alertTriggered
                    ? 'h-full bg-amber-500 transition-all'
                    : 'h-full bg-primary transition-all'
              }
              style={{ width: `${pctUsed}%` }}
            />
          </div>
          <div className="flex flex-wrap justify-between gap-2 text-xs text-muted-foreground tabular-nums">
            <span>
              Total counted tokens: {formatTokens(overview.totalCountedTokens)} ({totalCalls} billable/reserved call
              {totalCalls === 1 ? '' : 's'})
            </span>
            <span>
              Alert threshold: {formatUsd(overview.alertThresholdUsd)} ({thresholdPct}%)
            </span>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Run Spend Breakdown</CardTitle>
          <CardDescription>
            Organization-scoped spend recorded in the durable call journal for the current UTC day.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {overview.runs.length === 0 ? (
            <WorkbenchStateNotice
              tone="empty"
              icon={DollarSign}
              kicker="Run breakdown"
              heading="No model calls recorded today"
              message="Start a research run to record settled and unsettled spend in the journal."
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b text-xs uppercase tracking-wider text-muted-foreground">
                    <th className="py-2 pr-4 font-medium">Owner</th>
                    <th className="py-2 pr-4 font-medium">Settled</th>
                    <th className="py-2 pr-4 font-medium">Unsettled / Unknown</th>
                    <th className="py-2 pr-4 font-medium">Counted Total</th>
                    <th className="py-2 pr-4 font-medium">Tokens</th>
                    <th className="py-2 pr-4 font-medium">Calls</th>
                    <th className="py-2 font-medium">Last Call</th>
                  </tr>
                </thead>
                <tbody className="divide-y tabular-nums">
                  {overview.runs.map((run) => (
                    <tr key={`${run.ownerKind}:${run.ownerId}`}>
                      <td className="py-3 pr-4 font-mono text-xs">
                        {run.ownerKind === 'research_run' ? (
                          <Link
                            to={`/app/runs/${encodeURIComponent(run.ownerId)}`}
                            className="text-primary underline-offset-4 hover:underline"
                          >
                            {run.ownerId}
                          </Link>
                        ) : (
                          <span>
                            {run.ownerKind}:{run.ownerId}
                          </span>
                        )}
                      </td>
                      <td className="py-3 pr-4">{formatUsd(run.settledCostUsd)}</td>
                      <td className="py-3 pr-4">
                        {formatUsd(run.unsettledCostUsd)}
                        {run.unknownCallCount > 0 ? (
                          <span className="ml-1.5 text-xs text-muted-foreground">
                            ({run.unknownCallCount} unknown)
                          </span>
                        ) : null}
                      </td>
                      <td className="py-3 pr-4 font-medium">{formatUsd(run.totalCountedCostUsd)}</td>
                      <td className="py-3 pr-4">{formatTokens(run.totalCountedTokens)}</td>
                      <td className="py-3 pr-4">{run.callCount}</td>
                      <td className="py-3 text-xs text-muted-foreground">
                        {formatTimestamp(run.lastCallAt)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>
    </section>
  );
}
