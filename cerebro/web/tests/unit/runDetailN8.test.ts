import assert from 'node:assert/strict';
import fs from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const currentDir = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(currentDir, '../..');
const srcRoot = path.join(webRoot, 'src');

function resolveTsTarget(basePath: string): string | null {
  const candidates = [
    basePath,
    `${basePath}.ts`,
    `${basePath}.tsx`,
    path.join(basePath, 'index.ts'),
    path.join(basePath, 'index.tsx'),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
      return candidate;
    }
  }
  return null;
}

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith('@/')) {
      const target = resolveTsTarget(path.join(srcRoot, specifier.slice(2)));
      if (target) {
        return { url: pathToFileURL(target).href, shortCircuit: true };
      }
    }
    if ((specifier.startsWith('./') || specifier.startsWith('../')) && context.parentURL) {
      const parentDir = path.dirname(fileURLToPath(context.parentURL));
      const target = resolveTsTarget(path.resolve(parentDir, specifier));
      if (target) {
        return { url: pathToFileURL(target).href, shortCircuit: true };
      }
    }
    return nextResolve(specifier, context);
  },
});

const runsApi = await import('../../src/api/runs.ts');
const subresources = await import('../../src/pages/useRunDetailSubresources.ts');

const baseRunPayload = {
  run_id: 'run-n8-1',
  workflow_id: 'research.single-worker',
  workflow_version: '1.0.0',
  objective: 'Verify deterministic cost and delivery contracts',
  status: 'completed',
  dry_run: false,
  inputs: { query: 'Verify deterministic cost and delivery contracts' },
  created_at: '2026-12-30T23:59:50Z',
  updated_at: '2026-12-31T00:00:15Z',
  started_at: '2026-12-30T23:59:55Z',
  completed_at: '2026-12-31T00:00:15Z',
};

const baseCostSummary = {
  status: 'known',
  total_cost_usd: '0.00125000',
  settled_known_cost_usd: '0.00125000',
  settled_known_tokens: 420,
  settled_unknown_reserved_cost_usd: '0.00000000',
  settled_unknown_reserved_tokens: 0,
  open_reserved_cost_usd: '0.00000000',
  open_reserved_tokens: 0,
  known_calls: 2,
  unknown_calls: 0,
  open_calls: 0,
  released_unsent_calls: 0,
  total_calls: 2,
};

test('adaptRun parses N7 cost_summary, terminal_outcome_code, and evaluation_delivery_state', () => {
  const result = runsApi.adaptRun({
    ...baseRunPayload,
    terminal_outcome_code: 'BUDGET_EXCEEDED',
    evaluation_delivery_state: 'queued',
    cost_summary: baseCostSummary,
  });

  assert.equal(result.presentation.state, 'ready');
  assert.ok(result.value);
  assert.equal(result.value.terminalOutcomeCode, 'BUDGET_EXCEEDED');
  assert.equal(result.value.evaluationDeliveryState, 'queued');
  assert.deepEqual(result.value.costSummary, {
    status: 'known',
    totalCostUsd: '0.00125000',
    settledKnownCostUsd: '0.00125000',
    settledKnownTokens: 420,
    settledUnknownReservedCostUsd: '0.00000000',
    settledUnknownReservedTokens: 0,
    openReservedCostUsd: '0.00000000',
    openReservedTokens: 0,
    knownCalls: 2,
    unknownCalls: 0,
    openCalls: 0,
    releasedUnsentCalls: 0,
    totalCalls: 2,
  });
});

test('adaptRun rejects malformed cost_summary and arbitrary raw terminal_outcome_code', () => {
  const result = runsApi.adaptRun({
    ...baseRunPayload,
    terminal_outcome_code: 'psycopg2.OperationalError: secret',
    cost_summary: { status: 'known', total_cost_usd: 'not-a-decimal' },
  });

  assert.ok(result.value);
  assert.equal(result.value.terminalOutcomeCode, null);
  assert.equal(result.value.costSummary, null);
  assert.equal(result.presentation.state, 'partial');
  assert.ok(result.presentation.issues.some((issue) => issue.includes('cost_summary')));
});

test('describeRunCostSummary distinguishes known non-zero, true zero, pending, unknown, and absent', () => {
  const describe = (runsApi as Record<string, unknown>).describeRunCostSummary as (
    summary: unknown,
  ) => {
    label: string;
    amountText: string;
    detail: string;
    isTrueZero: boolean;
    isUnknown: boolean;
    isPending: boolean;
    isAbsent: boolean;
  };
  assert.equal(typeof describe, 'function', 'describeRunCostSummary must be exported');

  const knownPriced = describe({
    status: 'known',
    totalCostUsd: '0.00125000',
    settledKnownCostUsd: '0.00125000',
    settledKnownTokens: 420,
    settledUnknownReservedCostUsd: '0.00000000',
    settledUnknownReservedTokens: 0,
    openReservedCostUsd: '0.00000000',
    openReservedTokens: 0,
    knownCalls: 2,
    unknownCalls: 0,
    openCalls: 0,
    releasedUnsentCalls: 0,
    totalCalls: 2,
  });
  assert.equal(knownPriced.amountText, '$0.00125');
  assert.equal(knownPriced.isTrueZero, false);

  const trueZero = describe({
    status: 'known',
    totalCostUsd: '0.00000000',
    settledKnownCostUsd: '0.00000000',
    settledKnownTokens: 120,
    settledUnknownReservedCostUsd: '0.00000000',
    settledUnknownReservedTokens: 0,
    openReservedCostUsd: '0.00000000',
    openReservedTokens: 0,
    knownCalls: 1,
    unknownCalls: 0,
    openCalls: 0,
    releasedUnsentCalls: 0,
    totalCalls: 1,
  });
  assert.equal(trueZero.isTrueZero, true);
  assert.match(trueZero.amountText, /\$0\.00/);

  const pending = describe({
    status: 'pending',
    totalCostUsd: null,
    settledKnownCostUsd: '0.00050000',
    settledKnownTokens: 100,
    settledUnknownReservedCostUsd: '0.00000000',
    settledUnknownReservedTokens: 0,
    openReservedCostUsd: '0.05000000',
    openReservedTokens: 2000,
    knownCalls: 1,
    unknownCalls: 0,
    openCalls: 1,
    releasedUnsentCalls: 0,
    totalCalls: 2,
  });
  assert.equal(pending.isPending, true);
  assert.doesNotMatch(pending.amountText, /\$0\.05/);

  const unknown = describe({
    status: 'unknown',
    totalCostUsd: null,
    settledKnownCostUsd: '0.00050000',
    settledKnownTokens: 100,
    settledUnknownReservedCostUsd: '0.02000000',
    settledUnknownReservedTokens: 500,
    openReservedCostUsd: '0.00000000',
    openReservedTokens: 0,
    knownCalls: 1,
    unknownCalls: 1,
    openCalls: 0,
    releasedUnsentCalls: 0,
    totalCalls: 2,
  });
  assert.equal(unknown.isUnknown, true);
  assert.doesNotMatch(unknown.amountText, /\$0\.00/);

  const absent = describe({
    status: 'absent',
    totalCostUsd: null,
    settledKnownCostUsd: '0.00000000',
    settledKnownTokens: 0,
    settledUnknownReservedCostUsd: '0.00000000',
    settledUnknownReservedTokens: 0,
    openReservedCostUsd: '0.00000000',
    openReservedTokens: 0,
    knownCalls: 0,
    unknownCalls: 0,
    openCalls: 0,
    releasedUnsentCalls: 1,
    totalCalls: 1,
  });
  assert.equal(absent.isAbsent, true);
  assert.doesNotMatch(absent.amountText, /\$0\.00/);
  assert.match(absent.label, /no journal records/i);
  assert.match(absent.amountText, /no.*journal records/i);
  assert.doesNotMatch(absent.label, /no (?:billable )?calls/i);
  assert.doesNotMatch(absent.amountText, /no (?:billable )?(?:model )?calls/i);
  assert.doesNotMatch(absent.detail, /zero model calls/i);

  const absentZeroRows = describe({
    status: 'absent',
    totalCostUsd: null,
    settledKnownCostUsd: '0.00000000',
    settledKnownTokens: 0,
    settledUnknownReservedCostUsd: '0.00000000',
    settledUnknownReservedTokens: 0,
    openReservedCostUsd: '0.00000000',
    openReservedTokens: 0,
    knownCalls: 0,
    unknownCalls: 0,
    openCalls: 0,
    releasedUnsentCalls: 0,
    totalCalls: 0,
  });
  assert.equal(absentZeroRows.isAbsent, true);
  assert.match(absentZeroRows.detail, /no.*journal records/i);
  assert.doesNotMatch(absentZeroRows.detail, /zero model calls|no model calls|dispatched/i);

  const distinctAmounts = new Set([
    knownPriced.amountText,
    trueZero.amountText,
    pending.amountText,
    unknown.amountText,
    absent.amountText,
  ]);
  assert.equal(distinctAmounts.size, 5);
});

test('describeTerminalOutcome returns safe actionable copy for every N7 code', () => {
  const describeOutcome = (runsApi as Record<string, unknown>).describeTerminalOutcome as (
    code: string,
  ) => { title: string; guidance: string; actionLabel: string | null; isFailure: boolean };
  assert.equal(typeof describeOutcome, 'function', 'describeTerminalOutcome must be exported');

  for (const code of [
    'MISSING_CONFIGURATION',
    'INSUFFICIENT_EVIDENCE',
    'UNGROUNDED_ANSWER',
    'TIMEOUT',
    'BUDGET_EXCEEDED',
    'EXECUTION_FAILED',
  ]) {
    const info = describeOutcome(code);
    assert.equal(info.isFailure, true);
    assert.ok(info.title.length > 0);
    assert.ok(info.guidance.length > 0);
    assert.ok(info.actionLabel && info.actionLabel.length > 0);
  }
  assert.equal(describeOutcome('COMPLETED').isFailure, false);
  assert.equal(describeOutcome('CANCELLED').isFailure, false);
});

test('adaptEvaluationCollection respects explicit evaluation_delivery_state over not_attempted', () => {
  const unattempted = [
    {
      evaluator_id: 'claim_support',
      evaluator_version: '1.0.0',
      dimension: 'claim_support',
      status: 'not_attempted',
    },
  ];

  const disabled = runsApi.adaptEvaluationCollection({
    items: [],
    evaluator_states: unattempted,
    evaluation_delivery_state: 'disabled',
  });
  assert.equal((disabled as Record<string, unknown>).evaluationDeliveryState, 'disabled');
  assert.equal(disabled.hasPendingEvaluations, false);

  const completed = runsApi.adaptEvaluationCollection({
    items: [],
    evaluator_states: unattempted,
    evaluation_delivery_state: 'completed',
  });
  assert.equal((completed as Record<string, unknown>).evaluationDeliveryState, 'completed');
  assert.equal(completed.hasPendingEvaluations, false);

  const failed = runsApi.adaptEvaluationCollection({
    items: [],
    evaluator_states: unattempted,
    evaluation_delivery_state: 'failed',
  });
  assert.equal((failed as Record<string, unknown>).evaluationDeliveryState, 'failed');
  assert.equal(failed.hasPendingEvaluations, false);

  const queued = runsApi.adaptEvaluationCollection({
    items: [],
    evaluator_states: unattempted,
    evaluation_delivery_state: 'queued',
  });
  assert.equal((queued as Record<string, unknown>).evaluationDeliveryState, 'queued');
  assert.equal(queued.hasPendingEvaluations, true);

  const legacy = runsApi.adaptEvaluationCollection({
    items: [],
    evaluator_states: unattempted,
  });
  assert.equal(legacy.hasPendingEvaluations, true);
});

test('adaptRunCollection preserves next_cursor pagination without has_more while EventPage respects has_more=false', () => {
  const runPage = runsApi.adaptRunCollection({
    items: [baseRunPayload],
    next_cursor: 'cursor-page-2',
  });
  assert.equal(runPage.hasMore, true);
  assert.equal(runPage.nextCursor, 'cursor-page-2');

  const eventPage = runsApi.adaptEventCollection({
    items: [
      {
        event_id: 'evt-1',
        version: '1',
        run_id: 'run-n8-1',
        type: 'run.completed',
        summary: 'Completed',
      },
    ],
    next_cursor: 'evt-cursor-end',
    has_more: false,
  });
  assert.equal(eventPage.hasMore, undefined);
  assert.equal(eventPage.nextCursor, undefined);
});

test('active lifecycle polling still polls at 61 seconds while terminal disabled/completed stop', () => {
  const runningContract = runsApi.adaptRun({ ...baseRunPayload, status: 'running' });
  assert.equal(runsApi.runRefetchInterval(runningContract, 0), 2_000);
  assert.equal(runsApi.subresourceRefetchInterval('running', 0), 2_000);

  const shouldPoll = (runsApi as Record<string, unknown>).shouldPollPostTerminalEvaluation as (
    params: {
      runStatus?: string;
      deliveryState?: string | null;
      hasPendingEvaluations?: boolean;
    },
  ) => boolean;
  assert.equal(typeof shouldPoll, 'function', 'shouldPollPostTerminalEvaluation must be exported');
  assert.equal(
    shouldPoll({ runStatus: 'completed', deliveryState: 'disabled', hasPendingEvaluations: true }),
    false,
  );
  assert.equal(
    shouldPoll({ runStatus: 'completed', deliveryState: 'completed', hasPendingEvaluations: true }),
    false,
  );
  assert.equal(
    shouldPoll({ runStatus: 'completed', deliveryState: 'failed', hasPendingEvaluations: true }),
    false,
  );
  assert.equal(
    shouldPoll({ runStatus: 'completed', deliveryState: 'queued', hasPendingEvaluations: false }),
    true,
  );
});

test('resolveEvaluationDeliveryState does not let stale pre-terminal disabled cache mask newer queued terminal run', () => {
  const resolve = runsApi.resolveEvaluationDeliveryState as (
    runDeliveryState: string | null | undefined,
    evalDeliveryState: string | null | undefined,
    options?: {
      runIsTerminal?: boolean;
      evaluationsConfirmedTerminal?: boolean;
      runUpdatedAt?: number;
      evaluationsUpdatedAt?: number;
    },
  ) => string | null;

  // Stale cached "disabled" from running phase (confirmedTerminal=false) must NOT mask terminal run "queued"
  assert.equal(
    resolve('queued', 'disabled', {
      runIsTerminal: true,
      evaluationsConfirmedTerminal: false,
      runUpdatedAt: 2000,
      evaluationsUpdatedAt: 1000,
    }),
    'queued',
  );

  // Even if timestamps are equal, unconfirmed pre-terminal evaluations cache must NOT mask terminal run "queued"
  assert.equal(
    resolve('queued', 'disabled', {
      runIsTerminal: true,
      evaluationsConfirmedTerminal: false,
      runUpdatedAt: 1000,
      evaluationsUpdatedAt: 1000,
    }),
    'queued',
  );

  // Once terminal evaluations refresh succeeds (confirmedTerminal=true, newer timestamp), eval state wins
  assert.equal(
    resolve('queued', 'completed', {
      runIsTerminal: true,
      evaluationsConfirmedTerminal: true,
      runUpdatedAt: 2000,
      evaluationsUpdatedAt: 3000,
    }),
    'completed',
  );
});

test('resolveEvaluationDeliveryState and needsTerminalEvaluationReconciliation do not let fresh terminal detail suppress stale queued or unconfirmed evaluations on 1.5s remount', () => {
  const resolve = runsApi.resolveEvaluationDeliveryState as (
    runDeliveryState: string | null | undefined,
    evalDeliveryState: string | null | undefined,
    options?: {
      runStatus?: string;
      runIsTerminal?: boolean;
      evaluationsConfirmedTerminal?: boolean;
      runUpdatedAt?: number;
      evaluationsUpdatedAt?: number;
    },
  ) => string | null;
  const needsReconciliation = (runsApi as Record<string, unknown>)
    .needsTerminalEvaluationReconciliation as (params: {
    runStatus?: string;
    runDeliveryState?: string | null;
    evalDeliveryState?: string | null;
    hasPendingEvaluations?: boolean;
    evaluationsConfirmedTerminal?: boolean;
    runUpdatedAt?: number;
    evaluationsUpdatedAt?: number;
  }) => boolean;
  const shouldPoll = runsApi.shouldPollPostTerminalEvaluation as (params: {
    runStatus?: string;
    deliveryState?: string | null;
    hasPendingEvaluations?: boolean;
    needsReconciliation?: boolean;
  }) => boolean;

  assert.equal(
    typeof needsReconciliation,
    'function',
    'needsTerminalEvaluationReconciliation must be exported',
  );

  // Fast remount at 1.5s: detail refetched (completed at t=2500), evaluations still cached (queued at t=1000).
  assert.equal(
    resolve('completed', 'queued', {
      runStatus: 'completed',
      runIsTerminal: true,
      evaluationsConfirmedTerminal: true,
      runUpdatedAt: 2500,
      evaluationsUpdatedAt: 1000,
    }),
    'queued',
  );
  assert.equal(
    needsReconciliation({
      runStatus: 'completed',
      runDeliveryState: 'completed',
      evalDeliveryState: 'queued',
      hasPendingEvaluations: true,
      evaluationsConfirmedTerminal: true,
      runUpdatedAt: 2500,
      evaluationsUpdatedAt: 1000,
    }),
    true,
  );

  // Cached settled detail already present at mount with stale queued evaluations (including same-ms timestamps).
  assert.equal(
    resolve('completed', 'queued', {
      runStatus: 'completed',
      runIsTerminal: true,
      evaluationsConfirmedTerminal: true,
      runUpdatedAt: 2500,
      evaluationsUpdatedAt: 2500,
    }),
    'queued',
  );
  assert.equal(
    needsReconciliation({
      runStatus: 'completed',
      runDeliveryState: 'completed',
      evalDeliveryState: 'queued',
      hasPendingEvaluations: true,
      evaluationsConfirmedTerminal: true,
      runUpdatedAt: 2500,
      evaluationsUpdatedAt: 2500,
    }),
    true,
  );

  // Unconfirmed pre-terminal evaluations cache on terminal mount must also reconcile.
  assert.equal(
    needsReconciliation({
      runStatus: 'completed',
      runDeliveryState: 'completed',
      evalDeliveryState: 'disabled',
      hasPendingEvaluations: false,
      evaluationsConfirmedTerminal: false,
      runUpdatedAt: 2500,
      evaluationsUpdatedAt: 1000,
    }),
    true,
  );
  // Unconfirmed evaluation reconciliation on non-queued terminal runs must NOT start post-terminal polling
  // or manufacture a queued-to-settled transition that triggers redundant artifacts/evidence refreshes.
  assert.equal(
    shouldPoll({
      runStatus: 'completed',
      deliveryState: 'completed',
      hasPendingEvaluations: false,
      needsReconciliation: true,
    }),
    false,
  );
  assert.equal(
    shouldPoll({
      runStatus: 'completed',
      deliveryState: null,
      hasPendingEvaluations: false,
      needsReconciliation: true,
    }),
    false,
  );
  // Disabled terminal runs must never poll even while confirming terminal state.
  assert.equal(
    shouldPoll({
      runStatus: 'completed',
      deliveryState: 'disabled',
      hasPendingEvaluations: false,
      needsReconciliation: true,
    }),
    false,
  );

  // Fresh mount where run status was not yet known (evaluationsConfirmedTerminal: undefined)
  // must NOT trigger reconciliation for regular disabled or consistent non-queued terminal runs.
  assert.equal(
    needsReconciliation({
      runStatus: 'completed',
      runDeliveryState: null,
      evalDeliveryState: null,
      hasPendingEvaluations: false,
      evaluationsConfirmedTerminal: undefined,
      runUpdatedAt: 2500,
      evaluationsUpdatedAt: 2490,
    }),
    false,
  );
  assert.equal(
    needsReconciliation({
      runStatus: 'completed',
      runDeliveryState: 'disabled',
      evalDeliveryState: 'disabled',
      hasPendingEvaluations: false,
      evaluationsConfirmedTerminal: undefined,
      runUpdatedAt: 2500,
      evaluationsUpdatedAt: 2490,
    }),
    false,
  );
  assert.equal(
    needsReconciliation({
      runStatus: 'completed',
      runDeliveryState: 'completed',
      evalDeliveryState: 'completed',
      hasPendingEvaluations: false,
      evaluationsConfirmedTerminal: undefined,
      runUpdatedAt: 2500,
      evaluationsUpdatedAt: 2490,
    }),
    false,
  );
  assert.equal(
    needsReconciliation({
      runStatus: 'completed',
      runDeliveryState: 'failed',
      evalDeliveryState: 'failed',
      hasPendingEvaluations: false,
      evaluationsConfirmedTerminal: undefined,
      runUpdatedAt: 2500,
      evaluationsUpdatedAt: 2490,
    }),
    false,
  );

  // Cold mismatch: explicit disabled evaluations conflicting with completed/failed delivery on
  // successful terminal detail reconciles once when not confirmed terminal at start, then stops.
  for (const runStatus of ['completed', 'completed-with-warnings'] as const) {
    for (const runDeliveryState of ['completed', 'failed'] as const) {
      assert.equal(
        needsReconciliation({
          runStatus,
          runDeliveryState,
          evalDeliveryState: 'disabled',
          hasPendingEvaluations: false,
          evaluationsConfirmedTerminal: undefined,
          runUpdatedAt: 2500,
          evaluationsUpdatedAt: 2490,
        }),
        true,
      );
      // Once confirmed terminal at start (after the single reconciliation fetch), no repeated refresh.
      assert.equal(
        needsReconciliation({
          runStatus,
          runDeliveryState,
          evalDeliveryState: 'disabled',
          hasPendingEvaluations: false,
          evaluationsConfirmedTerminal: true,
          runUpdatedAt: 2500,
          evaluationsUpdatedAt: 2490,
        }),
        false,
      );
    }
  }
  // Non-successful terminal runs never reconcile on disabled/settled mismatch.
  assert.equal(
    needsReconciliation({
      runStatus: 'failed',
      runDeliveryState: 'completed',
      evalDeliveryState: 'disabled',
      hasPendingEvaluations: false,
      evaluationsConfirmedTerminal: undefined,
      runUpdatedAt: 2500,
      evaluationsUpdatedAt: 2490,
    }),
    false,
  );

  // shouldRefetchEvaluationsOnMount forces refetch on mount only for queued or unconfirmed-pre-terminal cache.
  const shouldRefetchOnMount = (runsApi as Record<string, unknown>)
    .shouldRefetchEvaluationsOnMount as (data: unknown) => boolean | 'always';
  assert.equal(
    typeof shouldRefetchOnMount,
    'function',
    'shouldRefetchEvaluationsOnMount must be exported',
  );
  assert.equal(shouldRefetchOnMount(undefined), true);
  assert.equal(
    shouldRefetchOnMount({
      evaluationDeliveryState: 'queued',
      hasPendingEvaluations: true,
      confirmedTerminal: true,
    }),
    'always',
  );
  assert.equal(
    shouldRefetchOnMount({
      evaluationDeliveryState: null,
      hasPendingEvaluations: true,
      confirmedTerminal: undefined,
    }),
    'always',
  );
  assert.equal(
    shouldRefetchOnMount({
      evaluationDeliveryState: 'disabled',
      hasPendingEvaluations: false,
      confirmedTerminal: false,
    }),
    'always',
  );
  assert.equal(
    shouldRefetchOnMount({
      evaluationDeliveryState: 'completed',
      hasPendingEvaluations: false,
      confirmedTerminal: true,
    }),
    true,
  );
  assert.equal(
    shouldRefetchOnMount({
      evaluationDeliveryState: null,
      hasPendingEvaluations: false,
      confirmedTerminal: undefined,
    }),
    true,
  );

  // resolveEvaluationConfirmedTerminal distinguishes unknown fresh-mount status (undefined) from pre-terminal (false).
  const resolveConfirmed = (runsApi as Record<string, unknown>)
    .resolveEvaluationConfirmedTerminal as (
    statusBefore: string | undefined,
    statusAfter: string | undefined,
  ) => boolean | undefined;
  assert.equal(
    typeof resolveConfirmed,
    'function',
    'resolveEvaluationConfirmedTerminal must be exported',
  );
  assert.equal(resolveConfirmed(undefined, undefined), undefined);
  assert.equal(resolveConfirmed(undefined, 'completed'), undefined);
  assert.equal(resolveConfirmed('running', 'completed'), false);
  assert.equal(resolveConfirmed(undefined, 'running'), false);
  assert.equal(resolveConfirmed('completed', 'completed'), true);

  // Once evaluations settle and refresh after the run update, reconciliation and polling stop.
  assert.equal(
    needsReconciliation({
      runStatus: 'completed',
      runDeliveryState: 'completed',
      evalDeliveryState: 'completed',
      hasPendingEvaluations: false,
      evaluationsConfirmedTerminal: true,
      runUpdatedAt: 2500,
      evaluationsUpdatedAt: 2600,
    }),
    false,
  );
  // If reconciliation returns queued again (evalUpdatedAt >= runUpdatedAt), immediate reconciliation stops (poller takes over).
  assert.equal(
    needsReconciliation({
      runStatus: 'completed',
      runDeliveryState: 'completed',
      evalDeliveryState: 'queued',
      hasPendingEvaluations: true,
      evaluationsConfirmedTerminal: true,
      runUpdatedAt: 2500,
      evaluationsUpdatedAt: 2600,
    }),
    false,
  );
});

test('resolveEvaluationDeliveryState avoids false disabled notice for non-successful runs and scopes to eligible successful runs', () => {
  const resolve = runsApi.resolveEvaluationDeliveryState as (
    runDeliveryState: string | null | undefined,
    evalDeliveryState: string | null | undefined,
    options?: {
      runStatus?: string;
      runIsTerminal?: boolean;
      evaluationsConfirmedTerminal?: boolean;
      runUpdatedAt?: number;
      evaluationsUpdatedAt?: number;
    },
  ) => string | null;

  for (const ineligibleStatus of ['pending', 'running', 'cancelling', 'failed', 'cancelled']) {
    assert.equal(
      resolve('disabled', 'disabled', {
        runStatus: ineligibleStatus,
        runIsTerminal: ineligibleStatus === 'failed' || ineligibleStatus === 'cancelled',
        evaluationsConfirmedTerminal: true,
      }),
      null,
      `Expected null delivery state for ${ineligibleStatus} run instead of false disabled`,
    );
  }

  for (const eligibleStatus of ['completed', 'completed-with-warnings']) {
    assert.equal(
      resolve('disabled', 'disabled', {
        runStatus: eligibleStatus,
        runIsTerminal: true,
        evaluationsConfirmedTerminal: true,
      }),
      'disabled',
      `Expected disabled delivery state for eligible ${eligibleStatus} run`,
    );
  }
});

test('post-terminal evaluation poller caps at 6 rounds over 60s with a single timer and zero idle requests after', async (t) => {
  const createPoller = (subresources as Record<string, unknown>)
    .createPostTerminalEvalPoller as (params: {
    onPoll: () => Promise<void>;
    onStateChange?: (state: { rounds: number; exhausted: boolean }) => void;
    now?: () => number;
  }) => {
    sync: (active: boolean) => void;
    stop: () => void;
    getState: () => { rounds: number; exhausted: boolean; activeTimers: number };
  };
  assert.equal(typeof createPoller, 'function', 'createPostTerminalEvalPoller must be exported');

  t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
  let polls = 0;
  const poller = createPoller({
    onPoll: async () => {
      polls += 1;
    },
  });

  poller.sync(true);
  // Duplicate sync(true) must not create a second timer.
  poller.sync(true);
  assert.equal(poller.getState().activeTimers, 1);

  for (let round = 1; round <= 6; round += 1) {
    t.mock.timers.tick(10_000);
    await Promise.resolve();
    await Promise.resolve();
    assert.equal(polls, round);
  }

  assert.equal(poller.getState().exhausted, true);
  assert.equal(poller.getState().activeTimers, 0);

  // Zero idle requests over the next 60 seconds after exhaustion.
  t.mock.timers.tick(60_000);
  await Promise.resolve();
  assert.equal(polls, 6);
  poller.stop();
});

test('post-terminal evaluation poller stops immediately when evaluation settles on round 2', async (t) => {
  const createPoller = (subresources as Record<string, unknown>)
    .createPostTerminalEvalPoller as (params: {
    onPoll: () => Promise<void>;
    onStateChange?: (state: { rounds: number; exhausted: boolean }) => void;
    now?: () => number;
  }) => {
    sync: (active: boolean) => void;
    stop: () => void;
    getState: () => { rounds: number; exhausted: boolean; activeTimers: number };
  };
  assert.equal(typeof createPoller, 'function', 'createPostTerminalEvalPoller must be exported');

  t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
  let polls = 0;
  const poller = createPoller({
    onPoll: async () => {
      polls += 1;
      if (polls === 2) {
        poller.sync(false);
      }
    },
  });

  poller.sync(true);
  t.mock.timers.tick(10_000);
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(polls, 1);

  t.mock.timers.tick(10_000);
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(polls, 2);
  assert.equal(poller.getState().exhausted, false);
  assert.equal(poller.getState().activeTimers, 0);

  // Zero idle requests for 60 seconds after settling.
  t.mock.timers.tick(60_000);
  await Promise.resolve();
  assert.equal(polls, 2);
  poller.stop();
});

test('post-terminal evaluation poller survives a rejected poll round and continues', async (t) => {
  const createPoller = (subresources as Record<string, unknown>)
    .createPostTerminalEvalPoller as (params: {
    onPoll: () => Promise<void>;
    onStateChange?: (state: { rounds: number; exhausted: boolean }) => void;
    now?: () => number;
  }) => {
    sync: (active: boolean) => void;
    stop: () => void;
    getState: () => { rounds: number; exhausted: boolean; activeTimers: number };
  };

  t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
  let attempts = 0;
  const poller = createPoller({
    onPoll: async () => {
      attempts += 1;
      if (attempts === 1) {
        throw new Error('transient network error');
      }
      poller.sync(false);
    },
  });

  poller.sync(true);
  t.mock.timers.tick(10_000);
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(attempts, 1);
  assert.equal(poller.getState().rounds, 1);
  assert.equal(poller.getState().exhausted, false);
  assert.equal(poller.getState().activeTimers, 1);

  t.mock.timers.tick(10_000);
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(attempts, 2);
  assert.equal(poller.getState().rounds, 2);
  assert.equal(poller.getState().activeTimers, 0);
  poller.stop();
});
