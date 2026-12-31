import assert from 'node:assert/strict';
import fs from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { AxiosError, AxiosHeaders } from 'axios';

const currentFilename = fileURLToPath(import.meta.url);
const currentDirname = path.dirname(currentFilename);
const webRoot = path.resolve(currentDirname, '../..');
const srcRoot = path.join(webRoot, 'src');

function resolveTsFile(basePath: string): string | null {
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
      const target = resolveTsFile(path.join(srcRoot, specifier.slice(2)));
      if (target) {
        return { shortCircuit: true, url: pathToFileURL(target).href };
      }
    }
    if ((specifier.startsWith('./') || specifier.startsWith('../')) && context.parentURL) {
      const parentDir = path.dirname(fileURLToPath(context.parentURL));
      const target = resolveTsFile(path.resolve(parentDir, specifier));
      if (target) {
        return { shortCircuit: true, url: pathToFileURL(target).href };
      }
    }
    return nextResolve(specifier, context);
  },
});

const workflowsModule = await import('../../src/api/workflows.ts');
const preflightModule = await import('../../src/components/workflows/runSetupPreflight.ts');

function makeAxiosError(status: number, data: unknown, code = 'ERR_BAD_REQUEST'): AxiosError {
  const headers = new AxiosHeaders();
  return new AxiosError('Request failed', code, { headers }, undefined, {
    status,
    statusText: 'Error',
    headers,
    config: { headers },
    data,
  });
}

function makeNetworkError(code = 'ECONNABORTED', message = 'timeout of 30000ms exceeded'): AxiosError {
  const headers = new AxiosHeaders();
  return new AxiosError(message, code, { headers });
}

test('adaptWorkflow parses N7 provider_policy, readiness, and budget summaries', () => {
  const adapted = workflowsModule.adaptWorkflow({
    workflow_id: 'research.single-worker',
    workflow_version: '1',
    name: 'Single-worker literature research',
    description: 'Bounded literature review.',
    task_types: ['literature_review'],
    input_schema: { type: 'object', properties: { objective: { type: 'string' } } },
    output_schema: { type: 'object' },
    routing_policy_id: 'research.single-worker.v1',
    supports_dry_run: false,
    max_cost_usd: '1.00',
    provider_policy: {
      routing_policy_id: 'research.single-worker.v1',
      routing_policy_version: '1',
      strategy: 'balanced',
      collaboration_mode: 'single_worker',
      fallback_mode: 'fail_closed',
      provider_allowlist: ['deepseek', 'gemini'],
      model_allowlist: ['deepseek-v3'],
      default_provider: 'deepseek',
      configured_provider: 'deepseek',
      configured_providers: ['deepseek'],
    },
    readiness: {
      status: 'configured',
      launchable: true,
      provider_configured: true,
      probed: false,
      blocking_reasons: [],
    },
    budget: {
      max_cost_usd: '1.00',
      max_total_tokens: 50000,
      min_total_tokens: 1000,
      max_tool_invocations: 10,
      max_parallel_tasks: 1,
      max_attempts_per_task: 2,
      task_timeout_seconds: 120,
      daily_budget_limit_usd: '10.00',
      can_narrow_only: true,
      overshoot_possible: true,
    },
  });

  assert.equal(adapted.presentation.state, 'ready');
  assert.ok(adapted.value);
  const wf = adapted.value as Record<string, unknown>;
  assert.deepEqual(wf.providerSummary, {
    routingPolicyId: 'research.single-worker.v1',
    routingPolicyVersion: '1',
    strategy: 'balanced',
    collaborationMode: 'single_worker',
    fallbackMode: 'fail_closed',
    providerAllowlist: ['deepseek', 'gemini'],
    modelAllowlist: ['deepseek-v3'],
    defaultProvider: 'deepseek',
    configuredProvider: 'deepseek',
    configuredProviders: ['deepseek'],
  });
  assert.deepEqual(wf.readiness, {
    status: 'configured',
    launchable: true,
    providerConfigured: true,
    probed: false,
    blockingReasons: [],
  });
  assert.deepEqual(wf.budget, {
    maxCostUsd: '1.00',
    maxTotalTokens: 50000,
    minTotalTokens: 1000,
    maxToolInvocations: 10,
    maxParallelTasks: 1,
    maxAttemptsPerTask: 2,
    taskTimeoutSeconds: 120,
    dailyBudgetLimitUsd: '10.00',
    canNarrowOnly: true,
    overshootPossible: true,
  });
});

test('adaptWorkflow fails closed when N7 readiness payload is malformed', () => {
  const adapted = workflowsModule.adaptWorkflow({
    workflow_id: 'research.single-worker',
    workflow_version: '1',
    name: 'Single-worker literature research',
    description: 'Bounded literature review.',
    input_schema: { type: 'object' },
    supports_dry_run: false,
    max_cost_usd: '1.00',
    readiness: { status: 'configured' }, // missing boolean launchable
  });

  assert.ok(adapted.value);
  assert.equal(adapted.presentation.state, 'partial');
  const wf = adapted.value as { readiness?: { launchable: boolean; status: string } };
  assert.equal(wf.readiness?.launchable, false);
  assert.equal(wf.readiness?.status, 'unavailable');
});

test('deliberate live input: non-canonical workflows start blank while canonical fixture keeps fixed objective', () => {
  const { getInitialObjective } = preflightModule;

  assert.equal(typeof getInitialObjective, 'function');
  assert.equal(getInitialObjective(false), '');
  assert.equal(getInitialObjective(true), preflightModule.FIXED_OBJECTIVE);
});

test('preflight blocks unconfigured provider and daily spend cap before any submission', () => {
  const unconfigured = workflowsModule.adaptWorkflow({
    workflow_id: 'research.single-worker',
    workflow_version: '1',
    name: 'Single-worker literature research',
    description: 'Bounded literature review.',
    input_schema: { type: 'object' },
    supports_dry_run: false,
    max_cost_usd: '1.00',
    provider_policy: {
      provider_allowlist: ['deepseek'],
      default_provider: 'deepseek',
      configured_provider: null,
      configured_providers: [],
    },
    readiness: {
      status: 'unconfigured',
      launchable: false,
      provider_configured: false,
      probed: false,
      blocking_reasons: ['PROVIDER_NOT_CONFIGURED'],
    },
  });
  assert.ok(unconfigured.value);

  const checks = preflightModule.buildPreflightChecks({
    workflow: unconfigured.value,
    isCanonicalCorpusWorkflow: false,
    isCanonicalWorkflow: true,
    hasObjective: true,
    costValid: true,
    budgetDetail: 'Model-call budget is 1.00 USD.',
  });

  const providerCheck = checks.find((c) => c.id === 'provider');
  assert.ok(providerCheck, 'expected a provider readiness preflight check');
  assert.equal(providerCheck.passed, false);
  assert.match(providerCheck.detail, /provider/i);
  assert.match(providerCheck.detail, /deepseek/i);

  const dailyCapBlocked = workflowsModule.adaptWorkflow({
    workflow_id: 'research.single-worker',
    workflow_version: '1',
    name: 'Single-worker literature research',
    description: 'Bounded literature review.',
    input_schema: { type: 'object' },
    supports_dry_run: false,
    max_cost_usd: '1.00',
    provider_policy: {
      provider_allowlist: ['deepseek'],
      default_provider: 'deepseek',
      configured_provider: 'deepseek',
      configured_providers: ['deepseek'],
    },
    readiness: {
      status: 'unavailable',
      launchable: false,
      provider_configured: true,
      probed: false,
      blocking_reasons: ['DAILY_SPEND_CAP_EXCEEDED'],
    },
  });
  assert.ok(dailyCapBlocked.value);
  const dailyChecks = preflightModule.buildPreflightChecks({
    workflow: dailyCapBlocked.value,
    isCanonicalCorpusWorkflow: false,
    isCanonicalWorkflow: true,
    hasObjective: true,
    costValid: true,
    budgetDetail: 'Model-call budget is 1.00 USD.',
  });
  const dailyProviderCheck = dailyChecks.find((c) => c.id === 'provider');
  assert.ok(dailyProviderCheck);
  assert.equal(dailyProviderCheck.passed, false);
  assert.match(dailyProviderCheck.detail, /daily spend cap/i);

  const readySummary = preflightModule.describeProviderSummary(dailyCapBlocked.value);
  assert.equal(readySummary.label, 'deepseek');

  const unconfiguredSummary = preflightModule.describeProviderSummary(unconfigured.value);
  assert.equal(unconfiguredSummary.label, 'Not configured');
  assert.equal(unconfiguredSummary.configured, false);
});

test('submission controller prevents double submit and reuses idempotency key on retry until intent changes', () => {
  const { createSubmissionController } = preflightModule;

  assert.equal(typeof createSubmissionController, 'function');

  let seq = 0;
  const controller = createSubmissionController(() => `idem-key-${++seq}`);

  const first = controller.begin('fp-1');
  assert.deepEqual(first, { key: 'idem-key-1' });

  // Double submit while first is still in flight must be rejected synchronously
  const duplicate = controller.begin('fp-1');
  assert.equal(duplicate, null);

  // Ambiguous / lost-response outcome preserves key for identical intent
  controller.complete('ambiguous');
  const retrySame = controller.begin('fp-1');
  assert.deepEqual(retrySame, { key: 'idem-key-1' });

  // Changing intent rotates the key
  controller.complete('ambiguous');
  const changedIntent = controller.begin('fp-2');
  assert.deepEqual(changedIntent, { key: 'idem-key-2' });

  // Idempotency conflict rotates the key on next attempt even for same fingerprint
  controller.complete('conflict');
  const afterConflict = controller.begin('fp-2');
  assert.deepEqual(afterConflict, { key: 'idem-key-3' });

  // Successful creation clears intent so next launch gets a fresh key
  controller.complete('created');
  const nextRun = controller.begin('fp-2');
  assert.deepEqual(nextRun, { key: 'idem-key-4' });
});

test('describeSubmissionRecovery maps real backend error envelopes and lost responses to safe actionable recovery', () => {
  const { describeSubmissionRecovery: describeRecovery } = preflightModule;

  assert.equal(typeof describeRecovery, 'function');

  const unconfigured = describeRecovery(
    makeAxiosError(503, {
      error: { code: 'PROVIDER_NOT_CONFIGURED', message: 'Model provider is not configured', details: {} },
    }),
  );
  assert.equal(unconfigured.code, 'PROVIDER_NOT_CONFIGURED');
  assert.equal(unconfigured.suggestRefreshCatalog, true);
  assert.match(unconfigured.summary, /provider/i);

  const dailySpendCap = describeRecovery(
    makeAxiosError(429, {
      error: { code: 'DAILY_SPEND_CAP_EXCEEDED', message: 'Organization daily spend cap exceeded', details: {} },
    }),
  );
  assert.equal(dailySpendCap.code, 'DAILY_SPEND_CAP_EXCEEDED');
  assert.match(dailySpendCap.actionGuidance, /daily|cap|budget/i);

  const concurrencyCap = describeRecovery(
    makeAxiosError(429, {
      error: { code: 'run_concurrency_cap_exceeded', message: 'Request failed', details: {} },
    }),
  );
  assert.equal(concurrencyCap.code, 'run_concurrency_cap_exceeded');
  assert.equal(concurrencyCap.reusesIdempotencyKey, true);
  assert.equal(concurrencyCap.suggestRunHistory, true);
  assert.equal(concurrencyCap.rotateKeyOnRetry, false);
  assert.match(concurrencyCap.summary, /concurrent/i);
  assert.match(concurrencyCap.actionGuidance, /active run|run history/i);

  const dailyRunCap = describeRecovery(
    makeAxiosError(429, {
      error: { code: 'run_daily_cap_exceeded', message: 'Request failed', details: {} },
    }),
  );
  assert.equal(dailyRunCap.code, 'run_daily_cap_exceeded');
  assert.equal(dailyRunCap.reusesIdempotencyKey, true);
  assert.equal(dailyRunCap.suggestRunHistory, true);
  assert.equal(dailyRunCap.rotateKeyOnRetry, false);
  assert.match(dailyRunCap.summary, /daily/i);
  assert.match(dailyRunCap.actionGuidance, /24-hour|daily/i);

  const lostResponse = describeRecovery(makeNetworkError());
  assert.equal(lostResponse.reusesIdempotencyKey, true);
  assert.equal(lostResponse.suggestRunHistory, true);
  assert.match(lostResponse.actionGuidance, /idempotency|duplicate|preserved/i);

  const conflict = describeRecovery(
    makeAxiosError(409, {
      error: {
        code: 'IDEMPOTENCY_CONFLICT',
        message: 'Idempotency key is already bound to a different request',
        details: {},
      },
    }),
  );
  assert.equal(conflict.code, 'IDEMPOTENCY_CONFLICT');
  assert.equal(conflict.rotateKeyOnRetry, true);
  assert.equal(conflict.reusesIdempotencyKey, false);
  assert.equal(conflict.suggestRunHistory, true);

  const legacyFixture = describeRecovery(
    makeAxiosError(422, { detail: 'contract fixture rejected this run submission' }),
  );
  assert.equal(legacyFixture.summary, 'contract fixture rejected this run submission');

  const capacity = describeRecovery(
    makeAxiosError(429, {
      error: { code: 'CAPACITY_SATURATED', message: 'Execution capacity limit reached', details: {} },
    }),
  );
  assert.equal(capacity.code, 'CAPACITY_SATURATED');
  assert.equal(capacity.reusesIdempotencyKey, true);
  assert.equal(capacity.suggestRunHistory, true);

  const internalErr = describeRecovery(
    makeAxiosError(500, {
      error: {
        code: 'INTERNAL_SERVER_ERROR',
        message: 'psycopg2 secret stack trace',
        details: { correlation_id: 'corr-123' },
      },
    }),
  );
  assert.equal(internalErr.code, 'INTERNAL_SERVER_ERROR');
  assert.doesNotMatch(internalErr.summary, /psycopg2/);
  assert.equal(internalErr.reusesIdempotencyKey, true);
  assert.equal(internalErr.suggestRunHistory, true);
});

test('recovery navigation state restores objective only for matching live workflow and never overrides canonical fixtures', () => {
  const {
    parseWorkflowRecoveryState: parseRecovery,
    resolveRecoveredObjective: resolveRecovered,
    selectInitialWorkflow: selectInitial,
  } = preflightModule;

  assert.equal(typeof parseRecovery, 'function');
  assert.equal(typeof resolveRecovered, 'function');
  assert.equal(typeof selectInitial, 'function');

  assert.equal(parseRecovery(null), null);
  assert.equal(parseRecovery({ preserveObjective: '   ', workflowId: 'research.live' }), null);
  assert.equal(parseRecovery({ preserveObjective: 'Valid question', workflowId: '' }), null);

  const parsed = parseRecovery({
    preserveObjective: 'What mechanisms link sleep spindles to memory consolidation?',
    workflowId: 'research.single-worker',
  });
  assert.deepEqual(parsed, {
    preserveObjective: 'What mechanisms link sleep spindles to memory consolidation?',
    workflowId: 'research.single-worker',
  });

  // Matching live workflow receives preserved objective
  assert.equal(
    resolveRecovered({
      workflowId: 'research.single-worker',
      isCanonicalCorpusWorkflow: false,
      recoveryState: parsed,
    }),
    'What mechanisms link sleep spindles to memory consolidation?',
  );

  // Non-matching live workflow stays blank
  assert.equal(
    resolveRecovered({
      workflowId: 'research.other-live',
      isCanonicalCorpusWorkflow: false,
      recoveryState: parsed,
    }),
    '',
  );

  // Canonical fixture workflow ALWAYS preserves FIXED_OBJECTIVE even if recovery state targets it
  const canonicalRecovery = parseRecovery({
    preserveObjective: 'Attempt to overwrite fixed fixture objective',
    workflowId: preflightModule.CANONICAL_WORKFLOW_ID,
  });
  assert.equal(
    resolveRecovered({
      workflowId: preflightModule.CANONICAL_WORKFLOW_ID,
      isCanonicalCorpusWorkflow: true,
      recoveryState: canonicalRecovery,
    }),
    preflightModule.FIXED_OBJECTIVE,
  );

  // Workflow selection prefers recovery workflowId before explicit user override
  const fixtureResult = workflowsModule.adaptWorkflow({
    workflow_id: preflightModule.CANONICAL_WORKFLOW_ID,
    workflow_version: '1.0.0',
    name: 'Fixture',
    description: 'Fixture workflow',
    input_schema: { type: 'object' },
    supported_modes: ['fixture', 'live'],
    max_cost_usd: '1.00',
  });
  assert.ok(fixtureResult.value);
  const fixtureWf = fixtureResult.value;
  const liveResult = workflowsModule.adaptWorkflow({
    workflow_id: 'research.single-worker',
    workflow_version: '1',
    name: 'Live',
    description: 'Live workflow',
    input_schema: { type: 'object' },
    supported_modes: ['live'],
    max_cost_usd: '1.00',
  });
  assert.ok(liveResult.value);
  const liveWf = liveResult.value;

  assert.equal(selectInitial([fixtureWf, liveWf], null, parsed)?.id, 'research.single-worker');
  assert.equal(
    selectInitial([fixtureWf, liveWf], { id: fixtureWf.id, version: fixtureWf.version }, parsed)
      ?.id,
    fixtureWf.id,
  );
  assert.equal(
    selectInitial(
      [fixtureWf, liveWf],
      null,
      parseRecovery({ preserveObjective: 'Q', workflowId: 'unknown.wf' }),
    )?.id,
    fixtureWf.id,
  );
});


