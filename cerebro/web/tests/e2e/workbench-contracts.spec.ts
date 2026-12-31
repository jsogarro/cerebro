import { expect, test } from '@playwright/test';
import { QueryClient, QueryObserver } from '@tanstack/react-query';
import { AxiosError, type AxiosAdapter, type InternalAxiosRequestConfig } from 'axios';
import { apiClient } from '../../src/api/client';
import {
  adaptArtifact,
  adaptClaimSupport,
  adaptEvaluation,
  adaptEvaluationCollection,
  adaptEvidence,
  adaptEvidenceCollection,
  adaptRun,
  adaptRunCollection,
  adaptTask,
  advanceUploadClock,
  applyUploadEvidenceUpdate,
  CITATION_EXCERPT_TTL_MS,
  createBoundedScheduler,
  EVIDENCE_PAGE_REQUEST_TIMEOUT_MS,
  evidenceRefetchInterval,
  EXCERPT_REQUEST_TIMEOUT_MS,
  expireStaleUploadEvidence,
  fetchCitedPassageExcerpt,
  fetchRunEvidence,
  fetchRuns,
  nextUploadEvidenceDeadline,
  nextUploadEvidenceRemainingMs,
  reconcileEvidenceCollection,
  runRefetchInterval,
  runsRefetchInterval,
  shouldSkipRunEvidenceExcerptHydration,
  subresourceRefetchInterval,
  UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
  UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS,
  type EvidenceCollectionContract,
  type UploadEvidenceUpdate,
} from '../../src/api/runs';
import {
  availableEvidenceFixture,
  malformedRunFixture,
  mixedSupportArtifactFixture,
  partialRunFixture,
  unavailableEvidenceFixture,
  workbenchContractFixtures,
} from './fixtures/workbench-contract-fixtures';

function createGate(): { promise: Promise<void>; resolve: () => void } {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

function adaptV2SpanFixture(
  displayText: string,
  findings: readonly {
    finding_id: string;
    ordinal: number;
    text: string;
    prose_span: readonly [number, number];
  }[],
) {
  return adaptArtifact({
    artifact_id: 'art-n5-spans',
    run_id: 'run-n5-spans',
    type: 'research_report',
    schema_version: '2.0.0',
    workflow_id: 'literature-review',
    workflow_version: '2.0.0',
    status: 'final',
    content_sha256: 'a'.repeat(64),
    report_status: 'v2',
    report_view: {
      report_version: 'v2',
      inventory_version: 'material-claim:1.0',
      prose_sha256: 'b'.repeat(64),
      display_text: displayText,
      findings: findings.map((item) => ({
        ...item,
        claim_ids: ['claim-1'],
        citations: [],
        unresolved_refs: [],
      })),
    },
    evidence_ids: [],
    claims: [],
  });
}

function buildAxiosResponse(config: InternalAxiosRequestConfig, data: unknown) {
  return {
    data,
    status: 200,
    statusText: 'OK',
    headers: {},
    config,
  };
}

function buildAxiosStatusError(config: InternalAxiosRequestConfig, status: number): AxiosError {
  return new AxiosError(
    `Request failed with status code ${status}`,
    AxiosError.ERR_BAD_RESPONSE,
    config,
    undefined,
    { data: { detail: `HTTP ${status}` }, status, statusText: 'Error', headers: {}, config },
  );
}

function buildAxiosCancelError(config: InternalAxiosRequestConfig): AxiosError {
  const error = new AxiosError('canceled', AxiosError.ERR_CANCELED, config);
  error.name = 'CanceledError';
  return error;
}

function awaitGateOrAbort(
  gate: Promise<void>,
  config: InternalAxiosRequestConfig,
  onAbort?: () => void,
): Promise<void> {
  const signal = config.signal as AbortSignal | undefined;
  if (signal?.aborted) {
    onAbort?.();
    return Promise.reject(buildAxiosCancelError(config));
  }
  return new Promise<void>((resolve, reject) => {
    const handleAbort = () => {
      onAbort?.();
      reject(buildAxiosCancelError(config));
    };
    signal?.addEventListener('abort', handleAbort, { once: true });
    void gate.then(() => {
      signal?.removeEventListener('abort', handleAbort);
      resolve();
    });
  });
}

async function withMockApiAdapter<T>(adapter: AxiosAdapter, run: () => Promise<T>): Promise<T> {
  const previous = apiClient.defaults.adapter;
  apiClient.defaults.adapter = adapter;
  try {
    return await run();
  } finally {
    apiClient.defaults.adapter = previous;
  }
}

function currentMonotonicMs(): number {
  return typeof performance === 'undefined' ? Date.now() : performance.now();
}

function buildSeededLiveCollection(
  runId: string,
  ids: readonly string[],
  purgedIds: readonly string[] = [],
): EvidenceCollectionContract {
  const monoNow = currentMonotonicMs();
  const wallNow = Date.now();
  const liveOffset = UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS;
  const rawItems = [
    ...ids.map((id, idx) => ({
      ...availableEvidenceFixture,
      evidence_id: id,
      run_id: runId,
      source_type: 'uploaded_document',
      content_sha256: `${String(idx + 10).padStart(2, '0')}${'a'.repeat(62)}`,
      excerpt: `Cached live excerpt for ${id}`,
    })),
    ...purgedIds.map((id, idx) => ({
      ...unavailableEvidenceFixture,
      evidence_id: id,
      run_id: runId,
      source_type: 'uploaded_document',
      source_status: 'source_purged',
      content_sha256: `${String(idx + 50).padStart(2, '0')}${'b'.repeat(62)}`,
      excerpt: null,
    })),
  ];
  const base = adaptEvidenceCollection({ run_id: runId, items: rawItems });
  const uploadExcerptReceivedAt: Record<string, number> = {};
  const uploadExcerptWallReceivedAt: Record<string, number> = {};
  for (const id of ids) {
    uploadExcerptReceivedAt[id] = monoNow - liveOffset;
    uploadExcerptWallReceivedAt[id] = wallNow - liveOffset;
  }
  return {
    ...base,
    uploadExcerptReceivedAt,
    uploadExcerptWallReceivedAt,
  };
}

function buildSeededRetryCollection(
  runId: string,
  ids: readonly string[],
): EvidenceCollectionContract {
  const monoNow = currentMonotonicMs();
  const wallNow = Date.now();
  const offset = UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS;
  const base = adaptEvidenceCollection({
    run_id: runId,
    items: ids.map((id, idx) => ({
      ...unavailableEvidenceFixture,
      evidence_id: id,
      run_id: runId,
      source_type: 'uploaded_document',
      content_sha256: `${String(idx + 10).padStart(2, '0')}${'d'.repeat(62)}`,
      excerpt: null,
    })),
  });
  const uploadExcerptRetryAt: Record<string, number> = {};
  const uploadExcerptWallRetryAt: Record<string, number> = {};
  for (const id of ids) {
    uploadExcerptRetryAt[id] = monoNow - offset;
    uploadExcerptWallRetryAt[id] = wallNow - offset;
  }
  return {
    ...base,
    hasRetryableExcerptErrors: true,
    retryableUploadEvidenceIds: [...ids],
    uploadExcerptRetryAt,
    uploadExcerptWallRetryAt,
  };
}

function buildRawUploadMeta(runId: string, id: string, purged = false): Record<string, unknown> {
  return {
    evidence_id: id,
    run_id: runId,
    source_type: 'uploaded_document',
    locator: 'char:0-40',
    content_sha256: 'c'.repeat(64),
    source_status: purged ? 'source_purged' : 'available',
    ...(purged ? { availability: 'unavailable', excerpt: null } : {}),
  };
}

async function withAcceleratedRevalidationTimers<T>(run: () => Promise<T>): Promise<T> {
  const originalSetTimeout = globalThis.setTimeout;
  globalThis.setTimeout = ((
    callback: (...args: unknown[]) => void,
    delay?: number,
    ...args: unknown[]
  ) => {
    const effectiveDelay =
      typeof delay === 'number' &&
      delay >= UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS - 5_000 &&
      delay <= UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS
        ? 5
        : delay;
    return originalSetTimeout(callback, effectiveDelay, ...args);
  }) as typeof globalThis.setTimeout;
  try {
    return await run();
  } finally {
    globalThis.setTimeout = originalSetTimeout;
  }
}

async function runAntiStarvationTrial(
  totalUploads: number,
): Promise<{ normalCompleted: number; highCompleted: number; peak: number }> {
  const scheduler = createBoundedScheduler(4);
  let active = 0;
  let peak = 0;
  let normalCompleted = 0;
  let highCompleted = 0;
  let stopped = false;
  const inFlightGates: (() => void)[] = [];

  const runTask = (kind: 'normal' | 'high') =>
    scheduler.run(
      () =>
        new Promise<void>((resolve) => {
          active += 1;
          peak = Math.max(peak, active);
          inFlightGates.push(() => {
            active -= 1;
            if (kind === 'normal') normalCompleted += 1;
            else highCompleted += 1;
            resolve();
          });
        }),
      undefined,
      { priority: kind },
    );

  const refreshTasks: Promise<void>[] = [];
  const enqueueRefreshLoop = () => {
    if (stopped) return;
    const p = runTask('high').then(() => {
      if (!stopped && normalCompleted < totalUploads) enqueueRefreshLoop();
    });
    refreshTasks.push(p);
  };

  const initialTasks = Array.from({ length: totalUploads }, () =>
    runTask('normal').then(() => {
      if (normalCompleted <= 12) enqueueRefreshLoop();
    }),
  );

  const flushBatch = async () => {
    const batch = inFlightGates.splice(0, inFlightGates.length);
    for (const release of batch) release();
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
    return batch.length;
  };

  await new Promise<void>((resolve) => setTimeout(resolve, 0));
  const maxWaves = totalUploads * 4 + 20;
  for (let waves = 0; waves < maxWaves; waves += 1) {
    if (normalCompleted >= totalUploads) break;
    expect(active).toBeLessThanOrEqual(4);
    const released = await flushBatch();
    expect(released).toBeGreaterThan(0);
  }

  stopped = true;
  expect(normalCompleted).toBe(totalUploads);
  while (inFlightGates.length > 0) await flushBatch();

  await Promise.all(initialTasks);
  await Promise.all(refreshTasks);
  return { normalCompleted, highCompleted, peak };
}

function makeRun(index: number) {
  return {
    ...workbenchContractFixtures.runs.completed,
    run_id: `run-n8-history-${String(index).padStart(2, '0')}`,
    objective: `Historical run #${String(index).padStart(2, '0')}`,
  };
}

test.describe('workbench transport contracts', () => {
  test('keeps every documented lifecycle state distinct', () => {
    const expectedStates = {
      pending: 'pending',
      running: 'running',
      warning: 'completed-with-warnings',
      failed: 'failed',
      cancelled: 'cancelled',
      completed: 'completed',
    } as const;

    for (const [fixtureName, expectedState] of Object.entries(expectedStates)) {
      const fixture =
        workbenchContractFixtures.runs[
          fixtureName as keyof typeof workbenchContractFixtures.runs
        ];
      const contract = adaptRun(fixture);
      expect(contract.value?.status).toBe(expectedState);
    }
  });

  test('does not promote unavailable or untrusted metrics to measured values', () => {
    const unavailable = adaptRun(workbenchContractFixtures.runs.pending);
    expect(unavailable.value?.metrics.cost).toEqual({
      value: null,
      origin: 'unavailable',
      unit: 'USD',
    });

    const partial = adaptRun(partialRunFixture);
    expect(partial.presentation.state).toBe('partial');
    expect(partial.value?.status).toBe('unknown');
    expect(partial.value?.metrics.cost).toEqual({
      value: null,
      origin: 'unavailable',
      unit: 'USD',
    });
  });

  test('surfaces malformed required fields without inventing a run', () => {
    const contract = adaptRun(malformedRunFixture);
    expect(contract.value).toBeNull();
    expect(contract.presentation.state).toBe('malformed');
  });

  test('keeps source availability separate from mixed claim support', () => {
    const available = adaptEvidence(availableEvidenceFixture);
    const unavailable = adaptEvidence(unavailableEvidenceFixture);
    const artifact = adaptArtifact(mixedSupportArtifactFixture);

    expect(available.value?.availability).toBe('available');
    expect(unavailable.value?.availability).toBe('unavailable');
    expect(artifact.value?.claims.map((claim) => claim.status)).toEqual([
      'supported',
      'partially-supported',
      'disputed',
      'unsupported',
    ]);
  });

  test('does not accept positive claim support without evidence references', () => {
    const contract = adaptClaimSupport({
      claim_id: 'claim-invalid-positive-fixture',
      claim_text: 'An invented token has an assignment.',
      artifact_id: 'artifact-mixed-support-fixture',
      evidence_ids: [''],
      support_status: 'supported',
      explanation: 'This intentionally inconsistent fixture has no evidence.',
    });

    expect(contract.presentation.state).toBe('partial');
    expect(contract.value?.status).toBe('unknown');
    expect(contract.value?.rawStatus).toBe('supported');
  });

  test('marks malformed and unknown nested task data as partial', () => {
    const malformedInvocations = adaptTask({
      task_id: 'task-malformed-invocations-fixture',
      run_id: 'run-running-fixture',
      phase: 'fixture-phase',
      status: 'running',
      tool_invocations: { unexpected: true },
    });
    const unknownInvocationStatus = adaptTask({
      task_id: 'task-unknown-invocation-status-fixture',
      run_id: 'run-running-fixture',
      phase: 'fixture-phase',
      status: 'running',
      tool_invocations: [
        {
          invocation_id: 'invocation-unknown-status-fixture',
          tool: 'fixture-tool',
          status: 'future_state_not_known_to_client',
        },
      ],
    });

    expect(malformedInvocations.presentation.state).toBe('partial');
    expect(unknownInvocationStatus.presentation.state).toBe('partial');
    expect(unknownInvocationStatus.value?.toolInvocations[0]?.status).toBe('unknown');
  });

  test('marks a present non-array claims field as partial', () => {
    const contract = adaptArtifact({
      ...mixedSupportArtifactFixture,
      claims: { unexpected: true },
    });

    expect(contract.presentation.state).toBe('partial');
    expect(contract.value?.claims).toEqual([]);
  });

  test('polls only active, valid run contracts and stops after bounded failures', () => {
    const running = adaptRun(workbenchContractFixtures.runs.running);
    const cancelling = adaptRun({
      ...workbenchContractFixtures.runs.running,
      status: 'cancelling',
    });
    const succeeded = adaptRun({
      ...workbenchContractFixtures.runs.completed,
      status: 'succeeded',
    });
    const completed = adaptRun(workbenchContractFixtures.runs.completed);

    expect(cancelling.value?.status).toBe('cancelling');
    expect(cancelling.presentation.state).toBe('ready');
    expect(succeeded.value?.status).toBe('completed');
    expect(succeeded.presentation.state).toBe('ready');

    expect(runRefetchInterval(running, 0)).toBe(2_000);
    expect(runRefetchInterval(cancelling, 0)).toBe(2_000);
    expect(runRefetchInterval(running, 3)).toBe(false);
    expect(runRefetchInterval(completed, 0)).toBe(false);
    expect(runRefetchInterval(succeeded, 0)).toBe(false);
    expect(runRefetchInterval(adaptRun(partialRunFixture), 0)).toBe(false);
    expect(subresourceRefetchInterval('running', 0)).toBe(2_000);
    expect(subresourceRefetchInterval('cancelling', 0)).toBe(2_000);
    expect(subresourceRefetchInterval('running', 3)).toBe(false);
    expect(subresourceRefetchInterval('completed', 0)).toBe(false);
    expect(
      runsRefetchInterval(
        adaptRunCollection({
          items: [
            { ...workbenchContractFixtures.runs.running, status: 'cancelling' },
            { ...workbenchContractFixtures.runs.completed, status: 'succeeded' },
          ],
        }),
        0,
      ),
    ).toBe(2_000);
    expect(
      runsRefetchInterval(
        adaptRunCollection({
          items: [{ ...workbenchContractFixtures.runs.completed, status: 'succeeded' }],
        }),
        0,
      ),
    ).toBe(false);

    const liveUploadEvidence = adaptEvidenceCollection({
      items: [
        {
          ...availableEvidenceFixture,
          source_type: 'uploaded_document',
          excerpt: 'Live upload excerpt',
        },
      ],
    });
    const purgedUploadEvidence = adaptEvidenceCollection({
      items: [
        {
          ...unavailableEvidenceFixture,
          source_type: 'uploaded_document',
          source_status: 'source_purged',
          excerpt: null,
        },
      ],
    });
    const webEvidence = adaptEvidenceCollection({
      items: [availableEvidenceFixture],
    });

    expect(evidenceRefetchInterval('running', liveUploadEvidence, 0)).toBe(2_000);
    expect(evidenceRefetchInterval('completed', liveUploadEvidence, 0)).toBe(
      UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS,
    );
    expect(evidenceRefetchInterval('completed', purgedUploadEvidence, 0)).toBe(false);
    expect(
      evidenceRefetchInterval(
        'completed',
        { ...purgedUploadEvidence, hasRetryableExcerptErrors: true },
        0,
      ),
    ).toBe(UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS);
    expect(evidenceRefetchInterval('completed', webEvidence, 0)).toBe(false);
    expect(evidenceRefetchInterval('completed', liveUploadEvidence, 3)).toBe(false);

    expect(UPLOAD_EVIDENCE_FRESHNESS_TTL_MS).toBeGreaterThan(
      UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS,
    );
    const mixedEvidence = adaptEvidenceCollection({
      items: [
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-stale',
          source_type: 'uploaded_document',
          excerpt: 'Stale upload text',
        },
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-web-keep',
          source_type: 'search_result',
          excerpt: 'Persistent web excerpt',
        },
      ],
    });
    const expiredLocally = expireStaleUploadEvidence(mixedEvidence);
    expect(expiredLocally.hasRetryableExcerptErrors).toBe(true);
    expect(expiredLocally.items[0]?.availability).toBe('unavailable');
    expect(expiredLocally.items[0]?.excerpt).toBeNull();
    expect(expiredLocally.items[1]?.availability).toBe('available');
    expect(expiredLocally.items[1]?.excerpt).toBe('Persistent web excerpt');
    expect(evidenceRefetchInterval('completed', expiredLocally, 0)).toBe(
      UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS,
    );
  });

  test('tracks per-upload arrival deadlines independently so a slow sibling cannot extend expiry', () => {
    const base = adaptEvidenceCollection({
      items: [
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-early',
          source_type: 'uploaded_document',
          excerpt: 'Early upload excerpt',
        },
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-late',
          source_type: 'uploaded_document',
          excerpt: 'Late upload excerpt',
        },
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-web-keep',
          source_type: 'search_result',
          excerpt: 'Persistent web excerpt',
        },
      ],
    });
    const batch = {
      ...base,
      uploadExcerptReceivedAt: {
        'ev-upload-early': 1_000,
        'ev-upload-late': 41_000,
      },
    };

    expect(nextUploadEvidenceDeadline(batch, 41_000)).toBe(
      1_000 + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
    );
    expect(
      expireStaleUploadEvidence(batch, 1_000 + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS - 1, 41_000),
    ).toBe(batch);

    const afterEarlyDeadline = expireStaleUploadEvidence(
      batch,
      1_000 + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
      41_000,
    );
    expect(afterEarlyDeadline.hasRetryableExcerptErrors).toBe(true);
    expect(afterEarlyDeadline.items[0]).toMatchObject({
      id: 'ev-upload-early',
      availability: 'unavailable',
      excerpt: null,
    });
    expect(afterEarlyDeadline.items[1]).toMatchObject({
      id: 'ev-upload-late',
      availability: 'available',
      excerpt: 'Late upload excerpt',
    });
    expect(afterEarlyDeadline.items[2]).toMatchObject({
      id: 'ev-web-keep',
      availability: 'available',
      excerpt: 'Persistent web excerpt',
    });
    expect(afterEarlyDeadline.uploadExcerptReceivedAt).toEqual({
      'ev-upload-late': 41_000,
    });
    expect(
      nextUploadEvidenceDeadline(
        afterEarlyDeadline,
        1_000 + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
      ),
    ).toBe(41_000 + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS);

    const afterLateDeadline = expireStaleUploadEvidence(
      afterEarlyDeadline,
      41_000 + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
      1_000 + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
    );
    expect(afterLateDeadline.items[1]).toMatchObject({
      id: 'ev-upload-late',
      availability: 'unavailable',
      excerpt: null,
    });
    expect(afterLateDeadline.uploadExcerptReceivedAt).toBeUndefined();
    expect(
      nextUploadEvidenceDeadline(afterLateDeadline, 41_000 + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS),
    ).toBeNull();

    const epochZeroBatch = {
      ...base,
      uploadExcerptReceivedAt: { 'ev-upload-early': 0, 'ev-upload-late': 0 },
    };
    expect(nextUploadEvidenceDeadline(epochZeroBatch, 0)).toBe(
      UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
    );
    expect(nextUploadEvidenceDeadline(epochZeroBatch)).toBe(
      UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
    );
  });

  test('applies independent per-upload renewals and confirmed purges without altering pending siblings', () => {
    const base = adaptEvidenceCollection({
      items: [
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-a',
          source_type: 'uploaded_document',
          excerpt: 'Initial A excerpt',
        },
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-b',
          source_type: 'uploaded_document',
          excerpt: 'Initial B excerpt',
        },
      ],
    });
    const initial = {
      ...base,
      uploadExcerptReceivedAt: {
        'ev-upload-a': 1_000,
        'ev-upload-b': 1_000,
      },
    };

    const renewedEvidence = adaptEvidence({
      ...availableEvidenceFixture,
      evidence_id: 'ev-upload-a',
      source_type: 'uploaded_document',
      excerpt: 'Renewed A excerpt',
    }).value;
    if (renewedEvidence === null) throw new Error('Expected valid renewed upload evidence');
    const afterRenew = applyUploadEvidenceUpdate(
      initial,
      { evidence: renewedEvidence, receivedAt: 31_000, retryable: false },
      31_000,
    );
    expect(afterRenew.items[0]?.excerpt).toBe('Renewed A excerpt');
    expect(afterRenew.items[1]?.excerpt).toBe('Initial B excerpt');
    expect(afterRenew.uploadExcerptReceivedAt).toEqual({
      'ev-upload-a': 31_000,
      'ev-upload-b': 1_000,
    });
    expect(nextUploadEvidenceDeadline(afterRenew)).toBe(
      1_000 + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
    );

    const staleOutOfOrder = applyUploadEvidenceUpdate(
      afterRenew,
      {
        evidence: { ...renewedEvidence, excerpt: 'Older A excerpt' },
        receivedAt: 15_000,
        retryable: false,
      },
      32_000,
    );
    expect(staleOutOfOrder).toBe(afterRenew);

    const afterSiblingExpires = expireStaleUploadEvidence(
      afterRenew,
      1_000 + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
    );
    expect(afterSiblingExpires.items[0]).toMatchObject({
      id: 'ev-upload-a',
      availability: 'available',
      excerpt: 'Renewed A excerpt',
    });
    expect(afterSiblingExpires.items[1]).toMatchObject({
      id: 'ev-upload-b',
      availability: 'unavailable',
      excerpt: null,
    });
    expect(nextUploadEvidenceDeadline(afterSiblingExpires)).toBe(
      31_000 + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
    );

    const purgedEvidence = adaptEvidence({
      ...unavailableEvidenceFixture,
      evidence_id: 'ev-upload-a',
      source_type: 'uploaded_document',
      source_status: 'source_purged',
      excerpt: null,
    }).value;
    if (purgedEvidence === null) throw new Error('Expected valid purged upload evidence');
    const afterConfirmedPurge = applyUploadEvidenceUpdate(
      initial,
      { evidence: purgedEvidence, receivedAt: null, retryable: false },
      31_000,
    );
    expect(afterConfirmedPurge.hasRetryableExcerptErrors).toBeUndefined();
    expect(afterConfirmedPurge.items[0]).toMatchObject({
      id: 'ev-upload-a',
      availability: 'unavailable',
      excerpt: null,
    });
    expect(afterConfirmedPurge.items[1]).toMatchObject({
      id: 'ev-upload-b',
      availability: 'available',
      excerpt: 'Initial B excerpt',
    });
    expect(afterConfirmedPurge.uploadExcerptReceivedAt).toEqual({
      'ev-upload-b': 1_000,
    });

    const afterTransientFailure = applyUploadEvidenceUpdate(
      initial,
      { evidence: purgedEvidence, receivedAt: null, retryable: true },
      31_000,
    );
    expect(afterTransientFailure.hasRetryableExcerptErrors).toBe(true);
    expect(afterTransientFailure.uploadExcerptReceivedAt).toEqual({
      'ev-upload-b': 1_000,
    });

    const alreadyExpiredUpdate = applyUploadEvidenceUpdate(
      initial,
      { evidence: renewedEvidence, receivedAt: 1_000, retryable: false },
      1_000 + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
    );
    expect(alreadyExpiredUpdate.items[0]).toMatchObject({
      id: 'ev-upload-a',
      availability: 'unavailable',
      excerpt: null,
    });
    expect(alreadyExpiredUpdate.hasRetryableExcerptErrors).toBe(true);
  });

  test('adapts evaluation explanation from explanation, rationale, or default text', () => {
    const base = {
      evaluation_id: 'eval-1',
      run_id: 'run-1',
      evaluator_id: 'claims.coverage',
      evaluator_version: '1.0.0',
      method: 'deterministic',
      status: 'passed',
      severity: 'info',
    };

    const withExplanation = adaptEvaluation({
      ...base,
      explanation: 'All claims are backed by evidence.',
      rationale: 'Ignored because explanation is present.',
    });
    expect(withExplanation.value?.explanation).toBe('All claims are backed by evidence.');

    const withRationale = adaptEvaluation({
      ...base,
      rationale: 'Coverage met threshold.',
    });
    expect(withRationale.value?.explanation).toBe('Coverage met threshold.');

    const withNeither = adaptEvaluation({
      ...base,
      rationale: null,
    });
    expect(withNeither.value?.explanation).toBe('No evaluation explanation provided.');
  });

  test('keeps evaluation error, failed, abstained, and not_attempted states distinct', () => {
    const base = {
      evaluation_id: 'eval-state',
      run_id: 'run-1',
      evaluator_id: 'fixture.claim_support',
      evaluator_version: '1',
      method: 'deterministic',
    };

    expect(adaptEvaluation({ ...base, status: 'passed' }).value).toMatchObject({
      status: 'passed',
      rawStatus: null,
    });
    expect(adaptEvaluation({ ...base, status: 'failed' }).value).toMatchObject({
      status: 'failed',
      rawStatus: null,
      severity: 'error',
    });
    expect(adaptEvaluation({ ...base, status: 'error' }).value).toMatchObject({
      status: 'error',
      rawStatus: null,
      severity: 'error',
    });
    expect(adaptEvaluation({ ...base, status: 'abstained' }).value).toMatchObject({
      status: 'abstained',
      rawStatus: null,
    });
    expect(adaptEvaluation({ ...base, status: 'not_attempted' }).value).toMatchObject({
      status: 'not-attempted',
      rawStatus: null,
    });
    expect(adaptEvaluation({ ...base, status: 'skipped' }).value).toMatchObject({
      status: 'not-run',
      rawStatus: 'skipped',
    });

    const collection = adaptEvaluationCollection({
      items: [],
      evaluator_states: [
        {
          evaluator_id: 'fixture.claim_support',
          evaluator_version: '1',
          dimension: 'claim_support',
          status: 'not_attempted',
        },
      ],
    });
    expect(collection.hasPendingEvaluations).toBe(true);
    expect(collection.evaluatorStates).toEqual([
      {
        evaluatorId: 'fixture.claim_support',
        evaluatorVersion: '1',
        dimension: 'claim_support',
        status: 'not-attempted',
        rawStatus: null,
      },
    ]);
  });

  test('propagates top-level run_id onto evidence items in adaptEvidenceCollection', () => {
    const collection = adaptEvidenceCollection({
      run_id: 'run-1',
      items: [
        {
          evidence_id: 'ev-1',
          source_type: 'web',
          locator: 'char:0-10',
          content_sha256: 'abc',
          acquired_at: '2026-11-01T00:00:00Z',
        },
      ],
    });
    expect(collection.items).toHaveLength(1);
    expect(collection.items[0]?.runId).toBe('run-1');
  });

  test('restricts completed-run retryable excerpt polling to uploaded_document evidence', () => {
    const searchOnlyEvidence = adaptEvidenceCollection({
      items: [
        {
          ...unavailableEvidenceFixture,
          evidence_id: 'ev-search-503',
          source_type: 'search_result',
          excerpt: null,
        },
      ],
    });
    const uploadEvidence = adaptEvidenceCollection({
      items: [
        {
          ...unavailableEvidenceFixture,
          evidence_id: 'ev-upload-503',
          source_type: 'uploaded_document',
          excerpt: null,
        },
      ],
    });

    expect(
      evidenceRefetchInterval(
        'completed',
        { ...searchOnlyEvidence, hasRetryableExcerptErrors: true },
        0,
      ),
    ).toBe(false);
    expect(
      evidenceRefetchInterval(
        'completed',
        { ...uploadEvidence, hasRetryableExcerptErrors: true },
        0,
      ),
    ).toBe(UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS);
  });

  test('preserves actual raw source_status for source_purged evidence without inventing raw unavailable', () => {
    const purgedWithoutAvailability = adaptEvidence({
      evidence_id: 'ev-purged-no-availability',
      run_id: 'run-1',
      source_type: 'uploaded_document',
      locator: 'char:0-10',
      source_status: 'source_purged',
    });
    expect(purgedWithoutAvailability.presentation.state).toBe('ready');
    expect(purgedWithoutAvailability.value).toMatchObject({
      availability: 'unavailable',
      rawAvailability: 'source_purged',
      excerpt: null,
    });

    const purgedWithStaleAvailable = adaptEvidence({
      evidence_id: 'ev-purged-stale-available',
      run_id: 'run-1',
      source_type: 'uploaded_document',
      locator: 'char:0-10',
      source_status: 'source_purged',
      availability: 'available',
      excerpt: 'Must never surface after purge',
    });
    expect(purgedWithStaleAvailable.presentation.state).toBe('ready');
    expect(purgedWithStaleAvailable.value).toMatchObject({
      availability: 'unavailable',
      rawAvailability: 'source_purged',
      excerpt: null,
    });

    const plainUnavailable = adaptEvidence({
      evidence_id: 'ev-plain-unavailable',
      run_id: 'run-1',
      source_type: 'uploaded_document',
      locator: 'char:0-10',
      availability: 'unavailable',
      excerpt: null,
    });
    expect(plainUnavailable.value).toMatchObject({
      availability: 'unavailable',
      rawAvailability: null,
      excerpt: null,
    });
  });

  test('checks wall elapsed time across sleep while preserving monotonic expiry and per-upload deadlines', () => {
    const base = adaptEvidenceCollection({
      items: [
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-early',
          source_type: 'uploaded_document',
          excerpt: 'Early upload excerpt',
        },
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-late',
          source_type: 'uploaded_document',
          excerpt: 'Late upload excerpt',
        },
      ],
    });
    const batch = {
      ...base,
      uploadExcerptReceivedAt: {
        'ev-upload-early': 1_000,
        'ev-upload-late': 41_000,
      },
      uploadExcerptWallReceivedAt: {
        'ev-upload-early': 1_000_000,
        'ev-upload-late': 1_040_000,
      },
    };

    // Wall clock jumps backward by 300s after 20s awake: remaining tracks monotonic clock.
    expect(nextUploadEvidenceRemainingMs(batch, { monotonicMs: 21_000, wallMs: 720_000 })).toBe(
      40_000,
    );
    expect(expireStaleUploadEvidence(batch, { monotonicMs: 60_999, wallMs: 759_999 })).toBe(batch);
    const expiredByMono = expireStaleUploadEvidence(batch, {
      monotonicMs: 61_000,
      wallMs: 760_000,
    });
    expect(expiredByMono.items[0]).toMatchObject({
      id: 'ev-upload-early',
      availability: 'unavailable',
      excerpt: null,
    });
    expect(expiredByMono.items[1]).toMatchObject({
      id: 'ev-upload-late',
      availability: 'available',
      excerpt: 'Late upload excerpt',
    });
    expect(expiredByMono.uploadExcerptReceivedAt).toEqual({ 'ev-upload-late': 41_000 });
    expect(expiredByMono.uploadExcerptWallReceivedAt).toEqual({ 'ev-upload-late': 1_040_000 });

    // Laptop sleeps 25s at t=41s (monotonic stays paused at 41_000 while wall reaches 1_065_000):
    // early upload wall-expires while late upload stays live with 35s wall remaining.
    expect(nextUploadEvidenceRemainingMs(batch, { monotonicMs: 41_000, wallMs: 1_065_000 })).toBe(
      -5_000,
    );
    const expiredAcrossSleep = expireStaleUploadEvidence(batch, {
      monotonicMs: 41_000,
      wallMs: 1_065_000,
    });
    expect(expiredAcrossSleep.hasRetryableExcerptErrors).toBe(true);
    expect(expiredAcrossSleep.items[0]).toMatchObject({
      id: 'ev-upload-early',
      availability: 'unavailable',
      excerpt: null,
    });
    expect(expiredAcrossSleep.items[1]).toMatchObject({
      id: 'ev-upload-late',
      availability: 'available',
      excerpt: 'Late upload excerpt',
    });
    expect(expiredAcrossSleep.uploadExcerptWallReceivedAt).toEqual({
      'ev-upload-late': 1_040_000,
    });
    expect(
      nextUploadEvidenceRemainingMs(expiredAcrossSleep, {
        monotonicMs: 41_000,
        wallMs: 1_065_000,
      }),
    ).toBe(35_000);

    // Renewal propagates wallReceivedAt and clears wall-stale updates immediately.
    const renewedLate = adaptEvidence({
      ...availableEvidenceFixture,
      evidence_id: 'ev-upload-late',
      source_type: 'uploaded_document',
      excerpt: 'Renewed late excerpt',
    }).value;
    if (renewedLate === null) throw new Error('Expected valid renewed upload evidence');
    const afterRenew = applyUploadEvidenceUpdate(
      expiredAcrossSleep,
      {
        evidence: renewedLate,
        receivedAt: 42_000,
        wallReceivedAt: 1_070_000,
        retryable: false,
      },
      { monotonicMs: 42_000, wallMs: 1_070_000 },
    );
    expect(afterRenew.uploadExcerptWallReceivedAt).toEqual({ 'ev-upload-late': 1_070_000 });
    const afterLateWallSleep = expireStaleUploadEvidence(afterRenew, {
      monotonicMs: 43_000,
      wallMs: 1_070_000 + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
    });
    expect(afterLateWallSleep.items[1]).toMatchObject({
      id: 'ev-upload-late',
      availability: 'unavailable',
      excerpt: null,
    });
    expect(afterLateWallSleep.uploadExcerptReceivedAt).toBeUndefined();
    expect(afterLateWallSleep.uploadExcerptWallReceivedAt).toBeUndefined();
  });

  test('expires pre-rollback receipts immediately on backward wall-clock jump and fails closed on paused-monotonic sleep while preserving post-rollback awake deadlines', () => {
    const base = adaptEvidenceCollection({
      items: [
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-early',
          source_type: 'uploaded_document',
          excerpt: 'Early upload excerpt',
        },
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-late',
          source_type: 'uploaded_document',
          excerpt: 'Late upload excerpt',
        },
      ],
    });

    // t=0: early upload arrives.
    const t0 = advanceUploadClock(null, { monotonicMs: 1_000, wallMs: 1_000_000 });
    expect(t0.elapsedMs).toBe(1_000);

    // t=40s awake: late upload arrives.
    const t40 = advanceUploadClock(t0, { monotonicMs: 41_000, wallMs: 1_040_000 });
    expect(t40.elapsedMs).toBe(41_000);

    const preRollbackBatch = {
      ...base,
      uploadExcerptReceivedAt: {
        'ev-upload-early': t0.elapsedMs,
        'ev-upload-late': t40.elapsedMs,
      },
      uploadExcerptWallReceivedAt: {
        'ev-upload-early': t0.lastWallMs,
        'ev-upload-late': t40.lastWallMs,
      },
    };

    // Unexplained 5-minute wall-clock rollback fails closed on every receipt predating it.
    const afterRollback = advanceUploadClock(t40, { monotonicMs: 42_000, wallMs: 741_000 });
    expect(afterRollback.elapsedMs).toBe(t40.elapsedMs + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS);
    const expiredPreRollback = expireStaleUploadEvidence(preRollbackBatch, {
      monotonicMs: afterRollback.elapsedMs,
      wallMs: afterRollback.lastWallMs,
    });
    expect(expiredPreRollback.items[0]).toMatchObject({
      id: 'ev-upload-early',
      availability: 'unavailable',
      excerpt: null,
    });
    expect(expiredPreRollback.items[1]).toMatchObject({
      id: 'ev-upload-late',
      availability: 'unavailable',
      excerpt: null,
    });

    // Fresh receipts recorded after the rollback preserve independent per-upload awake deadlines.
    const postLate = advanceUploadClock(afterRollback, { monotonicMs: 82_000, wallMs: 781_000 });
    const postBatch = {
      ...base,
      uploadExcerptReceivedAt: {
        'ev-upload-early': afterRollback.elapsedMs,
        'ev-upload-late': postLate.elapsedMs,
      },
      uploadExcerptWallReceivedAt: {
        'ev-upload-early': afterRollback.lastWallMs,
        'ev-upload-late': postLate.lastWallMs,
      },
    };

    // +20s awake (monotonic and wall advance together): early reaches 60s and expires;
    // late has 20s elapsed and stays live with 40s remaining.
    const afterTwentyAwake = advanceUploadClock(postLate, {
      monotonicMs: 102_000,
      wallMs: 801_000,
    });
    expect(afterTwentyAwake.elapsedMs).toBe(postLate.elapsedMs + 20_000);
    const expiredEarly = expireStaleUploadEvidence(postBatch, {
      monotonicMs: afterTwentyAwake.elapsedMs,
      wallMs: afterTwentyAwake.lastWallMs,
    });
    expect(expiredEarly.items[0]).toMatchObject({
      id: 'ev-upload-early',
      availability: 'unavailable',
      excerpt: null,
    });
    expect(expiredEarly.items[1]).toMatchObject({
      id: 'ev-upload-late',
      availability: 'available',
      excerpt: 'Late upload excerpt',
    });
    expect(
      nextUploadEvidenceRemainingMs(expiredEarly, {
        monotonicMs: afterTwentyAwake.elapsedMs,
        wallMs: afterTwentyAwake.lastWallMs,
      }),
    ).toBe(40_000);

    // Paused-monotonic sleep (+25s wall, 0ms mono) fails closed on remaining pre-suspend receipt
    // because a concurrent wall rollback could mask a >60s suspend.
    const afterSuspendWake = advanceUploadClock(afterTwentyAwake, {
      monotonicMs: 102_000,
      wallMs: 826_000,
    });
    expect(afterSuspendWake.elapsedMs).toBe(
      afterTwentyAwake.elapsedMs + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
    );
    const expiredLate = expireStaleUploadEvidence(expiredEarly, {
      monotonicMs: afterSuspendWake.elapsedMs,
      wallMs: afterSuspendWake.lastWallMs,
    });
    expect(expiredLate.items[1]).toMatchObject({
      id: 'ev-upload-late',
      availability: 'unavailable',
      excerpt: null,
    });

    // Normal monotonic expiry for a receipt captured after wake still fires at 60s.
    const monoPostT0 = advanceUploadClock(afterSuspendWake, {
      monotonicMs: 102_000,
      wallMs: 826_000,
    });
    const monoPostT60 = advanceUploadClock(monoPostT0, {
      monotonicMs: 162_000,
      wallMs: 886_000,
    });
    expect(monoPostT60.elapsedMs - monoPostT0.elapsedMs).toBe(60_000);
  });

  test('fails closed on unexplained backward wall-clock jump during sleep with no intervening sample', () => {
    const base = adaptEvidenceCollection({
      items: [
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-rollback-sleep',
          source_type: 'uploaded_document',
          excerpt: 'Upload excerpt predating backward clock jump during sleep',
        },
      ],
    });

    const t0 = advanceUploadClock(null, { monotonicMs: 1_000, wallMs: 1_000_000 });
    const t5 = advanceUploadClock(t0, { monotonicMs: 6_000, wallMs: 1_005_000 });
    const batch = {
      ...base,
      uploadExcerptReceivedAt: { 'ev-upload-rollback-sleep': t0.elapsedMs },
      uploadExcerptWallReceivedAt: { 'ev-upload-rollback-sleep': t0.lastWallMs },
    };

    // Same-millisecond sample must not spuriously expire.
    const sameTick = advanceUploadClock(t5, { monotonicMs: 6_000, wallMs: 1_005_000 });
    expect(sameTick.elapsedMs).toBe(t5.elapsedMs);
    expect(
      expireStaleUploadEvidence(batch, {
        monotonicMs: sameTick.elapsedMs,
        wallMs: sameTick.lastWallMs,
      }),
    ).toBe(batch);

    // 5m backward wall-clock jump + 65s sleep with no intervening tick (net -235s wall, 0ms mono).
    const afterWake = advanceUploadClock(t5, { monotonicMs: 6_000, wallMs: 770_000 });
    expect(afterWake.elapsedMs - t0.elapsedMs).toBeGreaterThanOrEqual(
      UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
    );
    expect(
      nextUploadEvidenceRemainingMs(batch, {
        monotonicMs: afterWake.elapsedMs,
        wallMs: afterWake.lastWallMs,
      }),
    ).toBeLessThanOrEqual(0);
    const expired = expireStaleUploadEvidence(batch, {
      monotonicMs: afterWake.elapsedMs,
      wallMs: afterWake.lastWallMs,
    });
    expect(expired.hasRetryableExcerptErrors).toBe(true);
    expect(expired.items[0]).toMatchObject({
      id: 'ev-upload-rollback-sleep',
      availability: 'unavailable',
      excerpt: null,
    });

    // Fresh receipt captured after the rollback retains a full TTL window.
    const renewedBatch = {
      ...base,
      uploadExcerptReceivedAt: { 'ev-upload-rollback-sleep': afterWake.elapsedMs },
      uploadExcerptWallReceivedAt: { 'ev-upload-rollback-sleep': afterWake.lastWallMs },
    };
    const tenSecondsLater = advanceUploadClock(afterWake, {
      monotonicMs: 16_000,
      wallMs: 780_000,
    });
    expect(
      expireStaleUploadEvidence(renewedBatch, {
        monotonicMs: tenSecondsLater.elapsedMs,
        wallMs: tenSecondsLater.lastWallMs,
      }),
    ).toBe(renewedBatch);
    expect(
      nextUploadEvidenceRemainingMs(renewedBatch, {
        monotonicMs: tenSecondsLater.elapsedMs,
        wallMs: tenSecondsLater.lastWallMs,
      }),
    ).toBe(50_000);
  });

  test('fails closed on wake when 65s sleep plus 30s rollback yields positive net wall delta and paused monotonic clock', () => {
    const base = adaptEvidenceCollection({
      items: [
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-positive-net-rollback-sleep',
          source_type: 'uploaded_document',
          excerpt: 'Upload excerpt predating sleep with concurrent 30s rollback',
        },
      ],
    });

    const t0 = advanceUploadClock(null, { monotonicMs: 1_000, wallMs: 1_000_000 });
    const t5 = advanceUploadClock(t0, { monotonicMs: 6_000, wallMs: 1_005_000 });
    const batch = {
      ...base,
      uploadExcerptReceivedAt: { 'ev-upload-positive-net-rollback-sleep': t0.elapsedMs },
      uploadExcerptWallReceivedAt: { 'ev-upload-positive-net-rollback-sleep': t0.lastWallMs },
    };

    // Small awake jitter within tolerance must not spuriously expire.
    const t6Jitter = advanceUploadClock(t5, { monotonicMs: 7_000, wallMs: 1_006_150 });
    expect(
      expireStaleUploadEvidence(batch, {
        monotonicMs: t6Jitter.elapsedMs,
        wallMs: t6Jitter.lastWallMs,
      }),
    ).toBe(batch);

    // 65s asleep + 30s rollback with no intermediate sample: +35s positive wall delta, 0ms mono.
    const afterWake = advanceUploadClock(t6Jitter, { monotonicMs: 7_000, wallMs: 1_041_150 });
    expect(afterWake.elapsedMs - t0.elapsedMs).toBeGreaterThanOrEqual(
      UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
    );
    expect(
      nextUploadEvidenceRemainingMs(batch, {
        monotonicMs: afterWake.elapsedMs,
        wallMs: afterWake.lastWallMs,
      }),
    ).toBeLessThanOrEqual(0);
    const expired = expireStaleUploadEvidence(batch, {
      monotonicMs: afterWake.elapsedMs,
      wallMs: afterWake.lastWallMs,
    });
    expect(expired.hasRetryableExcerptErrors).toBe(true);
    expect(expired.items[0]).toMatchObject({
      id: 'ev-upload-positive-net-rollback-sleep',
      availability: 'unavailable',
      excerpt: null,
    });

    // Fresh receipt after wake retains a full TTL while awake, and fails closed if monotonic
    // advances far ahead of wall clock (e.g. 40s awake + 30s rollback = +10s positive wall delta).
    const postWakeBatch = {
      ...base,
      uploadExcerptReceivedAt: { 'ev-upload-positive-net-rollback-sleep': afterWake.elapsedMs },
      uploadExcerptWallReceivedAt: { 'ev-upload-positive-net-rollback-sleep': afterWake.lastWallMs },
    };
    const tenSecondsAwake = advanceUploadClock(afterWake, {
      monotonicMs: 17_000,
      wallMs: 1_051_150,
    });
    expect(
      expireStaleUploadEvidence(postWakeBatch, {
        monotonicMs: tenSecondsAwake.elapsedMs,
        wallMs: tenSecondsAwake.lastWallMs,
      }),
    ).toBe(postWakeBatch);
    expect(
      nextUploadEvidenceRemainingMs(postWakeBatch, {
        monotonicMs: tenSecondsAwake.elapsedMs,
        wallMs: tenSecondsAwake.lastWallMs,
      }),
    ).toBe(50_000);

    const positiveDivergentRollback = advanceUploadClock(tenSecondsAwake, {
      monotonicMs: 57_000,
      wallMs: 1_061_150,
    });
    const expiredOnDivergence = expireStaleUploadEvidence(postWakeBatch, {
      monotonicMs: positiveDivergentRollback.elapsedMs,
      wallMs: positiveDivergentRollback.lastWallMs,
    });
    expect(expiredOnDivergence.items[0]).toMatchObject({
      id: 'ev-upload-positive-net-rollback-sleep',
      availability: 'unavailable',
      excerpt: null,
    });
  });

  test('bounds shared initial and retry tasks to concurrency cap and drops aborted queued tasks', async () => {
    const scheduler = createBoundedScheduler(4);
    let active = 0;
    let peak = 0;
    let startedAborted = false;
    const gates: (() => void)[] = [];
    const releaseAll = () => {
      while (gates.length > 0) {
        const next = gates.shift();
        if (next !== undefined) next();
      }
    };

    const runGated = (label: string, signal?: AbortSignal) =>
      scheduler.run(
        () =>
          new Promise<string>((resolve) => {
            active += 1;
            peak = Math.max(peak, active);
            gates.push(() => {
              active -= 1;
              resolve(label);
            });
          }),
        signal,
      );

    // 1 slow sibling + 12 queued tasks share the 4-request cap.
    const slowTask = runGated('slow');
    const retryTasks = Array.from({ length: 12 }, (_, idx) => runGated(`retry-${idx + 1}`));
    const abortController = new AbortController();
    const abortedQueued = scheduler.run(async () => {
      startedAborted = true;
      return 'never';
    }, abortController.signal);
    abortController.abort();

    await expect(abortedQueued).rejects.toMatchObject({ name: 'AbortError' });
    expect(startedAborted).toBe(false);
    expect(active).toBe(4);
    expect(peak).toBe(4);

    // Hold slow sibling (gates[0]) while draining all 12 retry tasks in batches of 3.
    const slowResolve = gates.shift();
    if (slowResolve === undefined) throw new Error('Expected slow task gate');
    let completedRetries = 0;
    while (completedRetries < 12) {
      expect(active).toBeLessThanOrEqual(4);
      expect(peak).toBe(4);
      const count = gates.length;
      expect(count).toBeGreaterThan(0);
      expect(count).toBeLessThanOrEqual(3);
      releaseAll();
      completedRetries += count;
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }

    const retryResults = await Promise.all(retryTasks);
    expect(retryResults).toHaveLength(12);
    expect(active).toBe(1);
    expect(peak).toBe(4);

    slowResolve();
    expect(await slowTask).toBe('slow');
    expect(active).toBe(0);
    expect(peak).toBe(4);
  });

  test('ignores out-of-order older non-live upload updates while applying newer purges and rejecting stale live receipts', () => {
    const base = adaptEvidenceCollection({
      items: [
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-order',
          source_type: 'uploaded_document',
          excerpt: 'Fresh upload excerpt',
        },
      ],
    });
    const current = {
      ...base,
      uploadExcerptReceivedAt: { 'ev-upload-order': 30_000 },
      uploadExcerptWallReceivedAt: { 'ev-upload-order': 1_030_000 },
    };
    const unavailableEvidence = adaptEvidence({
      ...unavailableEvidenceFixture,
      evidence_id: 'ev-upload-order',
      source_type: 'uploaded_document',
      excerpt: null,
    }).value;
    if (unavailableEvidence === null) throw new Error('Expected valid unavailable upload evidence');

    // A delayed timeout/503 from an earlier dispatch (t=10s) must not clobber a newer receipt (t=30s).
    const olderFailure = applyUploadEvidenceUpdate(
      current,
      {
        evidence: unavailableEvidence,
        receivedAt: null,
        dispatchedAt: 10_000,
        retryable: true,
      },
      { monotonicMs: 35_000, wallMs: 1_035_000 },
    );
    expect(olderFailure).toBe(current);

    // A confirmed purge dispatched at or after the current receipt (t=30s) clears the live excerpt.
    const newerPurge = applyUploadEvidenceUpdate(
      current,
      {
        evidence: unavailableEvidence,
        receivedAt: null,
        dispatchedAt: 30_000,
        retryable: false,
      },
      { monotonicMs: 35_000, wallMs: 1_035_000 },
    );
    expect(newerPurge.items[0]).toMatchObject({
      id: 'ev-upload-order',
      availability: 'unavailable',
      excerpt: null,
    });
    expect(newerPurge.uploadExcerptReceivedAt).toBeUndefined();
    expect(newerPurge.hasRetryableExcerptErrors).toBeUndefined();
  });

  test('prioritizes high-priority upload refresh/retry tasks ahead of queued normal tasks without exceeding concurrency cap', async () => {
    expect(EXCERPT_REQUEST_TIMEOUT_MS).toBeGreaterThan(0);
    expect(EXCERPT_REQUEST_TIMEOUT_MS).toBeLessThan(UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS);
    expect(EVIDENCE_PAGE_REQUEST_TIMEOUT_MS).toBeGreaterThan(
      UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS,
    );
    expect(EVIDENCE_PAGE_REQUEST_TIMEOUT_MS).toBeLessThan(UPLOAD_EVIDENCE_FRESHNESS_TTL_MS);

    const scheduler = createBoundedScheduler(2);
    const started: string[] = [];
    const gates: (() => void)[] = [];
    const enqueue = (label: string, priority: 'high' | 'normal' = 'normal', signal?: AbortSignal) =>
      scheduler.run(
        () =>
          new Promise<string>((resolve) => {
            started.push(label);
            gates.push(() => resolve(label));
          }),
        signal,
        { priority },
      );

    const t1 = enqueue('normal-1');
    const t2 = enqueue('normal-2');
    const t3 = enqueue('normal-3');
    const abortedHighController = new AbortController();
    const abortedHigh = enqueue('high-aborted', 'high', abortedHighController.signal);
    const highRefresh = enqueue('high-refresh', 'high');
    abortedHighController.abort();

    await expect(abortedHigh).rejects.toMatchObject({ name: 'AbortError' });
    expect(started).toEqual(['normal-1', 'normal-2']);

    gates.shift()?.();
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
    expect(started).toEqual(['normal-1', 'normal-2', 'high-refresh']);

    gates.shift()?.();
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
    expect(started).toEqual(['normal-1', 'normal-2', 'high-refresh', 'normal-3']);

    while (gates.length > 0) {
      gates.shift()?.();
    }
    expect(await Promise.all([t1, t2, t3, highRefresh])).toEqual([
      'normal-1',
      'normal-2',
      'normal-3',
      'high-refresh',
    ]);
  });

  test('retains per-evidence watermark through confirmed purge so older or tied live updates cannot restore plaintext and clears stale retryable flag', () => {
    const base = adaptEvidenceCollection({
      items: [
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-wm',
          source_type: 'uploaded_document',
          excerpt: 'Initial live upload excerpt',
        },
        {
          ...unavailableEvidenceFixture,
          evidence_id: 'ev-upload-other',
          source_type: 'uploaded_document',
          excerpt: null,
        },
      ],
    });
    const current = {
      ...base,
      hasRetryableExcerptErrors: true,
      uploadExcerptReceivedAt: { 'ev-upload-wm': 30_000 },
      uploadExcerptWallReceivedAt: { 'ev-upload-wm': 1_030_000 },
    };
    const purgedEvidence = adaptEvidence({
      ...unavailableEvidenceFixture,
      evidence_id: 'ev-upload-wm',
      source_type: 'uploaded_document',
      source_status: 'source_purged',
      excerpt: null,
    }).value;
    const delayedLiveEvidence = adaptEvidence({
      ...availableEvidenceFixture,
      evidence_id: 'ev-upload-wm',
      source_type: 'uploaded_document',
      excerpt: 'Delayed pre-purge plaintext that must never be restored',
    }).value;
    const newerLiveEvidence = adaptEvidence({
      ...availableEvidenceFixture,
      evidence_id: 'ev-upload-wm',
      source_type: 'uploaded_document',
      excerpt: 'Genuinely newer live upload excerpt',
    }).value;
    if (!purgedEvidence || !delayedLiveEvidence || !newerLiveEvidence) {
      throw new Error('Expected valid upload evidence fixtures');
    }

    // Confirmed purge at t=30s clears plaintext receipt, retains watermark, and clears stale retryable flag
    // when no other upload is tracked as retryable.
    const singleUploadCurrent = {
      ...adaptEvidenceCollection({
        items: [
          {
            ...availableEvidenceFixture,
            evidence_id: 'ev-upload-wm',
            source_type: 'uploaded_document',
            excerpt: 'Initial live upload excerpt',
          },
        ],
      }),
      hasRetryableExcerptErrors: true,
      uploadExcerptReceivedAt: { 'ev-upload-wm': 30_000 },
      uploadExcerptWallReceivedAt: { 'ev-upload-wm': 1_030_000 },
    };
    const afterPurge = applyUploadEvidenceUpdate(
      singleUploadCurrent,
      {
        evidence: purgedEvidence,
        receivedAt: null,
        dispatchedAt: 30_000,
        retryable: false,
      },
      { monotonicMs: 35_000, wallMs: 1_035_000 },
    );
    expect(afterPurge.items[0]).toMatchObject({
      id: 'ev-upload-wm',
      availability: 'unavailable',
      excerpt: null,
    });
    expect(afterPurge.uploadExcerptReceivedAt).toBeUndefined();
    expect(afterPurge.hasRetryableExcerptErrors).toBeUndefined();

    // Delayed earlier live response (dispatchedAt=10s < 30s) MUST NOT restore plaintext after purge.
    const afterOlderLive = applyUploadEvidenceUpdate(
      afterPurge,
      {
        evidence: delayedLiveEvidence,
        receivedAt: 10_000,
        wallReceivedAt: 1_010_000,
        dispatchedAt: 10_000,
        retryable: false,
      },
      { monotonicMs: 36_000, wallMs: 1_036_000 },
    );
    expect(afterOlderLive).toBe(afterPurge);
    expect(afterOlderLive.items[0]?.excerpt).toBeNull();

    // Same-timestamp tie live response (dispatchedAt=30s === 30s) MUST NOT restore plaintext after purge.
    const afterTieLive = applyUploadEvidenceUpdate(
      afterPurge,
      {
        evidence: delayedLiveEvidence,
        receivedAt: 30_000,
        wallReceivedAt: 1_030_000,
        dispatchedAt: 30_000,
        retryable: false,
      },
      { monotonicMs: 36_000, wallMs: 1_036_000 },
    );
    expect(afterTieLive).toBe(afterPurge);
    expect(afterTieLive.items[0]?.excerpt).toBeNull();

    // Explicit source_purged is terminal: even a newer live response cannot restore plaintext.
    const afterNewerLiveOnPurged = applyUploadEvidenceUpdate(
      afterPurge,
      {
        evidence: newerLiveEvidence,
        receivedAt: 60_000,
        wallReceivedAt: 1_060_000,
        dispatchedAt: 60_000,
        retryable: false,
      },
      { monotonicMs: 61_000, wallMs: 1_061_000 },
    );
    expect(afterNewerLiveOnPurged).toBe(afterPurge);
    expect(afterNewerLiveOnPurged.items[0]?.excerpt).toBeNull();

    // Non-source_purged unavailable retains dispatch-order rules: genuinely newer live (60s > 30s) IS accepted.
    const genericUnavailable = adaptEvidence({
      ...unavailableEvidenceFixture,
      evidence_id: 'ev-upload-wm',
      source_type: 'uploaded_document',
      excerpt: null,
    }).value;
    if (!genericUnavailable) throw new Error('Expected generic unavailable fixture');
    const afterGenericUnavailable = applyUploadEvidenceUpdate(
      singleUploadCurrent,
      {
        evidence: genericUnavailable,
        receivedAt: null,
        dispatchedAt: 30_000,
        retryable: true,
      },
      { monotonicMs: 35_000, wallMs: 1_035_000 },
    );
    const afterNewerLive = applyUploadEvidenceUpdate(
      afterGenericUnavailable,
      {
        evidence: newerLiveEvidence,
        receivedAt: 60_000,
        wallReceivedAt: 1_060_000,
        dispatchedAt: 60_000,
        retryable: false,
      },
      { monotonicMs: 61_000, wallMs: 1_061_000 },
    );
    expect(afterNewerLive.items[0]).toMatchObject({
      id: 'ev-upload-wm',
      availability: 'available',
      excerpt: 'Genuinely newer live upload excerpt',
    });

    // When a second upload is still retryable, confirming purge on the first preserves hasRetryableExcerptErrors.
    const afterPartialPurge = applyUploadEvidenceUpdate(
      current,
      {
        evidence: purgedEvidence,
        receivedAt: null,
        dispatchedAt: 30_000,
        retryable: false,
      },
      { monotonicMs: 35_000, wallMs: 1_035_000 },
    );
    expect(afterPartialPurge.hasRetryableExcerptErrors).toBe(true);
  });

  test('computes evidenceRefetchInterval from remaining time on each upload receipt instead of resetting a flat 30s interval', () => {
    const base = adaptEvidenceCollection({
      items: [
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-early-poll',
          source_type: 'uploaded_document',
          excerpt: 'Early upload excerpt',
        },
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-late-poll',
          source_type: 'uploaded_document',
          excerpt: 'Late upload excerpt',
        },
      ],
    });
    const batch = {
      ...base,
      uploadExcerptReceivedAt: {
        'ev-upload-early-poll': 1_000,
        'ev-upload-late-poll': 20_000,
      },
      uploadExcerptWallReceivedAt: {
        'ev-upload-early-poll': 1_000_000,
        'ev-upload-late-poll': 1_019_000,
      },
    };
    // Collection finishes 28.1s after early receipt: next poll must fire in 1.9s, not flat 30s.
    expect(
      evidenceRefetchInterval('completed', batch, {
        failureCount: 0,
        now: { monotonicMs: 29_100, wallMs: 1_028_100 },
      }),
    ).toBe(1_900);

    // At or past 30s elapsed, clamp to 1ms (never 0, which disables TanStack Query refetchInterval).
    expect(
      evidenceRefetchInterval('completed', batch, {
        failureCount: 0,
        now: { monotonicMs: 31_000, wallMs: 1_030_000 },
      }),
    ).toBe(1);

    // After early upload is renewed at 31_000, late upload (receipt 20_000) governs: 19s remaining.
    const renewedEarly = {
      ...batch,
      uploadExcerptReceivedAt: {
        'ev-upload-early-poll': 31_000,
        'ev-upload-late-poll': 20_000,
      },
      uploadExcerptWallReceivedAt: {
        'ev-upload-early-poll': 1_030_000,
        'ev-upload-late-poll': 1_019_000,
      },
    };
    expect(
      evidenceRefetchInterval('completed', renewedEarly, {
        failureCount: 0,
        now: { monotonicMs: 31_000, wallMs: 1_030_000 },
      }),
    ).toBe(19_000);
  });

  test('reconciles final collection publication against per-evidence watermarks so older or tied live payloads cannot restore purged plaintext', () => {
    const liveInitial = adaptEvidenceCollection({
      items: [
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-reconcile',
          run_id: 'run-reconcile',
          source_type: 'uploaded_document',
          excerpt: 'Older live plaintext from initial fetch',
        },
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-search-keep',
          run_id: 'run-reconcile',
          source_type: 'search_result',
          excerpt: 'Search result excerpt',
        },
      ],
    });
    const purgedEvidence = adaptEvidence({
      ...unavailableEvidenceFixture,
      evidence_id: 'ev-upload-reconcile',
      run_id: 'run-reconcile',
      source_type: 'uploaded_document',
      source_status: 'source_purged',
      excerpt: null,
    }).value;
    if (!purgedEvidence) throw new Error('Expected purged evidence fixture');

    const cachedPurged = applyUploadEvidenceUpdate(
      {
        ...liveInitial,
        hasRetryableExcerptErrors: true,
        retryableUploadEvidenceIds: ['ev-upload-reconcile'],
        uploadExcerptReceivedAt: { 'ev-upload-reconcile': 30_000 },
        uploadExcerptWallReceivedAt: { 'ev-upload-reconcile': 1_030_000 },
        uploadExcerptWatermarks: { 'ev-upload-reconcile': { dispatchedAt: 30_000, sequence: 2 } },
      },
      {
        evidence: purgedEvidence,
        receivedAt: null,
        dispatchedAt: 30_000,
        dispatchSequence: 5,
        retryable: false,
      },
      { monotonicMs: 31_000, wallMs: 1_031_000 },
    );
    expect(cachedPurged.hasRetryableExcerptErrors).toBeUndefined();
    expect(cachedPurged.uploadExcerptWatermarks).toEqual({
      'ev-upload-reconcile': { dispatchedAt: 30_000, sequence: 5 },
    });

    // Older live collection publication (seq 2 < seq 5, same timestamp) must not restore plaintext.
    const olderCollection = {
      ...liveInitial,
      hasRetryableExcerptErrors: true,
      retryableUploadEvidenceIds: ['ev-upload-reconcile'],
      uploadExcerptReceivedAt: { 'ev-upload-reconcile': 30_000 },
      uploadExcerptWallReceivedAt: { 'ev-upload-reconcile': 1_030_000 },
      uploadExcerptWatermarks: { 'ev-upload-reconcile': { dispatchedAt: 30_000, sequence: 2 } },
    };
    const reconciledOlder = reconcileEvidenceCollection(cachedPurged, olderCollection);
    expect(reconciledOlder.items[0]).toMatchObject({
      id: 'ev-upload-reconcile',
      availability: 'unavailable',
      rawAvailability: 'source_purged',
      excerpt: null,
    });
    expect(reconciledOlder.uploadExcerptReceivedAt).toBeUndefined();
    expect(reconciledOlder.uploadExcerptWallReceivedAt).toBeUndefined();
    expect(reconciledOlder.uploadExcerptWatermarks).toEqual({
      'ev-upload-reconcile': { dispatchedAt: 30_000, sequence: 5 },
    });
    expect(reconciledOlder.hasRetryableExcerptErrors).toBeUndefined();

    // Same-timestamp, same-sequence tie on final collection publication also fails closed.
    const tiedCollection = {
      ...liveInitial,
      uploadExcerptReceivedAt: { 'ev-upload-reconcile': 30_000 },
      uploadExcerptWallReceivedAt: { 'ev-upload-reconcile': 1_030_000 },
      uploadExcerptWatermarks: { 'ev-upload-reconcile': { dispatchedAt: 30_000, sequence: 5 } },
    };
    const reconciledTie = reconcileEvidenceCollection(cachedPurged, tiedCollection);
    expect(reconciledTie.items[0]?.excerpt).toBeNull();
    expect(reconciledTie.uploadExcerptReceivedAt).toBeUndefined();

    // Explicit source_purged is terminal: even a strictly newer live collection (seq 6 > seq 5) stays purged.
    const newerCollection = {
      ...liveInitial,
      uploadExcerptReceivedAt: { 'ev-upload-reconcile': 60_000 },
      uploadExcerptWallReceivedAt: { 'ev-upload-reconcile': 1_060_000 },
      uploadExcerptWatermarks: { 'ev-upload-reconcile': { dispatchedAt: 60_000, sequence: 6 } },
    };
    const reconciledNewerOnPurged = reconcileEvidenceCollection(cachedPurged, newerCollection);
    expect(reconciledNewerOnPurged.items[0]).toMatchObject({
      id: 'ev-upload-reconcile',
      availability: 'unavailable',
      rawAvailability: 'source_purged',
      excerpt: null,
    });
    expect(reconciledNewerOnPurged.uploadExcerptReceivedAt).toBeUndefined();

    // Non-source_purged unavailable retains watermark ordering: strictly newer live (seq 6 > seq 5) IS accepted.
    const genericUnavailableEvidence = adaptEvidence({
      ...unavailableEvidenceFixture,
      evidence_id: 'ev-upload-reconcile',
      run_id: 'run-reconcile',
      source_type: 'uploaded_document',
      excerpt: null,
    }).value;
    if (!genericUnavailableEvidence) throw new Error('Expected generic unavailable evidence');
    const cachedUnavailable = applyUploadEvidenceUpdate(
      {
        ...liveInitial,
        uploadExcerptReceivedAt: { 'ev-upload-reconcile': 30_000 },
        uploadExcerptWallReceivedAt: { 'ev-upload-reconcile': 1_030_000 },
        uploadExcerptWatermarks: { 'ev-upload-reconcile': { dispatchedAt: 30_000, sequence: 2 } },
      },
      {
        evidence: genericUnavailableEvidence,
        receivedAt: null,
        dispatchedAt: 30_000,
        dispatchSequence: 5,
        retryable: true,
      },
      { monotonicMs: 31_000, wallMs: 1_031_000 },
    );
    const reconciledNewer = reconcileEvidenceCollection(cachedUnavailable, newerCollection);
    expect(reconciledNewer.items[0]).toMatchObject({
      id: 'ev-upload-reconcile',
      availability: 'available',
      excerpt: 'Older live plaintext from initial fetch',
    });

    // Cross-run isolation: a watermark from another run never suppresses a different run's item.
    const differentRunCollection = adaptEvidenceCollection({
      items: [
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-reconcile',
          run_id: 'run-other-tenant',
          source_type: 'uploaded_document',
          excerpt: 'Other run live excerpt',
        },
      ],
    });
    const reconciledOtherRun = reconcileEvidenceCollection(cachedPurged, {
      ...differentRunCollection,
      uploadExcerptReceivedAt: { 'ev-upload-reconcile': 10_000 },
      uploadExcerptWatermarks: { 'ev-upload-reconcile': { dispatchedAt: 10_000, sequence: 1 } },
    });
    expect(reconciledOtherRun.items[0]?.excerpt).toBe('Other run live excerpt');
  });

  test('preserves remaining upload revalidation time across mid-interval setQueryData timer restarts', () => {
    const base = adaptEvidenceCollection({
      items: [
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-a',
          source_type: 'uploaded_document',
          excerpt: 'Upload A live excerpt',
        },
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-b',
          source_type: 'uploaded_document',
          excerpt: 'Upload B live excerpt',
        },
      ],
    });
    const initial = {
      ...base,
      uploadExcerptReceivedAt: { 'ev-upload-a': 1_000, 'ev-upload-b': 1_000 },
      uploadExcerptWallReceivedAt: { 'ev-upload-a': 1_000_000, 'ev-upload-b': 1_000_000 },
      uploadExcerptWatermarks: {
        'ev-upload-a': { dispatchedAt: 1_000, sequence: 1 },
        'ev-upload-b': { dispatchedAt: 1_000, sequence: 2 },
      },
    };
    // At t=20s, an unrelated setQueryData update touches Upload B (re-triggering refetchInterval).
    // Upload A's original receipt (t=1s) still has only 10s left until its 30s revalidation.
    const updatedB = adaptEvidence({
      ...availableEvidenceFixture,
      evidence_id: 'ev-upload-b',
      source_type: 'uploaded_document',
      excerpt: 'Upload B refreshed mid-interval',
    }).value;
    if (!updatedB) throw new Error('Expected upload B fixture');
    const afterSetQueryData = applyUploadEvidenceUpdate(
      initial,
      {
        evidence: updatedB,
        receivedAt: 21_000,
        wallReceivedAt: 1_020_000,
        dispatchedAt: 21_000,
        dispatchSequence: 3,
        retryable: false,
      },
      { monotonicMs: 21_000, wallMs: 1_020_000 },
    );
    expect(
      evidenceRefetchInterval('completed', afterSetQueryData, {
        failureCount: 0,
        now: { monotonicMs: 21_000, wallMs: 1_020_000 },
      }),
    ).toBe(10_000);

    // Verify with a real TanStack QueryClient + QueryObserver that setQueryData recomputes
    // remaining interval rather than resetting flat 30s, and structuralSharing keeps purged watermarks.
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const observedIntervals: (number | false)[] = [];
    let currentMono = 1_000;
    let currentWall = 1_000_000;
    const queryKey = ['runs', 'detail', 'run-sqd-observer', 'evidence'] as const;
    queryClient.setQueryData(queryKey, initial);
    const observer = new QueryObserver(queryClient, {
      queryKey,
      queryFn: async () => initial,
      enabled: true,
      staleTime: Infinity,
      refetchInterval: (query) => {
        const interval = evidenceRefetchInterval('completed', query.state.data, {
          failureCount: query.state.fetchFailureCount,
          now: { monotonicMs: currentMono, wallMs: currentWall },
        });
        observedIntervals.push(interval);
        return interval;
      },
      structuralSharing: (previous, next) =>
        reconcileEvidenceCollection(
          previous as typeof initial | undefined,
          next as typeof initial,
        ),
    });
    let observerNotifications = 0;
    const unsubscribe = observer.subscribe(() => {
      observerNotifications += 1;
    });
    try {
      expect(observedIntervals.at(-1)).toBe(UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS);

      // Mid-interval setQueryData at t=21s restarts the observer timer with 10s remaining (NOT 30s).
      currentMono = 21_000;
      currentWall = 1_020_000;
      queryClient.setQueryData(queryKey, afterSetQueryData);
      expect(observedIntervals.at(-1)).toBe(10_000);
      expect(observerNotifications).toBeGreaterThanOrEqual(1);

      // Confirmed purge followed by older final collection publication via setQueryData keeps purge.
      const purgedA = adaptEvidence({
        ...unavailableEvidenceFixture,
        evidence_id: 'ev-upload-a',
        run_id: availableEvidenceFixture.run_id,
        source_type: 'uploaded_document',
        source_status: 'source_purged',
        excerpt: null,
      }).value;
      if (!purgedA) throw new Error('Expected purged A fixture');
      const withPurgedA = applyUploadEvidenceUpdate(
        afterSetQueryData,
        {
          evidence: purgedA,
          receivedAt: null,
          dispatchedAt: 22_000,
          dispatchSequence: 4,
          retryable: false,
        },
        { monotonicMs: 22_000, wallMs: 1_021_000 },
      );
      queryClient.setQueryData(queryKey, withPurgedA);
      queryClient.setQueryData(queryKey, initial);
      const finalData = queryClient.getQueryData<typeof initial>(queryKey);
      expect(finalData?.items[0]).toMatchObject({
        id: 'ev-upload-a',
        availability: 'unavailable',
        excerpt: null,
      });
      expect(finalData?.uploadExcerptReceivedAt?.['ev-upload-a']).toBeUndefined();
    } finally {
      unsubscribe();
      queryClient.clear();
    }
  });

  test('prevents repeated high-priority refreshes from starving queued normal tasks across 24 and 200 uploads', async () => {
    const small = await runAntiStarvationTrial(24);
    expect(small.normalCompleted).toBe(24);
    expect(small.highCompleted).toBeGreaterThan(0);
    expect(small.peak).toBe(4);

    const large = await runAntiStarvationTrial(200);
    expect(large.normalCompleted).toBe(200);
    expect(large.highCompleted).toBeGreaterThan(0);
    expect(large.peak).toBe(4);
  });

  test('retains per-upload retryable 503 deadline across completion, setQueryData restarts, and mixed 503/live siblings', () => {
    const base = adaptEvidenceCollection({
      items: [
        {
          ...unavailableEvidenceFixture,
          evidence_id: 'ev-upload-503',
          source_type: 'uploaded_document',
          excerpt: null,
        },
        {
          ...availableEvidenceFixture,
          evidence_id: 'ev-upload-live',
          source_type: 'uploaded_document',
          excerpt: 'Live sibling upload excerpt',
        },
      ],
    });
    const unavailable503 = adaptEvidence({
      ...unavailableEvidenceFixture,
      evidence_id: 'ev-upload-503',
      source_type: 'uploaded_document',
      excerpt: null,
    }).value;
    const liveSibling = adaptEvidence({
      ...availableEvidenceFixture,
      evidence_id: 'ev-upload-live',
      source_type: 'uploaded_document',
      excerpt: 'Live sibling refreshed at t=20s',
    }).value;
    const purged503 = adaptEvidence({
      ...unavailableEvidenceFixture,
      evidence_id: 'ev-upload-503',
      source_type: 'uploaded_document',
      source_status: 'source_purged',
      excerpt: null,
    }).value;
    if (!unavailable503 || !liveSibling || !purged503) {
      throw new Error('Expected upload evidence fixtures');
    }

    // Sole 503 upload failed at t=1_000: collection completes at t=29_000 -> 2s remaining, not flat 30s.
    const soleBase = adaptEvidenceCollection({
      items: [
        {
          ...unavailableEvidenceFixture,
          evidence_id: 'ev-upload-503',
          source_type: 'uploaded_document',
          excerpt: null,
        },
      ],
    });
    const soleWith503 = applyUploadEvidenceUpdate(
      soleBase,
      {
        evidence: unavailable503,
        receivedAt: null,
        dispatchedAt: 1_000,
        wallReceivedAt: 1_000_000,
        dispatchSequence: 1,
        retryable: true,
      },
      { monotonicMs: 1_000, wallMs: 1_000_000 },
    );
    expect(
      evidenceRefetchInterval('completed', soleWith503, {
        failureCount: 0,
        now: { monotonicMs: 29_000, wallMs: 1_028_000 },
      }),
    ).toBe(2_000);

    // At or past 30s since 503, clamp to 1ms.
    expect(
      evidenceRefetchInterval('completed', soleWith503, {
        failureCount: 0,
        now: { monotonicMs: 32_000, wallMs: 1_031_000 },
      }),
    ).toBe(1);

    // Mixed 503 (t=1_000) + live sibling (t=20_000): at t=21_000 minimum deadline is 10s (from 503), not 29s (from live).
    const mixedInitial = applyUploadEvidenceUpdate(
      {
        ...base,
        uploadExcerptReceivedAt: { 'ev-upload-live': 20_000 },
        uploadExcerptWallReceivedAt: { 'ev-upload-live': 1_019_000 },
        uploadExcerptWatermarks: { 'ev-upload-live': { dispatchedAt: 20_000, sequence: 2 } },
      },
      {
        evidence: unavailable503,
        receivedAt: null,
        dispatchedAt: 1_000,
        wallReceivedAt: 1_000_000,
        dispatchSequence: 1,
        retryable: true,
      },
      { monotonicMs: 20_000, wallMs: 1_019_000 },
    );
    expect(
      evidenceRefetchInterval('completed', mixedInitial, {
        failureCount: 0,
        now: { monotonicMs: 21_000, wallMs: 1_020_000 },
      }),
    ).toBe(10_000);

    // Mid-interval setQueryData updating live sibling at t=25_000 must still preserve 503's 6s remaining deadline.
    const afterSiblingUpdate = applyUploadEvidenceUpdate(
      mixedInitial,
      {
        evidence: liveSibling,
        receivedAt: 25_000,
        wallReceivedAt: 1_024_000,
        dispatchedAt: 25_000,
        dispatchSequence: 3,
        retryable: false,
      },
      { monotonicMs: 25_000, wallMs: 1_024_000 },
    );
    expect(
      evidenceRefetchInterval('completed', afterSiblingUpdate, {
        failureCount: 0,
        now: { monotonicMs: 25_000, wallMs: 1_024_000 },
      }),
    ).toBe(6_000);

    // Real TanStack QueryClient + QueryObserver restarts timer with 6s remaining, not flat 30s.
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const observedIntervals: (number | false)[] = [];
    let currentMono = 21_000;
    let currentWall = 1_020_000;
    const queryKey = ['runs', 'detail', 'run-503-deadline-observer', 'evidence'] as const;
    queryClient.setQueryData(queryKey, mixedInitial);
    const observer = new QueryObserver(queryClient, {
      queryKey,
      queryFn: async () => mixedInitial,
      enabled: true,
      staleTime: Infinity,
      refetchInterval: (query) => {
        const interval = evidenceRefetchInterval('completed', query.state.data, {
          failureCount: query.state.fetchFailureCount,
          now: { monotonicMs: currentMono, wallMs: currentWall },
        });
        observedIntervals.push(interval);
        return interval;
      },
      structuralSharing: (previous, next) =>
        reconcileEvidenceCollection(
          previous as typeof mixedInitial | undefined,
          next as typeof mixedInitial,
        ),
    });
    let notifications = 0;
    const unsubscribe = observer.subscribe(() => {
      notifications += 1;
    });
    try {
      expect(observedIntervals.at(-1)).toBe(10_000);
      currentMono = 25_000;
      currentWall = 1_024_000;
      queryClient.setQueryData(queryKey, afterSiblingUpdate);
      expect(observedIntervals.at(-1)).toBe(6_000);
      expect(notifications).toBeGreaterThanOrEqual(1);

      // Confirming purge on 503 upload clears its retry deadline so live sibling (t=25_000) governs (30s).
      const afterPurge = applyUploadEvidenceUpdate(
        afterSiblingUpdate,
        {
          evidence: purged503,
          receivedAt: null,
          dispatchedAt: 25_000,
          dispatchSequence: 4,
          retryable: false,
        },
        { monotonicMs: 25_000, wallMs: 1_024_000 },
      );
      queryClient.setQueryData(queryKey, afterPurge);
      expect(observedIntervals.at(-1)).toBe(30_000);
    } finally {
      unsubscribe();
      queryClient.clear();
    }
  });

  test('seeds cached live upload deadlines during a slow metadata page without seeding purged uploads and deduplicates on arrival', async () => {
    const runId = 'run-contract-seed-live-dedupe';
    const liveId = 'ev-live-seeded';
    const purgedId = 'ev-purged-skipped';
    const cached = buildSeededLiveCollection(runId, [liveId], [purgedId]);
    const metaGate = createGate();
    const liveRequested = createGate();
    const excerptCounts = new Map<string, number>();
    const updates: UploadEvidenceUpdate[] = [];

    const adapter: AxiosAdapter = async (config) => {
      const url = config.url ?? '';
      if (url === `/runs/${runId}/evidence`) {
        await awaitGateOrAbort(metaGate.promise, config);
        return buildAxiosResponse(config, {
          run_id: runId,
          items: [buildRawUploadMeta(runId, liveId), buildRawUploadMeta(runId, purgedId, true)],
          has_more: false,
          next_cursor: null,
        });
      }
      const match = /^\/runs\/[^/]+\/evidence\/([^/]+)\/excerpt$/.exec(url);
      if (match?.[1] !== undefined) {
        const id = match[1];
        excerptCounts.set(id, (excerptCounts.get(id) ?? 0) + 1);
        if (id === liveId) liveRequested.resolve();
        return buildAxiosResponse(config, {
          evidence_id: id,
          run_id: runId,
          locator: 'char:0-40',
          content_sha256: 'c'.repeat(64),
          availability: 'available',
          excerpt: `Refreshed live excerpt for ${id}`,
        });
      }
      throw buildAxiosStatusError(config, 404);
    };

    const result = await withMockApiAdapter(adapter, async () => {
      const fetchPromise = fetchRunEvidence(runId, undefined, {
        cachedEvidence: cached,
        onUploadUpdate: (update) => updates.push(update),
      });
      await liveRequested.promise;
      await expect.poll(() => updates.length).toBe(1);
      expect(updates[0]?.evidence).toMatchObject({
        id: liveId,
        availability: 'available',
        excerpt: `Refreshed live excerpt for ${liveId}`,
      });
      expect(excerptCounts.get(purgedId) ?? 0).toBe(0);
      metaGate.resolve();
      return fetchPromise;
    });

    expect(excerptCounts.get(liveId)).toBe(1);
    expect(excerptCounts.get(purgedId) ?? 0).toBe(0);
    expect(result.items[0]).toMatchObject({
      id: liveId,
      availability: 'available',
      excerpt: `Refreshed live excerpt for ${liveId}`,
    });
    expect(result.items[1]).toMatchObject({
      id: purgedId,
      availability: 'unavailable',
      excerpt: null,
    });
  });

  test('preserves the global per-run 4-request cap across metadata failure and immediate retry without losing purge updates or blocking abort', async () => {
    const runId = 'run-contract-global-cap';
    const wave1Ids = ['ev-cap-1', 'ev-cap-2', 'ev-cap-3', 'ev-cap-4'];
    const wave2Ids = ['ev-cap-5', 'ev-cap-6', 'ev-cap-7', 'ev-cap-8'];
    const cached = buildSeededRetryCollection(runId, wave1Ids);
    let inFlight = 0;
    let peakInFlight = 0;
    let abortedExcerpts = 0;
    let evidenceCall = 0;
    const wave1Gates = new Map<string, ReturnType<typeof createGate>>();
    const wave2Gates = new Map<string, ReturnType<typeof createGate>>();
    const wave1AllStarted = createGate();
    const updates: UploadEvidenceUpdate[] = [];
    let metaFailGate = createGate();
    let gateWave2 = true;

    const handleWave1Excerpt = async (config: InternalAxiosRequestConfig, id: string) => {
      const gate = createGate();
      wave1Gates.set(id, gate);
      if (wave1Gates.size === 4) wave1AllStarted.resolve();
      await awaitGateOrAbort(gate.promise, config, () => {
        abortedExcerpts += 1;
      });
      const isPurged = id === wave1Ids[0];
      return buildAxiosResponse(config, {
        evidence_id: id,
        run_id: runId,
        locator: 'char:0-40',
        content_sha256: 'c'.repeat(64),
        availability: isPurged ? 'unavailable' : 'available',
        excerpt: isPurged ? null : `Settled wave1 ${id}`,
      });
    };

    const handleWave2Excerpt = async (config: InternalAxiosRequestConfig, id: string) => {
      if (gateWave2) {
        const gate = createGate();
        wave2Gates.set(id, gate);
        await awaitGateOrAbort(gate.promise, config);
      }
      return buildAxiosResponse(config, {
        evidence_id: id,
        run_id: runId,
        locator: 'char:0-40',
        content_sha256: 'c'.repeat(64),
        availability: 'available',
        excerpt: `Wave2 ${id}`,
      });
    };

    const adapter: AxiosAdapter = async (config) => {
      const url = config.url ?? '';
      if (url === `/runs/${runId}/evidence`) {
        evidenceCall += 1;
        if (evidenceCall === 1 || evidenceCall === 3) {
          await awaitGateOrAbort(metaFailGate.promise, config);
          throw buildAxiosStatusError(config, 500);
        }
        return buildAxiosResponse(config, {
          run_id: runId,
          items: wave2Ids.map((id) => buildRawUploadMeta(runId, id)),
          has_more: false,
          next_cursor: null,
        });
      }
      const id = /^\/runs\/[^/]+\/evidence\/([^/]+)\/excerpt$/.exec(url)?.[1];
      if (id === undefined) throw buildAxiosStatusError(config, 404);
      inFlight += 1;
      peakInFlight = Math.max(peakInFlight, inFlight);
      try {
        return wave1Ids.includes(id)
          ? await handleWave1Excerpt(config, id)
          : await handleWave2Excerpt(config, id);
      } finally {
        inFlight -= 1;
      }
    };

    await withMockApiAdapter(adapter, async () => {
      const attempt1 = fetchRunEvidence(runId, undefined, {
        cachedEvidence: cached,
        onUploadUpdate: (update) => updates.push(update),
      });
      await wave1AllStarted.promise;
      expect(inFlight).toBe(4);
      metaFailGate.resolve();
      await expect(attempt1).rejects.toMatchObject({ response: { status: 500 } });
      expect(inFlight).toBe(4);
      expect(abortedExcerpts).toBe(0);

      // Immediate retry while all 4 wave-1 refreshes are still in flight must NOT exceed 4 concurrent requests.
      const attempt2 = fetchRunEvidence(runId);
      await new Promise<void>((resolve) => setTimeout(resolve, 25));
      expect(peakInFlight).toBe(4);
      expect(inFlight).toBe(4);
      expect(wave2Gates.size).toBe(0);

      gateWave2 = false;
      for (const gate of wave1Gates.values()) gate.resolve();
      const attempt2Result = await attempt2;
      expect(attempt2Result.items).toHaveLength(4);
      expect(peakInFlight).toBe(4);
      expect(inFlight).toBe(0);
      expect(updates.some((u) => u.evidence.id === wave1Ids[0] && u.evidence.excerpt === null)).toBe(
        true,
      );

      // Navigation abort cancels surviving refreshes and queued retries immediately without blocking.
      wave1Gates.clear();
      metaFailGate = createGate();
      const navController1 = new AbortController();
      const navController2 = new AbortController();
      const attempt3 = fetchRunEvidence(runId, navController1.signal, { cachedEvidence: cached });
      await expect.poll(() => wave1Gates.size).toBe(4);
      metaFailGate.resolve();
      await expect(attempt3).rejects.toMatchObject({ response: { status: 500 } });
      expect(inFlight).toBe(4);

      const attempt4 = fetchRunEvidence(runId, navController2.signal);
      await new Promise<void>((resolve) => setTimeout(resolve, 20));
      expect(peakInFlight).toBe(4);

      navController1.abort();
      navController2.abort();
      await expect(attempt4).rejects.toMatchObject({ name: 'AbortError' });
      await expect.poll(() => abortedExcerpts).toBe(4);
      await expect.poll(() => inFlight).toBe(0);

      // Subsequent attempt for the same run works cleanly after abort cleanup.
      const attempt5 = await fetchRunEvidence(runId);
      expect(attempt5.items).toHaveLength(4);
      expect(peakInFlight).toBe(4);
    });
  });

  test('treats explicit source_purged as terminal across incremental updates and final reconciliation while preserving transient-error ordering', () => {
    const runId = 'run-terminal-purge';
    const evidenceId = 'ev-terminal-purge';
    const liveCollection = {
      ...adaptEvidenceCollection({
        items: [
          {
            ...availableEvidenceFixture,
            evidence_id: evidenceId,
            run_id: runId,
            source_type: 'uploaded_document',
            excerpt: 'Seeded live plaintext',
          },
        ],
      }),
      uploadExcerptReceivedAt: { [evidenceId]: 31_000 },
      uploadExcerptWallReceivedAt: { [evidenceId]: 1_031_000 },
      uploadExcerptWatermarks: { [evidenceId]: { dispatchedAt: 31_000, sequence: 11 } },
    };
    const purgedEvidence = adaptEvidence({
      ...unavailableEvidenceFixture,
      evidence_id: evidenceId,
      run_id: runId,
      source_type: 'uploaded_document',
      source_status: 'source_purged',
      excerpt: null,
    }).value;
    const transientUnavailable = adaptEvidence({
      ...unavailableEvidenceFixture,
      evidence_id: evidenceId,
      run_id: runId,
      source_type: 'uploaded_document',
      excerpt: null,
    }).value;
    const newerLive = adaptEvidence({
      ...availableEvidenceFixture,
      evidence_id: evidenceId,
      run_id: runId,
      source_type: 'uploaded_document',
      excerpt: 'Newer live plaintext after purge',
    }).value;
    if (!purgedEvidence || !transientUnavailable || !newerLive) {
      throw new Error('Expected upload evidence fixtures');
    }

    // Incremental update: older-dispatched explicit source_purged overrides newer live refresh and preserves watermark.
    const purgedIncremental = applyUploadEvidenceUpdate(
      liveCollection,
      {
        evidence: purgedEvidence,
        receivedAt: null,
        dispatchedAt: 30_000,
        dispatchSequence: 10,
        retryable: false,
      },
      { monotonicMs: 35_000, wallMs: 1_035_000 },
    );
    expect(purgedIncremental.items[0]).toMatchObject({
      id: evidenceId,
      availability: 'unavailable',
      rawAvailability: 'source_purged',
      excerpt: null,
    });
    expect(purgedIncremental.uploadExcerptReceivedAt).toBeUndefined();
    expect(purgedIncremental.uploadExcerptWallReceivedAt).toBeUndefined();
    expect(purgedIncremental.hasRetryableExcerptErrors).toBeUndefined();
    expect(purgedIncremental.uploadExcerptWatermarks).toEqual({
      [evidenceId]: { dispatchedAt: 31_000, sequence: 11 },
    });

    // Once explicitly source_purged, neither a newer live update nor a newer transient 503 can revert it.
    expect(
      applyUploadEvidenceUpdate(
        purgedIncremental,
        {
          evidence: newerLive,
          receivedAt: 60_000,
          wallReceivedAt: 1_060_000,
          dispatchedAt: 60_000,
          dispatchSequence: 12,
          retryable: false,
        },
        { monotonicMs: 61_000, wallMs: 1_061_000 },
      ),
    ).toBe(purgedIncremental);
    expect(
      applyUploadEvidenceUpdate(
        purgedIncremental,
        {
          evidence: transientUnavailable,
          receivedAt: null,
          dispatchedAt: 60_000,
          dispatchSequence: 12,
          retryable: true,
        },
        { monotonicMs: 61_000, wallMs: 1_061_000 },
      ),
    ).toBe(purgedIncremental);

    // Transient 503 dispatched before the live refresh is still rejected (ordering preserved).
    expect(
      applyUploadEvidenceUpdate(
        liveCollection,
        {
          evidence: transientUnavailable,
          receivedAt: null,
          dispatchedAt: 30_000,
          dispatchSequence: 10,
          retryable: true,
        },
        { monotonicMs: 35_000, wallMs: 1_035_000 },
      ),
    ).toBe(liveCollection);

    // Final reconciliation: older-dispatched explicit source_purged collection overrides newer cached live collection.
    const olderPurgedCollection: EvidenceCollectionContract = {
      ...adaptEvidenceCollection({
        items: [
          {
            ...unavailableEvidenceFixture,
            evidence_id: evidenceId,
            run_id: runId,
            source_type: 'uploaded_document',
            source_status: 'source_purged',
            excerpt: null,
          },
        ],
      }),
      uploadExcerptWatermarks: { [evidenceId]: { dispatchedAt: 30_000, sequence: 10 } },
    };
    const reconciledPurge = reconcileEvidenceCollection(liveCollection, olderPurgedCollection);
    expect(reconciledPurge.items[0]).toMatchObject({
      id: evidenceId,
      availability: 'unavailable',
      rawAvailability: 'source_purged',
      excerpt: null,
    });
    expect(reconciledPurge.uploadExcerptReceivedAt).toBeUndefined();
    expect(reconciledPurge.hasRetryableExcerptErrors).toBeUndefined();
    expect(reconciledPurge.uploadExcerptWatermarks).toEqual({
      [evidenceId]: { dispatchedAt: 31_000, sequence: 11 },
    });

    // Final reconciliation: cached explicit source_purged rejects a newer live collection for the same run.
    const newerLiveCollection: EvidenceCollectionContract = {
      ...liveCollection,
      uploadExcerptReceivedAt: { [evidenceId]: 60_000 },
      uploadExcerptWallReceivedAt: { [evidenceId]: 1_060_000 },
      uploadExcerptWatermarks: { [evidenceId]: { dispatchedAt: 60_000, sequence: 12 } },
    };
    const reconciledAfterPurge = reconcileEvidenceCollection(
      olderPurgedCollection,
      newerLiveCollection,
    );
    expect(reconciledAfterPurge.items[0]).toMatchObject({
      id: evidenceId,
      availability: 'unavailable',
      rawAvailability: 'source_purged',
      excerpt: null,
    });
    expect(reconciledAfterPurge.uploadExcerptReceivedAt).toBeUndefined();
    expect(reconciledAfterPurge.uploadExcerptWatermarks).toEqual({
      [evidenceId]: { dispatchedAt: 60_000, sequence: 12 },
    });

    // Final reconciliation: older transient-error collection still loses to newer cached live collection.
    const olderTransientCollection: EvidenceCollectionContract = {
      ...adaptEvidenceCollection({
        items: [
          {
            ...unavailableEvidenceFixture,
            evidence_id: evidenceId,
            run_id: runId,
            source_type: 'uploaded_document',
            excerpt: null,
          },
        ],
      }),
      hasRetryableExcerptErrors: true,
      retryableUploadEvidenceIds: [evidenceId],
      uploadExcerptRetryAt: { [evidenceId]: 30_000 },
      uploadExcerptWatermarks: { [evidenceId]: { dispatchedAt: 30_000, sequence: 10 } },
    };
    const reconciledTransient = reconcileEvidenceCollection(
      liveCollection,
      olderTransientCollection,
    );
    expect(reconciledTransient.items[0]).toMatchObject({
      id: evidenceId,
      availability: 'available',
      excerpt: 'Seeded live plaintext',
    });
    expect(reconciledTransient.hasRetryableExcerptErrors).toBeUndefined();
  });

  test('applies explicit source_purged metadata dispatched before a seeded live refresh across incremental update, raw return, and reconciliation', async () => {
    const runId = 'run-contract-slow-meta-purge';
    const uploadId = 'ev-slow-meta-purge';
    const siblingId = 'ev-slow-meta-sibling';
    const cached = buildSeededLiveCollection(runId, [uploadId]);
    let cacheState: EvidenceCollectionContract = cached;
    let liveCacheBeforePurge: EvidenceCollectionContract | null = null;
    const metaGate = createGate();
    const siblingGate = createGate();
    const seededResolved = createGate();
    const updates: UploadEvidenceUpdate[] = [];

    const adapter: AxiosAdapter = async (config) => {
      const url = config.url ?? '';
      if (url === `/runs/${runId}/evidence`) {
        await awaitGateOrAbort(metaGate.promise, config);
        return buildAxiosResponse(config, {
          run_id: runId,
          items: [
            buildRawUploadMeta(runId, uploadId, true),
            {
              evidence_id: siblingId,
              run_id: runId,
              source_type: 'search_result',
              locator: 'char:0-20',
              content_sha256: 'e'.repeat(64),
              source_status: 'available',
            },
          ],
          has_more: false,
          next_cursor: null,
        });
      }
      if (url === `/runs/${runId}/evidence/${uploadId}/excerpt`) {
        return buildAxiosResponse(config, {
          evidence_id: uploadId,
          run_id: runId,
          locator: 'char:0-40',
          content_sha256: 'c'.repeat(64),
          availability: 'available',
          excerpt: 'Seeded live excerpt resolved before slow purge metadata',
        });
      }
      if (url === `/runs/${runId}/evidence/${siblingId}/excerpt`) {
        await awaitGateOrAbort(siblingGate.promise, config);
        return buildAxiosResponse(config, {
          evidence_id: siblingId,
          run_id: runId,
          locator: 'char:0-20',
          content_sha256: 'e'.repeat(64),
          availability: 'available',
          excerpt: 'Sibling search excerpt',
        });
      }
      throw buildAxiosStatusError(config, 404);
    };

    const rawResult = await withMockApiAdapter(adapter, async () => {
      const fetchPromise = fetchRunEvidence(runId, undefined, {
        cachedEvidence: cached,
        onUploadUpdate: (update) => {
          updates.push(update);
          cacheState = applyUploadEvidenceUpdate(cacheState, update);
          if (updates.length === 1) {
            liveCacheBeforePurge = cacheState;
            seededResolved.resolve();
          }
        },
      });
      await seededResolved.promise;
      expect(cacheState.items[0]?.excerpt).toBe(
        'Seeded live excerpt resolved before slow purge metadata',
      );
      metaGate.resolve();
      await expect.poll(() => updates.length).toBe(2);
      expect(cacheState.items[0]).toMatchObject({
        id: uploadId,
        availability: 'unavailable',
        rawAvailability: 'source_purged',
        excerpt: null,
      });
      expect(cacheState.uploadExcerptReceivedAt).toBeUndefined();
      siblingGate.resolve();
      return fetchPromise;
    });

    expect(rawResult.items[0]).toMatchObject({
      id: uploadId,
      availability: 'unavailable',
      rawAvailability: 'source_purged',
      excerpt: null,
    });
    expect(rawResult.uploadExcerptReceivedAt).toBeUndefined();
    expect(rawResult.hasRetryableExcerptErrors).toBeUndefined();
    const seededSeq = updates[0]?.dispatchSequence;
    const purgeSeq = updates[1]?.dispatchSequence;
    expect(typeof seededSeq).toBe('number');
    expect(typeof purgeSeq).toBe('number');
    expect(seededSeq).toBeGreaterThan(purgeSeq ?? Number.POSITIVE_INFINITY);
    expect(cacheState.uploadExcerptWatermarks?.[uploadId]).toEqual({
      dispatchedAt: updates[0]?.dispatchedAt,
      sequence: seededSeq,
    });
    expect(rawResult.uploadExcerptWatermarks?.[uploadId]).toEqual({
      dispatchedAt: updates[0]?.dispatchedAt,
      sequence: seededSeq,
    });

    // Direct reconciliation against the pre-purge live cache (newer sequence) must also accept explicit source_purged.
    if (liveCacheBeforePurge === null) throw new Error('Expected pre-purge live cache snapshot');
    const reconciled = reconcileEvidenceCollection(liveCacheBeforePurge, rawResult);
    expect(reconciled.items[0]).toMatchObject({
      id: uploadId,
      availability: 'unavailable',
      rawAvailability: 'source_purged',
      excerpt: null,
    });
    expect(reconciled.uploadExcerptReceivedAt).toBeUndefined();
    expect(evidenceRefetchInterval('completed', reconciled, { failureCount: 0 })).toBe(false);
  });

  test('records confirmed purge from a claimed in-flight seeded refresh in both incremental onUploadUpdate and the raw fetchRunEvidence return', async () => {
    const runId = 'run-contract-direct-raw-purge';
    const uploadId = 'ev-direct-raw-purge';
    const cached = buildSeededRetryCollection(runId, [uploadId]);
    const metaGate = createGate();
    const refresh2Started = createGate();
    const refresh2Gate = createGate();
    let excerptCalls = 0;
    const updates: UploadEvidenceUpdate[] = [];

    const adapter: AxiosAdapter = async (config) => {
      const url = config.url ?? '';
      if (url === `/runs/${runId}/evidence`) {
        await awaitGateOrAbort(metaGate.promise, config);
        return buildAxiosResponse(config, {
          run_id: runId,
          items: [buildRawUploadMeta(runId, uploadId)],
          has_more: false,
          next_cursor: null,
        });
      }
      if (url === `/runs/${runId}/evidence/${uploadId}/excerpt`) {
        excerptCalls += 1;
        if (excerptCalls === 1) {
          return buildAxiosResponse(config, {
            evidence_id: uploadId,
            run_id: runId,
            locator: 'char:0-40',
            content_sha256: 'c'.repeat(64),
            availability: 'available',
            excerpt: 'Recovered live plaintext that must not survive in raw return',
          });
        }
        refresh2Started.resolve();
        await awaitGateOrAbort(refresh2Gate.promise, config);
        return buildAxiosResponse(config, {
          evidence_id: uploadId,
          run_id: runId,
          locator: 'char:0-40',
          content_sha256: 'c'.repeat(64),
          availability: 'unavailable',
          excerpt: null,
        });
      }
      throw buildAxiosStatusError(config, 404);
    };

    const rawFinalCollection = await withAcceleratedRevalidationTimers(() =>
      withMockApiAdapter(adapter, async () => {
        const fetchPromise = fetchRunEvidence(runId, undefined, {
          cachedEvidence: cached,
          onUploadUpdate: (update) => updates.push(update),
        });
        await refresh2Started.promise;
        expect(updates).toHaveLength(1);
        expect(updates[0]?.evidence).toMatchObject({
          id: uploadId,
          availability: 'available',
          excerpt: 'Recovered live plaintext that must not survive in raw return',
        });

        // Metadata arrives while refresh #2 is in flight, claiming it with live retry #1 as fallback.
        metaGate.resolve();
        await new Promise<void>((resolve) => setTimeout(resolve, 15));
        refresh2Gate.resolve();
        return fetchPromise;
      }),
    );

    // 1. Independently assert incremental purge publication.
    expect(excerptCalls).toBe(2);
    expect(updates).toHaveLength(2);
    expect(updates[1]?.evidence).toMatchObject({
      id: uploadId,
      availability: 'unavailable',
      excerpt: null,
    });
    expect(updates[1]?.receivedAt).toBeNull();
    expect(updates[1]?.retryable).toBe(false);

    // 2. Independently assert raw returned fetchRunEvidence collection (no reconcileEvidenceCollection masking).
    expect(rawFinalCollection.items[0]).toMatchObject({
      id: uploadId,
      availability: 'unavailable',
      excerpt: null,
    });
    expect(rawFinalCollection.uploadExcerptReceivedAt).toBeUndefined();
    expect(rawFinalCollection.uploadExcerptWallReceivedAt).toBeUndefined();
    expect(rawFinalCollection.hasRetryableExcerptErrors).toBeUndefined();
    expect(rawFinalCollection.retryableUploadEvidenceIds).toBeUndefined();
    expect(rawFinalCollection.uploadExcerptWatermarks?.[uploadId]).toEqual({
      dispatchedAt: updates[1]?.dispatchedAt,
      sequence: updates[1]?.dispatchSequence,
    });
  });

  test('blocks excerpt dispatch, live callbacks, and plaintext raw return when cachedEvidence already has explicit source_purged', async () => {
    const runId = 'run-contract-cached-terminal-purge';
    const metaUploadId = 'ev-cached-purged-meta';
    const inlineUploadId = 'ev-cached-purged-inline';
    const cachedBase = buildSeededLiveCollection(runId, [], [metaUploadId, inlineUploadId]);
    const highCachedWatermark = { dispatchedAt: 999_000, sequence: 999_999 };
    const staleRetryMono = currentMonotonicMs() - UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS;
    const cached: EvidenceCollectionContract = {
      ...cachedBase,
      hasRetryableExcerptErrors: true,
      uploadExcerptRetryAt: { [metaUploadId]: staleRetryMono },
      uploadExcerptWallRetryAt: { [metaUploadId]: Date.now() - UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS },
      uploadExcerptWatermarks: { [metaUploadId]: highCachedWatermark },
    };
    const metaGate = createGate();
    let excerptCalls = 0;
    const updates: UploadEvidenceUpdate[] = [];

    const adapter: AxiosAdapter = async (config) => {
      const url = config.url ?? '';
      if (url === `/runs/${runId}/evidence`) {
        await awaitGateOrAbort(metaGate.promise, config);
        return buildAxiosResponse(config, {
          run_id: runId,
          items: [
            buildRawUploadMeta(runId, metaUploadId, false),
            {
              ...buildRawUploadMeta(runId, inlineUploadId, false),
              availability: 'available',
              excerpt: 'Leaked inline upload plaintext',
            },
          ],
          has_more: false,
          next_cursor: null,
        });
      }
      if (url.endsWith('/excerpt')) {
        excerptCalls += 1;
        return buildAxiosResponse(config, {
          evidence_id: metaUploadId,
          run_id: runId,
          locator: 'char:0-40',
          content_sha256: 'c'.repeat(64),
          availability: 'available',
          excerpt: 'Leaked fetched upload plaintext',
        });
      }
      throw buildAxiosStatusError(config, 404);
    };

    const rawResult = await withMockApiAdapter(adapter, async () => {
      const fetchPromise = fetchRunEvidence(runId, undefined, {
        cachedEvidence: cached,
        onUploadUpdate: (update) => updates.push(update),
      });
      // Hold metadata past the 1s seeded grace window to confirm cached purges are never seeded either.
      await new Promise<void>((resolve) => setTimeout(resolve, 1_100));
      metaGate.resolve();
      return fetchPromise;
    });

    expect(excerptCalls).toBe(0);
    expect(updates).toHaveLength(0);
    expect(rawResult.items).toHaveLength(2);
    for (const id of [metaUploadId, inlineUploadId]) {
      expect(rawResult.items.find((item) => item.id === id)).toMatchObject({
        id,
        availability: 'unavailable',
        rawAvailability: 'source_purged',
        excerpt: null,
      });
    }
    expect(rawResult.uploadExcerptReceivedAt).toBeUndefined();
    expect(rawResult.uploadExcerptWallReceivedAt).toBeUndefined();
    expect(rawResult.hasRetryableExcerptErrors).toBeUndefined();
    expect(rawResult.retryableUploadEvidenceIds).toBeUndefined();
    expect(rawResult.uploadExcerptWatermarks?.[metaUploadId]).toEqual(highCachedWatermark);

    // Non-paged payloads must also honor cached terminal source_purged entries and watermarks.
    const nonPagedAdapter: AxiosAdapter = async (config) => {
      if (config.url === `/runs/${runId}/evidence`) {
        return buildAxiosResponse(config, {
          evidence: [
            {
              ...buildRawUploadMeta(runId, metaUploadId, false),
              availability: 'available',
              excerpt: 'Leaked non-paged inline plaintext',
            },
          ],
        });
      }
      throw buildAxiosStatusError(config, 404);
    };
    const nonPagedResult = await withMockApiAdapter(nonPagedAdapter, () =>
      fetchRunEvidence(runId, undefined, {
        cachedEvidence: cached,
        onUploadUpdate: (update) => updates.push(update),
      }),
    );
    expect(updates).toHaveLength(0);
    expect(nonPagedResult.items[0]).toMatchObject({
      id: metaUploadId,
      availability: 'unavailable',
      rawAvailability: 'source_purged',
      excerpt: null,
    });
    expect(nonPagedResult.uploadExcerptReceivedAt).toBeUndefined();
    expect(nonPagedResult.uploadExcerptWatermarks?.[metaUploadId]).toEqual(highCachedWatermark);
  });

  test('scopes cached terminal source_purged to matching runId and still fetches non-purged unavailable uploads', async () => {
    const purgedRunId = 'run-contract-purged-scope-a';
    const otherRunId = 'run-contract-purged-scope-b';
    const sharedUploadId = 'ev-scope-upload';
    const cachedPurgedOtherRun = buildSeededLiveCollection(purgedRunId, [], [sharedUploadId]);
    const cachedTransientSameRun = buildSeededRetryCollection(otherRunId, [sharedUploadId]);
    let excerptCalls = 0;

    const adapter: AxiosAdapter = async (config) => {
      const url = config.url ?? '';
      if (url === `/runs/${otherRunId}/evidence`) {
        return buildAxiosResponse(config, {
          run_id: otherRunId,
          items: [buildRawUploadMeta(otherRunId, sharedUploadId, false)],
          has_more: false,
          next_cursor: null,
        });
      }
      if (url === `/runs/${otherRunId}/evidence/${sharedUploadId}/excerpt`) {
        excerptCalls += 1;
        return buildAxiosResponse(config, {
          evidence_id: sharedUploadId,
          run_id: otherRunId,
          locator: 'char:0-40',
          content_sha256: 'c'.repeat(64),
          availability: 'available',
          excerpt: `Recovered plaintext #${excerptCalls}`,
        });
      }
      throw buildAxiosStatusError(config, 404);
    };

    const crossRunResult = await withMockApiAdapter(adapter, () =>
      fetchRunEvidence(otherRunId, undefined, { cachedEvidence: cachedPurgedOtherRun }),
    );
    expect(excerptCalls).toBe(1);
    expect(crossRunResult.items[0]).toMatchObject({
      id: sharedUploadId,
      availability: 'available',
      excerpt: 'Recovered plaintext #1',
    });

    const transientResult = await withMockApiAdapter(adapter, () =>
      fetchRunEvidence(otherRunId, undefined, { cachedEvidence: cachedTransientSameRun }),
    );
    expect(excerptCalls).toBe(2);
    expect(transientResult.items[0]).toMatchObject({
      id: sharedUploadId,
      availability: 'available',
      excerpt: 'Recovered plaintext #2',
    });
  });

  test('preserves the higher observed watermark when an in-flight seeded refresh resolves after older source_purged metadata', async () => {
    const runId = 'run-contract-inflight-seeded-purge-wm';
    const uploadId = 'ev-inflight-seeded-purge-wm';
    const cached = buildSeededLiveCollection(runId, [uploadId]);
    const metaGate = createGate();
    const seededStarted = createGate();
    const seededGate = createGate();
    const updates: UploadEvidenceUpdate[] = [];

    const adapter: AxiosAdapter = async (config) => {
      const url = config.url ?? '';
      if (url === `/runs/${runId}/evidence`) {
        await awaitGateOrAbort(metaGate.promise, config);
        return buildAxiosResponse(config, {
          run_id: runId,
          items: [buildRawUploadMeta(runId, uploadId, true)],
          has_more: false,
          next_cursor: null,
        });
      }
      if (url === `/runs/${runId}/evidence/${uploadId}/excerpt`) {
        seededStarted.resolve();
        await awaitGateOrAbort(seededGate.promise, config);
        return buildAxiosResponse(config, {
          evidence_id: uploadId,
          run_id: runId,
          locator: 'char:0-40',
          content_sha256: 'c'.repeat(64),
          availability: 'available',
          excerpt: 'In-flight seeded live plaintext that must not overwrite purge',
        });
      }
      throw buildAxiosStatusError(config, 404);
    };

    const rawResult = await withMockApiAdapter(adapter, async () => {
      const fetchPromise = fetchRunEvidence(runId, undefined, {
        cachedEvidence: cached,
        onUploadUpdate: (update) => updates.push(update),
      });
      await seededStarted.promise;
      metaGate.resolve();
      await expect.poll(() => updates.length).toBe(1);
      seededGate.resolve();
      return fetchPromise;
    });

    expect(updates).toHaveLength(1);
    const purgeSeq = updates[0]?.dispatchSequence;
    expect(typeof purgeSeq).toBe('number');
    expect(rawResult.items[0]).toMatchObject({
      id: uploadId,
      availability: 'unavailable',
      rawAvailability: 'source_purged',
      excerpt: null,
    });
    expect(rawResult.uploadExcerptReceivedAt).toBeUndefined();
    expect(rawResult.uploadExcerptWatermarks?.[uploadId]?.sequence).toBeGreaterThan(
      purgeSeq ?? Number.POSITIVE_INFINITY,
    );
  });

  test('surfaces hasMore, nextCursor, and a partial showing-first-N state when evidence pagination hits the 50-page cap on a 51-page response', async () => {
    const runId = 'run-evidence-51-pages';
    const totalPages = 51;
    const pageSize = 200;
    let pageRequests = 0;

    const adapter: AxiosAdapter = async (config) => {
      const url = config.url ?? '';
      if (url === `/runs/${runId}/evidence`) {
        const params = (config.params ?? {}) as { cursor?: string };
        const pageIndex =
          typeof params.cursor === 'string' && params.cursor.startsWith('cursor-')
            ? Number(params.cursor.slice('cursor-'.length))
            : 0;
        pageRequests += 1;
        const isLastPage = pageIndex === totalPages - 1;
        const count = isLastPage ? 1 : pageSize;
        const items = Array.from({ length: count }, (_, idx) => {
          const globalIdx = pageIndex * pageSize + idx;
          return {
            ...availableEvidenceFixture,
            evidence_id: `ev-${globalIdx}`,
            run_id: runId,
            excerpt: `Excerpt ${globalIdx}`,
          };
        });
        return buildAxiosResponse(config, {
          run_id: runId,
          items,
          has_more: !isLastPage,
          next_cursor: isLastPage ? null : `cursor-${pageIndex + 1}`,
        });
      }
      throw buildAxiosStatusError(config, 404);
    };

    const result = await withMockApiAdapter(adapter, () => fetchRunEvidence(runId));

    expect(pageRequests).toBe(50);
    expect(result.items).toHaveLength(10_000);
    expect(result.hasMore).toBe(true);
    expect(result.nextCursor).toBe('cursor-50');
    expect(result.presentation.state).toBe('partial');
    expect(result.presentation.message).toContain('Showing first 10,000');

    // Negative control: a complete 2-page response stays ready with no truncation metadata.
    const completeRunId = 'run-evidence-2-pages';
    const completeAdapter: AxiosAdapter = async (config) => {
      const url = config.url ?? '';
      if (url === `/runs/${completeRunId}/evidence`) {
        const params = (config.params ?? {}) as { cursor?: string };
        const isSecond = params.cursor === 'cursor-1';
        return buildAxiosResponse(config, {
          run_id: completeRunId,
          items: [
            {
              ...availableEvidenceFixture,
              evidence_id: isSecond ? 'ev-2' : 'ev-1',
              run_id: completeRunId,
              excerpt: isSecond ? 'Second' : 'First',
            },
          ],
          has_more: !isSecond,
          next_cursor: isSecond ? null : 'cursor-1',
        });
      }
      throw buildAxiosStatusError(config, 404);
    };

    const complete = await withMockApiAdapter(completeAdapter, () =>
      fetchRunEvidence(completeRunId),
    );
    expect(complete.items).toHaveLength(2);
    expect(complete.hasMore).toBeUndefined();
    expect(complete.nextCursor).toBeUndefined();
    expect(complete.presentation.state).toBe('ready');
  });

  test('N5 adapts v2 research report view strictly and rejects unknown versions or invalid v2 with renderable content', async () => {
    const baseArtifact = {
      artifact_id: 'art-n5-1',
      run_id: 'run-n5-1',
      type: 'research_report',
      schema_version: '1.0.0',
      workflow_id: 'literature-review',
      workflow_version: '1.0.0',
      status: 'final',
      content_sha256: 'a'.repeat(64),
      evidence_ids: ['ev-1', 'ev-offpage'],
      claims: [],
    };
    const renderableLegacyContent = {
      title: 'Fallback Title That Must Not Render',
      summary: 'Fallback summary prose that must stay hidden on invalid v2.',
      sections: [{ heading: 'Section 1', body: 'Fallback body text.' }],
    };

    const validV2 = adaptArtifact({
      ...baseArtifact,
      report_status: 'v2',
      content: renderableLegacyContent,
      report_view: {
        report_version: 'v2',
        inventory_version: 'material-claim:1.0',
        prose_sha256: 'b'.repeat(64),
        display_text: 'Finding one prose.',
        findings: [
          {
            finding_id: 'f-1',
            ordinal: 0,
            text: 'Finding one prose.',
            prose_span: [0, 18],
            claim_ids: ['claim-1'],
            citations: [
              {
                handle: 'cit:h1',
                evidence_id: 'ev-1',
                source_ref: 'Source Alpha [1]',
                resolvable: true,
              },
            ],
            unresolved_refs: [{ ref: 'Unverified note', reason: 'missing_locator' }],
          },
        ],
      },
    });
    expect(validV2.value?.reportMode).toBe('v2');
    expect(validV2.value?.reportView?.reportVersion).toBe('v2');
    expect(validV2.value?.reportView?.findings).toHaveLength(1);
    expect(validV2.value?.reportView?.findings[0].citations[0]).toEqual({
      handle: 'cit:h1',
      evidenceId: 'ev-1',
      sourceRef: 'Source Alpha [1]',
      resolvable: true,
    });
    expect(validV2.value?.reportView?.findings[0].unresolvedRefs).toEqual([
      { ref: 'Unverified note', reason: 'missing_locator' },
    ]);

    const explicitLegacy = adaptArtifact({
      ...baseArtifact,
      report_status: 'legacy',
      content: renderableLegacyContent,
    });
    expect(explicitLegacy.value?.reportMode).toBe('legacy');
    expect(explicitLegacy.value?.reportView).toBeNull();

    const oldServerLegacy = adaptArtifact({
      ...baseArtifact,
      content: renderableLegacyContent,
    });
    expect(oldServerLegacy.value?.reportMode).toBe('legacy');
    expect(oldServerLegacy.value?.reportView).toBeNull();

    const unknownViewVersion = adaptArtifact({
      ...baseArtifact,
      report_status: 'v2',
      content: renderableLegacyContent,
      report_view: {
        report_version: 'v3',
        inventory_version: 'material-claim:1.0',
        prose_sha256: 'b'.repeat(64),
        display_text: 'Finding one prose.',
        findings: [],
      },
    });
    expect(unknownViewVersion.value?.reportMode).toBe('unavailable');
    expect(unknownViewVersion.value?.reportView).toBeNull();

    const wrongInventoryVersion = adaptArtifact({
      ...baseArtifact,
      report_status: 'v2',
      content: renderableLegacyContent,
      report_view: {
        report_version: 'v2',
        inventory_version: 'materiality:1.0.0',
        prose_sha256: 'b'.repeat(64),
        display_text: 'Finding one prose.',
        findings: [],
      },
    });
    expect(wrongInventoryVersion.value?.reportMode).toBe('unavailable');
    expect(wrongInventoryVersion.value?.reportView).toBeNull();

    const malformedArtifactDigest = adaptArtifact({
      ...baseArtifact,
      content_sha256: 'not-a-sha256',
      report_status: 'v2',
      content: renderableLegacyContent,
      report_view: {
        report_version: 'v2',
        inventory_version: 'material-claim:1.0',
        prose_sha256: 'b'.repeat(64),
        display_text: 'Finding one prose.',
        findings: [],
      },
    });
    expect(malformedArtifactDigest.value?.reportMode).toBe('unavailable');
    expect(malformedArtifactDigest.value?.reportView).toBeNull();

    const artifactWithoutDigest = Object.fromEntries(
      Object.entries(baseArtifact).filter(([key]) => key !== 'content_sha256'),
    );
    const missingArtifactDigestV2 = adaptArtifact({
      ...artifactWithoutDigest,
      report_status: 'v2',
      content: renderableLegacyContent,
      report_view: {
        report_version: 'v2',
        inventory_version: 'material-claim:1.0',
        prose_sha256: 'b'.repeat(64),
        display_text: 'Finding one prose.',
        findings: [],
      },
    });
    expect(missingArtifactDigestV2.value?.reportMode).toBe('unavailable');
    expect(missingArtifactDigestV2.value?.reportView).toBeNull();

    const malformedProseDigest = adaptArtifact({
      ...baseArtifact,
      report_status: 'v2',
      content: renderableLegacyContent,
      report_view: {
        report_version: 'v2',
        inventory_version: 'material-claim:1.0',
        prose_sha256: 'not-a-sha256',
        display_text: 'Finding one prose.',
        findings: [],
      },
    });
    expect(malformedProseDigest.value?.reportMode).toBe('unavailable');
    expect(malformedProseDigest.value?.reportView).toBeNull();

    const unknownContentVersion = adaptArtifact({
      ...baseArtifact,
      content: { ...renderableLegacyContent, report_version: 'v9' },
    });
    expect(unknownContentVersion.value?.reportMode).toBe('unavailable');
    expect(unknownContentVersion.value?.reportView).toBeNull();

    const invalidV2WithRenderableContent = adaptArtifact({
      ...baseArtifact,
      report_status: 'v2',
      content: renderableLegacyContent,
      report_view: {
        report_version: 'v2',
        inventory_version: 'material-claim:1.0',
        prose_sha256: 'b'.repeat(64),
        display_text: 'Short',
        findings: [
          {
            finding_id: 'f-bad',
            ordinal: 0,
            text: 'Short',
            prose_span: [0, 999],
            claim_ids: [],
            citations: [],
            unresolved_refs: [],
          },
        ],
      },
    });
    expect(invalidV2WithRenderableContent.value?.reportMode).toBe('unavailable');
    expect(invalidV2WithRenderableContent.value?.reportView).toBeNull();

    const contradictoryLegacy = adaptArtifact({
      ...baseArtifact,
      report_status: 'legacy',
      content: renderableLegacyContent,
      report_view: {
        report_version: 'v2',
        inventory_version: 'material-claim:1.0',
        prose_sha256: 'b'.repeat(64),
        display_text: 'Finding one prose.',
        findings: [],
      },
    });
    expect(contradictoryLegacy.value?.reportMode).toBe('unavailable');
    expect(contradictoryLegacy.value?.reportView).toBeNull();
  });

  test('N5 accepts astral Unicode Python code-point spans and rejects UTF-16 or malformed spans', async () => {
    const first = 'Coastal 🌊 marshes sequester carbon.';
    const second = 'Tidal 🧪 exchange drives recovery.';
    const displayText = `${first}\n\n${second}`;
    const firstLen = Array.from(first).length;
    const totalLen = Array.from(displayText).length;
    expect(firstLen).toBe(first.length - 1);

    const validAstral = adaptV2SpanFixture(displayText, [
      { finding_id: 'f-1', ordinal: 0, text: first, prose_span: [0, firstLen] },
      { finding_id: 'f-2', ordinal: 1, text: second, prose_span: [firstLen + 2, totalLen] },
    ]);
    expect(validAstral.value?.reportMode).toBe('v2');
    expect(validAstral.value?.reportView?.findings).toHaveLength(2);
    expect(validAstral.value?.reportView?.findings[1].proseSpan).toEqual([firstLen + 2, totalLen]);

    const validEmpty = adaptV2SpanFixture('', []);
    expect(validEmpty.value?.reportMode).toBe('v2');
    expect(validEmpty.value?.reportView?.displayText).toBe('');
    expect(validEmpty.value?.reportView?.findings).toEqual([]);

    const invalidCases = [
      adaptV2SpanFixture(displayText, [
        { finding_id: 'f-1', ordinal: 0, text: first, prose_span: [0, first.length] },
        { finding_id: 'f-2', ordinal: 1, text: second, prose_span: [first.length + 2, displayText.length] },
      ]),
      adaptV2SpanFixture(first, []),
      adaptV2SpanFixture(' ', []),
      adaptV2SpanFixture(first, [{ finding_id: 'f-1', ordinal: 0, text: first, prose_span: [0, 0] }]),
      adaptV2SpanFixture(displayText, [
        { finding_id: 'f-1', ordinal: 0, text: first, prose_span: [0, firstLen] },
      ]),
      adaptV2SpanFixture(`  ${first}`, [
        { finding_id: 'f-1', ordinal: 0, text: first, prose_span: [2, 2 + firstLen] },
      ]),
      adaptV2SpanFixture(`${first}  ${second}`, [
        { finding_id: 'f-1', ordinal: 0, text: first, prose_span: [0, firstLen] },
        { finding_id: 'f-2', ordinal: 1, text: second, prose_span: [firstLen + 2, totalLen] },
      ]),
      adaptV2SpanFixture(`${first}\n${second}`, [
        { finding_id: 'f-1', ordinal: 0, text: first, prose_span: [0, firstLen] },
        { finding_id: 'f-2', ordinal: 1, text: second, prose_span: [firstLen + 1, totalLen - 1] },
      ]),
      adaptV2SpanFixture('Finding one.', [
        { finding_id: 'f-1', ordinal: 0, text: 'Finding two.', prose_span: [0, 12] },
      ]),
    ];

    for (const invalid of invalidCases) {
      expect(invalid.value?.reportMode).toBe('unavailable');
      expect(invalid.value?.reportView).toBeNull();
    }
  });

  test('N5 fetchCitedPassageExcerpt sends citation_handle without caching and validates ownership', async () => {
    expect(CITATION_EXCERPT_TTL_MS).toBe(30_000);
    let calls = 0;
    const seenHandles: (string | undefined)[] = [];
    const adapter: AxiosAdapter = async (config) => {
      calls += 1;
      const params = (config.params ?? {}) as { citation_handle?: string };
      seenHandles.push(params.citation_handle);
      if (config.url === '/runs/run-n5/evidence/ev-99/excerpt' && params.citation_handle === 'cit:ok') {
        return buildAxiosResponse(config, {
          evidence_id: 'ev-99',
          run_id: 'run-n5',
          locator: 'page:4',
          content_sha256: 'c'.repeat(64),
          availability: 'available',
          excerpt: `Fresh passage call ${calls}`,
          citation_handle: 'cit:ok',
          excerpt_sha256: 'd'.repeat(64),
        });
      }
      if (config.url === '/runs/run-n5/evidence/ev-wrong/excerpt') {
        return buildAxiosResponse(config, {
          evidence_id: 'ev-other',
          run_id: 'run-other',
          locator: 'page:1',
          content_sha256: 'c'.repeat(64),
          availability: 'available',
          excerpt: 'Should be rejected',
          citation_handle: 'cit:wrong',
          excerpt_sha256: 'd'.repeat(64),
        });
      }
      if (config.url === '/runs/run-n5/evidence/ev-bad-excerpt-sha/excerpt') {
        return buildAxiosResponse(config, {
          evidence_id: 'ev-bad-excerpt-sha',
          run_id: 'run-n5',
          locator: 'page:1',
          content_sha256: 'c'.repeat(64),
          availability: 'available',
          excerpt: 'Should be withheld when excerpt_sha256 is malformed',
          citation_handle: 'cit:bad-sha',
          excerpt_sha256: 'not-a-sha256',
        });
      }
      if (config.url === '/runs/run-n5/evidence/ev-missing-excerpt-sha/excerpt') {
        return buildAxiosResponse(config, {
          evidence_id: 'ev-missing-excerpt-sha',
          run_id: 'run-n5',
          locator: 'page:1',
          content_sha256: 'c'.repeat(64),
          availability: 'available',
          excerpt: 'Should be withheld when excerpt_sha256 is missing',
          citation_handle: 'cit:missing-sha',
          excerpt_sha256: null,
        });
      }
      if (config.url === '/runs/run-n5/evidence/ev-bad-content-sha/excerpt') {
        return buildAxiosResponse(config, {
          evidence_id: 'ev-bad-content-sha',
          run_id: 'run-n5',
          locator: 'page:1',
          content_sha256: 'not-a-sha256',
          availability: 'available',
          excerpt: 'Should be withheld when content_sha256 is malformed',
          citation_handle: 'cit:bad-content-sha',
          excerpt_sha256: 'd'.repeat(64),
        });
      }
      throw buildAxiosStatusError(config, 404);
    };

    const first = await withMockApiAdapter(adapter, () =>
      fetchCitedPassageExcerpt({
        runId: 'run-n5',
        evidenceId: 'ev-99',
        citationHandle: 'cit:ok',
      }),
    );
    const second = await withMockApiAdapter(adapter, () =>
      fetchCitedPassageExcerpt({
        runId: 'run-n5',
        evidenceId: 'ev-99',
        citationHandle: 'cit:ok',
      }),
    );
    const mismatched = await withMockApiAdapter(adapter, () =>
      fetchCitedPassageExcerpt({
        runId: 'run-n5',
        evidenceId: 'ev-wrong',
        citationHandle: 'cit:wrong',
      }),
    );
    const badExcerptSha = await withMockApiAdapter(adapter, () =>
      fetchCitedPassageExcerpt({
        runId: 'run-n5',
        evidenceId: 'ev-bad-excerpt-sha',
        citationHandle: 'cit:bad-sha',
      }),
    );
    const missingExcerptSha = await withMockApiAdapter(adapter, () =>
      fetchCitedPassageExcerpt({
        runId: 'run-n5',
        evidenceId: 'ev-missing-excerpt-sha',
        citationHandle: 'cit:missing-sha',
      }),
    );
    const badContentSha = await withMockApiAdapter(adapter, () =>
      fetchCitedPassageExcerpt({
        runId: 'run-n5',
        evidenceId: 'ev-bad-content-sha',
        citationHandle: 'cit:bad-content-sha',
      }),
    );

    expect(calls).toBe(6);
    expect(seenHandles).toEqual([
      'cit:ok',
      'cit:ok',
      'cit:wrong',
      'cit:bad-sha',
      'cit:missing-sha',
      'cit:bad-content-sha',
    ]);
    expect(first.status).toBe('available');
    expect(first.excerpt).toBe('Fresh passage call 1');
    expect(second.status).toBe('available');
    expect(second.excerpt).toBe('Fresh passage call 2');
    expect(mismatched.status).toBe('unavailable');
    expect(mismatched.excerpt).toBeNull();
    expect(badExcerptSha.status).toBe('unavailable');
    expect(badExcerptSha.excerpt).toBeNull();
    expect(missingExcerptSha.status).toBe('unavailable');
    expect(missingExcerptSha.excerpt).toBeNull();
    expect(badContentSha.status).toBe('unavailable');
    expect(badContentSha.excerpt).toBeNull();

    // Also verify skipExcerptHydration performs zero /excerpt requests.
    let excerptCalls = 0;
    const evidenceAdapter: AxiosAdapter = async (config) => {
      if (config.url === '/runs/run-n5-meta/evidence') {
        return buildAxiosResponse(config, {
          run_id: 'run-n5-meta',
          items: [
            {
              evidence_id: 'ev-meta-1',
              source_type: 'search_result',
              source_uri: 'https://example.test/doc',
              locator: 'bytes:0-20',
              content_sha256: 'e'.repeat(64),
              trust: 'external_untrusted',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
          ],
          has_more: false,
          next_cursor: null,
        });
      }
      if (config.url?.endsWith('/excerpt')) {
        excerptCalls += 1;
      }
      throw buildAxiosStatusError(config, 404);
    };
    const metaResult = await withMockApiAdapter(evidenceAdapter, () =>
      fetchRunEvidence('run-n5-meta', undefined, { skipExcerptHydration: true }),
    );
    expect(metaResult.items).toHaveLength(1);
    expect(metaResult.items[0].excerpt).toBeNull();
    expect(metaResult.excerptHydrationSkipped).toBe(true);
    expect(excerptCalls).toBe(0);

    const terminalRun = adaptRun({
      run_id: 'run-n5-hydration-gate',
      status: 'completed',
      objective: 'Verify non-report fallback requires confirmed terminal artifacts.',
      workflow_id: 'literature-review',
      workflow_version: '2.0.0',
      routing_policy_version: '1.0.0',
      created_at: '2026-12-01T10:00:00Z',
      updated_at: '2026-12-01T10:01:00Z',
    }).value;
    const snapshotLegacyArtifact = adaptArtifact({
      artifact_id: 'art-snap-1',
      run_id: 'run-n5-hydration-gate',
      type: 'evidence_snapshot',
      schema_version: '1.0.0',
      workflow_id: 'literature-review',
      workflow_version: '2.0.0',
      status: 'final',
      content_sha256: '7'.repeat(64),
      content: { summary: 'Pre-terminal snapshot' },
      evidence_ids: [],
      claims: [],
    }).value;
    const legacyReportArtifact = adaptArtifact({
      artifact_id: 'art-report-1',
      run_id: 'run-n5-hydration-gate',
      type: 'research_report',
      schema_version: '1.0.0',
      workflow_id: 'literature-review',
      workflow_version: '2.0.0',
      status: 'final',
      content_sha256: '8'.repeat(64),
      report_status: 'legacy',
      content: { summary: 'Legacy report' },
      evidence_ids: [],
      claims: [],
    }).value;
    expect(snapshotLegacyArtifact).not.toBeNull();
    expect(legacyReportArtifact).not.toBeNull();
    expect(
      shouldSkipRunEvidenceExcerptHydration({
        run: terminalRun,
        artifacts: snapshotLegacyArtifact ? [snapshotLegacyArtifact] : [],
        artifactsConfirmedTerminal: false,
      }),
    ).toBe(true);
    expect(
      shouldSkipRunEvidenceExcerptHydration({
        run: terminalRun,
        artifacts: snapshotLegacyArtifact ? [snapshotLegacyArtifact] : [],
        artifactsConfirmedTerminal: true,
      }),
    ).toBe(false);
    expect(
      shouldSkipRunEvidenceExcerptHydration({
        run: terminalRun,
        artifacts: legacyReportArtifact ? [legacyReportArtifact] : [],
        artifactsConfirmedTerminal: false,
      }),
    ).toBe(false);

    // Also verify skipExcerptHydration skips seeded upload revalidation during refresh.
    let seededExcerptCalls = 0;
    const cachedUploadEvidence = adaptEvidenceCollection({
      run_id: 'run-n5-meta-seeded',
      items: [
        {
          evidence_id: 'ev-upload-1',
          source_type: 'uploaded_document',
          source_uri: 'upload://notes.txt',
          locator: 'bytes:0-20',
          content_sha256: 'f'.repeat(64),
          trust: 'user_supplied',
          acquired_at: '2026-12-01T10:00:10Z',
          availability: 'available',
          excerpt: 'Cached upload text',
        },
      ],
      has_more: false,
      next_cursor: null,
    });
    const staleCachedUpload: EvidenceCollectionContract = {
      ...cachedUploadEvidence,
      uploadExcerptReceivedAtById: {
        'ev-upload-1': { monotonicMs: 0, wallMs: 0 },
      },
    };
    const delayedSeededAdapter: AxiosAdapter = async (config) => {
      if (config.url === '/runs/run-n5-meta-seeded/evidence') {
        await new Promise((resolve) => setTimeout(resolve, 400));
        return buildAxiosResponse(config, {
          run_id: 'run-n5-meta-seeded',
          items: [
            {
              evidence_id: 'ev-upload-1',
              source_type: 'uploaded_document',
              source_uri: 'upload://notes.txt',
              locator: 'bytes:0-20',
              content_sha256: 'f'.repeat(64),
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
          ],
          has_more: false,
          next_cursor: null,
        });
      }
      if (config.url?.endsWith('/excerpt')) {
        seededExcerptCalls += 1;
        return buildAxiosResponse(config, {
          evidence_id: 'ev-upload-1',
          availability: 'available',
          excerpt: 'Unexpected seeded upload excerpt',
        });
      }
      throw buildAxiosStatusError(config, 404);
    };
    const seededMetaResult = await withMockApiAdapter(delayedSeededAdapter, () =>
      fetchRunEvidence('run-n5-meta-seeded', undefined, {
        skipExcerptHydration: true,
        cachedEvidence: staleCachedUpload,
      }),
    );
    expect(seededMetaResult.items).toHaveLength(1);
    expect(seededMetaResult.items[0].excerpt).toBeNull();
    expect(seededExcerptCalls).toBe(0);
  });

  test('N5 metadata-only evidence maps source_status available without unknown warning', async () => {
    const result = await withMockApiAdapter(
      async (config) => {
        if (config.url === '/runs/run-n5-meta-status/evidence') {
          return buildAxiosResponse(config, {
            run_id: 'run-n5-meta-status',
            items: [
              {
                evidence_id: 'ev-avail',
                source_type: 'search_result',
                source_uri: 'https://example.test/avail',
                locator: 'section:1',
                content_sha256: '1'.repeat(64),
                trust: 'external_untrusted',
                acquired_at: '2026-12-01T10:00:10Z',
                source_status: 'available',
              },
              {
                evidence_id: 'ev-partial',
                source_type: 'search_result',
                source_uri: 'https://example.test/partial',
                locator: 'section:2',
                content_sha256: '2'.repeat(64),
                trust: 'external_untrusted',
                acquired_at: '2026-12-01T10:00:11Z',
                source_status: 'partial',
              },
              {
                evidence_id: 'ev-upload-avail',
                source_type: 'uploaded_document',
                source_uri: 'upload://notes.txt',
                locator: 'section:4',
                content_sha256: '4'.repeat(64),
                trust: 'user_supplied',
                acquired_at: '2026-12-01T10:00:13Z',
                source_status: 'available',
              },
              {
                evidence_id: 'ev-purged',
                source_type: 'uploaded_document',
                source_uri: 'upload://purged.txt',
                locator: 'section:3',
                content_sha256: '3'.repeat(64),
                trust: 'user_supplied',
                acquired_at: '2026-12-01T10:00:12Z',
                source_status: 'source_purged',
              },
            ],
            has_more: false,
            next_cursor: null,
          });
        }
        throw buildAxiosStatusError(config, 404);
      },
      () => fetchRunEvidence('run-n5-meta-status', undefined, { skipExcerptHydration: true }),
    );
    expect(result.presentation.state).toBe('ready');
    expect(result.presentation.issues).toEqual([]);
    expect(result.items.map((i) => ({ id: i.id, availability: i.availability, raw: i.rawAvailability }))).toEqual([
      { id: 'ev-avail', availability: 'available', raw: null },
      { id: 'ev-partial', availability: 'partial', raw: null },
      { id: 'ev-upload-avail', availability: 'available', raw: null },
      { id: 'ev-purged', availability: 'unavailable', raw: 'source_purged' },
    ]);
  });

  test('N8 run history follows next_cursor across 51 runs without duplicates and handles cursor errors locally', async () => {
    const requestedCursors: (string | undefined)[] = [];
    const seenLocalErrorFlags: boolean[] = [];

    await withMockApiAdapter(
      async (config) => {
        if (config.url !== '/runs') {
          throw buildAxiosStatusError(config, 404);
        }
        const params = (config.params ?? {}) as Record<string, unknown>;
        const cursor = typeof params.cursor === 'string' ? params.cursor : undefined;
        requestedCursors.push(cursor);
        seenLocalErrorFlags.push(Boolean(config.handleErrorLocally));

        if (cursor === undefined) {
          return buildAxiosResponse(config, {
            items: Array.from({ length: 50 }, (_, idx) => makeRun(51 - idx)),
            next_cursor: 'cursor-page-2',
          });
        }
        if (cursor === 'cursor-page-2') {
          return buildAxiosResponse(config, {
            items: [makeRun(1)],
            next_cursor: null,
          });
        }
        if (cursor === 'cursor-error') {
          throw buildAxiosStatusError(config, 503);
        }
        throw buildAxiosStatusError(config, 400);
      },
      async () => {
        const page1 = await fetchRuns();
        expect(page1.items).toHaveLength(50);
        expect(page1.hasMore).toBe(true);
        expect(page1.nextCursor).toBe('cursor-page-2');
        expect(page1.presentation.issues).toEqual([]);

        const page2 = await fetchRuns({ cursor: page1.nextCursor ?? undefined });
        expect(page2.items).toHaveLength(1);
        expect(page2.items[0]?.id).toBe('run-n8-history-01');
        expect(page2.hasMore).toBeUndefined();
        expect(page2.nextCursor).toBeUndefined();

        const combinedIds = [...page1.items, ...page2.items].map((run) => run.id);
        expect(new Set(combinedIds).size).toBe(51);

        await expect(fetchRuns({ cursor: 'cursor-error' })).rejects.toMatchObject({
          response: { status: 503 },
        });
      },
    );

    expect(requestedCursors).toEqual([undefined, 'cursor-page-2', 'cursor-error']);
    expect(seenLocalErrorFlags).toEqual([true, true, true]);
  });
});
