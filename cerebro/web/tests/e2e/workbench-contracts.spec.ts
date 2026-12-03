import { expect, test } from '@playwright/test';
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
  evidenceRefetchInterval,
  expireStaleUploadEvidence,
  nextUploadEvidenceDeadline,
  nextUploadEvidenceRemainingMs,
  runRefetchInterval,
  runsRefetchInterval,
  subresourceRefetchInterval,
  UPLOAD_EVIDENCE_FRESHNESS_TTL_MS,
  UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS,
} from '../../src/api/runs';
import {
  availableEvidenceFixture,
  malformedRunFixture,
  mixedSupportArtifactFixture,
  partialRunFixture,
  unavailableEvidenceFixture,
  workbenchContractFixtures,
} from './fixtures/workbench-contract-fixtures';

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

  test('preserves elapsed age across backward wall-clock rollbacks followed by sleep while keeping per-upload deadlines', () => {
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

    const batch = {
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

    // Wall clock rolls back 5 minutes while awake (+1s monotonic).
    const afterRollback = advanceUploadClock(t40, { monotonicMs: 42_000, wallMs: 741_000 });
    expect(afterRollback.elapsedMs).toBe(42_000);
    expect(
      expireStaleUploadEvidence(batch, {
        monotonicMs: afterRollback.elapsedMs,
        wallMs: afterRollback.lastWallMs,
      }),
    ).toBe(batch);

    // Laptop sleeps 25s (monotonic paused at 42_000, wall advances +25_000 from rolled-back base):
    // early upload has 42s + 25s = 67s >= 60s and expires; late upload has 2s + 25s = 27s and stays live.
    const afterFirstSleep = advanceUploadClock(afterRollback, {
      monotonicMs: 42_000,
      wallMs: 766_000,
    });
    expect(afterFirstSleep.elapsedMs).toBe(67_000);
    const expiredEarly = expireStaleUploadEvidence(batch, {
      monotonicMs: afterFirstSleep.elapsedMs,
      wallMs: afterFirstSleep.lastWallMs,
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
        monotonicMs: afterFirstSleep.elapsedMs,
        wallMs: afterFirstSleep.lastWallMs,
      }),
    ).toBe(34_000);

    // Another 35s sleep (monotonic still paused) pushes late upload to 62s >= 60s.
    const afterSecondSleep = advanceUploadClock(afterFirstSleep, {
      monotonicMs: 42_000,
      wallMs: 801_000,
    });
    expect(afterSecondSleep.elapsedMs).toBe(102_000);
    const expiredLate = expireStaleUploadEvidence(expiredEarly, {
      monotonicMs: afterSecondSleep.elapsedMs,
      wallMs: afterSecondSleep.lastWallMs,
    });
    expect(expiredLate.items[1]).toMatchObject({
      id: 'ev-upload-late',
      availability: 'unavailable',
      excerpt: null,
    });

    // Normal monotonic expiry after a 5m rollback with no sleep still fires at 60s.
    const monoT0 = advanceUploadClock(null, { monotonicMs: 5_000, wallMs: 2_000_000 });
    const monoRollback = advanceUploadClock(monoT0, { monotonicMs: 25_000, wallMs: 1_720_000 });
    const monoT60 = advanceUploadClock(monoRollback, { monotonicMs: 65_000, wallMs: 1_760_000 });
    expect(monoT60.elapsedMs - monoT0.elapsedMs).toBe(60_000);
  });
});
