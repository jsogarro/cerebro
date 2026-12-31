import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';
import { installRunDetailContractApi, type RunDetailScenario } from './helpers/run-detail-contract-api';
import { finishRuntime, observeRuntime } from './helpers/runtime-observer';

const routeFor = (scenario: RunDetailScenario) => `/app/runs/run-detail-${scenario}`;

function createDeferred(): { promise: Promise<void>; resolve: () => void } {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

function releaseGateBatch(gates: Map<string, () => void>): void {
  const batch = Array.from(gates.entries());
  for (const [key] of batch) gates.delete(key);
  for (const [, release] of batch) release();
}

function buildUploadRunStaticResponses(runId: string, objective: string): Record<string, unknown> {
  const runPayload = {
    run_id: runId,
    status: 'completed',
    dry_run: true,
    objective,
    workflow_id: 'literature-review',
    workflow_version: '1.0.0',
    routing_policy_version: '1.0.0',
    created_at: '2026-12-01T10:00:00Z',
    updated_at: '2026-12-01T10:01:00Z',
    started_at: '2026-12-01T10:00:01Z',
    completed_at: '2026-12-01T10:01:00Z',
  };
  return {
    '/runs': { items: [runPayload] },
    [`/runs/${runId}`]: runPayload,
    [`/runs/${runId}/tasks`]: { run_id: runId, items: [], has_more: false, next_cursor: null },
    [`/runs/${runId}/event-history`]: { run_id: runId, items: [], has_more: false, next_cursor: null },
    [`/runs/${runId}/artifacts`]: { run_id: runId, items: [], has_more: false, next_cursor: null },
    [`/runs/${runId}/evaluations`]: {
      run_id: runId,
      items: [],
      evaluator_states: [],
      claim_supports: [],
    },
  };
}

function fulfillJson(
  route: { fulfill: (opts: Record<string, unknown>) => Promise<void> },
  body: unknown,
): Promise<void> {
  return route.fulfill({
    status: 200,
    contentType: 'application/json',
    body: JSON.stringify(body),
  });
}

async function installUploadRevalidationRoutes(
  page: Parameters<typeof installRunDetailContractApi>[0],
  config: {
    runId: string;
    evidenceId: string;
    contentSha256: string;
    objective: string;
    sourceUri: string;
    locator: string;
    getExcerptResponse: () => { status: number; body: Record<string, unknown> };
  },
): Promise<{ getCounts: () => { evidence: number; excerpt: number } }> {
  let evidence = 0;
  let excerpt = 0;
  const staticResponses = buildUploadRunStaticResponses(config.runId, config.objective);
  await page.route('**/api/v1/runs**', async (route) => {
    const path = new URL(route.request().url()).pathname.replace('/api/v1', '');
    if (path in staticResponses) {
      await fulfillJson(route, staticResponses[path]);
      return;
    }
    if (path === `/runs/${config.runId}/evidence`) {
      evidence += 1;
      await fulfillJson(route, {
        run_id: config.runId,
        items: [
          {
            evidence_id: config.evidenceId,
            source_type: 'uploaded_document',
            source_uri: config.sourceUri,
            locator: config.locator,
            content_sha256: config.contentSha256,
            trust: 'user_supplied',
            acquired_at: '2026-12-01T10:00:10Z',
            source_status: 'available',
          },
        ],
        next_cursor: null,
        has_more: false,
      });
      return;
    }
    if (path === `/runs/${config.runId}/evidence/${config.evidenceId}/excerpt`) {
      excerpt += 1;
      const response = config.getExcerptResponse();
      await route.fulfill({
        status: response.status,
        contentType: 'application/json',
        body: JSON.stringify(response.body),
      });
      return;
    }
    await route.fulfill({ status: 404, body: '{}' });
  });
  return { getCounts: () => ({ evidence, excerpt }) };
}

interface DualUploadItemConfig {
  evidenceId: string;
  contentSha256: string;
  sourceUri: string;
  locator: string;
  getSourceStatus?: (evidenceFetchCount: number) => 'available' | 'source_purged';
  getExcerpt?: (fetchCount: number) => Promise<string | null> | string | null;
  getExcerptResponse?: (
    fetchCount: number,
  ) =>
    | Promise<{ status: number; body: Record<string, unknown> }>
    | { status: number; body: Record<string, unknown> };
}

async function installDualUploadRevalidationRoutes(
  page: Parameters<typeof installRunDetailContractApi>[0],
  config: {
    runId: string;
    objective: string;
    uploads: readonly [DualUploadItemConfig, DualUploadItemConfig];
  },
): Promise<{ getCounts: () => { evidence: number; excerpts: Record<string, number> } }> {
  let evidence = 0;
  const excerpts: Record<string, number> = {
    [config.uploads[0].evidenceId]: 0,
    [config.uploads[1].evidenceId]: 0,
  };
  const staticResponses = buildUploadRunStaticResponses(config.runId, config.objective);
  const byPath = new Map(
    config.uploads.map((upload) => [
      `/runs/${config.runId}/evidence/${upload.evidenceId}/excerpt`,
      upload,
    ]),
  );

  await page.route('**/api/v1/runs**', async (route) => {
    const path = new URL(route.request().url()).pathname.replace('/api/v1', '');
    if (path in staticResponses) {
      await fulfillJson(route, staticResponses[path]);
      return;
    }
    if (path === `/runs/${config.runId}/evidence`) {
      evidence += 1;
      await fulfillJson(route, {
        run_id: config.runId,
        items: config.uploads.map((upload, index) => ({
          evidence_id: upload.evidenceId,
          source_type: 'uploaded_document',
          source_uri: upload.sourceUri,
          locator: upload.locator,
          content_sha256: upload.contentSha256,
          trust: 'user_supplied',
          acquired_at: `2026-12-01T10:00:1${index}Z`,
          source_status: upload.getSourceStatus?.(evidence) ?? 'available',
        })),
        next_cursor: null,
        has_more: false,
      });
      return;
    }
    const upload = byPath.get(path);
    if (upload) {
      const count = (excerpts[upload.evidenceId] ?? 0) + 1;
      excerpts[upload.evidenceId] = count;
      if (upload.getExcerptResponse) {
        const response = await upload.getExcerptResponse(count);
        await route.fulfill({
          status: response.status,
          contentType: 'application/json',
          body: JSON.stringify(response.body),
        });
        return;
      }
      const excerpt = upload.getExcerpt ? await upload.getExcerpt(count) : null;
      await fulfillJson(route, {
        evidence_id: upload.evidenceId,
        run_id: config.runId,
        locator: upload.locator,
        content_sha256: upload.contentSha256,
        availability: excerpt === null ? 'unavailable' : 'available',
        excerpt,
      });
      return;
    }
    await route.fulfill({ status: 404, body: '{}' });
  });

  return { getCounts: () => ({ evidence, excerpts: { ...excerpts } }) };
}

type PlaywrightPage = Parameters<typeof installRunDetailContractApi>[0];
type PlaywrightRoute = Parameters<Parameters<PlaywrightPage['route']>[1]>[0];

async function pauseClockAtFutureTick(page: PlaywrightPage, bufferMs = 1_000): Promise<number> {
  const now = await page.evaluate(() => Date.now());
  const pauseTarget = now + bufferMs;
  await page.clock.pauseAt(pauseTarget);
  return pauseTarget;
}

async function installRunApiRouter(
  page: PlaywrightPage,
  config: {
    runId: string;
    objective: string;
    onEvidence: (route: PlaywrightRoute) => Promise<void>;
    onExcerpt?: (route: PlaywrightRoute, evidenceId: string) => Promise<void>;
    onArtifacts?: (route: PlaywrightRoute) => Promise<void>;
  },
): Promise<void> {
  const staticResponses = buildUploadRunStaticResponses(config.runId, config.objective);
  await page.route('**/api/v1/runs**', async (route) => {
    const path = new URL(route.request().url()).pathname.replace('/api/v1', '');
    if (path === `/runs/${config.runId}/artifacts` && config.onArtifacts !== undefined) {
      await config.onArtifacts(route);
      return;
    }
    if (path in staticResponses) {
      await fulfillJson(route, staticResponses[path]);
      return;
    }
    if (path === `/runs/${config.runId}/evidence`) {
      await config.onEvidence(route);
      return;
    }
    const evidenceId = /^\/runs\/[^/]+\/evidence\/([^/]+)\/excerpt$/.exec(path)?.[1];
    if (evidenceId !== undefined && config.onExcerpt !== undefined) {
      await config.onExcerpt(route, evidenceId);
      return;
    }
    await route.fulfill({ status: 404, body: '{}' });
  });
}

function buildSearchBlockerItem(id: string, index: number, shaChar: string): Record<string, unknown> {
  return {
    evidence_id: id,
    source_type: 'search_result',
    source_uri: `https://example.org/blocker/${id}`,
    locator: 'char:0-20',
    content_sha256: `${String(index + 10).padStart(2, '0')}${shaChar.repeat(62)}`,
    trust: 'external',
    acquired_at: '2026-12-01T10:00:11Z',
    source_status: 'available',
  };
}

async function installStaggeredUploadRoutes(
  page: PlaywrightPage,
  config: {
    runId: string;
    objective: string;
    early: DualUploadItemConfig;
    late: DualUploadItemConfig;
    staggerOnWaves: readonly number[];
  },
): Promise<{
  waitForEarlyWave: (wave: number) => Promise<void>;
  releaseEarlyWave: (wave: number) => void;
  getCounts: () => { evidence: number; excerpts: Record<string, number> };
}> {
  const blockerIds = ['ev-stagger-b1', 'ev-stagger-b2', 'ev-stagger-b3'];
  const staggerWaves = new Set(config.staggerOnWaves);
  let evidence = 0;
  const excerpts: Record<string, number> = {
    [config.early.evidenceId]: 0,
    [config.late.evidenceId]: 0,
  };
  const waveGates = new Map<number, Map<string, () => void>>();
  const ensureWave = (wave: number) => {
    let map = waveGates.get(wave);
    if (map === undefined) {
      map = new Map<string, () => void>();
      waveGates.set(wave, map);
    }
    return map;
  };
  const holdForWave = async (wave: number, id: string) => {
    const gate = createDeferred();
    ensureWave(wave).set(id, gate.resolve);
    await gate.promise;
  };
  const fulfillUploadItem = async (
    route: PlaywrightRoute,
    upload: DualUploadItemConfig,
    count: number,
  ) => {
    const excerpt = upload.getExcerpt ? await upload.getExcerpt(count) : null;
    await fulfillJson(route, {
      evidence_id: upload.evidenceId,
      run_id: config.runId,
      locator: upload.locator,
      content_sha256: upload.contentSha256,
      availability: excerpt === null ? 'unavailable' : 'available',
      excerpt,
    });
  };

  await installRunApiRouter(page, {
    runId: config.runId,
    objective: config.objective,
    onEvidence: async (route) => {
      evidence += 1;
      await fulfillJson(route, {
        run_id: config.runId,
        items: [
          {
            evidence_id: config.early.evidenceId,
            source_type: 'uploaded_document',
            source_uri: config.early.sourceUri,
            locator: config.early.locator,
            content_sha256: config.early.contentSha256,
            trust: 'user_supplied',
            acquired_at: '2026-12-01T10:00:10Z',
            source_status: config.early.getSourceStatus?.(evidence) ?? 'available',
          },
          ...blockerIds.map((id, idx) => buildSearchBlockerItem(id, idx, 'b')),
          {
            evidence_id: config.late.evidenceId,
            source_type: 'uploaded_document',
            source_uri: config.late.sourceUri,
            locator: config.late.locator,
            content_sha256: config.late.contentSha256,
            trust: 'user_supplied',
            acquired_at: '2026-12-01T10:00:15Z',
            source_status: config.late.getSourceStatus?.(evidence) ?? 'available',
          },
        ],
        next_cursor: null,
        has_more: false,
      });
    },
    onExcerpt: async (route, evidenceId) => {
      const count = (excerpts[evidenceId] ?? 0) + 1;
      excerpts[evidenceId] = count;
      if (evidenceId === config.early.evidenceId) {
        if (staggerWaves.has(count)) await holdForWave(count, evidenceId);
        await fulfillUploadItem(route, config.early, count);
        return;
      }
      if (blockerIds.includes(evidenceId)) {
        if (staggerWaves.has(count)) await holdForWave(count, evidenceId);
        await fulfillJson(route, {
          evidence_id: evidenceId,
          run_id: config.runId,
          locator: 'char:0-20',
          content_sha256: 'b'.repeat(64),
          availability: 'unavailable',
          excerpt: null,
        });
        return;
      }
      if (evidenceId === config.late.evidenceId) {
        await fulfillUploadItem(route, config.late, count);
        return;
      }
      await route.fulfill({ status: 404, body: '{}' });
    },
  });

  return {
    waitForEarlyWave: async (wave: number) => {
      await expect.poll(() => ensureWave(wave).size).toBe(4);
    },
    releaseEarlyWave: (wave: number) => {
      for (const resolve of ensureWave(wave).values()) resolve();
    },
    getCounts: () => ({ evidence, excerpts: { ...excerpts } }),
  };
}

async function installWaveBackedUploadRoutes(
  page: PlaywrightPage,
  config: {
    runId: string;
    objective: string;
    first: DualUploadItemConfig;
    second: DualUploadItemConfig;
    waveCount: number;
  },
): Promise<{
  advanceWaves: (startWave: number, count: number, stepMs?: number) => Promise<void>;
  getCounts: () => { evidence: number; excerpts: Record<string, number> };
}> {
  const waves = Array.from({ length: config.waveCount }, (unusedWave, waveIdx) => {
    void unusedWave;
    return Array.from({ length: 4 }, (unusedSlot, slotIdx) => {
      void unusedSlot;
      return `ev-wave-${waveIdx + 1}-s${slotIdx + 1}`;
    });
  });
  const allBlockerIds = waves.flat();
  let evidence = 0;
  const excerpts: Record<string, number> = {
    [config.first.evidenceId]: 0,
    [config.second.evidenceId]: 0,
  };
  const wave2Gates = new Map<string, () => void>();
  const uploadById = new Map<string, DualUploadItemConfig>([
    [config.first.evidenceId, config.first],
    [config.second.evidenceId, config.second],
  ]);

  const fulfillUpload = async (
    route: PlaywrightRoute,
    upload: DualUploadItemConfig,
    count: number,
  ) => {
    if (upload.getExcerptResponse) {
      const response = await upload.getExcerptResponse(count);
      await route.fulfill({
        status: response.status,
        contentType: 'application/json',
        body: JSON.stringify(response.body),
      });
      return;
    }
    const excerpt = upload.getExcerpt ? await upload.getExcerpt(count) : null;
    await fulfillJson(route, {
      evidence_id: upload.evidenceId,
      run_id: config.runId,
      locator: upload.locator,
      content_sha256: upload.contentSha256,
      availability: excerpt === null ? 'unavailable' : 'available',
      excerpt,
    });
  };

  await installRunApiRouter(page, {
    runId: config.runId,
    objective: config.objective,
    onEvidence: async (route) => {
      evidence += 1;
      await fulfillJson(route, {
        run_id: config.runId,
        items: [
          {
            evidence_id: config.first.evidenceId,
            source_type: 'uploaded_document',
            source_uri: config.first.sourceUri,
            locator: config.first.locator,
            content_sha256: config.first.contentSha256,
            trust: 'user_supplied',
            acquired_at: '2026-12-01T10:00:10Z',
            source_status: config.first.getSourceStatus?.(evidence) ?? 'available',
          },
          ...allBlockerIds.map((id, idx) => buildSearchBlockerItem(id, idx, 'c')),
          {
            evidence_id: config.second.evidenceId,
            source_type: 'uploaded_document',
            source_uri: config.second.sourceUri,
            locator: config.second.locator,
            content_sha256: config.second.contentSha256,
            trust: 'user_supplied',
            acquired_at: '2026-12-01T10:00:15Z',
            source_status: config.second.getSourceStatus?.(evidence) ?? 'available',
          },
        ],
        next_cursor: null,
        has_more: false,
      });
    },
    onExcerpt: async (route, evidenceId) => {
      const count = (excerpts[evidenceId] ?? 0) + 1;
      excerpts[evidenceId] = count;
      const upload = uploadById.get(evidenceId);
      if (upload !== undefined) {
        await fulfillUpload(route, upload, count);
        return;
      }
      if (count === 2) {
        const gate = createDeferred();
        wave2Gates.set(evidenceId, gate.resolve);
        await gate.promise;
      }
      await fulfillJson(route, {
        evidence_id: evidenceId,
        run_id: config.runId,
        locator: 'char:0-20',
        content_sha256: 'c'.repeat(64),
        availability: 'unavailable',
        excerpt: null,
      });
    },
  });

  return {
    advanceWaves: async (startWave: number, count: number, stepMs = 10_000) => {
      for (let offset = 0; offset < count; offset += 1) {
        const wave = waves[startWave + offset];
        if (wave === undefined) throw new Error('Missing blocker wave');
        for (const id of wave) {
          await expect.poll(() => wave2Gates.has(id)).toBe(true);
        }
        await page.clock.runFor(stepMs);
        for (const id of wave) {
          wave2Gates.get(id)?.();
        }
      }
    },
    getCounts: () => ({ evidence, excerpts: { ...excerpts } }),
  };
}

test.describe('inspectable run detail', () => {
  test('makes the structured artifact the primary reading surface and keeps fixture context persistent', async ({ page }) => {
    await installRunDetailContractApi(page, 'completed');
    await page.goto(routeFor('completed'));

    const overview = page.getByRole('heading', { name: 'Run overview and configuration' });
    const artifact = page.getByRole('heading', { name: 'Research artifact', exact: true });
    await expect(overview).toBeVisible();
    await expect(artifact).toBeVisible();
    expect(await overview.evaluate((node) => node.getBoundingClientRect().top)).toBeLessThan(
      await artifact.evaluate((node) => node.getBoundingClientRect().top),
    );
    await expect(page.getByRole('heading', { name: 'An inspectable dossier of invented archive labels' })).toBeVisible();
    await expect(page.getByText('Controlled fixture context')).toHaveCount(2);
    await expect(page.getByText('Claims and support')).toBeVisible();
    for (const status of ['Supported', 'Partially supported', 'Disputed', 'Unsupported']) {
      await expect(page.getByText(status, { exact: true })).toBeVisible();
    }
  });

  test('moves focus to the exact cited excerpt, announces transfer, and returns coherently', async ({ page }) => {
    await installRunDetailContractApi(page, 'completed');
    await page.goto(routeFor('completed'));

    const supportedClaim = page.locator('.run-claim').filter({
      hasText: 'ALPHA belongs to the invented copper collection.',
    });
    const citation = supportedClaim.getByRole('button', { name: 'Inspect exact evidence 1' });
    await citation.focus();
    await page.keyboard.press('Enter');

    const excerpt = page.getByRole('blockquote', {
      name: /Exact evidence excerpt from Invented archive record ALPHA/,
    });
    await expect(excerpt).toBeFocused();
    await expect(excerpt).toContainText('Archive label ALPHA belongs to the invented copper collection.');
    await expect(page.locator('[aria-live="polite"]')).toContainText('Focused exact evidence excerpt');
    await expect(excerpt.locator('xpath=ancestor::article[1]')).toHaveClass(/run-evidence-record-selected/);

    await page.getByRole('button', { name: 'Return to claim' }).click();
    await expect(citation).toBeFocused();
    await expect(page.locator('[aria-live="polite"]')).toContainText('Returned to claim');
  });

  test('explains unsupported and absent excerpts without linking nowhere', async ({ page }) => {
    await installRunDetailContractApi(page, 'completed');
    await page.goto(routeFor('completed'));

    const unsupported = page.locator('.run-claim').filter({
      hasText: 'GAMMA belongs to an invented collection.',
    });
    await expect(unsupported).toContainText('No fixture record or excerpt for GAMMA was supplied.');
    await expect(unsupported).toContainText('No evidence is linked; there is no citation target to inspect.');
    await expect(unsupported.getByRole('button', { name: /Inspect exact evidence/ })).toHaveCount(0);

    const partial = page.locator('.run-claim').filter({
      hasText: 'ALPHA and BETA both belong to named invented collections.',
    });
    await expect(partial).toContainText('1 linked evidence record cannot provide an exact excerpt.');
  });

  test('does not hide valid subresources when optional run summary references are omitted', async ({
    page,
  }) => {
    await installRunDetailContractApi(page, 'omitted-summary-references');
    await page.goto(routeFor('omitted-summary-references'));

    await expect(
      page.getByRole('heading', {
        name: 'An inspectable dossier of invented archive labels',
      }),
    ).toBeVisible();
    await expect(page.getByText('fixture-grounding-auditor')).toBeVisible();
    await expect(
      page.getByText('Some artifact records failed run-integrity checks.'),
    ).toHaveCount(0);
  });

  test('quarantines subresources when reported summary references are malformed', async ({
    page,
  }) => {
    await installRunDetailContractApi(page, 'malformed-summary-references');
    await page.goto(routeFor('malformed-summary-references'));

    await expect(
      page.getByRole('heading', { name: 'An inspectable dossier of invented archive labels' }),
    ).toHaveCount(0);
    await expect(page.getByText('fixture-grounding-auditor')).toHaveCount(0);
    await expect(page.getByText(/artifact_ids contains one or more malformed references/)).toBeVisible();
    await expect(page.getByText(/evaluation_ids contains one or more malformed references/)).toBeVisible();
  });

  test('downgrades positive support when a referenced evidence record is missing', async ({
    page,
  }) => {
    await installRunDetailContractApi(page, 'missing-claim-evidence');
    await page.goto(routeFor('missing-claim-evidence'));

    const supportedClaim = page.locator('.run-claim').filter({
      hasText: 'ALPHA belongs to the invented copper collection.',
    });
    await expect(supportedClaim.getByText(/Unknown support/)).toBeVisible();
    await expect(supportedClaim).toContainText(
      'reported support cannot be independently verified',
    );
    await expect(
      page.getByText(/Claim claim-detail-supported references missing evidence evidence-detail-alpha/),
    ).toBeVisible();
  });

  test('downgrades supported claims whose referenced evidence is unavailable', async ({
    page,
  }) => {
    await installRunDetailContractApi(page, 'unavailable-supported-evidence');
    await page.goto(routeFor('unavailable-supported-evidence'));

    const supportedClaim = page.locator('.run-claim').filter({
      hasText: 'ALPHA belongs to the invented copper collection.',
    });
    await expect(supportedClaim.getByText(/Unknown support/)).toBeVisible();
    await expect(supportedClaim).toContainText(
      'not available for independent verification',
    );
    await expect(
      page.getByText(/Claim claim-detail-supported references evidence evidence-detail-beta, but its availability is unavailable/),
    ).toBeVisible();
  });

  test('keeps returned evidence independently inspectable when no artifact can be rendered', async ({ page }) => {
    await installRunDetailContractApi(page, 'evidence-only');
    await page.goto(routeFor('evidence-only'));
    await expect(page.getByRole('heading', { name: 'No artifacts have been recorded' })).toBeVisible();
    await expect(page.getByRole('heading', { name: 'Exact evidence' })).toBeVisible();
    await expect(page.getByRole('blockquote', {
      name: /Exact evidence excerpt from Invented archive record ALPHA/,
    })).toBeVisible();
  });

  for (const scenario of ['evidence-unavailable', 'evidence-malformed'] as const) {
    test(`does not recast ${scenario.replace('evidence-', '')} evidence as authoritative absence`, async ({ page }) => {
      await installRunDetailContractApi(page, scenario);
      await page.goto(routeFor(scenario));
      await expect(page.getByRole('heading', { name: 'An inspectable dossier of invented archive labels' })).toBeVisible();
      await expect(page.getByText(`Evidence inspection is ${scenario === 'evidence-unavailable' ? 'unavailable' : 'malformed'}; citation targets cannot be resolved yet.`).first()).toBeVisible();
      await expect(page.getByText('No evidence records were returned.')).toHaveCount(0);
      await expect(page.getByText('No evidence is linked; there is no citation target to inspect.')).toHaveCount(0);
      await expect(page.getByText(/references missing evidence/)).toHaveCount(0);
      await expect(page.getByText(/reported support cannot be independently verified/)).toHaveCount(0);
    });
  }

  test('keeps evidence loading distinct until the contract resolves', async ({ page }) => {
    const api = await installRunDetailContractApi(page, 'evidence-loading');
    await page.goto(routeFor('evidence-loading'));
    await expect(page.getByText('Evidence inspection is loading; citation targets cannot be resolved yet.').first()).toBeVisible();
    await expect(page.getByText('No evidence records were returned.')).toHaveCount(0);
    api.releaseEvidence();
    await expect(page.getByRole('button', { name: 'Inspect exact evidence 1' }).first()).toBeVisible();
  });

  test('renders the ordered task/event research log with attempts, degradation, failure detail, and collapsed traces', async ({ page }) => {
    await installRunDetailContractApi(page, 'failed');
    await page.goto(routeFor('failed'));

    await expect(page.getByRole('heading', { name: 'Ordered research log' })).toBeVisible();
    await expect(page.getByText('Attempt 3')).toBeVisible();
    await expect(page.getByText('The test-only validator rejected a deliberately malformed fixture record.')).toBeVisible();
    await expect(page.getByText('Controlled fixture execution started.')).toBeVisible();
    const traceDetail = page.getByText('Trace and event metadata').first();
    await expect(traceDetail).toBeVisible();
    expect(await traceDetail.evaluate((node) => (node.parentElement as HTMLDetailsElement).open)).toBe(false);
    await expect(page.getByText('trace-test-only-detail').first()).toBeHidden();
  });

  test('shows evaluation identity, type, version, severity, explanation, references, and operational origins', async ({ page }) => {
    await installRunDetailContractApi(page, 'completed');
    await page.goto(routeFor('completed'));

    await expect(page.getByText('fixture-grounding-auditor')).toBeVisible();
    await expect(page.getByText('vtest-v5')).toBeVisible();
    await expect(page.getByText('Evaluator · deterministic')).toBeVisible();
    await expect(page.getByText('warning · severity warning')).toBeVisible();
    await expect(page.getByText('Supported claims have exact excerpts; the BETA evidence gap remains explicit.')).toBeVisible();
    const evaluationRecord = page.getByText('fixture-grounding-auditor').locator('xpath=ancestor::article[1]');
    await expect(evaluationRecord.getByText('artifact-detail-fixture')).toBeVisible();

    const ledger = page.getByRole('heading', { name: 'Provider and cost ledger' }).locator('xpath=ancestor::section[1]');
    await expect(ledger.getByText('contract-fixture-provider')).toBeVisible();
    await expect(ledger.getByText('fixture-research-synthesis')).toBeVisible();
    await expect(ledger.locator('.workbench-provenance-fixture')).toHaveCount(10);
    await expect(page.getByText('Prompts, policy, and developer metadata')).toBeVisible();
    await expect(page.getByText(/TEST ONLY: classify invented labels/)).toBeHidden();
  });

  test('never defaults unavailable operational values to zero', async ({ page }) => {
    await installRunDetailContractApi(page, 'cancelled');
    await page.goto(routeFor('cancelled'));

    const ledgerSection = page.getByRole('heading', { name: 'Provider and cost ledger' }).locator('xpath=..');
    await expect(ledgerSection.getByText('Not available')).toHaveCount(10);
    await expect(ledgerSection.locator('.workbench-provenance-unavailable')).toHaveCount(10);
    await expect(ledgerSection).not.toContainText('$0');
    await expect(ledgerSection).not.toContainText('0 USD');
  });

  for (const scenario of ['running', 'warning', 'failed', 'cancelled'] as const) {
    test(`renders the ${scenario} lifecycle without substituting inspection records`, async ({ page }) => {
      await installRunDetailContractApi(page, scenario);
      await page.goto(routeFor(scenario));
      const expected = scenario === 'warning' ? 'Completed with warnings' : `${scenario[0].toUpperCase()}${scenario.slice(1)}`;
      await expect(page.getByText(expected, { exact: true }).first()).toBeVisible();
      if (scenario === 'warning') {
        await expect(page.getByText(/BETA fixture record was unavailable/)).toBeVisible();
        await expect(page.getByText('Degradation detail')).toBeVisible();
      }
      if (scenario === 'failed') {
        await expect(page.getByText(/Fixture validation intentionally rejected/)).toBeVisible();
      }
      if (scenario === 'running' || scenario === 'failed' || scenario === 'cancelled') {
        await expect(page.getByRole('heading', { name: 'No artifacts have been recorded' })).toBeVisible();
      }
    });
  }

  test('keeps malformed detail and subresource failures route-local and retryable', async ({ page }) => {
    await installRunDetailContractApi(page, 'malformed');
    await page.goto(routeFor('malformed'));
    await expect(page.getByRole('heading', { name: 'The run response could not be interpreted' })).toBeVisible();
    await expect(page.getByRole('heading', { name: 'The artifacts response could not be interpreted' })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Retry run overview' })).toBeVisible();
    await expect(page.getByText('API Error')).toHaveCount(0);
  });

  test('recovers the run overview from backend unavailability with route-local retry', async ({ page }) => {
    await installRunDetailContractApi(page, 'unavailable-once');
    await page.goto(routeFor('unavailable-once'));
    await expect(page.getByRole('heading', { name: 'This run is unavailable' })).toBeVisible();
    await expect(page.getByText('API Error')).toHaveCount(0);
    await page.getByRole('button', { name: 'Retry run overview' }).click();
    await expect(page.getByText('Completed', { exact: true }).first()).toBeVisible();
  });

  test('retains valid partial records while exposing malformed peers', async ({ page }) => {
    await installRunDetailContractApi(page, 'partial');
    await page.goto(routeFor('partial'));
    await expect(page.getByText('Some run fields could not be interpreted.')).toBeVisible();
    await expect(page.getByText('Some artifact fields could not be interpreted.')).toBeVisible();
    await expect(page.getByRole('heading', { name: 'An inspectable dossier of invented archive labels' })).toBeVisible();
    await expect(page.getByText('Unknown state')).toBeVisible();
  });

  test('gives the evidence rail an internal scroll region on desktop and relaxes it on mobile (D0)', async ({
    page,
  }) => {
    await installRunDetailContractApi(page, 'completed');
    await page.setViewportSize({ width: 1280, height: 1000 });
    await page.goto(routeFor('completed'));

    const rail = page.locator('.run-evidence-rail');
    await expect(rail).toBeVisible();
    const desktop = await rail.evaluate((el) => {
      const style = getComputedStyle(el);
      return { overflowY: style.overflowY, maxHeight: style.maxHeight };
    });
    expect(desktop.overflowY).toBe('auto');
    expect(desktop.maxHeight).not.toBe('none');

    await page.setViewportSize({ width: 900, height: 1000 });
    const mobile = await rail.evaluate((el) => getComputedStyle(el).maxHeight);
    expect(mobile).toBe('none');
  });

  test('consolidates claim support into a pill badge with a numbered citation/evidence affordance (D1)', async ({
    page,
  }) => {
    await installRunDetailContractApi(page, 'completed');
    await page.goto(routeFor('completed'));

    const supportedClaim = page.locator('.run-claim').filter({
      hasText: 'ALPHA belongs to the invented copper collection.',
    });
    // Consolidated workbench pill (D1) — claim support routes through the shared badge.
    await expect(supportedClaim.locator('.wb-badge').first()).toBeVisible();
    // The citation carries a numbered index matching its evidence card.
    const citation = supportedClaim.getByRole('button', { name: 'Inspect exact evidence 1' });
    await expect(citation.locator('.run-cite-idx')).toHaveText('1');
    await expect(page.locator('.run-evidence-record .run-evidence-index').first()).toHaveText('1');
  });

  for (const viewport of [
    { name: 'desktop', width: 1280, height: 1000 },
    { name: '390px', width: 390, height: 844 },
  ]) {
    test(`${viewport.name} has keyboard citation parity, no A/AA axe violations, and no page overflow`, async ({ page }) => {
      await page.setViewportSize({ width: viewport.width, height: viewport.height });
      await installRunDetailContractApi(page, 'completed');
      await page.goto(routeFor('completed'));

      const citation = page.getByRole('button', { name: 'Inspect exact evidence 1' }).first();
      await citation.focus();
      await page.keyboard.press('Enter');
      await expect(page.getByRole('blockquote', { name: /Exact evidence excerpt/ })).toBeFocused();

      const results = await new AxeBuilder({ page })
        .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
        .analyze();
      expect(results.violations).toEqual([]);

      const widths = await page.evaluate(() => ({
        document: document.documentElement.scrollWidth,
        viewport: document.documentElement.clientWidth,
      }));
      expect(widths.document).toBeLessThanOrEqual(widths.viewport);
      await expect(page.getByText('Content hash').first()).toBeVisible();
      await expect(page.getByText('Fixture reference').first()).toBeVisible();
    });
  }

  test('does not serve cached uploaded-document excerpt plaintext after source purge in the same SPA session', async ({
    page,
  }) => {
    const runId = 'run-upload-cache';
    const evidenceId = 'ev-upload-1';
    const contentSha256 = 'a'.repeat(64);
    const secretExcerpt = 'Confidential uploaded clinical manuscript span.';
    let purged = false;
    let excerptFetchesAfterPurge = 0;
    const purgedEvidenceGate = createDeferred();
    const purgedEvidenceRequested = createDeferred();
    const staticResponses = buildUploadRunStaticResponses(
      runId,
      'Verify upload excerpt cache invalidation after deletion.',
    );

    const buildEvidenceBody = () => ({
      run_id: runId,
      items: [
        {
          evidence_id: evidenceId,
          source_type: 'uploaded_document',
          source_uri: 'urn:cerebro:upload:manuscript',
          locator: 'char:0-46',
          content_sha256: contentSha256,
          trust: 'user_supplied',
          acquired_at: '2026-12-01T10:00:10Z',
          source_status: purged ? 'source_purged' : 'available',
        },
      ],
      next_cursor: null,
      has_more: false,
    });
    const buildExcerptBody = () => ({
      evidence_id: evidenceId,
      run_id: runId,
      locator: 'char:0-46',
      content_sha256: contentSha256,
      availability: purged ? 'unavailable' : 'available',
      excerpt: purged ? null : secretExcerpt,
    });

    await page.route('**/api/v1/runs**', async (route) => {
      const path = new URL(route.request().url()).pathname.replace('/api/v1', '');
      if (path in staticResponses) {
        await fulfillJson(route, staticResponses[path]);
        return;
      }
      if (path === `/runs/${runId}/evidence`) {
        if (purged) {
          purgedEvidenceRequested.resolve();
          await purgedEvidenceGate.promise;
        }
        await fulfillJson(route, buildEvidenceBody());
        return;
      }
      if (path === `/runs/${runId}/evidence/${evidenceId}/excerpt`) {
        if (purged) excerptFetchesAfterPurge += 1;
        await fulfillJson(route, buildExcerptBody());
        return;
      }
      await route.fulfill({ status: 404, body: '{}' });
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(secretExcerpt)).toBeVisible();

    purged = true;
    await page.getByRole('button', { name: 'Back to run ledger' }).click();
    await expect(page.getByRole('link', { name: /Open run/ }).first()).toBeVisible();
    await page.getByRole('link', { name: /Open run/ }).first().click();

    await purgedEvidenceRequested.promise;
    expect(await page.getByText(secretExcerpt).count()).toBe(0);
    purgedEvidenceGate.resolve();

    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    expect(excerptFetchesAfterPurge).toBe(0);
  });

  test('fetches a fresh uploaded-document excerpt on second visit when metadata stays available', async ({
    page,
  }) => {
    const runId = 'run-upload-revalidate-visit';
    const evidenceId = 'ev-upload-2';
    const contentSha256 = 'b'.repeat(64);
    const secretExcerpt = 'Short-lived uploaded clinical excerpt for revisit check.';
    let excerptAvailable = true;
    let excerptFetches = 0;
    const staticResponses = {
      ...buildUploadRunStaticResponses(
        runId,
        'Verify upload excerpts are not served from the SPA cache on revisit.',
      ),
      [`/runs/${runId}/evidence`]: {
        run_id: runId,
        items: [
          {
            evidence_id: evidenceId,
            source_type: 'uploaded_document',
            source_uri: 'urn:cerebro:upload:manuscript-2',
            locator: 'char:0-54',
            content_sha256: contentSha256,
            trust: 'user_supplied',
            acquired_at: '2026-12-01T10:00:10Z',
            source_status: 'available',
          },
        ],
        next_cursor: null,
        has_more: false,
      },
    };

    await page.route('**/api/v1/runs**', async (route) => {
      const path = new URL(route.request().url()).pathname.replace('/api/v1', '');
      if (path in staticResponses) {
        await fulfillJson(route, staticResponses[path]);
        return;
      }
      if (path === `/runs/${runId}/evidence/${evidenceId}/excerpt`) {
        excerptFetches += 1;
        await fulfillJson(route, {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'char:0-54',
          content_sha256: contentSha256,
          availability: excerptAvailable ? 'available' : 'unavailable',
          excerpt: excerptAvailable ? secretExcerpt : null,
        });
        return;
      }
      await route.fulfill({ status: 404, body: '{}' });
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(excerptFetches).toBe(1);

    excerptAvailable = false;
    await page.getByRole('button', { name: 'Back to run ledger' }).click();
    await expect(page.getByRole('link', { name: /Open run/ }).first()).toBeVisible();
    await page.getByRole('link', { name: /Open run/ }).first().click();

    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    expect(excerptFetches).toBe(2);
  });

  test('revalidates mounted completed-run upload excerpt and clears expired text without navigating away', async ({
    page,
  }) => {
    const runId = 'run-upload-mounted-expiry';
    const evidenceId = 'ev-upload-3';
    const contentSha256 = 'c'.repeat(64);
    const secretExcerpt = 'Mounted completed-run uploaded excerpt that expires in place.';
    let expired = false;
    let evidenceFetches = 0;
    let excerptFetches = 0;
    const staticResponses = buildUploadRunStaticResponses(
      runId,
      'Verify mounted completed-run upload excerpts clear after expiry.',
    );

    await page.route('**/api/v1/runs**', async (route) => {
      const path = new URL(route.request().url()).pathname.replace('/api/v1', '');
      if (path in staticResponses) {
        await fulfillJson(route, staticResponses[path]);
        return;
      }
      if (path === `/runs/${runId}/evidence`) {
        evidenceFetches += 1;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: evidenceId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:manuscript-3',
              locator: 'char:0-61',
              content_sha256: contentSha256,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
        return;
      }
      if (path === `/runs/${runId}/evidence/${evidenceId}/excerpt`) {
        excerptFetches += 1;
        await fulfillJson(route, {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'char:0-61',
          content_sha256: contentSha256,
          availability: expired ? 'unavailable' : 'available',
          excerpt: expired ? null : secretExcerpt,
        });
        return;
      }
      await route.fulfill({ status: 404, body: '{}' });
    });

    await page.clock.install();
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(evidenceFetches).toBe(1);
    expect(excerptFetches).toBe(1);

    expired = true;
    await page.clock.runFor(30_000);

    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
    expect(evidenceFetches).toBeGreaterThanOrEqual(2);
    expect(excerptFetches).toBeGreaterThanOrEqual(2);

    const fetchesAfterExpiry = evidenceFetches;
    await page.clock.runFor(60_000);
    expect(evidenceFetches).toBe(fetchesAfterExpiry);
  });

  test('hides expired uploaded-document excerpt locally while offline before reconnection', async ({
    page,
  }) => {
    const runId = 'run-upload-offline-expiry';
    const evidenceId = 'ev-upload-offline';
    const contentSha256 = 'd'.repeat(64);
    const secretExcerpt = 'Offline mounted upload excerpt that must expire locally.';
    let expired = false;
    const tracker = await installUploadRevalidationRoutes(page, {
      runId,
      evidenceId,
      contentSha256,
      objective: 'Verify mounted upload excerpts expire locally when offline.',
      sourceUri: 'urn:cerebro:upload:manuscript-offline',
      locator: 'char:0-56',
      getExcerptResponse: () => ({
        status: 200,
        body: {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'char:0-56',
          content_sha256: contentSha256,
          availability: expired ? 'unavailable' : 'available',
          excerpt: expired ? null : secretExcerpt,
        },
      }),
    });

    await page.clock.install();
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });

    await page.context().setOffline(true);
    await page.clock.runFor(60_000);

    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });

    await page.context().setOffline(false);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts().evidence).toBeGreaterThanOrEqual(2);
    expect(tracker.getCounts().excerpt).toBeGreaterThanOrEqual(2);

    expired = true;
    await page.clock.runFor(30_000);
    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    const fetchesAfterExpiry = tracker.getCounts().evidence;
    await page.clock.runFor(60_000);
    expect(tracker.getCounts().evidence).toBe(fetchesAfterExpiry);
  });

  test('hides uploaded-document excerpt during initial and transient 503 document_storage_unavailable and recovers on 200 without navigation', async ({
    page,
  }) => {
    const runId = 'run-upload-transient-503';
    const evidenceId = 'ev-upload-503';
    const contentSha256 = 'e'.repeat(64);
    const secretExcerpt = 'Transiently unavailable uploaded excerpt that recovers automatically.';
    let excerptMode: 'available' | 'transient-503' | 'confirmed-unavailable' = 'transient-503';
    const tracker = await installUploadRevalidationRoutes(page, {
      runId,
      evidenceId,
      contentSha256,
      objective: 'Verify upload excerpt revalidation survives initial and transient 503 errors.',
      sourceUri: 'urn:cerebro:upload:manuscript-503',
      locator: 'char:0-69',
      getExcerptResponse: () =>
        excerptMode === 'transient-503'
          ? { status: 503, body: { detail: { code: 'document_storage_unavailable' } } }
          : {
              status: 200,
              body: {
                evidence_id: evidenceId,
                run_id: runId,
                locator: 'char:0-69',
                content_sha256: contentSha256,
                availability: excerptMode === 'available' ? 'available' : 'unavailable',
                excerpt: excerptMode === 'available' ? secretExcerpt : null,
              },
            },
    });

    await page.clock.install();
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });

    // Encryption key restored: scheduled timer recovers automatically without navigation or manual refetch.
    excerptMode = 'available';
    await page.clock.runFor(30_000);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts().excerpt).toBeGreaterThanOrEqual(2);

    excerptMode = 'transient-503';
    await page.clock.runFor(30_000);
    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
    expect(tracker.getCounts().excerpt).toBeGreaterThanOrEqual(3);

    excerptMode = 'available';
    await page.clock.runFor(30_000);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts().excerpt).toBeGreaterThanOrEqual(4);

    excerptMode = 'confirmed-unavailable';
    await page.clock.runFor(30_000);
    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    const fetchesAfterConfirmed = tracker.getCounts().evidence;
    await page.clock.runFor(60_000);
    expect(tracker.getCounts().evidence).toBe(fetchesAfterConfirmed);
  });

  test('discards an upload excerpt that expires while a slow sibling excerpt is still in flight', async ({
    page,
  }) => {
    const runId = 'run-upload-slow-sibling-expired';
    const fastId = 'ev-upload-fast';
    const slowId = 'ev-upload-slow';
    const fastSha = '1'.repeat(64);
    const slowSha = '2'.repeat(64);
    const fastExcerpt = 'Fast upload excerpt that expires before slow sibling returns.';
    const slowExcerpt = 'Slow sibling upload excerpt arriving after fast deadline.';
    let fastAvailable = true;
    let slowAvailable = true;

    const tracker = await installStaggeredUploadRoutes(page, {
      runId,
      objective: 'Verify a slow sibling upload does not publish an already-expired upload excerpt.',
      staggerOnWaves: [1],
      early: {
        evidenceId: fastId,
        contentSha256: fastSha,
        sourceUri: 'urn:cerebro:upload:fast-doc',
        locator: 'char:0-61',
        getExcerpt: () => (fastAvailable ? fastExcerpt : null),
      },
      late: {
        evidenceId: slowId,
        contentSha256: slowSha,
        sourceUri: 'urn:cerebro:upload:slow-doc',
        locator: 'char:0-57',
        getExcerpt: () => (slowAvailable ? slowExcerpt : null),
      },
    });

    await page.clock.install({ time: new Date('2026-12-03T12:00:00Z') });
    await page.goto(`/app/runs/${runId}`);

    await tracker.waitForEarlyWave(1);
    const beforeSleep = await pauseClockAtFutureTick(page);
    await page.clock.setSystemTime(beforeSleep + 65_000);
    await page.clock.runFor(0);

    await page.evaluate((target) => {
      const store = window as unknown as {
        sawExpiredUpload?: boolean;
        expiredUploadObserver?: MutationObserver;
      };
      store.sawExpiredUpload = (document.body.textContent ?? '').includes(target);
      const observer = new MutationObserver(() => {
        if ((document.body.textContent ?? '').includes(target)) {
          store.sawExpiredUpload = true;
        }
      });
      observer.observe(document.documentElement, {
        childList: true,
        subtree: true,
        characterData: true,
      });
      store.expiredUploadObserver = observer;
    }, fastExcerpt);

    const slowFirstResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${slowId}/excerpt`),
    );
    tracker.releaseEarlyWave(1);
    await slowFirstResponse;
    await page.clock.resume();

    await expect(page.getByText(slowExcerpt)).toBeVisible();
    await expect(page.getByText(fastExcerpt)).toHaveCount(0);
    const sawExpiredUpload = await page.evaluate(() => {
      const store = window as unknown as {
        sawExpiredUpload?: boolean;
        expiredUploadObserver?: MutationObserver;
      };
      store.expiredUploadObserver?.disconnect();
      return Boolean(store.sawExpiredUpload);
    });
    expect(sawExpiredUpload).toBe(false);
    await expect(page.getByText(fastSha.slice(0, 12))).toBeVisible();
    expect(tracker.getCounts().excerpts[fastId]).toBe(1);
    expect(tracker.getCounts().excerpts[slowId]).toBe(1);

    slowAvailable = false;
    await page.clock.runFor(30_000);
    await expect(page.getByText(fastExcerpt)).toBeVisible();
    await expect(page.getByText(slowExcerpt)).toHaveCount(0);

    fastAvailable = false;
    await page.clock.runFor(30_000);
    await expect(page.getByText(fastExcerpt)).toHaveCount(0);
    const fetchesAfterConfirmed = tracker.getCounts().evidence;
    await page.clock.runFor(60_000);
    expect(tracker.getCounts().evidence).toBe(fetchesAfterConfirmed);
  });

  test('expires an upload excerpt at its own deadline when a slower sibling resolves before expiry', async ({
    page,
  }) => {
    const runId = 'run-upload-slow-sibling-partial';
    const earlyId = 'ev-upload-early';
    const lateId = 'ev-upload-late';
    const earlySha = '3'.repeat(64);
    const lateSha = '4'.repeat(64);
    const earlyExcerpt = 'Early upload excerpt with original 60s deadline.';
    const lateExcerpt = 'Late sibling upload excerpt dispatched 10s later.';

    const tracker = await installStaggeredUploadRoutes(page, {
      runId,
      objective:
        'Verify an upload excerpt keeps its own dispatch deadline even when a queued sibling dispatches later.',
      staggerOnWaves: [1],
      early: {
        evidenceId: earlyId,
        contentSha256: earlySha,
        sourceUri: 'urn:cerebro:upload:early-doc',
        locator: 'char:0-48',
        getExcerpt: () => earlyExcerpt,
      },
      late: {
        evidenceId: lateId,
        contentSha256: lateSha,
        sourceUri: 'urn:cerebro:upload:late-doc',
        locator: 'char:0-49',
        getExcerpt: () => lateExcerpt,
      },
    });

    await page.clock.install();
    const lateFirstResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${lateId}/excerpt`),
    );
    await page.goto(`/app/runs/${runId}`);

    await tracker.waitForEarlyWave(1);
    await page.clock.runFor(10_000);
    tracker.releaseEarlyWave(1);
    await lateFirstResponse;

    await expect(page.getByText(earlyExcerpt)).toBeVisible();
    await expect(page.getByText(lateExcerpt)).toBeVisible();

    await page.context().setOffline(true);
    await page.clock.runFor(50_000);

    await expect(page.getByText(earlyExcerpt)).toHaveCount(0);
    await expect(page.getByText(lateExcerpt)).toBeVisible();

    await page.clock.runFor(10_000);
    await expect(page.getByText(lateExcerpt)).toHaveCount(0);
  });

  test('expires mounted uploaded-document excerpt on monotonic elapsed time when Date.now moves backward while offline', async ({
    page,
  }) => {
    const runId = 'run-upload-backward-clock';
    const evidenceId = 'ev-upload-backward-clock';
    const contentSha256 = '5'.repeat(64);
    const secretExcerpt = 'Offline upload excerpt that must still expire if Date.now moves backward.';
    const tracker = await installUploadRevalidationRoutes(page, {
      runId,
      evidenceId,
      contentSha256,
      objective: 'Verify offline upload expiry survives backward wall-clock jumps.',
      sourceUri: 'urn:cerebro:upload:backward-clock',
      locator: 'char:0-73',
      getExcerptResponse: () => ({
        status: 200,
        body: {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'char:0-73',
          content_sha256: contentSha256,
          availability: 'available',
          excerpt: secretExcerpt,
        },
      }),
    });

    await page.clock.install({ time: new Date('2026-12-03T12:00:00Z') });
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });

    await page.context().setOffline(true);
    await page.clock.runFor(20_000);
    await expect(page.getByText(secretExcerpt)).toBeVisible();

    const beforeJump = await page.evaluate(() => Date.now());
    await page.clock.setSystemTime(beforeJump - 300_000);
    const afterJump = await page.evaluate(() => Date.now());
    expect(afterJump).toBeLessThan(beforeJump);

    await page.clock.runFor(40_000);
    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });

    await page.context().setOffline(false);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts().evidence).toBeGreaterThanOrEqual(2);
    expect(tracker.getCounts().excerpt).toBeGreaterThanOrEqual(2);
  });

  test('renews a fast upload excerpt independently while a slow sibling revalidation stays pending', async ({
    page,
  }) => {
    const runId = 'run-upload-independent-renew';
    const fastId = 'ev-upload-fast-renew';
    const slowId = 'ev-upload-slow-renew';
    const fastSha = '6'.repeat(64);
    const slowSha = '7'.repeat(64);
    const fastInitialExcerpt = 'Fast upload initial excerpt before 30s and 60s renewals.';
    const fastAt30Excerpt = 'Fast upload excerpt renewed at 30s while slow sibling is pending.';
    const fastAt60Excerpt = 'Fast upload excerpt renewed again at 60s while slow sibling stays queued.';
    const slowExcerpt = 'Slow sibling upload excerpt whose 30s revalidation stays queued.';

    const tracker = await installWaveBackedUploadRoutes(page, {
      runId,
      objective: 'Verify upload A renews independently at 30s and 60s while upload B revalidation is pending.',
      waveCount: 4,
      first: {
        evidenceId: fastId,
        contentSha256: fastSha,
        sourceUri: 'urn:cerebro:upload:fast-renew',
        locator: 'char:0-73',
        getExcerpt: (count) => {
          if (count === 1) return fastInitialExcerpt;
          if (count === 2) return fastAt30Excerpt;
          return fastAt60Excerpt;
        },
      },
      second: {
        evidenceId: slowId,
        contentSha256: slowSha,
        sourceUri: 'urn:cerebro:upload:slow-renew',
        locator: 'char:0-64',
        getExcerpt: () => slowExcerpt,
      },
    });

    await page.clock.install();
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(fastInitialExcerpt)).toBeVisible();
    await expect(page.getByText(slowExcerpt)).toBeVisible();
    expect(tracker.getCounts().excerpts[fastId]).toBe(1);
    expect(tracker.getCounts().excerpts[slowId]).toBe(1);

    const fastSecondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${fastId}/excerpt`),
    );
    await page.clock.runFor(30_000);
    await fastSecondResponse;
    await expect(page.getByText(fastAt30Excerpt)).toBeVisible();
    expect(tracker.getCounts().excerpts[fastId]).toBe(2);

    // 3 waves x 10s = +30s (t=60s): releasing wave 2 frees a slot for high-priority fastId (count=3)
    // while wave 3 keeps slowId queued so slowExcerpt expires at its original 60s deadline.
    const fastThirdResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${fastId}/excerpt`),
    );
    await tracker.advanceWaves(0, 3);
    await fastThirdResponse;
    await expect(page.getByText(slowExcerpt)).toHaveCount(0);
    await expect(page.getByText(fastAt60Excerpt)).toBeVisible();
    expect(tracker.getCounts().excerpts[fastId]).toBe(3);

    const slowSecondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${slowId}/excerpt`),
    );
    await tracker.advanceWaves(3, 1, 0);
    await slowSecondResponse;

    await expect(page.getByText(slowExcerpt)).toBeVisible();
    await expect(page.getByText(fastAt60Excerpt)).toBeVisible();

    // Go offline at t=60s: a t=30s receipt would expire at t=90s, so staying visible at t=95s
    // and expiring at t=120s proves the t=60s renewal receipt persisted through final publication.
    await page.context().setOffline(true);
    await page.clock.runFor(35_000);
    await expect(page.getByText(fastAt60Excerpt)).toBeVisible();
    await expect(page.getByText(slowExcerpt)).toBeVisible();

    await page.clock.runFor(25_000);
    await expect(page.getByText(fastAt60Excerpt)).toHaveCount(0);
    await expect(page.getByText(slowExcerpt)).toHaveCount(0);
  });

  test('publishes a confirmed upload excerpt purge immediately while a slow sibling stays pending', async ({
    page,
  }) => {
    const runId = 'run-upload-independent-excerpt-purge';
    const purgedId = 'ev-upload-purged-excerpt';
    const slowId = 'ev-upload-slow-excerpt-purge';
    const purgedSha = '8'.repeat(64);
    const slowSha = '9'.repeat(64);
    const purgedExcerpt = 'Upload excerpt confirmed unavailable at 30s while sibling hangs.';
    const slowExcerpt = 'Slow sibling upload still pending after confirmed purge.';
    const slowSecondRequested = createDeferred();
    const slowSecondGate = createDeferred();
    let purgedAvailable = true;

    await installDualUploadRevalidationRoutes(page, {
      runId,
      objective: 'Verify confirmed excerpt purge publishes without waiting on slow sibling.',
      uploads: [
        {
          evidenceId: purgedId,
          contentSha256: purgedSha,
          sourceUri: 'urn:cerebro:upload:purged-excerpt',
          locator: 'char:0-64',
          getExcerpt: () => (purgedAvailable ? purgedExcerpt : null),
        },
        {
          evidenceId: slowId,
          contentSha256: slowSha,
          sourceUri: 'urn:cerebro:upload:slow-excerpt-purge',
          locator: 'char:0-56',
          getExcerpt: async (count) => {
            if (count === 2) {
              slowSecondRequested.resolve();
              await slowSecondGate.promise;
            }
            return slowExcerpt;
          },
        },
      ],
    });

    await page.clock.install();
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(purgedExcerpt)).toBeVisible();
    await expect(page.getByText(slowExcerpt)).toBeVisible();

    purgedAvailable = false;
    const purgedSecondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${purgedId}/excerpt`),
    );
    await page.clock.runFor(30_000);
    await purgedSecondResponse;
    await slowSecondRequested.promise;

    await expect(page.getByText(purgedExcerpt)).toHaveCount(0);
    await expect(page.getByText(slowExcerpt)).toBeVisible();
    await expect(page.getByText(purgedSha.slice(0, 12))).toBeVisible();

    slowSecondGate.resolve();
    await expect(page.getByText(purgedExcerpt)).toHaveCount(0);
    await expect(page.getByText(slowExcerpt)).toBeVisible();
  });

  test('publishes a source_purged metadata status immediately while a slow sibling excerpt stays pending', async ({
    page,
  }) => {
    const runId = 'run-upload-independent-status-purge';
    const purgedId = 'ev-upload-status-purged';
    const slowId = 'ev-upload-slow-status-purge';
    const purgedSha = 'a'.repeat(64);
    const slowSha = 'b'.repeat(64);
    const purgedExcerpt = 'Upload excerpt marked source_purged at 30s while sibling hangs.';
    const slowExcerpt = 'Slow sibling upload still pending after source_purged metadata.';
    const slowSecondRequested = createDeferred();
    const slowSecondGate = createDeferred();

    const tracker = await installDualUploadRevalidationRoutes(page, {
      runId,
      objective: 'Verify source_purged metadata publishes immediately without waiting on slow sibling.',
      uploads: [
        {
          evidenceId: purgedId,
          contentSha256: purgedSha,
          sourceUri: 'urn:cerebro:upload:status-purged',
          locator: 'char:0-63',
          getSourceStatus: (count) => (count >= 2 ? 'source_purged' : 'available'),
          getExcerpt: () => purgedExcerpt,
        },
        {
          evidenceId: slowId,
          contentSha256: slowSha,
          sourceUri: 'urn:cerebro:upload:slow-status-purge',
          locator: 'char:0-63',
          getExcerpt: async (count) => {
            if (count === 2) {
              slowSecondRequested.resolve();
              await slowSecondGate.promise;
            }
            return slowExcerpt;
          },
        },
      ],
    });

    await page.clock.install();
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(purgedExcerpt)).toBeVisible();
    await expect(page.getByText(slowExcerpt)).toBeVisible();

    await page.clock.runFor(30_000);
    await slowSecondRequested.promise;

    await expect(page.getByText(purgedExcerpt)).toHaveCount(0);
    await expect(page.getByText(slowExcerpt)).toBeVisible();
    expect(tracker.getCounts().excerpts[purgedId]).toBe(1);

    slowSecondGate.resolve();
    await expect(page.getByText(purgedExcerpt)).toHaveCount(0);
    await expect(page.getByText(slowExcerpt)).toBeVisible();
  });

  test('expires offline uploaded-document excerpt across sleep when performance.now pauses and Date.now advances past TTL', async ({
    page,
  }) => {
    const runId = 'run-upload-sleep-wall-expiry';
    const evidenceId = 'ev-upload-sleep';
    const contentSha256 = 'c'.repeat(64);
    const secretExcerpt = 'Offline upload excerpt that must expire when wall time passes during sleep.';
    const tracker = await installUploadRevalidationRoutes(page, {
      runId,
      evidenceId,
      contentSha256,
      objective: 'Verify offline upload expiry survives macOS sleep pausing performance.now.',
      sourceUri: 'urn:cerebro:upload:sleep-expiry',
      locator: 'char:0-75',
      getExcerptResponse: () => ({
        status: 200,
        body: {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'char:0-75',
          content_sha256: contentSha256,
          availability: 'available',
          excerpt: secretExcerpt,
        },
      }),
    });

    await page.clock.install({ time: new Date('2026-12-03T12:00:00Z') });
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });

    await page.context().setOffline(true);
    await page.clock.runFor(10_000);
    await expect(page.getByText(secretExcerpt)).toBeVisible();

    const beforeSleep = await page.evaluate(() => ({
      wall: Date.now(),
      mono: performance.now(),
    }));
    await page.clock.setSystemTime(beforeSleep.wall + 65_000);
    const afterSleep = await page.evaluate(() => ({
      wall: Date.now(),
      mono: performance.now(),
    }));
    expect(afterSleep.wall - beforeSleep.wall).toBeGreaterThanOrEqual(65_000);
    expect(afterSleep.mono - beforeSleep.mono).toBeLessThan(1_000);

    // Wake without a visibilitychange or focus event: bounded wake check must clear promptly
    // rather than waiting out the remaining ~50s of paused monotonic time.
    await page.clock.runFor(2_000);
    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });

    await page.context().setOffline(false);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts().evidence).toBeGreaterThanOrEqual(2);
    expect(tracker.getCounts().excerpt).toBeGreaterThanOrEqual(2);
  });

  test('expires offline uploaded-document excerpt immediately on focus wake after sleep without waiting for timer', async ({
    page,
  }) => {
    const runId = 'run-upload-sleep-focus-wake';
    const evidenceId = 'ev-upload-sleep-focus';
    const contentSha256 = 'd'.repeat(64);
    const secretExcerpt = 'Offline upload excerpt that must expire immediately on focus wake.';
    const tracker = await installUploadRevalidationRoutes(page, {
      runId,
      evidenceId,
      contentSha256,
      objective: 'Verify focus wake immediately expires wall-stale upload excerpts.',
      sourceUri: 'urn:cerebro:upload:sleep-focus',
      locator: 'char:0-66',
      getExcerptResponse: () => ({
        status: 200,
        body: {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'char:0-66',
          content_sha256: contentSha256,
          availability: 'available',
          excerpt: secretExcerpt,
        },
      }),
    });

    await page.clock.install({ time: new Date('2026-12-03T12:00:00Z') });
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(secretExcerpt)).toBeVisible();

    await page.context().setOffline(true);
    await page.clock.runFor(10_000);
    await expect(page.getByText(secretExcerpt)).toBeVisible();

    const beforeSleep = await pauseClockAtFutureTick(page);
    await page.clock.setSystemTime(beforeSleep + 65_000);
    await page.clock.runFor(0);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    await page.evaluate(() => window.dispatchEvent(new Event('focus')));
    await page.clock.runFor(0);

    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });
  });

  test('fails closed on all pre-suspend upload excerpts when performance.now pauses during sleep while preserving awake per-upload deadlines', async ({
    page,
  }) => {
    const runId = 'run-upload-sleep-per-upload';
    const earlyId = 'ev-upload-sleep-early';
    const lateId = 'ev-upload-sleep-late';
    const earlySha = 'e'.repeat(64);
    const lateSha = 'f'.repeat(64);
    const earlyExcerpt = 'Early upload excerpt expiring across paused-monotonic sleep.';
    const lateExcerpt = 'Late sibling upload excerpt also failing closed across paused-monotonic sleep.';

    const tracker = await installStaggeredUploadRoutes(page, {
      runId,
      objective:
        'Verify paused-monotonic sleep fails closed on all pre-suspend uploads while fresh post-wake uploads keep independent awake deadlines.',
      staggerOnWaves: [1, 2],
      early: {
        evidenceId: earlyId,
        contentSha256: earlySha,
        sourceUri: 'urn:cerebro:upload:sleep-early',
        locator: 'char:0-60',
        getExcerpt: () => earlyExcerpt,
      },
      late: {
        evidenceId: lateId,
        contentSha256: lateSha,
        sourceUri: 'urn:cerebro:upload:sleep-late',
        locator: 'char:0-78',
        getExcerpt: () => lateExcerpt,
      },
    });

    await page.clock.install({ time: new Date('2026-12-03T12:00:00Z') });
    const lateFirstResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${lateId}/excerpt`),
    );
    await page.goto(`/app/runs/${runId}`);

    await tracker.waitForEarlyWave(1);
    await page.clock.runFor(10_000);
    tracker.releaseEarlyWave(1);
    await lateFirstResponse;

    await expect(page.getByText(earlyExcerpt)).toBeVisible();
    await expect(page.getByText(lateExcerpt)).toBeVisible();

    // Paused monotonic clock with +25s net wall jump cannot rule out a >60s suspend plus
    // rollback, so both pre-suspend uploads must fail closed on wake.
    await page.context().setOffline(true);
    const beforeSleep = await page.evaluate(() => Date.now());
    await page.clock.setSystemTime(beforeSleep + 25_000);
    await page.clock.runFor(2_000);

    await expect(page.getByText(earlyExcerpt)).toHaveCount(0);
    await expect(page.getByText(lateExcerpt)).toHaveCount(0);

    // Reconnecting establishes fresh post-wake receipts whose independent awake deadlines hold.
    const lateSecondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${lateId}/excerpt`),
    );
    await page.context().setOffline(false);
    await tracker.waitForEarlyWave(2);
    await page.clock.runFor(10_000);
    tracker.releaseEarlyWave(2);
    await lateSecondResponse;

    await expect(page.getByText(earlyExcerpt)).toBeVisible();
    await expect(page.getByText(lateExcerpt)).toBeVisible();

    await page.context().setOffline(true);
    await page.clock.runFor(50_000);
    await expect(page.getByText(earlyExcerpt)).toHaveCount(0);
    await expect(page.getByText(lateExcerpt)).toBeVisible();

    await page.clock.runFor(10_000);
    await expect(page.getByText(lateExcerpt)).toHaveCount(0);
  });

  test('does not keep polling a completed run when a search_result excerpt returns 503', async ({
    page,
  }) => {
    const runId = 'run-search-503-no-poll';
    const searchEvidenceId = 'ev-search-503';
    const uploadEvidenceId = 'ev-upload-purged-mixed';
    const searchSha = '1'.repeat(64);
    const uploadSha = '2'.repeat(64);
    let evidenceFetches = 0;
    let searchExcerptFetches = 0;
    let uploadExcerptFetches = 0;
    const staticResponses = buildUploadRunStaticResponses(
      runId,
      'Verify completed run does not poll indefinitely on search_result 503 excerpt errors.',
    );

    await page.route('**/api/v1/runs**', async (route) => {
      const path = new URL(route.request().url()).pathname.replace('/api/v1', '');
      if (path in staticResponses) {
        await fulfillJson(route, staticResponses[path]);
        return;
      }
      if (path === `/runs/${runId}/evidence`) {
        evidenceFetches += 1;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: searchEvidenceId,
              source_type: 'search_result',
              source_uri: 'https://example.org/search-record',
              locator: 'char:0-40',
              content_sha256: searchSha,
              trust: 'external',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
            {
              evidence_id: uploadEvidenceId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:confirmed-unavailable',
              locator: 'char:0-40',
              content_sha256: uploadSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:11Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
        return;
      }
      if (path === `/runs/${runId}/evidence/${searchEvidenceId}/excerpt`) {
        searchExcerptFetches += 1;
        await route.fulfill({
          status: 503,
          contentType: 'application/json',
          body: JSON.stringify({ detail: 'Transient search snapshot error' }),
        });
        return;
      }
      if (path === `/runs/${runId}/evidence/${uploadEvidenceId}/excerpt`) {
        uploadExcerptFetches += 1;
        await fulfillJson(route, {
          evidence_id: uploadEvidenceId,
          run_id: runId,
          locator: 'char:0-40',
          content_sha256: uploadSha,
          availability: 'unavailable',
          excerpt: null,
        });
        return;
      }
      await route.fulfill({ status: 404, body: '{}' });
    });

    await page.clock.install();
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(searchSha.slice(0, 12))).toBeVisible();
    await expect(page.getByText(uploadSha.slice(0, 12))).toBeVisible();
    expect(evidenceFetches).toBe(1);
    expect(searchExcerptFetches).toBe(1);
    expect(uploadExcerptFetches).toBe(1);

    await page.clock.runFor(90_000);
    expect(evidenceFetches).toBe(1);
    expect(searchExcerptFetches).toBe(1);
    expect(uploadExcerptFetches).toBe(1);
  });

  test('renders source_purged badge with actual raw status instead of an invented unavailable label', async ({
    page,
  }) => {
    const runId = 'run-source-purged-badge';
    const evidenceId = 'ev-source-purged-badge';
    const contentSha256 = '3'.repeat(64);
    const staticResponses = buildUploadRunStaticResponses(
      runId,
      'Verify source_purged metadata preserves its raw status in the badge.',
    );

    await page.route('**/api/v1/runs**', async (route) => {
      const path = new URL(route.request().url()).pathname.replace('/api/v1', '');
      if (path in staticResponses) {
        await fulfillJson(route, staticResponses[path]);
        return;
      }
      if (path === `/runs/${runId}/evidence`) {
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: evidenceId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:purged-badge',
              locator: 'char:0-24',
              content_sha256: contentSha256,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'source_purged',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
        return;
      }
      await route.fulfill({ status: 404, body: '{}' });
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
    const record = page.locator('.run-evidence-record').first();
    await expect(record.locator('.wb-badge')).toContainText('Unavailable');
    await expect(record.locator('.wb-badge')).toContainText('(reported as "source_purged")');
    await expect(record.locator('.wb-badge')).not.toContainText('(reported as "unavailable")');
  });

  test('expires offline uploaded-document excerpt when wall clock rolls back 5 minutes before a 65-second sleep', async ({
    page,
  }) => {
    const runId = 'run-upload-rollback-then-sleep';
    const evidenceId = 'ev-upload-rollback-sleep';
    const contentSha256 = '4'.repeat(64);
    const secretExcerpt =
      'Offline upload excerpt that must expire across 65s sleep after a 5m rollback.';
    const tracker = await installUploadRevalidationRoutes(page, {
      runId,
      evidenceId,
      contentSha256,
      objective: 'Verify rollback followed by sleep still expires offline upload excerpts.',
      sourceUri: 'urn:cerebro:upload:rollback-then-sleep',
      locator: 'char:0-76',
      getExcerptResponse: () => ({
        status: 200,
        body: {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'char:0-76',
          content_sha256: contentSha256,
          availability: 'available',
          excerpt: secretExcerpt,
        },
      }),
    });

    await page.clock.install({ time: new Date('2026-12-03T12:00:00Z') });
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });

    await page.context().setOffline(true);
    await page.clock.runFor(5_000);
    await expect(page.getByText(secretExcerpt)).toBeVisible();

    const beforeRollback = await page.evaluate(() => Date.now());
    await page.clock.setSystemTime(beforeRollback - 300_000);
    await page.clock.runFor(1_000);
    // Unexplained backward wall-clock jump fails closed on pre-rollback receipt.
    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });

    // Reconnecting re-fetches a fresh receipt under the rolled-back clock, which still
    // expires across a subsequent 65s sleep while offline.
    await page.context().setOffline(false);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts().evidence).toBeGreaterThanOrEqual(2);
    expect(tracker.getCounts().excerpt).toBeGreaterThanOrEqual(2);

    await page.context().setOffline(true);
    const beforeSleep = await page.evaluate(() => ({
      wall: Date.now(),
      mono: performance.now(),
    }));
    await page.clock.setSystemTime(beforeSleep.wall + 65_000);
    const afterSleep = await page.evaluate(() => ({
      wall: Date.now(),
      mono: performance.now(),
    }));
    expect(afterSleep.wall - beforeSleep.wall).toBeGreaterThanOrEqual(65_000);
    expect(afterSleep.mono - beforeSleep.mono).toBeLessThan(1_000);

    await page.clock.runFor(2_000);
    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();

    await page.context().setOffline(false);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
  });

  test('expires offline uploaded-document excerpt immediately on wake after rollback during sleep with no intervening tick', async ({
    page,
  }) => {
    const runId = 'run-upload-rollback-during-sleep-wake';
    const evidenceId = 'ev-upload-rollback-during-sleep';
    const contentSha256 = 'b'.repeat(64);
    const secretExcerpt =
      'Offline upload excerpt that must fail closed immediately on wake after rollback during sleep.';
    const tracker = await installUploadRevalidationRoutes(page, {
      runId,
      evidenceId,
      contentSha256,
      objective:
        'Verify rollback during sleep with no intervening sample fails closed before another timer fires.',
      sourceUri: 'urn:cerebro:upload:rollback-during-sleep',
      locator: 'char:0-93',
      getExcerptResponse: () => ({
        status: 200,
        body: {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'char:0-93',
          content_sha256: contentSha256,
          availability: 'available',
          excerpt: secretExcerpt,
        },
      }),
    });

    await page.clock.install({ time: new Date('2026-12-03T12:00:00Z') });
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });

    await page.context().setOffline(true);
    await page.clock.runFor(5_000);
    await expect(page.getByText(secretExcerpt)).toBeVisible();

    const beforeSleep = await pauseClockAtFutureTick(page);
    // 5m backward wall-clock rollback + 65s sleep with NO intervening timer tick.
    await page.clock.setSystemTime(beforeSleep - 300_000 + 65_000);
    await page.clock.runFor(0);
    await expect(page.getByText(secretExcerpt)).toBeVisible();

    // Wake before any timer fires: focus handler must fail closed immediately.
    await page.evaluate(() => window.dispatchEvent(new Event('focus')));
    await page.clock.runFor(0);

    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });

    await page.clock.resume();
    await page.context().setOffline(false);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts().evidence).toBeGreaterThanOrEqual(2);
    expect(tracker.getCounts().excerpt).toBeGreaterThanOrEqual(2);
  });

  test('expires offline uploaded-document excerpt immediately on wake after 65s sleep with 30s rollback yielding positive net wall delta', async ({
    page,
  }) => {
    const runId = 'run-upload-sleep-positive-net-rollback';
    const evidenceId = 'ev-upload-sleep-positive-net-rollback';
    const contentSha256 = 'f'.repeat(64);
    const secretExcerpt =
      'Offline upload excerpt that must fail closed on wake when 65s sleep plus 30s rollback leaves +35s wall delta.';
    const tracker = await installUploadRevalidationRoutes(page, {
      runId,
      evidenceId,
      contentSha256,
      objective:
        'Verify 65s sleep with 30s rollback (+35s net wall, paused monotonic) fails closed immediately on wake with frozen timers.',
      sourceUri: 'urn:cerebro:upload:sleep-positive-net-rollback',
      locator: 'char:0-108',
      getExcerptResponse: () => ({
        status: 200,
        body: {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'char:0-108',
          content_sha256: contentSha256,
          availability: 'available',
          excerpt: secretExcerpt,
        },
      }),
    });

    await page.clock.install({ time: new Date('2026-12-03T12:00:00Z') });
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });

    await page.context().setOffline(true);
    await page.clock.runFor(5_000);
    await expect(page.getByText(secretExcerpt)).toBeVisible();

    await pauseClockAtFutureTick(page);
    const beforeSleep = await page.evaluate(() => ({
      wall: Date.now(),
      mono: performance.now(),
    }));
    // 65s sleep + 30s rollback with NO intermediate tick: positive +35s wall delta, 0ms monotonic.
    await page.clock.setSystemTime(beforeSleep.wall + 65_000 - 30_000);
    await page.clock.runFor(0);
    const afterSleep = await page.evaluate(() => ({
      wall: Date.now(),
      mono: performance.now(),
    }));
    expect(afterSleep.wall - beforeSleep.wall).toBe(35_000);
    expect(afterSleep.mono - beforeSleep.mono).toBe(0);
    await expect(page.getByText(secretExcerpt)).toBeVisible();

    // Wake with timers frozen: focus handler must fail closed immediately before any timer fires.
    await page.evaluate(() => window.dispatchEvent(new Event('focus')));
    await page.clock.runFor(0);

    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });

    await page.clock.resume();
    await page.context().setOffline(false);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts().evidence).toBeGreaterThanOrEqual(2);
    expect(tracker.getCounts().excerpt).toBeGreaterThanOrEqual(2);
  });

  test('fails closed on pre-rollback uploads across a wall-clock rollback and preserves post-rollback awake per-upload deadlines until suspend', async ({
    page,
  }) => {
    const runId = 'run-upload-rollback-sleep-per-upload';
    const earlyId = 'ev-upload-rollback-early';
    const lateId = 'ev-upload-rollback-late';
    const earlySha = '5'.repeat(64);
    const lateSha = '6'.repeat(64);
    const earlyExcerpt = 'Early upload excerpt expiring after rollback fail-closed and post-rollback awake TTL.';
    const lateExcerpt = 'Late upload excerpt staying live while awake then failing closed on suspend.';

    const tracker = await installStaggeredUploadRoutes(page, {
      runId,
      objective:
        'Verify pre-rollback uploads fail closed on rollback and post-rollback awake per-upload deadlines hold until suspend.',
      staggerOnWaves: [1, 2],
      early: {
        evidenceId: earlyId,
        contentSha256: earlySha,
        sourceUri: 'urn:cerebro:upload:rollback-early',
        locator: 'char:0-85',
        getExcerpt: () => earlyExcerpt,
      },
      late: {
        evidenceId: lateId,
        contentSha256: lateSha,
        sourceUri: 'urn:cerebro:upload:rollback-late',
        locator: 'char:0-76',
        getExcerpt: () => lateExcerpt,
      },
    });

    await page.clock.install({ time: new Date('2026-12-03T12:00:00Z') });
    const lateFirstResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${lateId}/excerpt`),
    );
    await page.goto(`/app/runs/${runId}`);

    await tracker.waitForEarlyWave(1);
    await page.clock.runFor(10_000);
    tracker.releaseEarlyWave(1);
    await lateFirstResponse;

    await expect(page.getByText(earlyExcerpt)).toBeVisible();
    await expect(page.getByText(lateExcerpt)).toBeVisible();

    await page.context().setOffline(true);
    const beforeRollback = await page.evaluate(() => Date.now());
    await page.clock.setSystemTime(beforeRollback - 300_000);
    await page.clock.runFor(1_000);
    await expect(page.getByText(earlyExcerpt)).toHaveCount(0);
    await expect(page.getByText(lateExcerpt)).toHaveCount(0);

    // Go back online to establish fresh post-rollback receipts staggered by 10s.
    const lateSecondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${lateId}/excerpt`),
    );
    await page.context().setOffline(false);
    await tracker.waitForEarlyWave(2);
    await page.clock.runFor(10_000);
    tracker.releaseEarlyWave(2);
    await lateSecondResponse;

    await expect(page.getByText(earlyExcerpt)).toBeVisible();
    await expect(page.getByText(lateExcerpt)).toBeVisible();

    // Awake progression expires early at 60s while late remains visible with 10s left.
    await page.context().setOffline(true);
    await page.clock.runFor(50_000);
    await expect(page.getByText(earlyExcerpt)).toHaveCount(0);
    await expect(page.getByText(lateExcerpt)).toBeVisible();

    // Paused-monotonic suspend (+25s wall, 0ms mono) fails closed on the remaining live receipt.
    const beforeSleep = await page.evaluate(() => Date.now());
    await page.clock.setSystemTime(beforeSleep + 25_000);
    await page.clock.runFor(2_000);

    await expect(page.getByText(lateExcerpt)).toHaveCount(0);
  });

  test('retries a 503 upload excerpt independently while a slow sibling excerpt remains pending', async ({
    page,
  }) => {
    const runId = 'run-upload-503-independent-retry';
    const retryId = 'ev-upload-503-retry';
    const slowId = 'ev-upload-503-slow-sibling';
    const retrySha = '7'.repeat(64);
    const slowSha = '8'.repeat(64);
    const initialRetryExcerpt = 'Upload A initial excerpt before transient 503.';
    const recoveredRetryExcerpt = 'Upload A recovered excerpt while sibling B is still pending.';
    const slowExcerpt = 'Upload B sibling excerpt whose 30s revalidation remains pending.';
    const slowSecondRequested = createDeferred();
    const slowSecondGate = createDeferred();

    const tracker = await installWaveBackedUploadRoutes(page, {
      runId,
      objective:
        'Verify a 503 upload excerpt retries independently while sibling excerpts keep Promise.all pending.',
      waveCount: 3,
      first: {
        evidenceId: retryId,
        contentSha256: retrySha,
        sourceUri: 'urn:cerebro:upload:retry-503',
        locator: 'char:0-60',
        getExcerptResponse: (count) =>
          count === 2
            ? { status: 503, body: { detail: 'Temporary upstream outage for upload A' } }
            : {
                status: 200,
                body: {
                  evidence_id: retryId,
                  run_id: runId,
                  locator: 'char:0-60',
                  content_sha256: retrySha,
                  availability: 'available',
                  excerpt: count === 1 ? initialRetryExcerpt : recoveredRetryExcerpt,
                },
              },
      },
      second: {
        evidenceId: slowId,
        contentSha256: slowSha,
        sourceUri: 'urn:cerebro:upload:slow-sibling-503',
        locator: 'char:0-64',
        getExcerpt: async (count) => {
          if (count === 2) {
            slowSecondRequested.resolve();
            await slowSecondGate.promise;
          }
          return slowExcerpt;
        },
      },
    });

    await page.clock.install();
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(initialRetryExcerpt)).toBeVisible();
    await expect(page.getByText(slowExcerpt)).toBeVisible();
    expect(tracker.getCounts().excerpts[retryId]).toBe(1);
    expect(tracker.getCounts().excerpts[slowId]).toBe(1);

    const retry503Response = page.waitForResponse(
      (response) =>
        response.url().includes(`/runs/${runId}/evidence/${retryId}/excerpt`) &&
        response.status() === 503,
    );
    await page.clock.runFor(30_000);
    await retry503Response;

    await expect(page.getByText(initialRetryExcerpt)).toHaveCount(0);
    await expect(page.getByText(retrySha.slice(0, 12))).toBeVisible();
    await expect(page.getByText(slowExcerpt)).toBeVisible();
    expect(tracker.getCounts().excerpts[retryId]).toBe(2);

    const retryRecoveredResponse = page.waitForResponse(
      (response) =>
        response.url().includes(`/runs/${runId}/evidence/${retryId}/excerpt`) &&
        response.status() === 200,
    );
    await tracker.advanceWaves(0, 3);
    await retryRecoveredResponse;
    await slowSecondRequested.promise;

    await expect(page.getByText(recoveredRetryExcerpt)).toBeVisible();
    await expect(page.getByText(slowExcerpt)).toHaveCount(0);
    expect(tracker.getCounts().excerpts[retryId]).toBeGreaterThanOrEqual(3);
    expect(tracker.getCounts().excerpts[slowId]).toBe(2);

    const slowSecondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${slowId}/excerpt`),
    );
    slowSecondGate.resolve();
    await slowSecondResponse;

    await expect(page.getByText(recoveredRetryExcerpt)).toBeVisible();
    await expect(page.getByText(slowExcerpt)).toBeVisible();
  });

  test('stops independent retries for a 503 upload once a retry confirms unavailable while a sibling stays pending', async ({
    page,
  }) => {
    const runId = 'run-upload-503-retry-confirmed-unavailable';
    const retryId = 'ev-upload-503-confirmed-gone';
    const slowId = 'ev-upload-503-still-pending';
    const retrySha = '9'.repeat(64);
    const slowSha = 'a'.repeat(64);
    const initialRetryExcerpt = 'Upload A initial excerpt before 503 then confirmed purge.';
    const slowExcerpt = 'Upload B sibling excerpt still pending during confirmed purge.';
    const slowSecondRequested = createDeferred();
    const slowSecondGate = createDeferred();

    const tracker = await installWaveBackedUploadRoutes(page, {
      runId,
      objective:
        'Verify independent retry stops when confirmed unavailable while sibling stays pending.',
      waveCount: 6,
      first: {
        evidenceId: retryId,
        contentSha256: retrySha,
        sourceUri: 'urn:cerebro:upload:retry-confirmed-gone',
        locator: 'char:0-57',
        getExcerptResponse: (count) => {
          if (count === 1) {
            return {
              status: 200,
              body: {
                evidence_id: retryId,
                run_id: runId,
                locator: 'char:0-57',
                content_sha256: retrySha,
                availability: 'available',
                excerpt: initialRetryExcerpt,
              },
            };
          }
          if (count === 2) {
            return { status: 503, body: { detail: 'Transient upstream error' } };
          }
          return {
            status: 200,
            body: {
              evidence_id: retryId,
              run_id: runId,
              locator: 'char:0-57',
              content_sha256: retrySha,
              availability: 'unavailable',
              excerpt: null,
            },
          };
        },
      },
      second: {
        evidenceId: slowId,
        contentSha256: slowSha,
        sourceUri: 'urn:cerebro:upload:slow-confirmed-gone',
        locator: 'char:0-62',
        getExcerpt: async (count) => {
          if (count === 2) {
            slowSecondRequested.resolve();
            await slowSecondGate.promise;
          }
          return count === 1 ? slowExcerpt : null;
        },
      },
    });

    await page.clock.install();
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(initialRetryExcerpt)).toBeVisible();
    await expect(page.getByText(slowExcerpt)).toBeVisible();

    const retry503Response = page.waitForResponse(
      (response) =>
        response.url().includes(`/runs/${runId}/evidence/${retryId}/excerpt`) &&
        response.status() === 503,
    );
    await page.clock.runFor(30_000);
    await retry503Response;
    await expect(page.getByText(initialRetryExcerpt)).toHaveCount(0);

    const confirmedUnavailableResponse = page.waitForResponse(
      (response) =>
        response.url().includes(`/runs/${runId}/evidence/${retryId}/excerpt`) &&
        response.status() === 200,
    );
    await tracker.advanceWaves(0, 3);
    await confirmedUnavailableResponse;
    expect(tracker.getCounts().excerpts[retryId]).toBe(3);

    await tracker.advanceWaves(3, 3);
    await slowSecondRequested.promise;
    expect(tracker.getCounts().excerpts[retryId]).toBe(3);

    const slowSecondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${slowId}/excerpt`),
    );
    slowSecondGate.resolve();
    await slowSecondResponse;

    const evidenceAfterBothUnavailable = tracker.getCounts().evidence;
    await page.clock.runFor(60_000);
    expect(tracker.getCounts().evidence).toBe(evidenceAfterBothUnavailable);
  });

  test('bounds 12 transient 503 upload retries to the 4-request concurrency cap while a sibling stays pending', async ({
    page,
  }) => {
    const runId = 'run-upload-503-bounded-retries';
    const slowId = 'ev-upload-503-slow-cap';
    const slowSha = 'c'.repeat(64);
    const slowInitialExcerpt = 'Slow sibling upload initial excerpt before bounded retry wave.';
    const slowRecoveredExcerpt = 'Slow sibling upload excerpt resolved after bounded retries.';
    const preBlockers = Array.from({ length: 8 }, (unusedBlocker, idx) => {
      void unusedBlocker;
      return `ev-search-cap-pre-${idx + 1}`;
    });
    const retryItems = Array.from({ length: 12 }, (unusedItem, idx) => {
      void unusedItem;
      const suffix = String(idx + 1).padStart(2, '0');
      return {
        evidenceId: `ev-upload-503-cap-${suffix}`,
        contentSha256: `${suffix}${'d'.repeat(62)}`,
        sourceUri: `urn:cerebro:upload:retry-cap-${suffix}`,
        initialExcerpt: `Upload ${suffix} initial excerpt before transient 503.`,
        recoveredExcerpt: `Upload ${suffix} recovered via bounded retry while sibling pending.`,
      };
    });
    const firstRetry = retryItems[0];
    const middleRetry = retryItems[5];
    const lastRetry = retryItems[11];
    if (!firstRetry || !middleRetry || !lastRetry) {
      throw new Error('Expected 12 retry upload fixtures');
    }

    const retryById = new Map(retryItems.map((item) => [item.evidenceId, item]));
    const requestCounts = new Map<string, number>();
    const wave2PreGates = new Map<string, () => void>();
    let inFlight = 0;
    let peakInFlight = 0;
    let retryInFlight = 0;
    let peakRetryInFlight = 0;
    let secondWave503Done = 0;
    let retryArrivals = 0;
    const slowSecondRequested = createDeferred();
    const slowSecondGate = createDeferred();
    const allSecondWave503Done = createDeferred();
    const waitingRetries: (() => void)[] = [];

    const buildEvidenceItems = () => [
      ...retryItems.map((item) => ({
        evidence_id: item.evidenceId,
        source_type: 'uploaded_document',
        source_uri: item.sourceUri,
        locator: 'char:0-66',
        content_sha256: item.contentSha256,
        trust: 'user_supplied',
        acquired_at: '2026-12-01T10:00:11Z',
        source_status: 'available',
      })),
      ...preBlockers.map((id, idx) => buildSearchBlockerItem(id, idx, 'e')),
      {
        evidence_id: slowId,
        source_type: 'uploaded_document',
        source_uri: 'urn:cerebro:upload:slow-cap',
        locator: 'char:0-62',
        content_sha256: slowSha,
        trust: 'user_supplied',
        acquired_at: '2026-12-01T10:00:10Z',
        source_status: 'available',
      },
    ];

    const fulfillRetryExcerpt = async (
      route: PlaywrightRoute,
      item: (typeof retryItems)[number],
      count: number,
    ) => {
      if (count === 1) {
        await fulfillJson(route, {
          evidence_id: item.evidenceId,
          run_id: runId,
          locator: 'char:0-66',
          content_sha256: item.contentSha256,
          availability: 'available',
          excerpt: item.initialExcerpt,
        });
        return;
      }
      if (count === 2) {
        await route.fulfill({
          status: 503,
          contentType: 'application/json',
          body: JSON.stringify({ detail: 'Transient 503 during revalidation' }),
        });
        secondWave503Done += 1;
        if (secondWave503Done === retryItems.length) allSecondWave503Done.resolve();
        return;
      }
      retryInFlight += 1;
      peakRetryInFlight = Math.max(peakRetryInFlight, retryInFlight);
      retryArrivals += 1;
      const gate = createDeferred();
      waitingRetries.push(gate.resolve);
      await gate.promise;
      retryInFlight -= 1;
      await fulfillJson(route, {
        evidence_id: item.evidenceId,
        run_id: runId,
        locator: 'char:0-66',
        content_sha256: item.contentSha256,
        availability: 'available',
        excerpt: item.recoveredExcerpt,
      });
    };

    const handleExcerptRoute = async (route: PlaywrightRoute, evidenceId: string) => {
      const count = (requestCounts.get(evidenceId) ?? 0) + 1;
      requestCounts.set(evidenceId, count);
      inFlight += 1;
      peakInFlight = Math.max(peakInFlight, inFlight);
      try {
        if (preBlockers.includes(evidenceId)) {
          if (count === 2) {
            const gate = createDeferred();
            wave2PreGates.set(evidenceId, gate.resolve);
            await gate.promise;
          }
          await fulfillJson(route, {
            evidence_id: evidenceId,
            run_id: runId,
            locator: 'char:0-20',
            content_sha256: 'e'.repeat(64),
            availability: 'unavailable',
            excerpt: null,
          });
          return;
        }
        if (evidenceId === slowId) {
          if (count === 2) {
            slowSecondRequested.resolve();
            await slowSecondGate.promise;
          }
          await fulfillJson(route, {
            evidence_id: slowId,
            run_id: runId,
            locator: 'char:0-62',
            content_sha256: slowSha,
            availability: 'available',
            excerpt: count === 1 ? slowInitialExcerpt : slowRecoveredExcerpt,
          });
          return;
        }
        const item = retryById.get(evidenceId);
        if (item === undefined) {
          await route.fulfill({ status: 404, body: '{}' });
          return;
        }
        await fulfillRetryExcerpt(route, item, count);
      } finally {
        inFlight -= 1;
      }
    };

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify 12 transient 503 upload retries share the 4-request concurrency cap with a pending sibling.',
      onEvidence: async (route) => {
        await fulfillJson(route, {
          run_id: runId,
          items: buildEvidenceItems(),
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: handleExcerptRoute,
    });

    await page.clock.install();
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(slowInitialExcerpt)).toBeVisible();
    await expect(page.getByText(firstRetry.initialExcerpt)).toBeVisible();
    await expect(page.getByText(lastRetry.initialExcerpt)).toBeVisible();
    expect(peakInFlight).toBeLessThanOrEqual(4);

    // Trigger 30s revalidation: all 12 siblings hit 503; drain 2 pre-blocker waves (20s) so slowId holds 1 slot at t=50s.
    await page.clock.runFor(30_000);
    await allSecondWave503Done.promise;
    for (const startIdx of [0, 4]) {
      await expect.poll(() => wave2PreGates.size).toBeGreaterThanOrEqual(startIdx + 4);
      await page.clock.runFor(10_000);
      for (const id of preBlockers.slice(startIdx, startIdx + 4)) {
        wave2PreGates.get(id)?.();
      }
    }
    await slowSecondRequested.promise;
    expect(peakInFlight).toBeLessThanOrEqual(4);
    await expect.poll(() => inFlight).toBe(1);

    // Advance 10s to t=60s so all 12 independent retry timers fire while slow sibling holds 1 slot (10s in flight < 15s timeout).
    await page.clock.runFor(10_000);
    await expect.poll(() => waitingRetries.length).toBeGreaterThanOrEqual(3);
    await page.clock.runFor(200);

    // At most 3 retries may run concurrently alongside the 1 pending sibling (total cap = 4).
    expect(peakInFlight).toBeLessThanOrEqual(4);
    expect(peakRetryInFlight).toBeLessThanOrEqual(3);
    expect(inFlight).toBe(4);
    expect(waitingRetries).toHaveLength(3);
    expect(retryArrivals).toBe(3);

    // Release retries wave by wave and confirm all 12 make progress without exceeding the cap.
    let released = 0;
    while (released < retryItems.length) {
      expect(peakInFlight).toBeLessThanOrEqual(4);
      expect(peakRetryInFlight).toBeLessThanOrEqual(3);
      const batch = waitingRetries.splice(0);
      released += batch.length;
      for (const resolve of batch) resolve();
      if (released < retryItems.length) {
        const expectedNext = Math.min(3, retryItems.length - released);
        await expect.poll(() => waitingRetries.length).toBe(expectedNext);
        await page.clock.runFor(50);
      }
    }

    expect(retryArrivals).toBe(12);
    expect(peakInFlight).toBe(4);
    expect(peakRetryInFlight).toBe(3);
    await expect.poll(() => inFlight).toBe(1);
    await expect(page.getByText(firstRetry.recoveredExcerpt)).toBeVisible();
    await expect(page.getByText(middleRetry.recoveredExcerpt)).toBeVisible();
    await expect(page.getByText(lastRetry.recoveredExcerpt)).toBeVisible();
    await expect(page.getByText(slowInitialExcerpt)).toHaveCount(0);

    // Release the slow sibling and confirm all excerpts remain visible.
    const slowSecondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${slowId}/excerpt`),
    );
    slowSecondGate.resolve();
    await slowSecondResponse;
    await expect(page.getByText(slowRecoveredExcerpt)).toBeVisible();
    await expect(page.getByText(firstRetry.recoveredExcerpt)).toBeVisible();
    await expect(page.getByText(lastRetry.recoveredExcerpt)).toBeVisible();
    expect(peakInFlight).toBe(4);
  });

  test('rejects a delayed pre-purge upload excerpt response instead of granting a fresh 60s receipt on arrival', async ({
    page,
  }) => {
    const runId = 'run-upload-delayed-prepurge-excerpt';
    const evidenceId = 'ev-upload-delayed-prepurge';
    const contentSha256 = 'e'.repeat(64);
    const prePurgeExcerpt = 'Prepared pre-purge upload excerpt that must expire from dispatch.';
    const firstRequested = createDeferred();
    const firstGate = createDeferred();
    const secondRequested = createDeferred();
    const secondGate = createDeferred();
    let excerptCount = 0;
    let evidenceCount = 0;
    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify delayed pre-purge upload excerpt responses date freshness from dispatch and reject stale arrival.',
      onEvidence: async (route) => {
        evidenceCount += 1;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: evidenceId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:delayed-prepurge',
              locator: 'char:0-65',
              content_sha256: contentSha256,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        if (id !== evidenceId) {
          await route.fulfill({ status: 404, body: '{}' });
          return;
        }
        excerptCount += 1;
        const count = excerptCount;
        if (count === 1) {
          firstRequested.resolve();
          await firstGate.promise;
        }
        if (count === 2) {
          secondRequested.resolve();
          await secondGate.promise;
        }
        await fulfillJson(route, {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'char:0-65',
          content_sha256: contentSha256,
          availability: count <= 2 ? 'available' : 'unavailable',
          excerpt: count <= 2 ? prePurgeExcerpt : null,
        });
      },
    });

    await page.clock.install({ time: new Date('2026-12-03T12:00:00Z') });
    await page.goto(`/app/runs/${runId}`);
    await firstRequested.promise;

    // Delay the first prepared response by 10s (under per-request timeout): receipt must reflect t=0 dispatch.
    await page.clock.runFor(10_000);
    firstGate.resolve();
    await expect(page.getByText(prePurgeExcerpt)).toBeVisible();

    // Offline for 50s (60s from dispatch, only 50s from arrival) must already expire the excerpt.
    await page.context().setOffline(true);
    await page.clock.runFor(50_000);
    await expect(page.getByText(prePurgeExcerpt)).toHaveCount(0);
    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();

    // Reconnect: hold a second prepared pre-purge response across a 90s gap and prove it never renders.
    await page.context().setOffline(false);
    await secondRequested.promise;
    const beforeDelay = await page.evaluate(() => Date.now());
    await page.clock.pauseAt(beforeDelay + 1_000);
    await page.clock.setSystemTime(beforeDelay + 90_000);
    await page.clock.runFor(0);

    await page.evaluate((target) => {
      const store = window as unknown as {
        sawDelayedPrePurge?: boolean;
        delayedPrePurgeObserver?: MutationObserver;
      };
      store.sawDelayedPrePurge = (document.body.textContent ?? '').includes(target);
      const observer = new MutationObserver(() => {
        if ((document.body.textContent ?? '').includes(target)) {
          store.sawDelayedPrePurge = true;
        }
      });
      observer.observe(document.documentElement, {
        childList: true,
        subtree: true,
        characterData: true,
      });
      store.delayedPrePurgeObserver = observer;
    }, prePurgeExcerpt);

    const secondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${evidenceId}/excerpt`),
    );
    secondGate.resolve();
    await secondResponse;
    await page.clock.runFor(0);

    await expect(page.getByText(prePurgeExcerpt)).toHaveCount(0);
    const sawDelayedPrePurge = await page.evaluate(() => {
      const store = window as unknown as {
        sawDelayedPrePurge?: boolean;
        delayedPrePurgeObserver?: MutationObserver;
      };
      store.delayedPrePurgeObserver?.disconnect();
      return Boolean(store.sawDelayedPrePurge);
    });
    expect(sawDelayedPrePurge).toBe(false);

    // Resuming lets retry confirm post-purge unavailability and stop polling.
    await page.clock.resume();
    await page.clock.runFor(30_000);
    await expect.poll(() => excerptCount).toBe(3);
    await expect(page.getByText(prePurgeExcerpt)).toHaveCount(0);
    const evidenceAfterPurge = evidenceCount;
    await page.clock.runFor(60_000);
    expect(evidenceCount).toBe(evidenceAfterPurge);
  });

  test('rejects a delayed pre-purge inline upload metadata response before publication', async ({
    page,
  }) => {
    const runId = 'run-upload-delayed-inline-metadata';
    const evidenceId = 'ev-upload-delayed-inline';
    const contentSha256 = 'f'.repeat(64);
    const inlinePrePurgeExcerpt =
      'Inline pre-purge upload excerpt delayed 90s that must never render.';
    const firstEvidenceRequested = createDeferred();
    const firstEvidenceGate = createDeferred();
    let evidenceCount = 0;
    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify delayed pre-purge inline upload metadata responses are rejected before publication.',
      onEvidence: async (route) => {
        evidenceCount += 1;
        const count = evidenceCount;
        if (count === 1) {
          firstEvidenceRequested.resolve();
          await firstEvidenceGate.promise;
        }
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: evidenceId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:delayed-inline',
              locator: 'char:0-66',
              content_sha256: contentSha256,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: count === 1 ? 'available' : 'source_purged',
              availability: count === 1 ? 'available' : 'unavailable',
              excerpt: count === 1 ? inlinePrePurgeExcerpt : null,
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
    });

    await page.clock.install({ time: new Date('2026-12-03T12:00:00Z') });
    await page.goto(`/app/runs/${runId}`);
    await firstEvidenceRequested.promise;
    const beforeDelay = await page.evaluate(() => Date.now());
    await page.clock.pauseAt(beforeDelay + 1_000);
    await page.clock.setSystemTime(beforeDelay + 90_000);
    await page.clock.runFor(0);

    await page.evaluate((target) => {
      const store = window as unknown as {
        sawDelayedInline?: boolean;
        delayedInlineObserver?: MutationObserver;
      };
      store.sawDelayedInline = (document.body.textContent ?? '').includes(target);
      const observer = new MutationObserver(() => {
        if ((document.body.textContent ?? '').includes(target)) {
          store.sawDelayedInline = true;
        }
      });
      observer.observe(document.documentElement, {
        childList: true,
        subtree: true,
        characterData: true,
      });
      store.delayedInlineObserver = observer;
    }, inlinePrePurgeExcerpt);

    const firstEvidenceResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence`),
    );
    firstEvidenceGate.resolve();
    await firstEvidenceResponse;
    await page.clock.runFor(0);

    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
    await expect(page.getByText(inlinePrePurgeExcerpt)).toHaveCount(0);
    const sawDelayedInline = await page.evaluate(() => {
      const store = window as unknown as {
        sawDelayedInline?: boolean;
        delayedInlineObserver?: MutationObserver;
      };
      store.delayedInlineObserver?.disconnect();
      return Boolean(store.sawDelayedInline);
    });
    expect(sawDelayedInline).toBe(false);

    // Retry confirms source_purged and stops polling.
    await page.clock.resume();
    await page.clock.runFor(30_000);
    await expect.poll(() => evidenceCount).toBe(2);
    await expect(page.getByText(inlinePrePurgeExcerpt)).toHaveCount(0);
    await page.clock.runFor(60_000);
    expect(evidenceCount).toBe(2);
  });

  test('releases scheduler slots via per-request timeout when four stalled excerpts block an upload 503 retry', async ({
    page,
  }) => {
    const runId = 'run-upload-stalled-slots-timeout';
    const retryId = 'ev-upload-slot-retry';
    const stallUploadId = 'ev-upload-stalled-slot';
    const tailId = 'ev-search-tail-slot';
    const preBlockers = Array.from({ length: 12 }, (_, idx) => `ev-search-pre-${idx + 1}`);
    const stalledSearches = ['ev-search-stall-1', 'ev-search-stall-2', 'ev-search-stall-3'];
    const retrySha = '1'.repeat(64);
    const stallUploadSha = '2'.repeat(64);
    const retryInitial = 'Retry upload initial excerpt before 503 and 4-slot stall.';
    const retryRecovered = 'Retry upload recovered after 4 stalled slots timed out.';
    const stallUploadInitial = 'Stalled upload initial excerpt before indefinite stall.';
    const stallUploadRecovered = 'Stalled upload recovered after timeout marked it retryable.';
    const counts = new Map<string, number>();
    const wave2PreGates = new Map<string, () => void>();
    const stalledStarted = new Set<string>();
    const allFourStalled = createDeferred();
    const cleanupStalled = createDeferred();
    const tailRequested = createDeferred();
    const tailGate = createDeferred();

    const buildItems = () => [
      {
        evidence_id: retryId,
        source_type: 'uploaded_document',
        source_uri: 'urn:cerebro:upload:slot-retry',
        locator: 'char:0-55',
        content_sha256: retrySha,
        trust: 'user_supplied',
        acquired_at: '2026-12-01T10:00:10Z',
        source_status: 'available',
      },
      ...preBlockers.map((id, idx) => buildSearchBlockerItem(id, idx, '3')),
      ...stalledSearches.map((id, idx) => buildSearchBlockerItem(id, idx + 20, '4')),
      {
        evidence_id: stallUploadId,
        source_type: 'uploaded_document',
        source_uri: 'urn:cerebro:upload:stalled-slot',
        locator: 'char:0-58',
        content_sha256: stallUploadSha,
        trust: 'user_supplied',
        acquired_at: '2026-12-01T10:00:13Z',
        source_status: 'available',
      },
      buildSearchBlockerItem(tailId, 40, '5'),
    ];

    const fulfillUpload = async (
      route: Parameters<Parameters<typeof page.route>[1]>[0],
      id: string,
      count: number,
    ) => {
      if (id === retryId) {
        if (count === 2) {
          await route.fulfill({
            status: 503,
            contentType: 'application/json',
            body: JSON.stringify({ detail: 'Transient 503 while 4 slots later stall' }),
          });
          return;
        }
        await fulfillJson(route, {
          evidence_id: retryId,
          run_id: runId,
          locator: 'char:0-55',
          content_sha256: retrySha,
          availability: 'available',
          excerpt: count === 1 ? retryInitial : retryRecovered,
        });
        return;
      }
      if (count === 2) {
        stalledStarted.add(id);
        if (stalledStarted.size === 4) allFourStalled.resolve();
        await cleanupStalled.promise;
        return;
      }
      await fulfillJson(route, {
        evidence_id: stallUploadId,
        run_id: runId,
        locator: 'char:0-58',
        content_sha256: stallUploadSha,
        availability: 'available',
        excerpt: count === 1 ? stallUploadInitial : stallUploadRecovered,
      });
    };

    const fulfillSearch = async (
      route: Parameters<Parameters<typeof page.route>[1]>[0],
      id: string,
      count: number,
    ) => {
      if (preBlockers.includes(id) && count === 2) {
        const gate = createDeferred();
        wave2PreGates.set(id, gate.resolve);
        await gate.promise;
      } else if (stalledSearches.includes(id) && count === 2) {
        stalledStarted.add(id);
        if (stalledStarted.size === 4) allFourStalled.resolve();
        await cleanupStalled.promise;
        return;
      } else if (id === tailId && count === 2) {
        tailRequested.resolve();
        await tailGate.promise;
      }
      await fulfillJson(route, {
        evidence_id: id,
        run_id: runId,
        locator: 'char:0-20',
        content_sha256: '3'.repeat(64),
        availability: count === 1 ? 'unavailable' : 'available',
        excerpt: count === 1 ? null : `Search excerpt ${id}`,
      });
    };

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify per-request timeout frees four stalled scheduler slots so upload 503 retries recover.',
      onEvidence: async (route) => {
        await fulfillJson(route, {
          run_id: runId,
          items: buildItems(),
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        const count = (counts.get(id) ?? 0) + 1;
        counts.set(id, count);
        if (id === retryId || id === stallUploadId) {
          await fulfillUpload(route, id, count);
        } else {
          await fulfillSearch(route, id, count);
        }
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect(page.getByText(retryInitial)).toBeVisible();
      await expect(page.getByText(stallUploadInitial)).toBeVisible();

      // Trigger wave 2 at t=30s: retryId hits 503 (schedules retry for t=60s); drain pre-blockers to t=55s.
      await page.clock.runFor(30_000);
      await expect(page.getByText(retryInitial)).toHaveCount(0);
      expect(counts.get(retryId)).toBe(2);

      // Drain 3 waves of 4 pre-blockers over 25s (10s + 10s + 5s) so all 4 stalled items occupy all 4 slots at t=55s.
      for (const [startIdx, stepMs] of [
        [0, 10_000],
        [4, 10_000],
        [8, 5_000],
      ] as const) {
        await expect.poll(() => wave2PreGates.size).toBeGreaterThanOrEqual(startIdx + 4);
        await page.clock.runFor(stepMs);
        for (const id of preBlockers.slice(startIdx, startIdx + 4)) {
          wave2PreGates.get(id)?.();
        }
      }

      await allFourStalled.promise;
      // Advance 5s to t=60s: retryId's independent retry fires while all 4 slots are occupied by stalled requests.
      await page.clock.runFor(5_000);
      expect(counts.get(retryId)).toBe(2);

      // Advance 10s to t=70s (15s after stalled requests started at t=55s): timeout aborts all 4 stalled slots.
      await page.clock.runFor(10_500);
      await tailRequested.promise;
      await expect(page.getByText(retryRecovered)).toBeVisible();
      expect(counts.get(retryId)).toBeGreaterThanOrEqual(3);
      await expect(page.getByText(stallUploadInitial)).toHaveCount(0);

      // Release tail sibling so Promise.all finishes, then confirm the timed-out upload retries and recovers.
      tailGate.resolve();
      await page.clock.runFor(30_000);
      await expect(page.getByText(stallUploadRecovered)).toBeVisible();
      await expect(page.getByText(retryRecovered)).toBeVisible();
    } finally {
      cleanupStalled.resolve();
    }
  });

  test('revalidates live uploaded-document 200 excerpts every 30s while sibling Promise.all stays pending, including after 503 recovery, and stops on purge or completion', async ({
    page,
  }) => {
    const runId = 'run-upload-live-independent-revalidate';
    const liveId = 'ev-upload-live-200';
    const recoverId = 'ev-upload-recover-then-live';
    const liveSha = '6'.repeat(64);
    const recoverSha = '7'.repeat(64);
    const searchWaves = Array.from({ length: 10 }, (unusedWave, wave) => {
      void unusedWave;
      return Array.from({ length: 4 }, (unusedSlot, slot) => {
        void unusedSlot;
        return `ev-search-w${wave + 1}-s${slot + 1}`;
      });
    });
    const allSearchIds = searchWaves.flat();
    const counts = new Map<string, number>();
    const wave2SearchGates = new Map<string, () => void>();
    let evidenceCount = 0;

    const buildItems = () => [
      {
        evidence_id: liveId,
        source_type: 'uploaded_document',
        source_uri: 'urn:cerebro:upload:live-200',
        locator: 'char:0-50',
        content_sha256: liveSha,
        trust: 'user_supplied',
        acquired_at: '2026-12-01T10:00:10Z',
        source_status: 'available',
      },
      {
        evidence_id: recoverId,
        source_type: 'uploaded_document',
        source_uri: 'urn:cerebro:upload:recover-then-live',
        locator: 'char:0-50',
        content_sha256: recoverSha,
        trust: 'user_supplied',
        acquired_at: '2026-12-01T10:00:11Z',
        source_status: 'available',
      },
      ...allSearchIds.map((id, idx) => ({
        evidence_id: id,
        source_type: 'search_result',
        source_uri: `https://example.org/live-wave/${idx + 1}`,
        locator: 'char:0-20',
        content_sha256: `${String(idx + 10).padStart(2, '0')}${'8'.repeat(62)}`,
        trust: 'external',
        acquired_at: '2026-12-01T10:00:12Z',
        source_status: 'available',
      })),
    ];

    const fulfillUpload = async (
      route: Parameters<Parameters<typeof page.route>[1]>[0],
      id: string,
      count: number,
    ) => {
      if (id === liveId) {
        const texts: Record<number, string | null> = {
          1: 'Live upload initial excerpt.',
          2: 'Live upload wave-2 excerpt.',
          3: 'Live upload independent 30s refresh excerpt.',
        };
        const excerpt = texts[count] ?? null;
        await fulfillJson(route, {
          evidence_id: liveId,
          run_id: runId,
          locator: 'char:0-50',
          content_sha256: liveSha,
          availability: excerpt === null ? 'unavailable' : 'available',
          excerpt,
        });
        return;
      }
      if (count === 2) {
        await route.fulfill({
          status: 503,
          contentType: 'application/json',
          body: JSON.stringify({ detail: 'Temporary 503 before recovery and live refresh' }),
        });
        return;
      }
      const texts: Record<number, string | null> = {
        1: 'Recover upload initial excerpt.',
        3: 'Recover upload 503-to-200 recovered excerpt.',
        4: 'Recover upload post-recovery 30s refreshed excerpt.',
      };
      const excerpt = texts[count] ?? null;
      await fulfillJson(route, {
        evidence_id: recoverId,
        run_id: runId,
        locator: 'char:0-50',
        content_sha256: recoverSha,
        availability: excerpt === null ? 'unavailable' : 'available',
        excerpt,
      });
    };

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify live upload 200 excerpts independently revalidate every 30s while sibling Promise.all stays pending.',
      onEvidence: async (route) => {
        evidenceCount += 1;
        await fulfillJson(route, {
          run_id: runId,
          items: buildItems(),
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        const count = (counts.get(id) ?? 0) + 1;
        counts.set(id, count);
        if (id === liveId || id === recoverId) {
          await fulfillUpload(route, id, count);
          return;
        }
        if (count === 2) {
          const gate = createDeferred();
          wave2SearchGates.set(id, gate.resolve);
          await gate.promise;
        }
        await fulfillJson(route, {
          evidence_id: id,
          run_id: runId,
          locator: 'char:0-20',
          content_sha256: '8'.repeat(64),
          availability: count === 1 ? 'unavailable' : 'available',
          excerpt: count === 1 ? null : `Search wave ${id}`,
        });
      },
    });

    const advanceSearchWaves = async (startWave: number, waveCount: number) => {
      for (let offset = 0; offset < waveCount; offset += 1) {
        const wave = searchWaves[startWave + offset];
        if (wave === undefined) throw new Error('Missing search wave fixture');
        for (const id of wave) {
          await expect.poll(() => wave2SearchGates.has(id)).toBe(true);
        }
        await page.clock.runFor(10_000);
        for (const id of wave) {
          wave2SearchGates.get(id)?.();
        }
      }
    };

    await page.clock.install();
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Live upload initial excerpt.')).toBeVisible();
    await expect(page.getByText('Recover upload initial excerpt.')).toBeVisible();
    expect(evidenceCount).toBe(1);

    // Wave 2 starts at t=30s: liveId returns 200, recoverId returns 503, search waves hold Promise.all open.
    await page.clock.runFor(30_000);
    await expect(page.getByText('Live upload wave-2 excerpt.')).toBeVisible();
    await expect(page.getByText('Recover upload initial excerpt.')).toHaveCount(0);
    expect(counts.get(liveId)).toBe(2);
    expect(counts.get(recoverId)).toBe(2);

    // +30s (3 waves x 10s = t=60s): liveId independently refreshes to count=3; recoverId recovers 503->200 to count=3.
    await advanceSearchWaves(0, 3);
    await expect(page.getByText('Live upload independent 30s refresh excerpt.')).toBeVisible();
    await expect(page.getByText('Recover upload 503-to-200 recovered excerpt.')).toBeVisible();
    expect(counts.get(liveId)).toBe(3);
    expect(counts.get(recoverId)).toBe(3);

    // +30s (3 waves x 10s = t=90s): liveId confirms purge (count=4) and stops; recoverId refreshes after 503->200 (count=4).
    await advanceSearchWaves(3, 3);
    await expect(page.getByText('Live upload independent 30s refresh excerpt.')).toHaveCount(0);
    await expect(page.getByText('Recover upload post-recovery 30s refreshed excerpt.')).toBeVisible();
    expect(counts.get(liveId)).toBe(4);
    expect(counts.get(recoverId)).toBe(4);

    // +30s (3 waves x 10s = t=120s): liveId stayed stopped at 4; recoverId confirms purge (count=5) and clears.
    await advanceSearchWaves(6, 3);
    await expect(page.getByText('Recover upload post-recovery 30s refreshed excerpt.')).toHaveCount(0);
    expect(counts.get(liveId)).toBe(4);
    expect(counts.get(recoverId)).toBe(5);

    // Finish the last search wave so Promise.all completes and disposes all timers.
    await advanceSearchWaves(9, 1);
    const evidenceAfterCompletion = evidenceCount;
    await page.clock.runFor(60_000);
    expect(evidenceCount).toBe(evidenceAfterCompletion);
    expect(counts.get(liveId)).toBe(4);
    expect(counts.get(recoverId)).toBe(5);
  });

  test('cleans up independent live-upload refresh timers when navigating away aborts a pending collection fetch', async ({
    page,
  }) => {
    const runId = 'run-upload-live-abort-cleanup';
    const liveId = 'ev-upload-live-abort';
    const liveSha = '9'.repeat(64);
    const siblingIds = ['ev-search-abort-1', 'ev-search-abort-2'];
    const counts = new Map<string, number>();
    const siblingGates = new Map<string, () => void>();
    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify navigating away aborts and cleans up independent live-upload refresh timers.',
      onEvidence: async (route) => {
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: liveId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:live-abort',
              locator: 'char:0-40',
              content_sha256: liveSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
            ...siblingIds.map((id, idx) => buildSearchBlockerItem(id, idx, 'a')),
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        const count = (counts.get(id) ?? 0) + 1;
        counts.set(id, count);
        if (id === liveId) {
          await fulfillJson(route, {
            evidence_id: liveId,
            run_id: runId,
            locator: 'char:0-40',
            content_sha256: liveSha,
            availability: 'available',
            excerpt: 'Live upload excerpt with pending independent refresh.',
          });
          return;
        }
        if (count === 2) {
          const gate = createDeferred();
          siblingGates.set(id, gate.resolve);
          await gate.promise;
        }
        await fulfillJson(route, {
          evidence_id: id,
          run_id: runId,
          locator: 'char:0-20',
          content_sha256: 'a'.repeat(64),
          availability: count === 1 ? 'unavailable' : 'available',
          excerpt: count === 1 ? null : `Sibling ${id}`,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect(page.getByText('Live upload excerpt with pending independent refresh.')).toBeVisible();

      // Start wave 2: liveId finishes 200 (scheduling 30s independent refresh) while siblings remain pending.
      await page.clock.runFor(30_000);
      await expect.poll(() => counts.get(liveId)).toBe(2);
      await expect.poll(() => siblingGates.size).toBe(siblingIds.length);

      // Navigate away to abort the query and prove no independent live-upload refresh fires later.
      await page.getByRole('button', { name: 'Back to run ledger' }).click();
      await expect(page.getByRole('link', { name: /Open run/ }).first()).toBeVisible();

      await page.clock.runFor(90_000);
      expect(counts.get(liveId)).toBe(2);
    } finally {
      for (const resolve of siblingGates.values()) resolve();
    }
  });

  test('treats a sole timed-out uploaded-document excerpt as retryable and recovers on the next revalidation', async ({
    page,
  }) => {
    const runId = 'run-upload-sole-timeout-retryable';
    const evidenceId = 'ev-upload-sole-timeout';
    const contentSha256 = 'c'.repeat(64);
    const recoveredExcerpt = 'Sole upload excerpt recovered after initial request timed out.';
    const firstStallCleanup = createDeferred();
    let evidenceCount = 0;
    let excerptCount = 0;

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify a sole timed-out upload excerpt is marked retryable and recovers automatically.',
      onEvidence: async (route) => {
        evidenceCount += 1;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: evidenceId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:sole-timeout',
              locator: 'char:0-62',
              content_sha256: contentSha256,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        if (id !== evidenceId) {
          await route.fulfill({ status: 404, body: '{}' });
          return;
        }
        excerptCount += 1;
        const count = excerptCount;
        if (count === 1) {
          await firstStallCleanup.promise;
          return;
        }
        await fulfillJson(route, {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'char:0-62',
          content_sha256: contentSha256,
          availability: count === 2 ? 'available' : 'unavailable',
          excerpt: count === 2 ? recoveredExcerpt : null,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect.poll(() => excerptCount).toBe(1);

      // Advance past the 15s per-request timeout: request aborts and renders unavailable (retryable).
      await page.clock.runFor(15_500);
      await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
      await expect(page.getByText(recoveredExcerpt)).toHaveCount(0);

      // Because timeout marked the upload retryable, 30s revalidation runs and recovers the excerpt.
      await page.clock.runFor(30_000);
      await expect(page.getByText(recoveredExcerpt)).toBeVisible();
      expect(excerptCount).toBe(2);

      // Confirmed unavailable stops further polling.
      await page.clock.runFor(30_000);
      await expect(page.getByText(recoveredExcerpt)).toHaveCount(0);
      const evidenceAfterPurge = evidenceCount;
      await page.clock.runFor(60_000);
      expect(evidenceCount).toBe(evidenceAfterPurge);
    } finally {
      firstStallCleanup.resolve();
    }
  });

  test('does not abort an already-dispatched 30s upload refresh on ordinary sibling completion while navigation abort still cancels it', async ({
    page,
  }) => {
    const runId = 'run-upload-completion-keeps-dispatched-refresh';
    const uploadId = 'ev-upload-in-flight-refresh';
    const uploadSha = 'd'.repeat(64);
    const wave2Excerpt = 'Upload excerpt active at t=30s whose t=60s refresh confirms purge after sibling finishes.';
    const searchWaves = Array.from({ length: 3 }, (unusedWave, wave) => {
      void unusedWave;
      return Array.from({ length: 4 }, (unusedSlot, slot) => {
        void unusedSlot;
        return `ev-search-comp-w${wave + 1}-s${slot + 1}`;
      });
    });
    const allSearchIds = searchWaves.flat();
    const counts = new Map<string, number>();
    const wave2SearchGates = new Map<string, () => void>();
    const refreshDispatched = createDeferred();
    const refreshGate = createDeferred();
    let evidenceCount = 0;
    let abortedRefreshRequests = 0;

    page.on('requestfailed', (request) => {
      if (request.url().includes(`/runs/${runId}/evidence/${uploadId}/excerpt`)) {
        abortedRefreshRequests += 1;
      }
    });

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify ordinary sibling completion lets an already-dispatched 30s upload refresh settle within its 15s timeout.',
      onEvidence: async (route) => {
        evidenceCount += 1;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: uploadId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:in-flight-refresh',
              locator: 'char:0-88',
              content_sha256: uploadSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
            ...allSearchIds.map((id, idx) => buildSearchBlockerItem(id, idx, 'd')),
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        const count = (counts.get(id) ?? 0) + 1;
        counts.set(id, count);
        if (id === uploadId) {
          if (count === 3) {
            refreshDispatched.resolve();
            await refreshGate.promise;
          }
          await fulfillJson(route, {
            evidence_id: uploadId,
            run_id: runId,
            locator: 'char:0-88',
            content_sha256: uploadSha,
            availability: count <= 2 ? 'available' : 'unavailable',
            excerpt: count <= 2 ? wave2Excerpt : null,
          });
          return;
        }
        if (count === 2) {
          const gate = createDeferred();
          wave2SearchGates.set(id, gate.resolve);
          await gate.promise;
        }
        await fulfillJson(route, {
          evidence_id: id,
          run_id: runId,
          locator: 'char:0-20',
          content_sha256: 'd'.repeat(64),
          availability: count === 1 ? 'unavailable' : 'available',
          excerpt: count === 1 ? null : `Search ${id}`,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect(page.getByText(wave2Excerpt)).toBeVisible();
      expect(counts.get(uploadId)).toBe(1);

      // Start wave 2 at t=30s: upload resolves live (count=2) and schedules t=60s refresh.
      await page.clock.runFor(30_000);
      await expect.poll(() => counts.get(uploadId)).toBe(2);

      // Advance search waves to t=60s so upload's independent refresh (count=3) dispatches while last wave is still open.
      for (const wave of searchWaves.slice(0, 2)) {
        for (const id of wave) await expect.poll(() => wave2SearchGates.has(id)).toBe(true);
        await page.clock.runFor(10_000);
        for (const id of wave) wave2SearchGates.get(id)?.();
      }
      const lastWave = searchWaves[2];
      if (!lastWave) throw new Error('Expected final search wave');
      for (const id of lastWave) await expect.poll(() => wave2SearchGates.has(id)).toBe(true);
      await page.clock.runFor(10_000);
      // Release one slot so the high-priority refresh dispatches while other siblings finish right after.
      const [firstLastId, ...restLastIds] = lastWave;
      if (firstLastId === undefined) throw new Error('Expected wave slot');
      wave2SearchGates.get(firstLastId)?.();
      await refreshDispatched.promise;
      expect(counts.get(uploadId)).toBe(3);

      // Complete all remaining siblings at t=60.5s while count=3 refresh is in flight.
      await page.clock.runFor(500);
      for (const id of restLastIds) wave2SearchGates.get(id)?.();

      // Advance 4s (well under 15s timeout): refresh must NOT have been aborted by sibling completion.
      await page.clock.runFor(4_000);
      expect(abortedRefreshRequests).toBe(0);

      // Refresh resolves with confirmed unavailable: plaintext clears immediately and polling stops.
      const purgeResponse = page.waitForResponse((response) =>
        response.url().includes(`/runs/${runId}/evidence/${uploadId}/excerpt`),
      );
      refreshGate.resolve();
      await purgeResponse;

      await expect(page.getByText(wave2Excerpt)).toHaveCount(0);
      expect(abortedRefreshRequests).toBe(0);
      const evidenceAfterPurge = evidenceCount;
      await page.clock.runFor(60_000);
      expect(evidenceCount).toBe(evidenceAfterPurge);
    } finally {
      refreshGate.resolve();
      for (const resolve of wave2SearchGates.values()) resolve();
    }
  });

  test('cancels an already-dispatched 30s upload refresh immediately on navigation abort after sibling completion', async ({
    page,
  }) => {
    const runId = 'run-upload-nav-abort-dispatched-refresh';
    const uploadId = 'ev-upload-nav-abort-refresh';
    const uploadSha = 'e'.repeat(64);
    const liveExcerpt = 'Upload excerpt whose post-sibling in-flight refresh cancels on navigation.';
    const searchWaves = Array.from({ length: 3 }, (unusedWave, wave) => {
      void unusedWave;
      return Array.from({ length: 4 }, (unusedSlot, slot) => {
        void unusedSlot;
        return `ev-search-nav-w${wave + 1}-s${slot + 1}`;
      });
    });
    const allSearchIds = searchWaves.flat();
    const counts = new Map<string, number>();
    const wave2SearchGates = new Map<string, () => void>();
    const refreshDispatched = createDeferred();
    const refreshGate = createDeferred();
    const refreshAborted = createDeferred();
    let abortedRefreshRequests = 0;

    page.on('requestfailed', (request) => {
      if (request.url().includes(`/runs/${runId}/evidence/${uploadId}/excerpt`)) {
        abortedRefreshRequests += 1;
        refreshAborted.resolve();
      }
    });

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify navigation abort cancels an already-dispatched 30s upload refresh even after siblings complete.',
      onEvidence: async (route) => {
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: uploadId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:nav-abort-refresh',
              locator: 'char:0-74',
              content_sha256: uploadSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
            ...allSearchIds.map((id, idx) => buildSearchBlockerItem(id, idx, 'e')),
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        const count = (counts.get(id) ?? 0) + 1;
        counts.set(id, count);
        if (id === uploadId) {
          if (count === 3) {
            refreshDispatched.resolve();
            await refreshGate.promise;
            return;
          }
          await fulfillJson(route, {
            evidence_id: uploadId,
            run_id: runId,
            locator: 'char:0-74',
            content_sha256: uploadSha,
            availability: 'available',
            excerpt: liveExcerpt,
          });
          return;
        }
        if (count === 2) {
          const gate = createDeferred();
          wave2SearchGates.set(id, gate.resolve);
          await gate.promise;
        }
        await fulfillJson(route, {
          evidence_id: id,
          run_id: runId,
          locator: 'char:0-20',
          content_sha256: 'e'.repeat(64),
          availability: count === 1 ? 'unavailable' : 'available',
          excerpt: count === 1 ? null : `Search ${id}`,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect(page.getByText(liveExcerpt)).toBeVisible();

      await page.clock.runFor(30_000);
      await expect.poll(() => counts.get(uploadId)).toBe(2);

      for (const wave of searchWaves.slice(0, 2)) {
        for (const id of wave) await expect.poll(() => wave2SearchGates.has(id)).toBe(true);
        await page.clock.runFor(10_000);
        for (const id of wave) wave2SearchGates.get(id)?.();
      }
      const lastWave = searchWaves[2];
      if (!lastWave) throw new Error('Expected final search wave');
      for (const id of lastWave) await expect.poll(() => wave2SearchGates.has(id)).toBe(true);
      await page.clock.runFor(10_000);
      const [firstLastId, ...restLastIds] = lastWave;
      if (firstLastId === undefined) throw new Error('Expected wave slot');
      wave2SearchGates.get(firstLastId)?.();
      await refreshDispatched.promise;

      // Finish remaining siblings: ordinary completion must NOT abort the in-flight refresh;
      // navigating away before the 15s timeout MUST abort it immediately.
      for (const id of restLastIds) wave2SearchGates.get(id)?.();
      await page.clock.runFor(1_000);
      expect(abortedRefreshRequests).toBe(0);
      await page.getByRole('button', { name: 'Back to run ledger' }).click();
      await expect(page.getByRole('link', { name: /Open run/ }).first()).toBeVisible();
      await refreshAborted.promise;
      expect(abortedRefreshRequests).toBe(1);

      await page.clock.runFor(60_000);
      expect(counts.get(uploadId)).toBe(3);
    } finally {
      refreshGate.resolve();
      for (const resolve of wave2SearchGates.values()) resolve();
    }
  });

  test('polls at remaining upload receipt time when collection finishes just before the 30s refresh', async ({
    page,
  }) => {
    const runId = 'run-upload-remaining-poll-interval';
    const uploadId = 'ev-upload-remaining-poll';
    const uploadSha = 'f'.repeat(64);
    const wave1Excerpt = 'Upload excerpt fetched at t=0 whose sibling finishes at t=28s.';
    const wave2Excerpt = 'Upload excerpt refreshed on time at t=30s instead of drifting to t=58s.';
    const searchWaves = Array.from({ length: 3 }, (unusedWave, wave) => {
      void unusedWave;
      return Array.from({ length: 4 }, (unusedSlot, slot) => {
        void unusedSlot;
        return `ev-search-rem-w${wave + 1}-s${slot + 1}`;
      });
    });
    const allSearchIds = searchWaves.flat();
    const counts = new Map<string, number>();
    const wave1SearchGates = new Map<string, () => void>();
    let evidenceCount = 0;

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify next query poll uses remaining time from each upload receipt when collection finishes just before 30s.',
      onEvidence: async (route) => {
        evidenceCount += 1;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: uploadId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:remaining-poll',
              locator: 'char:0-71',
              content_sha256: uploadSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
            ...allSearchIds.map((id, idx) => buildSearchBlockerItem(id, idx, 'f')),
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        const count = (counts.get(id) ?? 0) + 1;
        counts.set(id, count);
        if (id === uploadId) {
          const excerpt = [wave1Excerpt, wave2Excerpt][count - 1] ?? null;
          await fulfillJson(route, {
            evidence_id: uploadId,
            run_id: runId,
            locator: 'char:0-71',
            content_sha256: uploadSha,
            availability: excerpt === null ? 'unavailable' : 'available',
            excerpt,
          });
          return;
        }
        if (count === 1) {
          const gate = createDeferred();
          wave1SearchGates.set(id, gate.resolve);
          await gate.promise;
        }
        await fulfillJson(route, {
          evidence_id: id,
          run_id: runId,
          locator: 'char:0-20',
          content_sha256: 'f'.repeat(64),
          availability: 'available',
          excerpt: `Search ${id}`,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect.poll(() => counts.get(uploadId)).toBe(1);

      // Hold siblings for 28s total (10s + 10s + 8s) so collection finishes 2s before the 30s refresh.
      for (const [waveIdx, holdMs] of [
        [0, 10_000],
        [1, 10_000],
        [2, 8_000],
      ] as const) {
        const wave = searchWaves[waveIdx];
        if (!wave) throw new Error('Expected search wave');
        for (const id of wave) await expect.poll(() => wave1SearchGates.has(id)).toBe(true);
        await page.clock.runFor(holdMs);
        for (const id of wave) wave1SearchGates.get(id)?.();
      }

      await expect(page.getByText(wave1Excerpt)).toBeVisible();
      expect(evidenceCount).toBe(1);
      expect(counts.get(uploadId)).toBe(1);

      // Only 2.5s later (t=30.5s, NOT flat +30s at t=58s), TanStack Query MUST poll and refresh uploadId.
      await page.clock.runFor(2_500);
      await expect(page.getByText(wave2Excerpt)).toBeVisible();
      expect(evidenceCount).toBe(2);
      expect(counts.get(uploadId)).toBe(2);
    } finally {
      for (const resolve of wave1SearchGates.values()) resolve();
    }
  });

  test('revalidates inline live and retries stale inline uploaded_document entries via the bounded scheduler while siblings stay pending', async ({
    page,
  }) => {
    const runId = 'run-upload-inline-independent-scheduler';
    const inlineLiveId = 'ev-upload-inline-live';
    const inlineStaleId = 'ev-upload-inline-stale';
    const inlineLiveSha = '4'.repeat(64);
    const inlineStaleSha = '5'.repeat(64);
    const liveInitialText = 'Inline live upload excerpt from page 2 before 30s refresh.';
    const liveRefreshedText = 'Inline live upload excerpt refreshed at 30s while siblings pending.';
    const staleInlineText = 'Stale inline upload plaintext from delayed page 1 that must never render.';
    const staleRecoveredText = 'Stale inline upload excerpt recovered via 30s retry while siblings pending.';
    const searchWaves = Array.from({ length: 7 }, (unusedWave, wave) => {
      void unusedWave;
      return Array.from({ length: 4 }, (unusedSlot, slot) => {
        void unusedSlot;
        return `ev-search-inl-w${wave + 1}-s${slot + 1}`;
      });
    });
    const allSearchIds = searchWaves.flat();
    const counts = new Map<string, number>();
    const searchGates = new Map<string, () => void>();
    const page1Requested = createDeferred();
    const page1Gate = createDeferred();
    let evidencePageCalls = 0;

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify inline live and stale-retryable uploaded_document entries join the independent bounded refresh/retry scheduler while siblings remain pending.',
      onEvidence: async (route) => {
        const cursor = new URL(route.request().url()).searchParams.get('cursor');
        evidencePageCalls += 1;
        if (cursor === null) {
          page1Requested.resolve();
          await page1Gate.promise;
          await fulfillJson(route, {
            run_id: runId,
            items: [
              {
                evidence_id: inlineStaleId,
                source_type: 'uploaded_document',
                source_uri: 'urn:cerebro:upload:inline-stale',
                locator: 'char:0-73',
                content_sha256: inlineStaleSha,
                trust: 'user_supplied',
                acquired_at: '2026-12-01T10:00:10Z',
                source_status: 'available',
                availability: 'available',
                excerpt: staleInlineText,
              },
            ],
            next_cursor: 'page-2',
            has_more: true,
          });
          return;
        }
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: inlineLiveId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:inline-live',
              locator: 'char:0-67',
              content_sha256: inlineLiveSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:11Z',
              source_status: 'available',
              availability: 'available',
              excerpt: liveInitialText,
            },
            ...allSearchIds.map((id, idx) => buildSearchBlockerItem(id, idx, '4')),
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        const count = (counts.get(id) ?? 0) + 1;
        counts.set(id, count);
        if (id === inlineLiveId) {
          await fulfillJson(route, {
            evidence_id: inlineLiveId,
            run_id: runId,
            locator: 'char:0-67',
            content_sha256: inlineLiveSha,
            availability: count === 1 ? 'available' : 'unavailable',
            excerpt: count === 1 ? liveRefreshedText : null,
          });
          return;
        }
        if (id === inlineStaleId) {
          await fulfillJson(route, {
            evidence_id: inlineStaleId,
            run_id: runId,
            locator: 'char:0-73',
            content_sha256: inlineStaleSha,
            availability: count === 1 ? 'available' : 'unavailable',
            excerpt: count === 1 ? staleRecoveredText : null,
          });
          return;
        }
        const gate = createDeferred();
        searchGates.set(id, gate.resolve);
        await gate.promise;
        await fulfillJson(route, {
          evidence_id: id,
          run_id: runId,
          locator: 'char:0-20',
          content_sha256: '4'.repeat(64),
          availability: 'available',
          excerpt: `Search ${id}`,
        });
      },
    });

    const advanceWaves = async (startWave: number, waveCount: number) => {
      for (let offset = 0; offset < waveCount; offset += 1) {
        const wave = searchWaves[startWave + offset];
        if (!wave) throw new Error('Expected search wave');
        for (const id of wave) await expect.poll(() => searchGates.has(id)).toBe(true);
        await page.clock.runFor(10_000);
        for (const id of wave) searchGates.get(id)?.();
      }
    };

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await page1Requested.promise;

      // Delay page 1 across a 65s wall-clock gap so inlineStaleId arrives stale-retryable; page 2 then arrives fresh with inlineLiveId.
      const beforePage1Gap = await page.evaluate(() => Date.now());
      await page.clock.pauseAt(beforePage1Gap + 1_000);
      await page.clock.setSystemTime(beforePage1Gap + 65_000);
      await page.clock.runFor(0);
      page1Gate.resolve();
      await expect.poll(() => evidencePageCalls).toBe(2);
      await page.clock.resume();
      expect(counts.get(inlineLiveId) ?? 0).toBe(0);
      expect(counts.get(inlineStaleId) ?? 0).toBe(0);

      // +30s (3 waves x 10s) while siblings stay pending: both inline live and inline stale-retryable hit /excerpt!
      await advanceWaves(0, 3);
      await expect.poll(() => counts.get(inlineLiveId)).toBe(1);
      await expect.poll(() => counts.get(inlineStaleId)).toBe(1);

      // +30s (3 waves x 10s) while siblings still pending: both refresh again and confirm unavailable, then stop.
      await advanceWaves(3, 3);
      await expect.poll(() => counts.get(inlineLiveId)).toBe(2);
      await expect.poll(() => counts.get(inlineStaleId)).toBe(2);

      // Finish final search wave: final collection preserves confirmed unavailable and stops polling.
      await advanceWaves(6, 1);
      await expect(page.getByText(staleInlineText)).toHaveCount(0);
      await expect(page.getByText(liveInitialText)).toHaveCount(0);
      await expect(page.getByText(liveRefreshedText)).toHaveCount(0);
      await expect(page.getByText(staleRecoveredText)).toHaveCount(0);

      const pageCallsAfterDone = evidencePageCalls;
      await page.clock.runFor(60_000);
      expect(evidencePageCalls).toBe(pageCallsAfterDone);
      expect(counts.get(inlineLiveId)).toBe(2);
      expect(counts.get(inlineStaleId)).toBe(2);
    } finally {
      page1Gate.resolve();
      for (const resolve of searchGates.values()) resolve();
    }
  });

  test('polls at the earliest remaining upload receipt time across mixed-age uploads when collection completes', async ({
    page,
  }) => {
    const runId = 'run-upload-mixed-age-remaining-poll';
    const earlyId = 'ev-upload-mixed-early';
    const lateId = 'ev-upload-mixed-late';
    const earlySha = '2'.repeat(64);
    const lateSha = '3'.repeat(64);
    const earlyExcerpt = 'Early upload excerpt refreshed at t=30s while late sibling is queued.';
    const lateWave1Excerpt = 'Late upload excerpt dispatched at t=40s when collection completes.';
    const lateWave2Excerpt = 'Late upload excerpt refreshed at t=60s (20s after t=40s completion).';
    const searchWaves = Array.from({ length: 4 }, (unusedWave, wave) => {
      void unusedWave;
      return Array.from({ length: 4 }, (unusedSlot, slot) => {
        void unusedSlot;
        return `ev-search-sqd-w${wave + 1}-s${slot + 1}`;
      });
    });
    const allSearchIds = searchWaves.flat();
    const counts = new Map<string, number>();
    const wave1SearchGates = new Map<string, () => void>();
    let evidenceCount = 0;

    const fulfillMixedUpload = async (route: PlaywrightRoute, id: string, count: number) => {
      const isEarly = id === earlyId;
      const excerpts = isEarly ? [earlyExcerpt, earlyExcerpt] : [lateWave1Excerpt, lateWave2Excerpt];
      const excerpt = excerpts[count - 1] ?? null;
      await fulfillJson(route, {
        evidence_id: id,
        run_id: runId,
        locator: isEarly ? 'char:0-69' : 'char:0-68',
        content_sha256: isEarly ? earlySha : lateSha,
        availability: excerpt === null ? 'unavailable' : 'available',
        excerpt,
      });
    };

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify collection completion with mixed-age upload receipts polls on the earliest remaining receipt deadline.',
      onEvidence: async (route) => {
        evidenceCount += 1;
        const wave = evidenceCount;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: earlyId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:mixed-early',
              locator: 'char:0-69',
              content_sha256: earlySha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: wave === 1 ? 'available' : 'source_purged',
            },
            ...allSearchIds.map((id, idx) => buildSearchBlockerItem(id, idx, '2')),
            {
              evidence_id: lateId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:mixed-late',
              locator: 'char:0-68',
              content_sha256: lateSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:15Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        const count = (counts.get(id) ?? 0) + 1;
        counts.set(id, count);
        if (id === earlyId || id === lateId) {
          await fulfillMixedUpload(route, id, count);
          return;
        }
        if (count === 1) {
          const gate = createDeferred();
          wave1SearchGates.set(id, gate.resolve);
          await gate.promise;
        }
        await fulfillJson(route, {
          evidence_id: id,
          run_id: runId,
          locator: 'char:0-20',
          content_sha256: '2'.repeat(64),
          availability: 'available',
          excerpt: `Search ${id}`,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect.poll(() => counts.get(earlyId)).toBe(1);

      // 4 waves x 10s = 40s: earlyId refreshes at t=30s (next poll at t=60s); lateId resolves at t=40s.
      for (const wave of searchWaves) {
        for (const id of wave) await expect.poll(() => wave1SearchGates.has(id)).toBe(true);
        await page.clock.runFor(10_000);
        for (const id of wave) wave1SearchGates.get(id)?.();
      }
      await expect(page.getByText(lateWave1Excerpt)).toBeVisible();
      expect(evidenceCount).toBe(1);
      expect(counts.get(earlyId)).toBe(2);
      expect(counts.get(lateId)).toBe(1);

      // Only 20.5s after t=40s completion (t=60.5s, NOT t=70s), next poll fires for earlyId.
      await page.clock.runFor(20_500);
      await expect(page.getByText(lateWave2Excerpt)).toBeVisible();
      await expect(page.getByText(earlyExcerpt)).toHaveCount(0);
      expect(evidenceCount).toBe(2);
    } finally {
      for (const resolve of wave1SearchGates.values()) resolve();
    }
  });

  test('completes all 24 live upload initial excerpts under four-slot concurrency without starvation from repeated 30s refreshes', async ({
    page,
  }) => {
    const runId = 'run-upload-24-anti-starvation';
    const uploadIds = Array.from({ length: 24 }, (_, idx) => `ev-upload-starve-${idx + 1}`);
    const counts = new Map<string, number>();
    const activeGates = new Map<string, () => void>();
    let gatedInFlight = 0;
    let pendingFulfills = 0;
    let peakInFlight = 0;
    let evidenceCount = 0;

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify 24 live uploads under 4-slot concurrency all resolve despite repeated 30s high-priority refreshes.',
      onEvidence: async (route) => {
        evidenceCount += 1;
        await fulfillJson(route, {
          run_id: runId,
          items: uploadIds.map((id, idx) => ({
            evidence_id: id,
            source_type: 'uploaded_document',
            source_uri: `urn:cerebro:upload:starve-${idx + 1}`,
            locator: 'char:0-48',
            content_sha256: `${String(idx + 1).padStart(2, '0')}${'b'.repeat(62)}`,
            trust: 'user_supplied',
            acquired_at: '2026-12-01T10:00:10Z',
            source_status: 'available',
          })),
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        const count = (counts.get(id) ?? 0) + 1;
        counts.set(id, count);
        gatedInFlight += 1;
        peakInFlight = Math.max(peakInFlight, gatedInFlight);
        const gate = createDeferred();
        const key = `${id}#${count}`;
        activeGates.set(key, gate.resolve);
        await gate.promise;
        gatedInFlight -= 1;
        pendingFulfills += 1;
        try {
          await fulfillJson(route, {
            evidence_id: id,
            run_id: runId,
            locator: 'char:0-48',
            content_sha256: 'b'.repeat(64),
            availability: 'available',
            excerpt: `Upload ${id} wave ${count}`,
          });
        } finally {
          pendingFulfills -= 1;
        }
      },
    });

    const advanceUploadWave = async () => {
      await expect.poll(() => activeGates.size).toBe(4);
      expect(peakInFlight).toBeLessThanOrEqual(4);
      const batch = Array.from(activeGates.entries());
      for (const [key] of batch) activeGates.delete(key);
      await page.clock.runFor(12_000);
      if (counts.size >= uploadIds.length) {
        await pauseClockAtFutureTick(page);
      }
      for (const [, release] of batch) release();
    };

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);

      // Simulate 12-second successful excerpt responses in waves of 4 (20 waves = 4 simulated minutes).
      // Previously, high-priority refreshes starved uploads 13..24 indefinitely (stuck at 12 distinct uploads).
      for (let waves = 0; counts.size < uploadIds.length && waves < 25; waves += 1) {
        await advanceUploadWave();
      }

      const firstUploadId = uploadIds[0];
      const lastUploadId = uploadIds[23];
      if (!firstUploadId || !lastUploadId) throw new Error('Expected 24 upload IDs');
      const lastUploadExcerpt = page.getByText(`Upload ${lastUploadId} wave 1`);

      // Finish any remaining in-flight requests from the final wave so fetchRunEvidence settles
      // while the browser clock stays paused, preventing post-settle 1ms revalidation timers
      // from firing a second /evidence fetch before asserting single-pass completion.
      await expect
        .poll(async () => {
          releaseGateBatch(activeGates);
          await page.clock.runFor(0);
          const visible = await lastUploadExcerpt.isVisible();
          return visible && gatedInFlight === 0 && activeGates.size === 0 && pendingFulfills === 0;
        })
        .toBe(true);

      expect(counts.size).toBe(24);
      expect(peakInFlight).toBe(4);
      expect(evidenceCount).toBe(1);
      expect(counts.get(firstUploadId)).toBeGreaterThanOrEqual(2);
      await expect(lastUploadExcerpt).toBeVisible();
    } finally {
      releaseGateBatch(activeGates);
    }
  });

  test('starts bounded upload refresh scheduling as each evidence page arrives while page 2 hangs even with no pending excerpts', async ({
    page,
  }) => {
    const runId = 'run-upload-page1-inline-while-page2-hangs';
    const page1UploadId = 'ev-upload-page1-inline';
    const page2UploadId = 'ev-upload-page2-inline';
    const page1Sha = '6'.repeat(64);
    const page2Sha = '7'.repeat(64);
    const page1Initial = 'Page 1 inline live upload excerpt before 30s revalidation.';
    const page1Refreshed = 'Page 1 inline live upload excerpt revalidated at 30s while page 2 hung.';
    const page2Initial = 'Page 2 inline upload excerpt arriving after page 1 already refreshed.';
    const page2Requested = createDeferred();
    const page2Gate = createDeferred();
    let evidenceCalls = 0;
    let page1ExcerptCalls = 0;

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify first-page inline live upload revalidates at 30s while page 2 hangs even when no page has pending excerpts.',
      onEvidence: async (route) => {
        const cursor = new URL(route.request().url()).searchParams.get('cursor');
        evidenceCalls += 1;
        if (cursor === null) {
          const isPostRefreshPoll = page1ExcerptCalls > 0;
          await fulfillJson(route, {
            run_id: runId,
            items: [
              {
                evidence_id: page1UploadId,
                source_type: 'uploaded_document',
                source_uri: 'urn:cerebro:upload:page1-inline',
                locator: 'char:0-58',
                content_sha256: page1Sha,
                trust: 'user_supplied',
                acquired_at: '2026-12-01T10:00:10Z',
                source_status: 'available',
                availability: 'available',
                excerpt: isPostRefreshPoll ? page1Refreshed : page1Initial,
              },
            ],
            next_cursor: 'page-2',
            has_more: true,
          });
          return;
        }
        page2Requested.resolve();
        await page2Gate.promise;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: page2UploadId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:page2-inline',
              locator: 'char:0-68',
              content_sha256: page2Sha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:12Z',
              source_status: 'available',
              availability: 'available',
              excerpt: page2Initial,
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        if (id === page1UploadId) {
          page1ExcerptCalls += 1;
          await fulfillJson(route, {
            evidence_id: page1UploadId,
            run_id: runId,
            locator: 'char:0-58',
            content_sha256: page1Sha,
            availability: page1ExcerptCalls === 1 ? 'available' : 'unavailable',
            excerpt: page1ExcerptCalls === 1 ? page1Refreshed : null,
          });
          return;
        }
        await fulfillJson(route, {
          evidence_id: id,
          run_id: runId,
          locator: 'char:0-68',
          content_sha256: page2Sha,
          availability: 'unavailable',
          excerpt: null,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await page2Requested.promise;
      expect(evidenceCalls).toBe(2);
      expect(page1ExcerptCalls).toBe(0);

      // At t=30.5s while page 2 is still hanging (with zero pending excerpts anywhere),
      // page 1's inline live upload MUST revalidate via /excerpt.
      await page.clock.runFor(30_500);
      await expect.poll(() => page1ExcerptCalls).toBe(1);

      // Release page 2 at t=31s: final collection must reflect page 1's refreshed excerpt, not stale initial text.
      await page.clock.runFor(500);
      page2Gate.resolve();
      await expect(page.getByText(page1Refreshed)).toBeVisible();
      await expect(page.getByText(page2Initial)).toBeVisible();
      await expect(page.getByText(page1Initial)).toHaveCount(0);
    } finally {
      page2Gate.resolve();
    }
  });

  test('polls at remaining 503 retry deadline on collection completion for sole and mixed 503/live uploads', async ({
    page,
  }) => {
    const runId = 'run-upload-503-remaining-deadline';
    const retryId = 'ev-upload-sole-503-rem';
    const retrySha = 'a'.repeat(64);
    const recoveredExcerpt = 'Sole 503 upload recovered at t=30s instead of drifting to t=58s.';
    const searchWaves = Array.from({ length: 3 }, (unusedWave, wave) => {
      void unusedWave;
      return Array.from({ length: 4 }, (unusedSlot, slot) => {
        void unusedSlot;
        return `ev-search-503-w${wave + 1}-s${slot + 1}`;
      });
    });
    const allSearchIds = searchWaves.flat();
    const counts = new Map<string, number>();
    const wave1SearchGates = new Map<string, () => void>();
    let evidenceCount = 0;

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify sole retryable 503 upload polls at remaining 30s retry deadline when siblings finish at t=28s.',
      onEvidence: async (route) => {
        evidenceCount += 1;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: retryId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:sole-503-rem',
              locator: 'char:0-64',
              content_sha256: retrySha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
            ...allSearchIds.map((id, idx) => buildSearchBlockerItem(id, idx, '8')),
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        const count = (counts.get(id) ?? 0) + 1;
        counts.set(id, count);
        if (id === retryId) {
          if (count === 1) {
            await route.fulfill({
              status: 503,
              contentType: 'application/json',
              body: JSON.stringify({ detail: 'Transient 503 at t=0' }),
            });
            return;
          }
          await fulfillJson(route, {
            evidence_id: retryId,
            run_id: runId,
            locator: 'char:0-64',
            content_sha256: retrySha,
            availability: count === 2 ? 'available' : 'unavailable',
            excerpt: count === 2 ? recoveredExcerpt : null,
          });
          return;
        }
        if (count === 1) {
          const gate = createDeferred();
          wave1SearchGates.set(id, gate.resolve);
          await gate.promise;
        }
        await fulfillJson(route, {
          evidence_id: id,
          run_id: runId,
          locator: 'char:0-20',
          content_sha256: '8'.repeat(64),
          availability: 'available',
          excerpt: `Search ${id}`,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect.poll(() => counts.get(retryId)).toBe(1);

      // Hold search siblings for 28s total (10s + 10s + 8s) so collection finishes at t=28s, 2s before retry deadline.
      for (const [waveIdx, holdMs] of [
        [0, 10_000],
        [1, 10_000],
        [2, 8_000],
      ] as const) {
        const wave = searchWaves[waveIdx];
        if (!wave) throw new Error('Expected search wave');
        for (const id of wave) await expect.poll(() => wave1SearchGates.has(id)).toBe(true);
        await page.clock.runFor(holdMs);
        for (const id of wave) wave1SearchGates.get(id)?.();
      }

      await expect(page.getByText(retrySha.slice(0, 12))).toBeVisible();
      expect(evidenceCount).toBe(1);
      expect(counts.get(retryId)).toBe(1);

      // Only 2.5s later (t=30.5s, NOT flat +30s at t=58s), TanStack Query MUST poll and recover retryId.
      await page.clock.runFor(2_500);
      await expect(page.getByText(recoveredExcerpt)).toBeVisible();
      expect(evidenceCount).toBe(2);
      expect(counts.get(retryId)).toBe(2);
    } finally {
      for (const resolve of wave1SearchGates.values()) resolve();
    }
  });

  test('polls at earliest deadline across mixed 503 retryable and newer live upload siblings', async ({
    page,
  }) => {
    const runId = 'run-upload-mixed-503-live-deadline';
    const retryId = 'ev-upload-mixed-503';
    const liveId = 'ev-upload-mixed-live';
    const retrySha = 'c'.repeat(64);
    const liveSha = 'd'.repeat(64);
    const liveInitial = 'Mixed live sibling fetched at t=20s (next refresh at t=50s).';
    const retryRecovered = 'Mixed 503 sibling recovered at t=30s (10s after t=20s completion).';
    const searchWaves = Array.from({ length: 2 }, (unusedWave, wave) => {
      void unusedWave;
      return Array.from({ length: 4 }, (unusedSlot, slot) => {
        void unusedSlot;
        return `ev-search-m503-w${wave + 1}-s${slot + 1}`;
      });
    });
    const allSearchIds = searchWaves.flat();
    const counts = new Map<string, number>();
    const wave1SearchGates = new Map<string, () => void>();
    let evidenceCount = 0;

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify mixed 503 and newer live upload siblings poll at the earlier 503 retry deadline.',
      onEvidence: async (route) => {
        evidenceCount += 1;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: retryId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:mixed-503',
              locator: 'char:0-66',
              content_sha256: retrySha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
            ...allSearchIds.map((id, idx) => buildSearchBlockerItem(id, idx, '9')),
            {
              evidence_id: liveId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:mixed-live',
              locator: 'char:0-60',
              content_sha256: liveSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:15Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        const count = (counts.get(id) ?? 0) + 1;
        counts.set(id, count);
        if (id === retryId) {
          if (count === 1) {
            await route.fulfill({
              status: 503,
              contentType: 'application/json',
              body: JSON.stringify({ detail: 'Transient 503 at t=0 before live sibling resolves at t=20s' }),
            });
            return;
          }
          await fulfillJson(route, {
            evidence_id: retryId,
            run_id: runId,
            locator: 'char:0-66',
            content_sha256: retrySha,
            availability: count === 2 ? 'available' : 'unavailable',
            excerpt: count === 2 ? retryRecovered : null,
          });
          return;
        }
        if (id === liveId) {
          await fulfillJson(route, {
            evidence_id: liveId,
            run_id: runId,
            locator: 'char:0-60',
            content_sha256: liveSha,
            availability: 'available',
            excerpt: liveInitial,
          });
          return;
        }
        if (count === 1) {
          const gate = createDeferred();
          wave1SearchGates.set(id, gate.resolve);
          await gate.promise;
        }
        await fulfillJson(route, {
          evidence_id: id,
          run_id: runId,
          locator: 'char:0-20',
          content_sha256: '9'.repeat(64),
          availability: 'available',
          excerpt: `Search ${id}`,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect.poll(() => counts.get(retryId)).toBe(1);

      // Hold 2 search waves (20s total) so retryId failed at t=0 and liveId resolves fresh at t=20s.
      for (const wave of searchWaves) {
        for (const id of wave) await expect.poll(() => wave1SearchGates.has(id)).toBe(true);
        await page.clock.runFor(10_000);
        for (const id of wave) wave1SearchGates.get(id)?.();
      }

      await expect(page.getByText(liveInitial)).toBeVisible();
      expect(evidenceCount).toBe(1);
      expect(counts.get(retryId)).toBe(1);
      expect(counts.get(liveId)).toBe(1);

      // 10.5s after t=20s completion (t=30.5s, NOT t=50s when liveId would refresh), retryId recovers!
      await page.clock.runFor(10_500);
      await expect(page.getByText(retryRecovered)).toBeVisible();
      expect(evidenceCount).toBe(2);
      expect(counts.get(retryId)).toBe(2);
    } finally {
      for (const resolve of wave1SearchGates.values()) resolve();
    }
  });

  test('times out a stalled evidence metadata poll, releases fetching state, and recovers on later revalidation', async ({
    page,
  }) => {
    const runId = 'run-upload-evidence-metadata-timeout';
    const uploadId = 'ev-upload-meta-timeout';
    const uploadSha = '9'.repeat(64);
    const initialExcerpt = 'Upload excerpt active before stalled metadata poll.';
    const refreshedExcerpt = 'Upload excerpt recovered after stalled metadata poll timed out.';
    const stalledPollCleanup = createDeferred();
    let evidenceCalls = 0;
    let abortedEvidenceCalls = 0;

    page.on('requestfailed', (request) => {
      if (new URL(request.url()).pathname.endsWith(`/runs/${runId}/evidence`)) {
        abortedEvidenceCalls += 1;
      }
    });

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify stalled /runs/{runId}/evidence metadata polls fail via bounded timeout and later revalidate.',
      onEvidence: async (route) => {
        evidenceCalls += 1;
        const call = evidenceCalls;
        if (call === 2) {
          // Stall the second poll indefinitely: without a bounded metadata timeout this wedges forever.
          await stalledPollCleanup.promise;
          return;
        }
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: uploadId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:meta-timeout',
              locator: 'char:0-62',
              content_sha256: uploadSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        if (id !== uploadId) {
          await route.fulfill({ status: 404, body: '{}' });
          return;
        }
        const excerpt = evidenceCalls >= 3 ? refreshedExcerpt : initialExcerpt;
        await fulfillJson(route, {
          evidence_id: uploadId,
          run_id: runId,
          locator: 'char:0-62',
          content_sha256: uploadSha,
          availability: excerpt === null ? 'unavailable' : 'available',
          excerpt,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect(page.getByText(initialExcerpt)).toBeVisible();
      expect(evidenceCalls).toBe(1);

      // t=30s: background poll #2 fires and stalls indefinitely on /runs/{runId}/evidence.
      await page.clock.runFor(30_500);
      await expect.poll(() => evidenceCalls).toBe(2);

      // Advance past the bounded metadata page timeout (45s) + retry delay: stalled poll aborts,
      // releases fetching state, and subsequent retry recovers the excerpt instead of wedging forever.
      await page.clock.runFor(50_000);
      await expect.poll(() => abortedEvidenceCalls).toBe(1);
      await expect.poll(() => evidenceCalls).toBeGreaterThanOrEqual(3);
      await expect(page.getByText(refreshedExcerpt)).toBeVisible();
    } finally {
      stalledPollCleanup.resolve();
    }
  });

  test('lets an already-dispatched upload purge refresh settle when a metadata page times out while navigation still cancels it', async ({
    page,
  }) => {
    const runId = 'run-upload-meta-timeout-keeps-purge-refresh';
    const uploadId = 'ev-upload-meta-timeout-purge';
    const uploadSha = '1'.repeat(64);
    const liveExcerpt =
      'Cached live upload excerpt whose in-flight purge refresh settles after page 2 times out.';
    const wave2Blockers = ['ev-meta-b1', 'ev-meta-b2', 'ev-meta-b3', 'ev-meta-b4'];
    const blockerGates = new Map<string, () => void>();
    const page2Requested = createDeferred();
    const page2Stall = createDeferred();
    const refreshDispatched = createDeferred();
    const refreshGate = createDeferred();
    let evidenceWave = 0;
    let uploadExcerptCalls = 0;
    let abortedRefreshCalls = 0;
    let abortedPage2Calls = 0;

    page.on('requestfailed', (request) => {
      const url = request.url();
      if (url.includes(`/runs/${runId}/evidence/${uploadId}/excerpt`)) {
        abortedRefreshCalls += 1;
      }
      if (url.includes(`/runs/${runId}/evidence`) && url.includes('cursor=page-2')) {
        abortedPage2Calls += 1;
      }
    });

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify metadata page timeout lets an already-dispatched upload purge refresh finish instead of aborting it.',
      onEvidence: async (route) => {
        const cursor = new URL(route.request().url()).searchParams.get('cursor');
        if (cursor === null) {
          evidenceWave += 1;
          if (evidenceWave === 1) {
            await fulfillJson(route, {
              run_id: runId,
              items: [
                {
                  evidence_id: uploadId,
                  source_type: 'uploaded_document',
                  source_uri: 'urn:cerebro:upload:meta-timeout-purge',
                  locator: 'char:0-88',
                  content_sha256: uploadSha,
                  trust: 'user_supplied',
                  acquired_at: '2026-12-01T10:00:10Z',
                  source_status: 'available',
                  availability: 'available',
                  excerpt: liveExcerpt,
                },
              ],
              next_cursor: null,
              has_more: false,
            });
            return;
          }
          await fulfillJson(route, {
            run_id: runId,
            items: [
              ...wave2Blockers.map((id, idx) => buildSearchBlockerItem(id, idx, '1')),
              {
                evidence_id: uploadId,
                source_type: 'uploaded_document',
                source_uri: 'urn:cerebro:upload:meta-timeout-purge',
                locator: 'char:0-88',
                content_sha256: uploadSha,
                trust: 'user_supplied',
                acquired_at: '2026-12-01T10:00:10Z',
                source_status: 'available',
              },
            ],
            next_cursor: 'page-2',
            has_more: true,
          });
          return;
        }
        if (evidenceWave === 2) {
          page2Requested.resolve();
        }
        await page2Stall.promise;
      },
      onExcerpt: async (route, id) => {
        if (wave2Blockers.includes(id)) {
          if (evidenceWave === 2) {
            const gate = createDeferred();
            blockerGates.set(id, gate.resolve);
            await gate.promise;
          }
          await fulfillJson(route, {
            evidence_id: id,
            run_id: runId,
            locator: 'char:0-20',
            content_sha256: '1'.repeat(64),
            availability: 'available',
            excerpt: `Blocker ${id}`,
          });
          return;
        }
        if (id !== uploadId) {
          await route.fulfill({ status: 404, body: '{}' });
          return;
        }
        uploadExcerptCalls += 1;
        const call = uploadExcerptCalls;
        if (call === 2) {
          refreshDispatched.resolve();
          await refreshGate.promise;
        }
        await fulfillJson(route, {
          evidence_id: uploadId,
          run_id: runId,
          locator: 'char:0-88',
          content_sha256: uploadSha,
          availability: call === 1 ? 'available' : 'unavailable',
          excerpt: call === 1 ? liveExcerpt : null,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect(page.getByText(liveExcerpt)).toBeVisible();

      // Wave 2 starts at t=30s: 4 blockers hold slots until t=35s, page 2 starts at t=30s and hangs (times out at t=75s).
      await page.clock.runFor(30_000);
      await page2Requested.promise;
      for (const id of wave2Blockers) {
        await expect.poll(() => blockerGates.has(id)).toBe(true);
      }

      // Release blockers at t=35s: uploadId dispatches at t=35s (call=1, live) and schedules refresh at t=65s.
      await page.clock.runFor(5_000);
      for (const id of wave2Blockers) blockerGates.get(id)?.();
      await expect.poll(() => uploadExcerptCalls).toBe(1);

      // Advance 30s to t=65s: uploadId's refresh (call=2) dispatches while page 2 is still hanging.
      await page.clock.runFor(30_000);
      await refreshDispatched.promise;
      expect(uploadExcerptCalls).toBe(2);

      // Advance 10.5s to t=75.5s (past page 2's 45s timeout at t=75s, still within call=2's 15s timeout until t=80s):
      // page 2 times out, but the already-dispatched purge refresh MUST NOT be aborted.
      await page.clock.runFor(10_500);
      await expect.poll(() => abortedPage2Calls).toBeGreaterThanOrEqual(1);
      expect(abortedRefreshCalls).toBe(0);

      // At t=76s, the in-flight purge refresh resolves with unavailable and clears cached plaintext immediately!
      await page.clock.runFor(500);
      const purgeResponse = page.waitForResponse((response) =>
        response.url().includes(`/runs/${runId}/evidence/${uploadId}/excerpt`),
      );
      refreshGate.resolve();
      await purgeResponse;
      await expect(page.getByText(liveExcerpt)).toHaveCount(0);
      expect(abortedRefreshCalls).toBe(0);
    } finally {
      refreshGate.resolve();
      page2Stall.resolve();
      for (const resolve of blockerGates.values()) resolve();
    }
  });

  test('cancels an already-dispatched upload refresh immediately on navigation even after a metadata page times out', async ({
    page,
  }) => {
    const runId = 'run-upload-meta-timeout-nav-abort';
    const uploadId = 'ev-upload-meta-timeout-nav';
    const uploadSha = '5'.repeat(64);
    const liveExcerpt =
      'Cached live upload excerpt whose post-timeout in-flight refresh cancels on navigation.';
    const wave2Blockers = ['ev-mnav-b1', 'ev-mnav-b2', 'ev-mnav-b3', 'ev-mnav-b4'];
    const blockerGates = new Map<string, () => void>();
    const page2Requested = createDeferred();
    const page2Stall = createDeferred();
    const refreshDispatched = createDeferred();
    const refreshGate = createDeferred();
    let evidenceWave = 0;
    let uploadExcerptCalls = 0;
    let abortedRefreshCalls = 0;
    let abortedPage2Calls = 0;

    page.on('requestfailed', (request) => {
      const url = request.url();
      if (url.includes(`/runs/${runId}/evidence/${uploadId}/excerpt`)) {
        abortedRefreshCalls += 1;
      }
      if (url.includes(`/runs/${runId}/evidence`) && url.includes('cursor=page-2')) {
        abortedPage2Calls += 1;
      }
    });

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify navigation abort cancels an already-dispatched upload refresh immediately after a metadata page timeout.',
      onEvidence: async (route) => {
        const cursor = new URL(route.request().url()).searchParams.get('cursor');
        if (cursor === null) {
          evidenceWave += 1;
          const isWave1 = evidenceWave === 1;
          await fulfillJson(route, {
            run_id: runId,
            items: isWave1
              ? [
                  {
                    evidence_id: uploadId,
                    source_type: 'uploaded_document',
                    source_uri: 'urn:cerebro:upload:meta-timeout-nav',
                    locator: 'char:0-84',
                    content_sha256: uploadSha,
                    trust: 'user_supplied',
                    acquired_at: '2026-12-01T10:00:10Z',
                    source_status: 'available',
                    availability: 'available',
                    excerpt: liveExcerpt,
                  },
                ]
              : [
                  ...wave2Blockers.map((id, idx) => buildSearchBlockerItem(id, idx, '5')),
                  {
                    evidence_id: uploadId,
                    source_type: 'uploaded_document',
                    source_uri: 'urn:cerebro:upload:meta-timeout-nav',
                    locator: 'char:0-84',
                    content_sha256: uploadSha,
                    trust: 'user_supplied',
                    acquired_at: '2026-12-01T10:00:10Z',
                    source_status: 'available',
                  },
                ],
            next_cursor: isWave1 ? null : 'page-2',
            has_more: !isWave1,
          });
          return;
        }
        if (evidenceWave === 2) page2Requested.resolve();
        await page2Stall.promise;
      },
      onExcerpt: async (route, id) => {
        if (wave2Blockers.includes(id)) {
          if (evidenceWave === 2) {
            const gate = createDeferred();
            blockerGates.set(id, gate.resolve);
            await gate.promise;
          }
          await fulfillJson(route, {
            evidence_id: id,
            run_id: runId,
            locator: 'char:0-20',
            content_sha256: '5'.repeat(64),
            availability: 'available',
            excerpt: `Blocker ${id}`,
          });
          return;
        }
        uploadExcerptCalls += 1;
        if (uploadExcerptCalls === 2) {
          refreshDispatched.resolve();
          await refreshGate.promise;
          return;
        }
        await fulfillJson(route, {
          evidence_id: uploadId,
          run_id: runId,
          locator: 'char:0-84',
          content_sha256: uploadSha,
          availability: 'available',
          excerpt: liveExcerpt,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect(page.getByText(liveExcerpt)).toBeVisible();

      await page.clock.runFor(30_000);
      await page2Requested.promise;
      for (const id of wave2Blockers) await expect.poll(() => blockerGates.has(id)).toBe(true);

      await page.clock.runFor(5_000);
      for (const id of wave2Blockers) blockerGates.get(id)?.();
      await expect.poll(() => uploadExcerptCalls).toBe(1);

      await page.clock.runFor(30_000);
      await refreshDispatched.promise;

      // Page 2 times out at t=75s, leaving call=2 refresh in flight; pause timers so only navigation abort can cancel it.
      await page.clock.runFor(10_500);
      await expect.poll(() => abortedPage2Calls).toBeGreaterThanOrEqual(1);
      expect(abortedRefreshCalls).toBe(0);

      const beforeNav = await page.evaluate(() => Date.now());
      await page.clock.pauseAt(beforeNav + 100);
      await page.getByRole('button', { name: 'Back to run ledger' }).click();
      await page.clock.runFor(0);
      await expect.poll(() => abortedRefreshCalls, { timeout: 2_000 }).toBe(1);
      await page.clock.resume();
      await expect(page.getByRole('link', { name: /Open run/ }).first()).toBeVisible();
    } finally {
      refreshGate.resolve();
      page2Stall.resolve();
      for (const resolve of blockerGates.values()) resolve();
    }
  });

  test('seeds shared scheduler from cached upload 503 retry deadlines during a slow metadata page and deduplicates when metadata arrives', async ({
    page,
  }) => {
    const runId = 'run-upload-seed-cached-503-retry';
    const liveId = 'ev-upload-seed-live';
    const retryId = 'ev-upload-seed-503';
    const liveSha = '2'.repeat(64);
    const retrySha = '3'.repeat(64);
    const liveExcerpt = 'Live sibling triggering poll at t=30s while metadata page is slow.';
    const retryRecovered = 'Cached 503 upload recovered at t=50s while slow metadata page finishes at t=70s.';
    const searchWaves = Array.from({ length: 2 }, (unusedWave, wave) => {
      void unusedWave;
      return Array.from({ length: 4 }, (unusedSlot, slot) => {
        void unusedSlot;
        return `ev-search-seed-w${wave + 1}-s${slot + 1}`;
      });
    });
    const allSearchIds = searchWaves.flat();
    const counts = new Map<string, number>();
    const wave1SearchGates = new Map<string, () => void>();
    const poll2MetaRequested = createDeferred();
    const poll2MetaGate = createDeferred();
    let evidenceCalls = 0;

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify cached upload 503 retry due at t=50s runs on free scheduler during a slow metadata page (t=30s..t=70s) and deduplicates on metadata arrival.',
      onEvidence: async (route) => {
        evidenceCalls += 1;
        if (evidenceCalls === 2) {
          poll2MetaRequested.resolve();
          await poll2MetaGate.promise;
        }
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: liveId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:seed-live',
              locator: 'char:0-65',
              content_sha256: liveSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
            ...allSearchIds.map((id, idx) => buildSearchBlockerItem(id, idx, '4')),
            {
              evidence_id: retryId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:seed-503',
              locator: 'char:0-79',
              content_sha256: retrySha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:15Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        const count = (counts.get(id) ?? 0) + 1;
        counts.set(id, count);
        if (id === liveId) {
          await fulfillJson(route, {
            evidence_id: liveId,
            run_id: runId,
            locator: 'char:0-65',
            content_sha256: liveSha,
            availability: 'available',
            excerpt: liveExcerpt,
          });
          return;
        }
        if (id === retryId) {
          if (count === 1) {
            await route.fulfill({
              status: 503,
              contentType: 'application/json',
              body: JSON.stringify({ detail: 'Transient 503 at t=20s; retry due at t=50s' }),
            });
            return;
          }
          await fulfillJson(route, {
            evidence_id: retryId,
            run_id: runId,
            locator: 'char:0-79',
            content_sha256: retrySha,
            availability: 'available',
            excerpt: retryRecovered,
          });
          return;
        }
        if (count === 1) {
          const gate = createDeferred();
          wave1SearchGates.set(id, gate.resolve);
          await gate.promise;
        }
        await fulfillJson(route, {
          evidence_id: id,
          run_id: runId,
          locator: 'char:0-20',
          content_sha256: '4'.repeat(64),
          availability: 'available',
          excerpt: `Search ${id}`,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect.poll(() => counts.get(liveId)).toBe(1);

      // Hold 2 search waves (20s total) so liveId resolved at t=0 (poll due at t=30s)
      // and retryId hits 503 at t=20s (retry due at t=50s).
      for (const wave of searchWaves) {
        for (const id of wave) await expect.poll(() => wave1SearchGates.has(id)).toBe(true);
        await page.clock.runFor(10_000);
        for (const id of wave) wave1SearchGates.get(id)?.();
      }

      await expect(page.getByText(liveExcerpt)).toBeVisible();
      expect(counts.get(retryId)).toBe(1);

      // At t=30s, poll #2 starts for liveId, and its /evidence metadata page is slow (held until t=70s).
      await page.clock.runFor(10_500);
      await poll2MetaRequested.promise;
      expect(counts.get(retryId)).toBe(1);

      // Advance 20s to t=50.5s while metadata page is STILL pending (20.5s < 45s timeout):
      // seeded retry for retryId MUST run on the free scheduler and render recovered text NOW!
      await page.clock.runFor(20_000);
      await expect.poll(() => counts.get(retryId)).toBe(2);
      await expect(page.getByText(retryRecovered)).toBeVisible();

      // Advance another 19.5s to t=70s (40s metadata duration, under 45s timeout) and release metadata page:
      // both liveId (refreshed at t=30s and t=60s) and retryId MUST deduplicate on arrival and remain visible!
      await page.clock.runFor(19_500);
      const poll2Response = page.waitForResponse((response) =>
        response.url().includes(`/runs/${runId}/evidence`),
      );
      poll2MetaGate.resolve();
      await poll2Response;
      await page.clock.runFor(100);
      expect(counts.get(liveId)).toBe(3);
      expect(counts.get(retryId)).toBe(2);
      await expect(page.getByText(liveExcerpt)).toBeVisible();
      await expect(page.getByText(retryRecovered)).toBeVisible();
    } finally {
      poll2MetaGate.resolve();
      for (const resolve of wave1SearchGates.values()) resolve();
    }
  });

  test('clears plaintext in final collection when a seeded retry recovers live then a newer in-flight refresh confirms purge after metadata arrives', async ({
    page,
  }) => {
    const runId = 'run-upload-seed-recover-then-purge';
    const uploadId = 'ev-upload-seed-recover-purge';
    const uploadSha = '7'.repeat(64);
    const recoveredExcerpt = 'Seeded retry recovered live text that a newer in-flight refresh purges.';
    const poll2MetaRequested = createDeferred();
    const poll2MetaGate = createDeferred();
    const refresh2Requested = createDeferred();
    const refresh2Gate = createDeferred();
    let evidenceCalls = 0;
    let excerptCalls = 0;

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify final collection clears plaintext when a newer in-flight seeded refresh confirms purge after metadata arrives.',
      onEvidence: async (route) => {
        evidenceCalls += 1;
        if (evidenceCalls === 2) {
          poll2MetaRequested.resolve();
          await poll2MetaGate.promise;
        }
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: uploadId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:seed-recover-purge',
              locator: 'char:0-71',
              content_sha256: uploadSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        if (id !== uploadId) {
          await route.fulfill({ status: 404, body: '{}' });
          return;
        }
        excerptCalls += 1;
        const call = excerptCalls;
        if (call === 1) {
          await route.fulfill({
            status: 503,
            contentType: 'application/json',
            body: JSON.stringify({ detail: 'Transient 503 on initial load' }),
          });
          return;
        }
        if (call === 2) {
          await fulfillJson(route, {
            evidence_id: uploadId,
            run_id: runId,
            locator: 'char:0-71',
            content_sha256: uploadSha,
            availability: 'available',
            excerpt: recoveredExcerpt,
          });
          return;
        }
        if (call === 3) {
          refresh2Requested.resolve();
          await refresh2Gate.promise;
        }
        await fulfillJson(route, {
          evidence_id: uploadId,
          run_id: runId,
          locator: 'char:0-71',
          content_sha256: uploadSha,
          availability: 'unavailable',
          excerpt: null,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect(page.getByText(uploadSha.slice(0, 12))).toBeVisible();
      expect(excerptCalls).toBe(1);

      // t=31.5s: poll #2 starts with slow metadata; seeded retry #1 recovers live plaintext.
      await page.clock.runFor(31_500);
      await poll2MetaRequested.promise;
      await expect.poll(() => excerptCalls).toBe(2);
      await expect(page.getByText(recoveredExcerpt)).toBeVisible();

      // t=61.5s: newer seeded refresh #2 dispatches while metadata is still pending; hold it in flight.
      await page.clock.runFor(30_000);
      await refresh2Requested.promise;
      expect(excerptCalls).toBe(3);

      // t=65s: metadata arrives while newer refresh #2 is STILL in flight (35s < 45s page timeout).
      await page.clock.runFor(3_500);
      const poll2MetaResponse = page.waitForResponse((response) =>
        response.url().includes(`/runs/${runId}/evidence`),
      );
      poll2MetaGate.resolve();
      await poll2MetaResponse;

      // t=66s: pause clock so no follow-up poll can mask a stale final collection, then confirm purge:
      // final collection MUST clear plaintext immediately instead of republishing old live text.
      await page.clock.runFor(1_000);
      const beforePurge = await page.evaluate(() => Date.now());
      await page.clock.pauseAt(beforePurge + 100);
      const purgeResponse = page.waitForResponse((response) =>
        response.url().includes(`/runs/${runId}/evidence/${uploadId}/excerpt`),
      );
      refresh2Gate.resolve();
      await purgeResponse;
      await page.clock.runFor(0);

      expect(evidenceCalls).toBe(2);
      expect(excerptCalls).toBe(3);
      await expect(page.getByText(recoveredExcerpt)).toHaveCount(0);
      await expect(page.getByText(uploadSha.slice(0, 12))).toBeVisible();
      await page.clock.resume();
      await page.clock.runFor(60_000);
      expect(evidenceCalls).toBe(2);
      expect(excerptCalls).toBe(3);
    } finally {
      poll2MetaGate.resolve();
      refresh2Gate.resolve();
    }
  });

  test('seeds cached live upload deadlines during a slow metadata page so a t0 receipt refreshes before t60 and deduplicates at t70', async ({
    page,
  }) => {
    const runId = 'run-upload-seed-live-t0-t70';
    const uploadId = 'ev-upload-seed-live-t0';
    const uploadSha = '8'.repeat(64);
    const initialExcerpt = 'Cached live upload receipt at t=0 before slow metadata poll.';
    const refreshedAt30 = 'Seeded live refresh at t=30s while metadata page is slow.';
    const refreshedAt60 = 'Seeded live refresh at t=60s preventing local expiry before t=70s.';
    const poll2MetaRequested = createDeferred();
    const poll2MetaGate = createDeferred();
    let evidenceCalls = 0;
    let excerptCalls = 0;

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify cached live upload receipt at t0 refreshes during a t30..t70 metadata poll and deduplicates on arrival.',
      onEvidence: async (route) => {
        evidenceCalls += 1;
        if (evidenceCalls === 2) {
          poll2MetaRequested.resolve();
          await poll2MetaGate.promise;
        }
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: uploadId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:seed-live-t0',
              locator: 'char:0-66',
              content_sha256: uploadSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        if (id !== uploadId) {
          await route.fulfill({ status: 404, body: '{}' });
          return;
        }
        excerptCalls += 1;
        const texts: Record<number, string> = {
          1: initialExcerpt,
          2: refreshedAt30,
          3: refreshedAt60,
        };
        await fulfillJson(route, {
          evidence_id: uploadId,
          run_id: runId,
          locator: 'char:0-66',
          content_sha256: uploadSha,
          availability: 'available',
          excerpt: texts[excerptCalls] ?? refreshedAt60,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect(page.getByText(initialExcerpt)).toBeVisible();
      expect(excerptCalls).toBe(1);

      // t=31.5s: poll #2 metadata stalls until t=70s; cached live deadline MUST refresh before expiry.
      await page.clock.runFor(31_500);
      await poll2MetaRequested.promise;
      await expect.poll(() => excerptCalls).toBe(2);
      await expect(page.getByText(refreshedAt30)).toBeVisible();

      // t=61.5s: past original t=60s TTL while metadata is STILL pending; second refresh keeps upload live!
      await page.clock.runFor(30_000);
      await expect.poll(() => excerptCalls).toBe(3);
      await expect(page.getByText(refreshedAt60)).toBeVisible();

      // t=70s: metadata arrives; upload MUST deduplicate (no 4th /excerpt request) and stay visible.
      await page.clock.runFor(8_500);
      const poll2Response = page.waitForResponse((response) =>
        response.url().includes(`/runs/${runId}/evidence`),
      );
      poll2MetaGate.resolve();
      await poll2Response;
      await page.clock.runFor(100);
      expect(excerptCalls).toBe(3);
      await expect(page.getByText(refreshedAt60)).toBeVisible();
    } finally {
      poll2MetaGate.resolve();
    }
  });

  test('preserves the four-request concurrency cap when four post-failure upload refreshes overlap an immediate retry', async ({
    page,
  }) => {
    const runId = 'run-upload-post-failure-retry-cap';
    const uploadIds = ['ev-cap-u1', 'ev-cap-u2', 'ev-cap-u3', 'ev-cap-u4'];
    const wave2MetaFailGate = createDeferred();
    const wave2AllRefreshesStarted = createDeferred();
    const wave2RefreshGates = new Map<string, ReturnType<typeof createDeferred>>();
    const wave3MetaArrived = createDeferred();
    const counts = new Map<string, number>();
    let evidenceCalls = 0;
    let inFlight = 0;
    let peakInFlight = 0;

    const buildUploadItems = () =>
      uploadIds.map((id, idx) => ({
        evidence_id: id,
        source_type: 'uploaded_document',
        source_uri: `urn:cerebro:upload:cap-${idx + 1}`,
        locator: 'char:0-48',
        content_sha256: `${String(idx + 10).padStart(2, '0')}${'9'.repeat(62)}`,
        trust: 'user_supplied',
        acquired_at: `2026-12-01T10:00:1${idx}Z`,
        source_status: 'available',
      }));

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify four surviving upload refreshes after a metadata failure share the four-request cap with an immediate retry.',
      onEvidence: async (route) => {
        evidenceCalls += 1;
        if (evidenceCalls === 2) {
          await wave2MetaFailGate.promise;
          await route.fulfill({
            status: 500,
            contentType: 'application/json',
            body: JSON.stringify({ detail: 'Simulated metadata failure with 4 in-flight refreshes' }),
          });
          return;
        }
        if (evidenceCalls === 3) wave3MetaArrived.resolve();
        await fulfillJson(route, {
          run_id: runId,
          items: buildUploadItems(),
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        const count = (counts.get(id) ?? 0) + 1;
        counts.set(id, count);
        inFlight += 1;
        peakInFlight = Math.max(peakInFlight, inFlight);
        try {
          if (count === 1) {
            await route.fulfill({
              status: 503,
              contentType: 'application/json',
              body: JSON.stringify({ detail: 'Initial 503 to seed 4 concurrent retries' }),
            });
            return;
          }
          if (count === 2) {
            const gate = createDeferred();
            wave2RefreshGates.set(id, gate);
            if (wave2RefreshGates.size === 4) wave2AllRefreshesStarted.resolve();
            await gate.promise;
          }
          const isPurged = id === uploadIds[0] && count >= 2;
          await fulfillJson(route, {
            evidence_id: id,
            run_id: runId,
            locator: 'char:0-48',
            content_sha256: '9'.repeat(64),
            availability: isPurged ? 'unavailable' : 'available',
            excerpt: isPurged ? null : `Recovered cap upload ${id} call ${count}`,
          });
        } finally {
          inFlight -= 1;
        }
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect.poll(() => counts.get(uploadIds[3])).toBe(1);
      expect(peakInFlight).toBeLessThanOrEqual(4);

      // t=31.5s: poll #2 starts, all 4 seeded retries enter flight, then poll #2 metadata fails with 500.
      await page.clock.runFor(31_500);
      await wave2AllRefreshesStarted.promise;
      expect(inFlight).toBe(4);
      wave2MetaFailGate.resolve();

      // Advance 2s: TanStack Query retries poll #2 (evidenceCalls === 3) while 4 refreshes are still in flight.
      await page.clock.runFor(2_000);
      await wave3MetaArrived.promise;
      await page.clock.runFor(200);
      expect(peakInFlight).toBe(4);
      expect(inFlight).toBe(4);

      // Release all 4 surviving refreshes (u1 confirms purge, u2..u4 recover live) and verify retry completes within cap 4.
      for (const gate of wave2RefreshGates.values()) gate.resolve();
      await expect(page.getByText(`Recovered cap upload ${uploadIds[1]} call 3`)).toBeVisible();
      await expect(page.getByText(`Recovered cap upload ${uploadIds[3]} call 3`)).toBeVisible();
      await expect(page.getByText(`Recovered cap upload ${uploadIds[0]} call 2`)).toHaveCount(0);
      expect(peakInFlight).toBe(4);
    } finally {
      wave2MetaFailGate.resolve();
      for (const gate of wave2RefreshGates.values()) gate.resolve();
    }
  });

  test('clears cached plaintext when slow source_purged metadata dispatched before a seeded live refresh arrives afterward', async ({
    page,
  }) => {
    const runId = 'run-upload-slow-meta-source-purged';
    const uploadId = 'ev-upload-slow-meta-purged';
    const siblingId = 'ev-search-slow-meta-sibling';
    const uploadSha = 'a'.repeat(64);
    const initialExcerpt = 'Initial upload plaintext before slow source_purged metadata poll.';
    const seededExcerpt = 'Seeded live refresh plaintext dispatched after slow metadata request.';
    const poll2MetaRequested = createDeferred();
    const poll2MetaGate = createDeferred();
    const siblingPoll2Requested = createDeferred();
    const siblingPoll2Gate = createDeferred();
    let evidenceCalls = 0;
    let uploadExcerptCalls = 0;

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify explicit source_purged metadata dispatched before a seeded live refresh clears plaintext in both incremental update and final reconciliation.',
      onEvidence: async (route) => {
        evidenceCalls += 1;
        const call = evidenceCalls;
        if (call === 2) {
          poll2MetaRequested.resolve();
          await poll2MetaGate.promise;
        }
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: uploadId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:slow-meta-purged',
              locator: 'char:0-68',
              content_sha256: uploadSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: call >= 2 ? 'source_purged' : 'available',
            },
            buildSearchBlockerItem(siblingId, 1, 'a'),
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        if (id === siblingId) {
          if (evidenceCalls === 2) {
            siblingPoll2Requested.resolve();
            await siblingPoll2Gate.promise;
          }
          await fulfillJson(route, {
            evidence_id: siblingId,
            run_id: runId,
            locator: 'char:0-20',
            content_sha256: 'a'.repeat(64),
            availability: 'unavailable',
            excerpt: null,
          });
          return;
        }
        if (id !== uploadId) {
          await route.fulfill({ status: 404, body: '{}' });
          return;
        }
        uploadExcerptCalls += 1;
        await fulfillJson(route, {
          evidence_id: uploadId,
          run_id: runId,
          locator: 'char:0-68',
          content_sha256: uploadSha,
          availability: 'available',
          excerpt: uploadExcerptCalls === 1 ? initialExcerpt : seededExcerpt,
        });
      },
    });

    try {
      await page.clock.install();
      await page.goto(`/app/runs/${runId}`);
      await expect(page.getByText(initialExcerpt)).toBeVisible();
      expect(uploadExcerptCalls).toBe(1);

      // t=31.5s: poll #2 dispatches /evidence first (held slow), then seeded live refresh resolves with newer dispatch.
      await page.clock.runFor(31_500);
      await poll2MetaRequested.promise;
      await expect.poll(() => uploadExcerptCalls).toBe(2);
      await expect(page.getByText(seededExcerpt)).toBeVisible();

      // Pause clock at t=35s so TTL expiry cannot mask stale plaintext, then release slow source_purged metadata.
      await page.clock.runFor(3_500);
      const beforePurge = await page.evaluate(() => Date.now());
      await page.clock.pauseAt(beforePurge + 100);
      const poll2MetaResponse = page.waitForResponse((response) =>
        response.url().includes(`/runs/${runId}/evidence`),
      );
      poll2MetaGate.resolve();
      await poll2MetaResponse;
      await page.clock.runFor(0);

      // Incremental update must clear plaintext immediately while sibling excerpt is still pending.
      await expect(page.getByText(seededExcerpt)).toHaveCount(0);
      await expect(page.getByText('(reported as "source_purged")')).toBeVisible();

      // Release sibling excerpt so final collection reconciliation runs; plaintext must stay cleared and polling must stop.
      await siblingPoll2Requested.promise;
      siblingPoll2Gate.resolve();
      await page.clock.runFor(0);
      await expect(page.getByText(seededExcerpt)).toHaveCount(0);
      await expect(page.getByText('(reported as "source_purged")')).toBeVisible();

      await page.clock.resume();
      await page.clock.runFor(60_000);
      expect(evidenceCalls).toBe(2);
      expect(uploadExcerptCalls).toBe(2);
    } finally {
      poll2MetaGate.resolve();
      siblingPoll2Gate.resolve();
    }
  });

  test('never dispatches excerpt requests or renders plaintext when cached source_purged receives later available metadata', async ({
    page,
  }) => {
    const runId = 'run-upload-cached-terminal-purged';
    const purgedUploadId = 'ev-upload-terminal-purged';
    const liveSiblingId = 'ev-upload-live-sibling';
    const purgedSha = 'b'.repeat(64);
    const liveSha = 'c'.repeat(64);
    const liveExcerpt = 'Live sibling upload keeping revalidation active.';
    let evidenceCalls = 0;
    let purgedExcerptCalls = 0;

    await installRunApiRouter(page, {
      runId,
      objective:
        'Verify cached explicit source_purged blocks later excerpt fetches and plaintext rendering when stale available metadata arrives.',
      onEvidence: async (route) => {
        evidenceCalls += 1;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: purgedUploadId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:terminal-purged',
              locator: 'char:0-48',
              content_sha256: purgedSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:10Z',
              source_status: evidenceCalls === 1 ? 'source_purged' : 'available',
            },
            {
              evidence_id: liveSiblingId,
              source_type: 'uploaded_document',
              source_uri: 'urn:cerebro:upload:live-sibling',
              locator: 'char:0-48',
              content_sha256: liveSha,
              trust: 'user_supplied',
              acquired_at: '2026-12-01T10:00:11Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, id) => {
        if (id === purgedUploadId) {
          purgedExcerptCalls += 1;
          await fulfillJson(route, {
            evidence_id: purgedUploadId,
            run_id: runId,
            locator: 'char:0-48',
            content_sha256: purgedSha,
            availability: 'available',
            excerpt: 'Stale plaintext that must never be fetched or rendered.',
          });
          return;
        }
        if (id === liveSiblingId) {
          await fulfillJson(route, {
            evidence_id: liveSiblingId,
            run_id: runId,
            locator: 'char:0-48',
            content_sha256: liveSha,
            availability: 'available',
            excerpt: liveExcerpt,
          });
          return;
        }
        await route.fulfill({ status: 404, body: '{}' });
      },
    });

    await page.clock.install();
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(liveExcerpt)).toBeVisible();
    await expect(page.getByText('(reported as "source_purged")')).toBeVisible();
    expect(evidenceCalls).toBe(1);
    expect(purgedExcerptCalls).toBe(0);

    // Advance past the 30s revalidation interval so poll #2 returns stale source_status: available for the purged upload.
    await page.clock.runFor(31_500);
    await expect.poll(() => evidenceCalls).toBeGreaterThanOrEqual(2);
    expect(purgedExcerptCalls).toBe(0);
    await expect(page.getByText('Stale plaintext that must never be fetched or rendered.')).toHaveCount(0);
    await expect(page.getByText('(reported as "source_purged")')).toBeVisible();
  });

  test('shows a visible truncation banner when evidence pagination hits the 50-page cap', async ({
    page,
  }) => {
    const runId = 'run-evidence-page-cap-banner';
    const totalPages = 51;
    let evidenceCalls = 0;

    await installRunApiRouter(page, {
      runId,
      objective: 'Verify visible truncation notice when evidence exceeds 50 pages.',
      onEvidence: async (route) => {
        const cursor = new URL(route.request().url()).searchParams.get('cursor');
        const pageIndex = cursor?.startsWith('cursor-')
          ? Number(cursor.slice('cursor-'.length))
          : 0;
        evidenceCalls += 1;
        const isLastPage = pageIndex === totalPages - 1;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: `ev-cap-${pageIndex}`,
              source_type: 'search_result',
              source_uri: `https://example.test/doc-${pageIndex}`,
              locator: 'bytes:0-20',
              content_sha256: 'd'.repeat(64),
              trust: 'external_untrusted',
              acquired_at: '2026-12-01T10:00:10Z',
              availability: 'available',
              excerpt: `Evidence excerpt ${pageIndex}`,
            },
          ],
          next_cursor: isLastPage ? null : `cursor-${pageIndex + 1}`,
          has_more: !isLastPage,
        });
      },
      onExcerpt: async (route) => {
        await route.fulfill({ status: 404, body: '{}' });
      },
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Showing first 50 evidence records.')).toBeVisible();
    await expect(
      page.getByText('Additional evidence exists beyond the page limit (next cursor: cursor-50).'),
    ).toBeVisible();
    expect(evidenceCalls).toBe(50);
  });

  test('reports evidence not loaded rather than missing for a claim citing a record on page 51', async ({
    page,
  }) => {
    const runId = 'run-evidence-page-cap-claim-51';
    const totalPages = 51;
    const allEvidenceIds = Array.from({ length: totalPages }, (_, index) => `ev-cap-${index}`);

    await installRunApiRouter(page, {
      runId,
      objective: 'Distinguish truncated evidence on page 51 from genuinely missing evidence.',
      onArtifacts: async (route) => {
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              artifact_id: 'artifact-page-cap',
              run_id: runId,
              type: 'ResearchReport',
              schema_version: '1.0.0',
              workflow_id: 'literature-review',
              workflow_version: '1.0.0',
              created_at: '2026-12-01T10:00:50Z',
              content_hash: 'e'.repeat(64),
              evidence_ids: allEvidenceIds,
              validation_status: 'valid',
              content: {
                title: 'Truncated Evidence Report',
                summary: 'Cites one loaded record and one record on page 51.',
              },
              claims: [
                {
                  claim_id: 'claim-page-1',
                  claim_text: 'Page 1 evidence is loaded and inspectable.',
                  artifact_id: 'artifact-page-cap',
                  evidence_ids: ['ev-cap-0'],
                  support_status: 'supported',
                  explanation: 'Supported by the first evidence record.',
                },
                {
                  claim_id: 'claim-page-51',
                  claim_text: 'Page 51 evidence sits beyond the client page cap.',
                  artifact_id: 'artifact-page-cap',
                  evidence_ids: ['ev-cap-50'],
                  support_status: 'supported',
                  explanation: 'Supported by the 51st evidence record.',
                },
              ],
            },
          ],
          has_more: false,
          next_cursor: null,
        });
      },
      onEvidence: async (route) => {
        const cursor = new URL(route.request().url()).searchParams.get('cursor');
        const pageIndex = cursor?.startsWith('cursor-')
          ? Number(cursor.slice('cursor-'.length))
          : 0;
        const isLastPage = pageIndex === totalPages - 1;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: `ev-cap-${pageIndex}`,
              run_id: runId,
              source_type: 'search_result',
              source_uri: `https://example.test/doc-${pageIndex}`,
              locator: 'bytes:0-20',
              content_sha256: 'd'.repeat(64),
              trust: 'external_untrusted',
              acquired_at: '2026-12-01T10:00:10Z',
              availability: 'available',
              excerpt: `Evidence excerpt ${pageIndex}`,
            },
          ],
          next_cursor: isLastPage ? null : `cursor-${pageIndex + 1}`,
          has_more: !isLastPage,
        });
      },
      onExcerpt: async (route) => {
        await route.fulfill({ status: 404, body: '{}' });
      },
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Showing first 50 evidence records.')).toBeVisible();

    const loadedClaim = page.locator('li.run-claim').filter({
      hasText: 'Page 1 evidence is loaded and inspectable.',
    });
    await expect(loadedClaim.getByRole('button', { name: /Inspect exact evidence 1/i })).toBeVisible();

    const page51Claim = page.locator('li.run-claim').filter({
      hasText: 'Page 51 evidence sits beyond the client page cap.',
    });
    await expect(page51Claim.getByText(/evidence not loaded/i).first()).toBeVisible();
    await expect(page51Claim.getByText(/missing/i)).toHaveCount(0);
    await expect(page.getByText(/Claim claim-page-51 references missing evidence/i)).toHaveCount(0);
    await expect(page.getByText('Some evidence records failed run-integrity checks.')).toHaveCount(0);
  });

});

function buildN3RunFixture(runId: string, options?: { dryRun?: boolean; evidenceIds?: string[] }) {
  const runPayload = {
    run_id: runId,
    status: 'completed',
    dry_run: options?.dryRun ?? false,
    objective: 'Verify N3 v2 research report findings and cited passages',
    workflow_id: 'literature-review',
    workflow_version: '2.0.0',
    routing_policy_version: '1.0.0',
    created_at: '2026-12-30T09:00:00Z',
    updated_at: '2026-12-30T09:02:00Z',
    started_at: '2026-12-30T09:00:01Z',
    completed_at: '2026-12-30T09:02:00Z',
    ...(options?.evidenceIds ? { evidence_ids: options.evidenceIds } : {}),
  };
  const finding1Text =
    'Finding 1: Coastal marshes sequester carbon at high rates <script>window.xssRan=1</script>.';
  const finding2Text = 'Finding 2: Restoration velocity depends on tidal exchange.';
  const displayText = `${finding1Text}\n\n${finding2Text}`;
  const finding1End = Array.from(finding1Text).length;
  const finding2Start = finding1End + 2;
  const finding2End = Array.from(displayText).length;
  const artifactPayload = {
    artifact_id: `art-${runId}`,
    run_id: runId,
    type: 'research_report',
    schema_version: '2.0.0',
    workflow_id: 'literature-review',
    workflow_version: '2.0.0',
    status: 'final',
    content_sha256: 'a'.repeat(64),
    report_status: 'v2',
    content: {
      title: 'Legacy fallback title that must never render for v2',
      summary: 'Legacy fallback summary that must never render for v2',
    },
    report_view: {
      report_version: 'v2',
      inventory_version: 'material-claim:1.0',
      prose_sha256: 'b'.repeat(64),
      display_text: displayText,
      findings: [
        {
          finding_id: 'finding-1',
          ordinal: 0,
          text: finding1Text,
          prose_span: [0, finding1End],
          claim_ids: ['claim-1'],
          citations: [
            {
              handle: 'cit:f1-ev1',
              evidence_id: 'ev-page-1',
              source_ref: 'Marsh Carbon Study (2025)',
              resolvable: true,
            },
            {
              handle: 'cit:f1-ev-offpage',
              evidence_id: 'ev-off-page',
              source_ref: 'Deep Core Archive (Page 2)',
              resolvable: true,
            },
          ],
          unresolved_refs: [{ ref: 'Field Note 7', reason: 'locator_unavailable' }],
        },
        {
          finding_id: 'finding-2',
          ordinal: 1,
          text: finding2Text,
          prose_span: [finding2Start, finding2End],
          claim_ids: ['claim-2'],
          citations: [
            {
              handle: 'cit:f2-ev1-dup',
              evidence_id: 'ev-page-1',
              source_ref: 'Marsh Carbon Study (2025)',
              resolvable: true,
            },
          ],
          unresolved_refs: [],
        },
      ],
    },
    evidence_ids: ['ev-page-1', 'ev-off-page'],
    claims: [],
  };
  return { runPayload, artifactPayload };
}

function buildLegacyCompletionFixtures(
  runId: string,
  opts: { dryRun: boolean; objective: string; title: string; summary: string },
) {
  return {
    run: {
      run_id: runId,
      status: 'completed',
      dry_run: opts.dryRun,
      objective: opts.objective,
      workflow_id: 'literature-review',
      workflow_version: '1.0.0',
      routing_policy_version: '1.0.0',
      created_at: '2026-12-30T09:00:00Z',
      updated_at: '2026-12-30T09:01:00Z',
      started_at: '2026-12-30T09:00:01Z',
      completed_at: '2026-12-30T09:01:00Z',
      artifact_ids: [`art-${runId}`],
      evidence_ids: ['ev-legacy-1'],
    },
    artifact: {
      artifact_id: `art-${runId}`,
      run_id: runId,
      type: 'research_report',
      schema_version: '1.0.0',
      workflow_id: 'literature-review',
      workflow_version: '1.0.0',
      status: 'final',
      content_sha256: 'c'.repeat(64),
      report_status: 'legacy',
      content: { title: opts.title, summary: opts.summary },
      evidence_ids: ['ev-legacy-1'],
      claims: [],
    },
    evidencePage: {
      run_id: runId,
      items: [
        {
          evidence_id: 'ev-legacy-1',
          source_type: 'search_result',
          source_uri: 'https://example.test/legacy-source',
          locator: 'section:1',
          content_sha256: '5'.repeat(64),
          trust: 'external_untrusted',
          acquired_at: '2026-12-30T09:00:10Z',
          source_status: 'available',
        },
      ],
      next_cursor: null,
      has_more: false,
    },
  };
}

function buildPostTerminalEvalPayload(runId: string, passed: boolean) {
  const evaluatorState = {
    evaluator_id: 'fixture.claim_support',
    evaluator_version: '1.0.0',
    dimension: 'claim_support',
    status: passed ? 'passed' : 'not_attempted',
  };
  return {
    run_id: runId,
    items: passed
      ? [
          {
            evaluation_id: 'eval-1',
            ...evaluatorState,
            score: 1,
            summary: 'Supported',
          },
        ]
      : [],
    evaluator_states: [evaluatorState],
    claim_supports: [],
  };
}

async function installN5RunRouter(
  page: Parameters<typeof installRunDetailContractApi>[0],
  config: {
    runId: string;
    getRun: () => Record<string, unknown>;
    getArtifacts: () => Record<string, unknown>[] | Promise<Record<string, unknown>[]>;
    getEvaluations: () => Record<string, unknown> | Promise<Record<string, unknown>>;
    onEvidence: (route: Parameters<typeof fulfillJson>[0], url: URL) => Promise<void>;
    onExcerpt: (
      route: Parameters<typeof fulfillJson>[0],
      evidenceId: string,
      handle: string | null,
    ) => Promise<void>;
  },
): Promise<void> {
  await page.route('**/api/v1/runs**', async (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname.replace('/api/v1', '');
    if (path === '/runs') {
      await fulfillJson(route, { items: [config.getRun()] });
      return;
    }
    if (path === `/runs/${config.runId}`) {
      await fulfillJson(route, config.getRun());
      return;
    }
    if (path === `/runs/${config.runId}/tasks` || path === `/runs/${config.runId}/event-history`) {
      await fulfillJson(route, { run_id: config.runId, items: [], has_more: false, next_cursor: null });
      return;
    }
    if (path === `/runs/${config.runId}/artifacts`) {
      await fulfillJson(route, {
        run_id: config.runId,
        items: await config.getArtifacts(),
        has_more: false,
        next_cursor: null,
      });
      return;
    }
    if (path === `/runs/${config.runId}/evaluations`) {
      await fulfillJson(route, await config.getEvaluations());
      return;
    }
    if (path === `/runs/${config.runId}/evidence`) {
      await config.onEvidence(route, url);
      return;
    }
    const match = /^\/runs\/[^/]+\/evidence\/([^/]+)\/excerpt$/.exec(path);
    if (match) {
      await config.onExcerpt(route, match[1], url.searchParams.get('citation_handle'));
      return;
    }
    await route.fulfill({ status: 404, body: '{}' });
  });
}

const n5Test = test.extend({});
n5Test.use({ video: 'on' });

n5Test.describe('N5 research report v2 citation rendering', () => {
  n5Test('N5 reopens N3 payload, resolves on-demand citations including off-page and duplicates, separates uncited retrievals, supports keyboard open/return and late assessment', async ({
    page,
  }) => {
    const runId = 'run-n5-reopen';
    const { runPayload, artifactPayload } = buildN3RunFixture(runId);
    const excerptRequests: { evidenceId: string; handle: string | null }[] = [];
    let includeLateAssessment = false;

    const citedResponses: Record<string, Record<string, unknown>> = {
      'ev-page-1:cit:f1-ev1': {
        evidence_id: 'ev-page-1',
        run_id: runId,
        locator: 'section:2#p1',
        content_sha256: '1'.repeat(64),
        availability: 'available',
        excerpt: 'Exact cited passage from Marsh Carbon Study for finding 1.',
        citation_handle: 'cit:f1-ev1',
        excerpt_sha256: 'e'.repeat(64),
      },
      'ev-off-page:cit:f1-ev-offpage': {
        evidence_id: 'ev-off-page',
        run_id: runId,
        locator: 'core:depth-4m',
        content_sha256: '3'.repeat(64),
        availability: 'available',
        excerpt: 'Exact cited passage from Deep Core Archive outside the first evidence page.',
        citation_handle: 'cit:f1-ev-offpage',
        excerpt_sha256: 'f'.repeat(64),
      },
      'ev-page-1:cit:f2-ev1-dup': {
        evidence_id: 'ev-page-1',
        run_id: runId,
        locator: 'section:5#tidal',
        content_sha256: '1'.repeat(64),
        availability: 'available',
        excerpt: 'Second distinct passage from Marsh Carbon Study for finding 2.',
        citation_handle: 'cit:f2-ev1-dup',
        excerpt_sha256: '9'.repeat(64),
      },
    };

    await page.clock.install({ time: new Date('2026-12-30T10:00:00Z') });

    await installN5RunRouter(page, {
      runId,
      getRun: () => ({
        ...runPayload,
        evaluation_delivery_state: includeLateAssessment ? 'completed' : 'queued',
      }),
      getArtifacts: () => [artifactPayload],
      getEvaluations: () => ({
        run_id: runId,
        evaluation_delivery_state: includeLateAssessment ? 'completed' : 'queued',
        items: [],
        evaluator_states: includeLateAssessment
          ? []
          : [{ evaluator_id: 'claim-support', evaluator_version: '1.0.0', dimension: 'support', status: 'not-attempted' }],
        claim_supports: includeLateAssessment
          ? [
              {
                claim_support_id: 'cs-1',
                run_id: runId,
                artifact_id: `art-${runId}`,
                claim_id: 'claim-1',
                claim_text: 'Coastal marshes sequester carbon at high rates.',
                status: 'supported',
                evidence_ids: ['ev-page-1'],
                evaluator_id: 'claim-support',
                evaluator_version: '1.0.0',
                producer_kind: 'deterministic',
                explanation: 'Verified after late assessment completed.',
                evaluated_at: '2026-12-30T09:03:00Z',
              },
            ]
          : [],
      }),
      onEvidence: async (route, url) => {
        if (!url.searchParams.get('cursor')) {
          await fulfillJson(route, {
            run_id: runId,
            items: [
              {
                evidence_id: 'ev-page-1',
                source_type: 'search_result',
                source_uri: 'https://example.test/marsh-study',
                locator: 'section:2',
                content_sha256: '1'.repeat(64),
                trust: 'external_untrusted',
                acquired_at: '2026-12-30T09:00:10Z',
                source_status: 'available',
              },
              {
                evidence_id: 'ev-uncited-1',
                source_type: 'search_result',
                source_uri: 'https://example.test/uncited-background',
                locator: 'section:9',
                content_sha256: '2'.repeat(64),
                trust: 'external_untrusted',
                acquired_at: '2026-12-30T09:00:12Z',
                source_status: 'available',
              },
            ],
            next_cursor: 'cursor-page-2',
            has_more: true,
          });
          return;
        }
        await fulfillJson(route, { run_id: runId, items: [], next_cursor: null, has_more: true });
      },
      onExcerpt: async (route, evidenceId, handle) => {
        excerptRequests.push({ evidenceId, handle });
        const payload = citedResponses[`${evidenceId}:${handle ?? ''}`];
        if (payload) {
          await fulfillJson(route, payload);
          return;
        }
        await route.fulfill({ status: 404, body: '{}' });
      },
    });

    await page.goto(`/app/runs/${runId}`);

    // Exact visible findings rendered safely (no XSS, no legacy fallback).
    await expect(
      page.getByText('Finding 1: Coastal marshes sequester carbon at high rates <script>window.xssRan=1</script>.'),
    ).toBeVisible();
    await expect(
      page.getByText('Finding 2: Restoration velocity depends on tidal exchange.'),
    ).toBeVisible();
    await expect(page.getByText('Legacy fallback title that must never render for v2')).toHaveCount(0);
    await expect(page.evaluate(() => (window as unknown as { xssRan?: number }).xssRan)).resolves.toBeUndefined();

    // Unresolved reference shown without fake citation button.
    await expect(page.getByText(/Field Note 7/)).toBeVisible();

    // Separate uncited retrievals section without integrity error.
    const uncitedSection = page.getByRole('region', { name: /Uncited retrievals/i });
    await expect(uncitedSection).toBeVisible();
    await expect(uncitedSection.getByRole('heading', { name: 'section:9' })).toBeVisible();
    await expect(page.getByText('Some evidence records failed run-integrity checks.')).toHaveCount(0);

    // No automatic support badges before late assessment.
    await expect(page.getByText('No material claim records were attached to this artifact.')).toBeVisible();
    await expect(page.getByText(/^Supported$/i)).toHaveCount(0);

    // Zero excerpt requests before activation!
    expect(excerptRequests).toEqual([]);

    // Keyboard-only open and return on Finding 1's first citation.
    const finding1 = page.locator('[data-finding-id="finding-1"]');
    const f1FirstCite = finding1.getByRole('button', { name: /Marsh Carbon Study \(2025\)/i });
    await f1FirstCite.focus();
    await page.keyboard.press('Enter');

    await expect(
      page.getByText('Exact cited passage from Marsh Carbon Study for finding 1.'),
    ).toBeVisible();
    expect(excerptRequests).toEqual([{ evidenceId: 'ev-page-1', handle: 'cit:f1-ev1' }]);

    // Focus moved to excerpt blockquote; Return to citation restores focus to exact button.
    const excerptBlock = page.getByRole('region', { name: /Cited passage excerpt/i });
    await expect(excerptBlock).toBeVisible();
    await page.getByRole('button', { name: /Return to citation/i }).focus();
    await page.keyboard.press('Enter');
    await expect(f1FirstCite).toBeFocused();

    // Citation outside the first evidence page resolves directly on activation (1 request).
    const f1OffPageCite = finding1.getByRole('button', { name: /Deep Core Archive \(Page 2\)/i });
    await f1OffPageCite.click();
    await expect(
      page.getByText('Exact cited passage from Deep Core Archive outside the first evidence page.'),
    ).toBeVisible();
    expect(excerptRequests).toHaveLength(2);
    expect(excerptRequests[1]).toEqual({ evidenceId: 'ev-off-page', handle: 'cit:f1-ev-offpage' });

    // Duplicate citation target in Finding 2 resolves its own passage and returns focus to Finding 2's button.
    const finding2 = page.locator('[data-finding-id="finding-2"]');
    const f2DupCite = finding2.getByRole('button', { name: /Marsh Carbon Study \(2025\)/i });
    await f2DupCite.click();
    await expect(
      page.getByText('Second distinct passage from Marsh Carbon Study for finding 2.'),
    ).toBeVisible();
    expect(excerptRequests).toHaveLength(3);
    expect(excerptRequests[2]).toEqual({ evidenceId: 'ev-page-1', handle: 'cit:f2-ev1-dup' });
    await page.getByRole('button', { name: /Return to citation/i }).click();
    await expect(f2DupCite).toBeFocused();

    // Late assessment: once evaluations return claim_supports, Claim Register updates.
    includeLateAssessment = true;
    await page.clock.runFor(10_000);
    await expect(
      page.getByText('Verified after late assessment completed.'),
    ).toBeVisible({ timeout: 6_000 });

    const axeResults = await new AxeBuilder({ page })
      .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
      .analyze();
    expect(axeResults.violations).toEqual([]);
  });

  n5Test('N5 clears excerpts on close, blur, account change, observed purge, navigation, per-opening generation and 30s expiry', async ({
    page,
  }) => {
    await page.clock.install({ time: new Date('2026-12-30T10:00:00Z') });
    const runId = 'run-n5-lifecycle';
    const { runPayload, artifactPayload } = buildN3RunFixture(runId);
    let slowGate = createDeferred();
    let holdSlowHandle: string | null = null;
    let purgedEvidence = false;
    let excerptCallCount = 0;

    await installN5RunRouter(page, {
      runId,
      getRun: () => runPayload,
      getArtifacts: () => [artifactPayload],
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
      }),
      onEvidence: async (route) => {
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: 'ev-page-1',
              source_type: 'uploaded_document',
              source_uri: 'uploaded://doc-1',
              locator: 'section:2',
              content_sha256: '1'.repeat(64),
              trust: 'user_supplied',
              acquired_at: '2026-12-30T09:00:10Z',
              source_status: purgedEvidence ? 'source_purged' : 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, evidenceId, handle) => {
        excerptCallCount += 1;
        if (holdSlowHandle !== null && handle === holdSlowHandle) {
          await slowGate.promise;
        }
        await fulfillJson(route, {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'section:2',
          content_sha256: '1'.repeat(64),
          availability: 'available',
          excerpt: `Excerpt for ${handle} #${excerptCallCount}`,
          citation_handle: handle,
          excerpt_sha256: 'e'.repeat(64),
        });
      },
    });

    await page.goto(`/app/runs/${runId}`);
    const finding1 = page.locator('[data-finding-id="finding-1"]');
    const cite1 = finding1.getByRole('button', { name: /Marsh Carbon Study \(2025\)/i });
    const cite2 = finding1.getByRole('button', { name: /Deep Core Archive \(Page 2\)/i });

    // 1. Close clears excerpt immediately.
    await cite1.click();
    await expect(page.getByText('Excerpt for cit:f1-ev1 #1')).toBeVisible();
    await page.getByRole('button', { name: /Close excerpt/i }).click();
    await expect(page.getByText('Excerpt for cit:f1-ev1 #1')).toHaveCount(0);

    // 2. Window blur clears excerpt immediately.
    await cite1.click();
    await expect(page.getByText('Excerpt for cit:f1-ev1 #2')).toBeVisible();
    await page.evaluate(() => window.dispatchEvent(new Event('blur')));
    await expect(page.getByText('Excerpt for cit:f1-ev1 #2')).toHaveCount(0);

    // 3. Account change (storage event) clears excerpt immediately.
    await cite1.click();
    await expect(page.getByText('Excerpt for cit:f1-ev1 #3')).toBeVisible();
    await page.evaluate(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: 'cerebro.access_token',
          oldValue: 'tok-a',
          newValue: 'tok-b',
        }),
      );
    });
    await expect(page.getByText('Excerpt for cit:f1-ev1 #3')).toHaveCount(0);

    // 4. Per-opening generation: slow cite1 superseded by fast cite2 rejects late cite1 response.
    holdSlowHandle = 'cit:f1-ev1';
    slowGate = createDeferred();
    await cite1.click();
    await cite2.click();
    await expect(page.getByText('Excerpt for cit:f1-ev-offpage #5')).toBeVisible();
    slowGate.resolve();
    await page.clock.runFor(50);
    await expect(page.getByText('Excerpt for cit:f1-ev-offpage #5')).toBeVisible();
    await expect(page.getByText('Excerpt for cit:f1-ev1 #4')).toHaveCount(0);
    holdSlowHandle = null;

    // 5. 30-second expiry of open excerpt clears text and requires fresh activation (no background refresh).
    const excerptRegion = page.getByRole('region', { name: /Cited passage excerpt/i });
    const countBeforeExpiry = excerptCallCount;
    await page.clock.runFor(30_050);
    await expect(page.getByText('Excerpt for cit:f1-ev-offpage #5')).toHaveCount(0);
    await expect(excerptRegion.getByRole('status')).toContainText(/expired/i);
    expect(excerptCallCount).toBe(countBeforeExpiry);

    // 6. 30-second expiry of pending request cancels and rejects late response.
    holdSlowHandle = 'cit:f1-ev1';
    slowGate = createDeferred();
    await cite1.click();
    await page.clock.runFor(30_050);
    await expect(excerptRegion.getByRole('status')).toContainText(/expired/i);
    slowGate.resolve();
    await page.clock.runFor(50);
    await expect(page.getByText(/Excerpt for cit:f1-ev1/)).toHaveCount(0);
    holdSlowHandle = null;

    // 7. Observed purge clears open excerpt immediately when evidence refresh reports source_purged.
    await cite1.click();
    await expect(excerptRegion.getByText(/Excerpt for cit:f1-ev1/)).toBeVisible();
    purgedEvidence = true;
    await page.evaluate(() => {
      window.dispatchEvent(new Event('offline'));
      window.dispatchEvent(new Event('online'));
    });
    await page.clock.runFor(50);
    await expect(excerptRegion.getByText(/Excerpt for cit:f1-ev1/)).toHaveCount(0);
    await expect(excerptRegion.getByRole('status')).toContainText(/purged|unavailable/i);
    purgedEvidence = false;

    // 8. Navigation away cancels pending request cleanly.
    holdSlowHandle = 'cit:f1-ev1';
    slowGate = createDeferred();
    await cite2.click();
    await page.getByRole('button', { name: 'Back to run ledger' }).click();
    await expect(page).toHaveURL(/\/app\/runs$/);
    slowGate.resolve();
    await page.clock.runFor(50);
    await expect(page.getByText(/Excerpt for cit:f1-ev-offpage/)).toHaveCount(0);
    holdSlowHandle = null;
  });

  n5Test('N5 permanently clears purged excerpts even if evidence disappears, observes metadata-only purge while open, expires only live/pending, and avoids idle polling', async ({
    page,
  }) => {
    await page.clock.install({ time: new Date('2026-12-30T10:00:00Z') });
    const runId = 'run-n5-purge-permanent';
    const { runPayload, artifactPayload } = buildN3RunFixture(runId);
    let evidenceMode: 'available' | 'purged' | 'empty' = 'available';
    let evidenceCalls = 0;
    let excerptCalls = 0;
    let pendingGate: { promise: Promise<void>; resolve: () => void } | null = null;
    let returnUnavailableForOffPage = false;

    await installN5RunRouter(page, {
      runId,
      getRun: () => runPayload,
      getArtifacts: () => [artifactPayload],
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
      }),
      onEvidence: async (route) => {
        evidenceCalls += 1;
        await fulfillJson(route, {
          run_id: runId,
          items:
            evidenceMode === 'empty'
              ? []
              : [
                  {
                    evidence_id: 'ev-page-1',
                    source_type: 'uploaded_document',
                    source_uri: 'uploaded://doc-1',
                    locator: 'section:2',
                    content_sha256: '1'.repeat(64),
                    trust: 'user_supplied',
                    acquired_at: '2026-12-30T09:00:10Z',
                    source_status: evidenceMode === 'purged' ? 'source_purged' : 'available',
                  },
                ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, evidenceId, handle) => {
        excerptCalls += 1;
        if (pendingGate !== null) {
          await pendingGate.promise;
        }
        if (returnUnavailableForOffPage && evidenceId === 'ev-off-page') {
          await fulfillJson(route, {
            evidence_id: evidenceId,
            run_id: runId,
            locator: 'section:2',
            content_sha256: '2'.repeat(64),
            availability: 'unavailable',
            excerpt: null,
            citation_handle: handle,
          });
          return;
        }
        await fulfillJson(route, {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'section:2',
          content_sha256: '1'.repeat(64),
          availability: 'available',
          excerpt: `Secret passage ${excerptCalls}`,
          citation_handle: handle,
          excerpt_sha256: 'e'.repeat(64),
        });
      },
    });

    await page.goto(`/app/runs/${runId}`);
    const finding1 = page.locator('[data-finding-id="finding-1"]');
    const cite1 = finding1.getByRole('button', { name: /Marsh Carbon Study \(2025\)/i });
    const cite2 = finding1.getByRole('button', { name: /Deep Core Archive \(Page 2\)/i });
    const excerptRegion = page.getByRole('region', { name: /Cited passage excerpt/i });

    // 1. No idle polling when no excerpt is open.
    await expect(cite1).toBeVisible();
    const idleEvidenceBefore = evidenceCalls;
    await page.clock.runFor(15_000);
    expect(evidenceCalls).toBe(idleEvidenceBefore);
    expect(excerptCalls).toBe(0);

    // 2. Open excerpt, observe metadata-only purge automatically while open (no manual online event),
    //    then evidence disappears -> excerpt MUST stay permanently cleared and MUST NOT later expire.
    await cite1.click();
    await expect(excerptRegion.getByText('Secret passage 1')).toBeVisible();
    const excerptCallsAfterOpen = excerptCalls;
    evidenceMode = 'purged';
    await page.clock.runFor(6_000);
    await expect(excerptRegion.getByText('Secret passage 1')).toHaveCount(0);
    await expect(excerptRegion.getByRole('status')).toContainText(/purged|unavailable/i);
    expect(excerptCalls).toBe(excerptCallsAfterOpen);

    // Evidence now disappears on refresh -> purged excerpt must NOT resurrect.
    evidenceMode = 'empty';
    await page.evaluate(() => {
      window.dispatchEvent(new Event('offline'));
      window.dispatchEvent(new Event('online'));
    });
    await page.clock.runFor(100);
    await expect(excerptRegion.getByText('Secret passage 1')).toHaveCount(0);
    await expect(excerptRegion.getByRole('status')).toContainText(/purged|unavailable/i);

    // No idle polling and no late expiry while unavailable.
    const evidenceAfterPurge = evidenceCalls;
    await page.clock.runFor(35_000);
    expect(evidenceCalls).toBe(evidenceAfterPurge);
    await expect(excerptRegion.getByRole('status')).toContainText(/purged|unavailable/i);
    await expect(excerptRegion.getByRole('status')).not.toContainText(/expired/i);

    // 3. Pending response cancelled & permanently dropped when purge observed while loading.
    evidenceMode = 'available';
    await page.evaluate(() => {
      window.dispatchEvent(new Event('offline'));
      window.dispatchEvent(new Event('online'));
    });
    await page.clock.runFor(100);
    pendingGate = createDeferred();
    await cite1.click();
    evidenceMode = 'purged';
    await page.clock.runFor(6_000);
    await expect(excerptRegion.getByRole('status')).toContainText(/purged|unavailable/i);
    pendingGate.resolve();
    pendingGate = null;
    evidenceMode = 'empty';
    await page.evaluate(() => {
      window.dispatchEvent(new Event('offline'));
      window.dispatchEvent(new Event('online'));
    });
    await page.clock.runFor(100);
    await expect(excerptRegion.getByText(/Secret passage/)).toHaveCount(0);

    // 4. Direct unavailable excerpt response must NOT transition to expired after 30s and must NOT idle poll.
    returnUnavailableForOffPage = true;
    await cite2.click();
    await expect(excerptRegion.getByRole('status')).toContainText(/no longer available|unavailable/i);
    const evidenceAfterUnavailable = evidenceCalls;
    await page.clock.runFor(35_000);
    expect(evidenceCalls).toBe(evidenceAfterUnavailable);
    await expect(excerptRegion.getByRole('status')).not.toContainText(/expired/i);
  });

  n5Test('N5 handles unknown version, invalid v2, contradictory, non-run-owned evidence, historical legacy and fixture reads', async ({
    page,
  }) => {
    const runId = 'run-n5-edge';
    let currentArtifact: Record<string, unknown> = {};
    let currentRun: Record<string, unknown> = {};
    let excerptCalls = 0;

    await page.route('**/api/v1/runs**', async (route) => {
      const url = new URL(route.request().url());
      const path = url.pathname.replace('/api/v1', '');
      if (path === '/runs') {
        await fulfillJson(route, { items: [currentRun] });
        return;
      }
      if (path === `/runs/${runId}`) {
        await fulfillJson(route, currentRun);
        return;
      }
      if (path === `/runs/${runId}/tasks` || path === `/runs/${runId}/event-history`) {
        await fulfillJson(route, { run_id: runId, items: [], has_more: false, next_cursor: null });
        return;
      }
      if (path === `/runs/${runId}/evaluations`) {
        await fulfillJson(route, { run_id: runId, items: [], evaluator_states: [], claim_supports: [] });
        return;
      }
      if (path === `/runs/${runId}/evidence`) {
        await fulfillJson(route, { run_id: runId, items: [], has_more: false, next_cursor: null });
        return;
      }
      if (path === `/runs/${runId}/artifacts`) {
        await fulfillJson(route, {
          run_id: runId,
          items: [currentArtifact],
          has_more: false,
          next_cursor: null,
        });
        return;
      }
      if (path.endsWith('/excerpt')) {
        excerptCalls += 1;
        await route.fulfill({ status: 404, body: '{}' });
        return;
      }
      await route.fulfill({ status: 404, body: '{}' });
    });

    // Case 1: Invalid v2 with renderable content -> unavailable, no legacy fallback, no raw JSON.
    const base = buildN3RunFixture(runId, { dryRun: true, evidenceIds: ['ev-page-1'] });
    currentRun = base.runPayload;
    currentArtifact = {
      ...base.artifactPayload,
      report_status: 'v2',
      report_view: { report_version: 'v3', findings: [] },
    };
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(/report view is unavailable/i)).toBeVisible();
    await expect(page.getByText('Legacy fallback title that must never render for v2')).toHaveCount(0);
    await expect(page.getByText('"report_version"')).toHaveCount(0);

    // Case 2: Valid v2 in fixture mode with non-run-owned citation ('ev-off-page' excluded from run.evidence_ids).
    currentArtifact = base.artifactPayload;
    await page.reload();
    await expect(page.getByText('Controlled fixture context').first()).toBeVisible();
    const finding1 = page.locator('[data-finding-id="finding-1"]');
    await expect(
      finding1.getByRole('button', { name: /Marsh Carbon Study \(2025\)/i }),
    ).toBeVisible();
    await expect(
      finding1.getByRole('button', { name: /Deep Core Archive \(Page 2\)/i }),
    ).toHaveCount(0);
    expect(excerptCalls).toBe(0);

    // Case 3: Historical explicit legacy artifact keeps legacy rendering.
    currentArtifact = {
      artifact_id: `art-${runId}-legacy`,
      run_id: runId,
      type: 'research_report',
      schema_version: '1.0.0',
      workflow_id: 'literature-review',
      workflow_version: '1.0.0',
      status: 'final',
      content_sha256: 'c'.repeat(64),
      report_status: 'legacy',
      content: {
        title: 'Historical Legacy Report Title',
        summary: 'Historical legacy summary renders normally.',
      },
      evidence_ids: [],
      claims: [],
    };
    await page.reload();
    await expect(page.getByText('Historical Legacy Report Title')).toBeVisible();
    await expect(page.getByText('Historical legacy summary renders normally.')).toBeVisible();
  });

  n5Test('N5 never triggers automatic excerpt requests during active startup, terminal transition, or refresh for v2 runs', async ({
    page,
  }) => {
    const runId = 'run-n5-active-to-v2';
    const { runPayload, artifactPayload } = buildN3RunFixture(runId, {
      evidenceIds: ['ev-page-1', 'ev-off-page', 'ev-uncited-1', 'ev-uncited-2'],
    });
    let isCompleted = false;
    let evidenceFetches = 0;
    let artifactFetchesAfterComplete = 0;
    const excerptRequests: { evidenceId: string; handle: string | null }[] = [];
    const artifactReleaseGate = createDeferred();

    await installN5RunRouter(page, {
      runId,
      getRun: () =>
        isCompleted
          ? runPayload
          : {
              ...runPayload,
              status: 'running',
              completed_at: null,
            },
      getArtifacts: () => (isCompleted ? [artifactPayload] : []),
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
      }),
      onEvidence: async (route) => {
        evidenceFetches += 1;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: 'ev-page-1',
              source_type: 'search_result',
              source_uri: 'https://example.test/marsh-study',
              locator: 'section:2',
              content_sha256: '1'.repeat(64),
              trust: 'external_untrusted',
              acquired_at: '2026-12-30T09:00:10Z',
              source_status: 'available',
            },
            {
              evidence_id: 'ev-off-page',
              source_type: 'search_result',
              source_uri: 'https://example.test/deep-core',
              locator: 'core:depth-4m',
              content_sha256: '3'.repeat(64),
              trust: 'external_untrusted',
              acquired_at: '2026-12-30T09:00:11Z',
              source_status: 'available',
            },
            {
              evidence_id: 'ev-uncited-1',
              source_type: 'search_result',
              source_uri: 'https://example.test/uncited-1',
              locator: 'section:9',
              content_sha256: '2'.repeat(64),
              trust: 'external_untrusted',
              acquired_at: '2026-12-30T09:00:12Z',
              source_status: 'available',
            },
            {
              evidence_id: 'ev-uncited-2',
              source_type: 'search_result',
              source_uri: 'https://example.test/uncited-2',
              locator: 'section:10',
              content_sha256: '4'.repeat(64),
              trust: 'external_untrusted',
              acquired_at: '2026-12-30T09:00:13Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, evidenceId, handle) => {
        excerptRequests.push({ evidenceId, handle });
        await fulfillJson(route, {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'section:2#p1',
          content_sha256: '1'.repeat(64),
          availability: 'available',
          excerpt: 'On-demand v2 passage after user activation.',
          citation_handle: handle,
          excerpt_sha256: 'e'.repeat(64),
        });
      },
    });

    // Delay the first post-completion /artifacts fetch so any premature parallel evidence refetch is caught.
    await page.route(`**/api/v1/runs/${runId}/artifacts**`, async (route) => {
      if (isCompleted) {
        artifactFetchesAfterComplete += 1;
        if (artifactFetchesAfterComplete === 1) {
          await artifactReleaseGate.promise;
        }
      }
      await fulfillJson(route, {
        run_id: runId,
        items: isCompleted ? [artifactPayload] : [],
        has_more: false,
        next_cursor: null,
      });
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Running', { exact: true }).first()).toBeVisible();
    await expect.poll(() => evidenceFetches).toBeGreaterThanOrEqual(1);
    expect(excerptRequests).toEqual([]);

    // Transition to completed; hold /artifacts briefly to prove evidence does not hydrate before artifacts settle.
    isCompleted = true;
    await expect(page.getByText('Completed', { exact: true }).first()).toBeVisible({
      timeout: 10_000,
    });
    await expect.poll(() => artifactFetchesAfterComplete).toBeGreaterThanOrEqual(1);
    expect(excerptRequests).toEqual([]);

    artifactReleaseGate.resolve();
    await expect(
      page.getByText('Finding 1: Coastal marshes sequester carbon at high rates <script>window.xssRan=1</script>.'),
    ).toBeVisible();
    expect(excerptRequests).toEqual([]);

    // Cold reload/refresh of completed v2 run must also make zero automatic excerpt requests.
    await page.reload();
    await expect(
      page.getByText('Finding 1: Coastal marshes sequester carbon at high rates <script>window.xssRan=1</script>.'),
    ).toBeVisible();
    expect(excerptRequests).toEqual([]);

    // Explicit user activation triggers exactly one citation-handle excerpt request.
    await page.getByRole('button', { name: /Marsh Carbon Study \(2025\)/i }).first().click();
    await expect(page.getByText('On-demand v2 passage after user activation.')).toBeVisible();
    expect(excerptRequests).toEqual([{ evidenceId: 'ev-page-1', handle: 'cit:f1-ev1' }]);
  });

  n5Test('N5 cached empty artifacts during active-to-terminal race never trigger automatic v2 excerpts on retry or remount', async ({
    page,
  }) => {
    const runId = 'run-n5-cached-empty-race';
    const { runPayload, artifactPayload } = buildN3RunFixture(runId);
    let isCompleted = false;
    let artifactFetchesAfterComplete = 0;
    let evidenceFetchesAfterComplete = 0;
    const artifactReleaseGate = createDeferred();
    const excerptRequests: { evidenceId: string; handle: string | null }[] = [];

    await installN5RunRouter(page, {
      runId,
      getRun: () =>
        isCompleted
          ? runPayload
          : { ...runPayload, status: 'running', completed_at: null, artifact_ids: [] },
      getArtifacts: () => (isCompleted ? [artifactPayload] : []),
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
      }),
      onEvidence: async (route) => {
        if (isCompleted) evidenceFetchesAfterComplete += 1;
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: 'ev-page-1',
              source_type: 'uploaded_document',
              source_uri: 'uploaded://doc-1',
              locator: 'section:2',
              content_sha256: '1'.repeat(64),
              trust: 'user_supplied',
              acquired_at: '2026-12-30T09:00:10Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, evidenceId, handle) => {
        excerptRequests.push({ evidenceId, handle });
        await fulfillJson(route, {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'section:2',
          content_sha256: '1'.repeat(64),
          availability: 'available',
          excerpt: 'Should never auto-hydrate on v2.',
          citation_handle: handle ?? 'cit:auto',
          excerpt_sha256: 'e'.repeat(64),
        });
      },
    });

    await page.route(`**/api/v1/runs/${runId}/artifacts**`, async (route) => {
      if (isCompleted) {
        artifactFetchesAfterComplete += 1;
        if (artifactFetchesAfterComplete === 1) {
          await artifactReleaseGate.promise;
        }
      }
      await fulfillJson(route, {
        run_id: runId,
        items: isCompleted ? [artifactPayload] : [],
        has_more: false,
        next_cursor: null,
      });
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Running', { exact: true }).first()).toBeVisible();
    expect(excerptRequests).toEqual([]);

    // Transition to completed while /artifacts is still held (cached [] from active).
    isCompleted = true;
    await expect(page.getByText('Completed', { exact: true }).first()).toBeVisible({
      timeout: 10_000,
    });
    await expect.poll(() => artifactFetchesAfterComplete).toBeGreaterThanOrEqual(1);

    // Trigger an evidence reconnect/refetch while cached [] artifacts are still in place.
    await page.evaluate(() => {
      window.dispatchEvent(new Event('offline'));
      window.dispatchEvent(new Event('online'));
    });
    await expect.poll(() => evidenceFetchesAfterComplete).toBeGreaterThanOrEqual(1);
    expect(excerptRequests).toEqual([]);

    // Navigate away and back (remount) while cached [] artifacts are still unconfirmed terminal.
    await page.getByRole('button', { name: 'Back to run ledger' }).click();
    await expect(page).toHaveURL(/\/app\/runs$/);
    await page.goto(`/app/runs/${runId}`);
    artifactReleaseGate.resolve();
    await expect(
      page.getByText('Finding 1: Coastal marshes sequester carbon at high rates <script>window.xssRan=1</script>.'),
    ).toBeVisible({ timeout: 10_000 });
    expect(excerptRequests).toEqual([]);
  });

  n5Test('N5 preserves legacy excerpt hydration after active-to-completed transition', async ({
    page,
  }) => {
    const runId = 'run-n5-active-to-legacy';
    let isCompleted = false;
    let excerptCalls = 0;
    const fixtures = buildLegacyCompletionFixtures(runId, {
      dryRun: true,
      objective: 'Verify legacy runs still hydrate excerpts after completion.',
      title: 'Legacy Active-to-Complete Report',
      summary: 'Legacy summary renders normally after completion.',
    });

    await installN5RunRouter(page, {
      runId,
      getRun: () =>
        isCompleted
          ? fixtures.run
          : { ...fixtures.run, status: 'running', completed_at: null },
      getArtifacts: () => (isCompleted ? [fixtures.artifact] : []),
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
      }),
      onEvidence: async (route) => {
        await fulfillJson(route, fixtures.evidencePage);
      },
      onExcerpt: async (route) => {
        excerptCalls += 1;
        await fulfillJson(route, {
          evidence_id: 'ev-legacy-1',
          run_id: runId,
          locator: 'section:1',
          content_sha256: '5'.repeat(64),
          availability: 'available',
          excerpt: 'Legacy hydrated excerpt after completion.',
        });
      },
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Running', { exact: true }).first()).toBeVisible();
    isCompleted = true;
    await expect(page.getByText('Legacy Active-to-Complete Report')).toBeVisible({
      timeout: 10_000,
    });
    await expect(page.getByText('Legacy hydrated excerpt after completion.')).toBeVisible({
      timeout: 10_000,
    });
    expect(excerptCalls).toBeGreaterThanOrEqual(1);
  });

  n5Test('post-terminal evaluation completion does not abort an in-flight legacy excerpt request', async ({
    page,
  }, testInfo) => {
    const runId = 'run-n5-eval-excerpt-race';
    let isCompleted = false;
    let evalSettled = false;
    let excerptCalls = 0;
    const firstExcerptStarted = createDeferred();
    const postEvalArtifactsRequested = createDeferred();
    const firstExcerptGate = createDeferred();
    const fixtures = buildLegacyCompletionFixtures(runId, {
      dryRun: false,
      objective: 'Verify post-terminal evaluation sync does not abort in-flight excerpt hydration.',
      title: 'Legacy Eval Sync Report',
      summary: 'Legacy summary while post-terminal evaluation settles.',
    });

    const runtime = observeRuntime(page);

    await installN5RunRouter(page, {
      runId,
      getRun: () =>
        isCompleted
          ? fixtures.run
          : { ...fixtures.run, status: 'running', completed_at: null },
      getArtifacts: () => {
        if (evalSettled) postEvalArtifactsRequested.resolve();
        return isCompleted ? [fixtures.artifact] : [];
      },
      getEvaluations: async () => {
        if (!isCompleted) return buildPostTerminalEvalPayload(runId, false);
        await firstExcerptStarted.promise;
        evalSettled = true;
        return buildPostTerminalEvalPayload(runId, true);
      },
      onEvidence: async (route) => {
        await fulfillJson(route, fixtures.evidencePage);
      },
      onExcerpt: async (route) => {
        excerptCalls += 1;
        if (excerptCalls === 1) {
          firstExcerptStarted.resolve();
          await firstExcerptGate.promise;
        }
        await Promise.allSettled([
          fulfillJson(route, {
            evidence_id: 'ev-legacy-1',
            run_id: runId,
            locator: 'section:1',
            content_sha256: '5'.repeat(64),
            availability: 'available',
            excerpt: 'Legacy hydrated excerpt after eval sync.',
          }),
        ]);
      },
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Running', { exact: true }).first()).toBeVisible();
    isCompleted = true;

    await firstExcerptStarted.promise;
    await postEvalArtifactsRequested.promise;
    await page.evaluate(
      () =>
        new Promise<void>((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
        ),
    );
    firstExcerptGate.resolve();

    await expect(page.getByText('Legacy hydrated excerpt after eval sync.')).toBeVisible({
      timeout: 10_000,
    });
    await finishRuntime(runtime, testInfo);
    expect(excerptCalls).toBe(1);
  });

  n5Test('N5 supported v2 claims avoid false unavailable copy when excerpts are intentionally on demand', async ({
    page,
  }) => {
    const runId = 'run-n5-v2-on-demand-claims';
    const { runPayload, artifactPayload } = buildN3RunFixture(runId);
    const excerptRequests: string[] = [];

    const artifactWithClaims = {
      ...artifactPayload,
      report_view: {
        ...artifactPayload.report_view,
        findings: [
          {
            ...artifactPayload.report_view.findings[0],
            citations: [
              {
                handle: 'cit:f1-ev1',
                evidence_id: 'ev-page-1',
                source_ref: 'Marsh Carbon Study (2025)',
                resolvable: true,
              },
            ],
          },
          {
            ...artifactPayload.report_view.findings[1],
            citations: [
              {
                handle: 'cit:f2-ev-purged',
                evidence_id: 'ev-purged-1',
                source_ref: 'Purged Appendix (2025)',
                resolvable: true,
              },
            ],
          },
        ],
      },
      evidence_ids: ['ev-page-1', 'ev-purged-1'],
      claims: [
        {
          claim_id: 'claim-1',
          artifact_id: artifactPayload.artifact_id,
          claim_text: 'Coastal marshes sequester carbon at high rates.',
          support_status: 'supported',
          explanation: 'Backed by Marsh Carbon Study (2025).',
          evidence_ids: ['ev-page-1'],
        },
        {
          claim_id: 'claim-2',
          artifact_id: artifactPayload.artifact_id,
          claim_text: 'Purged appendix reported secondary rates.',
          support_status: 'supported',
          explanation: 'Source was purged after publication.',
          evidence_ids: ['ev-purged-1'],
        },
      ],
    };

    await installN5RunRouter(page, {
      runId,
      getRun: () => ({
        ...runPayload,
        evidence_ids: ['ev-page-1', 'ev-purged-1'],
      }),
      getArtifacts: () => [artifactWithClaims],
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
      }),
      onEvidence: async (route) => {
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: 'ev-page-1',
              source_type: 'uploaded_document',
              source_uri: 'uploaded://doc-1',
              locator: 'section:2',
              content_sha256: '1'.repeat(64),
              trust: 'user_supplied',
              acquired_at: '2026-12-30T09:00:10Z',
              source_status: 'available',
            },
            {
              evidence_id: 'ev-purged-1',
              source_type: 'uploaded_document',
              source_uri: 'uploaded://doc-purged',
              locator: 'section:9',
              content_sha256: '9'.repeat(64),
              trust: 'user_supplied',
              acquired_at: '2026-12-30T09:00:11Z',
              source_status: 'source_purged',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, evidenceId) => {
        excerptRequests.push(evidenceId);
        await route.abort();
      },
    });

    await page.goto(`/app/runs/${runId}`);
    const claimsRegion = page.getByRole('region', { name: /Claims and support/i });
    const supportedClaim = claimsRegion.locator('li', {
      hasText: 'Coastal marshes sequester carbon at high rates.',
    });
    const purgedClaim = claimsRegion.locator('li', {
      hasText: 'Purged appendix reported secondary rates.',
    });

    await expect(supportedClaim).toBeVisible();
    await expect(supportedClaim.getByText('Supported', { exact: true })).toBeVisible();
    await expect(supportedClaim.getByText(/on demand/i)).toBeVisible();
    await expect(
      supportedClaim.getByText(/has no exact excerpt available|cannot provide an exact excerpt|not available for independent verification/i),
    ).toHaveCount(0);

    await expect(purgedClaim).toBeVisible();
    await expect(purgedClaim.getByText(/Unknown support/i)).toBeVisible();
    await expect(purgedClaim.getByText(/not available for independent verification/i)).toBeVisible();
    await expect(purgedClaim.getByText(/on demand/i)).toHaveCount(0);
    expect(excerptRequests).toEqual([]);
  });

  n5Test('pre-terminal non-report snapshot artifact does not auto-hydrate excerpts before terminal v2 report confirmation', async ({
    page,
  }) => {
    const runId = 'run-n5-snapshot-before-v2';
    const { runPayload, artifactPayload } = buildN3RunFixture(runId);
    const snapshotArtifact = {
      artifact_id: `art-snapshot-${runId}`,
      run_id: runId,
      type: 'evidence_snapshot',
      schema_version: '1.0.0',
      workflow_id: 'literature-review',
      workflow_version: '2.0.0',
      status: 'final',
      content_sha256: '7'.repeat(64),
      content: { summary: 'Intermediate evidence snapshot while run is active.' },
      evidence_ids: ['ev-page-1'],
      claims: [],
    };
    let isCompleted = false;
    const terminalArtifactsGate = createDeferred();
    const terminalArtifactsRequested = createDeferred();
    const excerptRequests: string[] = [];

    await installN5RunRouter(page, {
      runId,
      getRun: () =>
        isCompleted
          ? { ...runPayload, artifact_ids: [snapshotArtifact.artifact_id, artifactPayload.artifact_id] }
          : {
              ...runPayload,
              status: 'running',
              completed_at: null,
              artifact_ids: [snapshotArtifact.artifact_id],
            },
      getArtifacts: async () => {
        if (!isCompleted) return [snapshotArtifact];
        terminalArtifactsRequested.resolve();
        await terminalArtifactsGate.promise;
        return [snapshotArtifact, artifactPayload];
      },
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
      }),
      onEvidence: async (route) => {
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: 'ev-page-1',
              source_type: 'uploaded_document',
              source_uri: 'uploaded://doc-1',
              locator: 'section:2',
              content_sha256: '1'.repeat(64),
              trust: 'user_supplied',
              acquired_at: '2026-12-30T09:00:10Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, evidenceId) => {
        excerptRequests.push(evidenceId);
        await fulfillJson(route, {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'section:2',
          content_sha256: '1'.repeat(64),
          availability: 'available',
          excerpt: 'Unexpected auto-hydrated excerpt during v2 transition.',
        });
      },
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Running', { exact: true }).first()).toBeVisible();
    isCompleted = true;
    await terminalArtifactsRequested.promise;
    // Wait for the terminal run status to render while terminal /artifacts has not settled yet.
    await expect(page.getByText('Completed', { exact: true }).first()).toBeVisible();
    expect(excerptRequests).toEqual([]);

    terminalArtifactsGate.resolve();
    await expect(page.getByText(/Coastal marshes sequester carbon at high rates/i).first()).toBeVisible({
      timeout: 10_000,
    });
    expect(excerptRequests).toEqual([]);
  });

  n5Test('terminal run with only a non-report artifact preserves true legacy excerpt hydration after terminal confirmation', async ({
    page,
  }) => {
    const runId = 'run-n5-true-legacy-non-report';
    const fixtures = buildLegacyCompletionFixtures(runId, {
      dryRun: false,
      objective: 'Verify true legacy run with only a non-report artifact hydrates excerpts after terminal confirmation.',
      title: 'Legacy Snapshot',
      summary: 'Non-report legacy summary.',
    });
    const nonReportArtifact = {
      ...fixtures.artifact,
      type: 'evidence_snapshot',
    };
    let excerptCalls = 0;

    await installN5RunRouter(page, {
      runId,
      getRun: () => fixtures.run,
      getArtifacts: () => [nonReportArtifact],
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
      }),
      onEvidence: async (route) => {
        await fulfillJson(route, fixtures.evidencePage);
      },
      onExcerpt: async (route) => {
        excerptCalls += 1;
        await fulfillJson(route, {
          evidence_id: 'ev-legacy-1',
          run_id: runId,
          locator: 'section:1',
          content_sha256: '5'.repeat(64),
          availability: 'available',
          excerpt: 'Confirmed legacy non-report hydrated excerpt.',
        });
      },
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Confirmed legacy non-report hydrated excerpt.')).toBeVisible({
      timeout: 10_000,
    });
    expect(excerptCalls).toBeGreaterThanOrEqual(1);
  });

  n5Test('transient /artifacts error then retry on legacy run rehydrates metadata-only evidence excerpts', async ({
    page,
  }) => {
    const runId = 'run-n5-artifacts-error-retry-legacy';
    const fixtures = buildLegacyCompletionFixtures(runId, {
      dryRun: false,
      objective: 'Verify transient /artifacts failure followed by retry rehydrates legacy evidence excerpts.',
      title: 'Legacy Retry Report',
      summary: 'Legacy report recovered after transient /artifacts error.',
    });
    let artifactsShouldFail = true;
    let evidenceCalls = 0;
    let excerptCalls = 0;

    await installN5RunRouter(page, {
      runId,
      getRun: () => fixtures.run,
      getArtifacts: () => [fixtures.artifact],
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
      }),
      onEvidence: async (route) => {
        evidenceCalls += 1;
        await fulfillJson(route, fixtures.evidencePage);
      },
      onExcerpt: async (route) => {
        excerptCalls += 1;
        await fulfillJson(route, {
          evidence_id: 'ev-legacy-1',
          run_id: runId,
          locator: 'section:1',
          content_sha256: '5'.repeat(64),
          availability: 'available',
          excerpt: 'Rehydrated legacy excerpt after artifacts retry.',
        });
      },
    });

    await page.route(`**/runs/${runId}/artifacts*`, async (route) => {
      if (artifactsShouldFail) {
        await route.fulfill({
          status: 503,
          contentType: 'application/json',
          body: JSON.stringify({ detail: 'artifacts temporarily unavailable' }),
        });
        return;
      }
      await route.fallback();
    });

    await page.goto(`/app/runs/${runId}`);
    const retryArtifactsButton = page.getByRole('button', { name: 'Retry artifacts' });
    await expect(retryArtifactsButton).toBeVisible({ timeout: 10_000 });
    await expect(page.getByRole('article', { name: 'section:1' })).toBeVisible({
      timeout: 10_000,
    });
    // Ensure the page is already focused before retrying /artifacts so clicking Retry does not rely on a window focus event.
    await page.getByRole('heading', { name: 'Run detail' }).click();
    await expect.poll(() => page.evaluate(() => document.hasFocus())).toBe(true);
    await expect.poll(() => evidenceCalls).toBeGreaterThanOrEqual(1);
    await expect(page.getByText('Rehydrated legacy excerpt after artifacts retry.')).toHaveCount(0);
    expect(excerptCalls).toBe(0);

    artifactsShouldFail = false;
    await retryArtifactsButton.dispatchEvent('click');

    await expect(page.getByText('Rehydrated legacy excerpt after artifacts retry.')).toBeVisible({
      timeout: 5_000,
    });
    expect(excerptCalls).toBeGreaterThanOrEqual(1);
  });

  n5Test('preserves integrity warnings and degrades supported v2 claim after evidence purge or absence', async ({
    page,
  }) => {
    const runId = 'run-n5-v2-claim-purge-absent';
    let evidenceMode: 'available' | 'purged' | 'absent' = 'available';
    const excerptRequests: string[] = [];

    const runPayload = {
      run_id: runId,
      status: 'completed',
      dry_run: true,
      objective: 'Verify supported v2 claims degrade when evidence is purged or absent.',
      workflow_id: 'literature-review',
      workflow_version: '2.0.0',
      routing_policy_version: '1.0.0',
      created_at: '2026-12-30T09:00:00Z',
      updated_at: '2026-12-30T09:01:00Z',
      started_at: '2026-12-30T09:00:01Z',
      completed_at: '2026-12-30T09:01:00Z',
      artifact_ids: [`art-${runId}`],
      evidence_ids: ['ev-v2-1'],
    };

    const findingText = 'Uploaded cohort data confirms the baseline effect.';
    const artifactPayload = {
      artifact_id: `art-${runId}`,
      run_id: runId,
      type: 'research_report',
      schema_version: '2.0.0',
      workflow_id: 'literature-review',
      workflow_version: '2.0.0',
      status: 'final',
      content_sha256: 'a'.repeat(64),
      report_status: 'v2',
      content: { title: 'Unused legacy fallback', summary: 'Unused' },
      report_view: {
        report_version: 'v2',
        inventory_version: 'material-claim:1.0',
        prose_sha256: 'b'.repeat(64),
        display_text: findingText,
        findings: [
          {
            finding_id: 'finding-1',
            ordinal: 0,
            text: findingText,
            prose_span: [0, Array.from(findingText).length],
            claim_ids: ['claim-v2-1'],
            citations: [
              {
                handle: 'cit:f1-ev1',
                evidence_id: 'ev-v2-1',
                source_ref: 'Cohort Upload (2026)',
                resolvable: true,
              },
            ],
            unresolved_refs: [],
          },
        ],
      },
      evidence_ids: ['ev-v2-1'],
      claims: [
        {
          claim_id: 'claim-v2-1',
          claim_text: findingText,
          artifact_id: `art-${runId}`,
          evidence_ids: ['ev-v2-1'],
          support_status: 'supported',
          explanation: 'Supported by uploaded cohort data.',
        },
      ],
    };

    await installN5RunRouter(page, {
      runId,
      getRun: () => runPayload,
      getArtifacts: () => [artifactPayload],
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
      }),
      onEvidence: async (route) => {
        const items =
          evidenceMode === 'absent'
            ? []
            : [
                {
                  evidence_id: 'ev-v2-1',
                  source_type: 'uploaded_document',
                  source_uri: 'uploaded://cohort-1',
                  locator: 'section:1',
                  content_sha256: '1'.repeat(64),
                  trust: 'user_supplied',
                  acquired_at: '2026-12-30T09:00:10Z',
                  source_status: evidenceMode === 'purged' ? 'source_purged' : 'available',
                },
              ];
        await fulfillJson(route, {
          run_id: runId,
          items,
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, evidenceId) => {
        excerptRequests.push(evidenceId);
        await route.fulfill({ status: 404, body: '{}' });
      },
    });

    // 1. Before deletion: available v2 evidence keeps Supported badge with no warnings and no excerpt reads.
    await page.goto(`/app/runs/${runId}`);
    const claimItem = page.locator('li.run-claim').filter({
      hasText: 'Uploaded cohort data confirms the baseline effect.',
    });
    await expect(claimItem.getByText('Supported', { exact: true })).toBeVisible();
    await expect(page.getByText('Some evidence records failed run-integrity checks.')).toHaveCount(0);
    expect(excerptRequests).toEqual([]);

    // 2. After purge: badge degrades and integrity warning appears without automatic excerpt reads.
    evidenceMode = 'purged';
    await page.reload();
    await expect(claimItem.getByText(/Unknown support/)).toBeVisible();
    await expect(claimItem.getByText('Supported', { exact: true })).toHaveCount(0);
    await expect(
      claimItem.getByText('1 linked evidence record is not available for independent verification.'),
    ).toBeVisible();
    await expect(page.getByText('Some evidence records failed run-integrity checks.')).toBeVisible();
    await expect(
      page.getByText(
        'Claim claim-v2-1 references evidence ev-v2-1, but its availability is unavailable; reported support cannot be independently verified.',
      ),
    ).toBeVisible();
    expect(excerptRequests).toEqual([]);

    // 3. When evidence is absent: badge degrades and missing-evidence integrity warning appears.
    evidenceMode = 'absent';
    await page.reload();
    await expect(claimItem.getByText(/Unknown support/)).toBeVisible();
    await expect(
      claimItem.getByText(
        '1 linked evidence record is missing, so the reported support cannot be independently verified.',
      ),
    ).toBeVisible();
    await expect(
      page.getByText(
        'Claim claim-v2-1 references missing evidence ev-v2-1; its reported support cannot be independently verified.',
      ),
    ).toBeVisible();
    expect(excerptRequests).toEqual([]);
  });

  n5Test('distinguishes out-of-inventory claim evidence IDs from truncated pagination on v2 runs', async ({
    page,
  }) => {
    const runId = 'run-n5-v2-inventory-vs-truncated';
    const excerptRequests: string[] = [];

    const runPayload = {
      run_id: runId,
      status: 'completed',
      dry_run: true,
      objective: 'Distinguish out-of-inventory claim IDs from truncated pagination on v2 runs.',
      workflow_id: 'literature-review',
      workflow_version: '2.0.0',
      routing_policy_version: '1.0.0',
      created_at: '2026-12-30T09:00:00Z',
      updated_at: '2026-12-30T09:01:00Z',
      started_at: '2026-12-30T09:00:01Z',
      completed_at: '2026-12-30T09:01:00Z',
      artifact_ids: [`art-${runId}`],
      evidence_ids: ['ev-page-1', 'ev-page-2'],
    };

    const findingText = 'Page 1 evidence is loaded and available.';
    const artifactPayload = {
      artifact_id: `art-${runId}`,
      run_id: runId,
      type: 'research_report',
      schema_version: '2.0.0',
      workflow_id: 'literature-review',
      workflow_version: '2.0.0',
      status: 'final',
      content_sha256: 'b'.repeat(64),
      report_status: 'v2',
      content: { title: 'Unused legacy fallback', summary: 'Unused' },
      report_view: {
        report_version: 'v2',
        inventory_version: 'material-claim:1.0',
        prose_sha256: 'c'.repeat(64),
        display_text: findingText,
        findings: [
          {
            finding_id: 'finding-1',
            ordinal: 0,
            text: findingText,
            prose_span: [0, Array.from(findingText).length],
            claim_ids: [
              'claim-loaded',
              'claim-truncated',
              'claim-out-of-inventory',
              'claim-zero-evidence',
            ],
            citations: [
              {
                handle: 'cit:f1-ev1',
                evidence_id: 'ev-page-1',
                source_ref: 'Page 1 Source',
                resolvable: true,
              },
            ],
            unresolved_refs: [],
          },
        ],
      },
      evidence_ids: ['ev-page-1', 'ev-page-2', 'ev-unmatched-99'],
      claims: [
        {
          claim_id: 'claim-loaded',
          claim_text: 'Loaded v2 evidence supports this claim.',
          artifact_id: `art-${runId}`,
          evidence_ids: ['ev-page-1'],
          support_status: 'supported',
          explanation: 'Backed by ev-page-1.',
        },
        {
          claim_id: 'claim-truncated',
          claim_text: 'Unloaded page-2 evidence sits beyond the page limit.',
          artifact_id: `art-${runId}`,
          evidence_ids: ['ev-page-2'],
          support_status: 'supported',
          explanation: 'Backed by ev-page-2 in run inventory.',
        },
        {
          claim_id: 'claim-out-of-inventory',
          claim_text: 'Unmatched evidence ID is absent from run inventory.',
          artifact_id: `art-${runId}`,
          evidence_ids: ['ev-unmatched-99'],
          support_status: 'supported',
          explanation: 'Cites an out-of-inventory evidence ID.',
        },
        {
          claim_id: 'claim-zero-evidence',
          claim_text: 'Zero linked evidence cannot earn an unqualified supported badge.',
          artifact_id: `art-${runId}`,
          evidence_ids: [],
          support_status: 'supported',
          explanation: 'Reports supported with no linked evidence.',
        },
        {
          claim_id: 'claim-unlisted-artifact',
          claim_text: 'Artifact claim ID absent from v2 report findings must be rejected.',
          artifact_id: `art-${runId}`,
          evidence_ids: ['ev-page-1'],
          support_status: 'supported',
          explanation: 'Not listed in reportView.findings claim_ids.',
        },
      ],
    };

    const artifactsServed = createDeferred();
    await installN5RunRouter(page, {
      runId,
      getRun: () => runPayload,
      getArtifacts: () => {
        artifactsServed.resolve();
        return [artifactPayload];
      },
      getEvaluations: async () => {
        await artifactsServed.promise;
        return {
          run_id: runId,
          items: [],
          evaluator_states: [],
          claim_supports: [
            {
              claim_support_id: 'cs-unlisted-live',
              run_id: runId,
              artifact_id: `art-${runId}`,
              claim_id: 'claim-unlisted-live',
              claim_text: 'Live overlay claim ID absent from v2 report findings must be rejected.',
              status: 'supported',
              evidence_ids: ['ev-page-1'],
              evaluator_id: 'claim-support',
              evaluator_version: '1.0.0',
              producer_kind: 'deterministic',
              explanation: 'Live overlay for an unlisted v2 claim ID.',
              evaluated_at: '2026-12-30T09:03:00Z',
            },
          ],
        };
      },
      onEvidence: async (route, url) => {
        if (!url.searchParams.get('cursor')) {
          await fulfillJson(route, {
            run_id: runId,
            items: [
              {
                evidence_id: 'ev-page-1',
                source_type: 'search_result',
                source_uri: 'https://example.test/page-1',
                locator: 'section:1',
                content_sha256: '1'.repeat(64),
                trust: 'external_untrusted',
                acquired_at: '2026-12-30T09:00:10Z',
                source_status: 'available',
              },
            ],
            next_cursor: 'cursor-page-2',
            has_more: true,
          });
          return;
        }
        await fulfillJson(route, {
          run_id: runId,
          items: [],
          next_cursor: null,
          has_more: true,
        });
      },
      onExcerpt: async (route, evidenceId) => {
        excerptRequests.push(evidenceId);
        await route.fulfill({ status: 404, body: '{}' });
      },
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Showing first 1 evidence records.')).toBeVisible();

    const loadedClaim = page.locator('li.run-claim').filter({
      hasText: 'Loaded v2 evidence supports this claim.',
    });
    await expect(loadedClaim.getByText('Supported', { exact: true })).toBeVisible();

    const truncatedClaim = page.locator('li.run-claim').filter({
      hasText: 'Unloaded page-2 evidence sits beyond the page limit.',
    });
    await expect(truncatedClaim.getByText(/Unknown support/)).toBeVisible();
    await expect(truncatedClaim.getByText(/evidence not loaded/i).first()).toBeVisible();
    await expect(truncatedClaim.getByText(/missing/i)).toHaveCount(0);
    await expect(
      page.getByText(/Claim claim-truncated references missing evidence/i),
    ).toHaveCount(0);

    const outOfInventoryClaim = page.locator('li.run-claim').filter({
      hasText: 'Unmatched evidence ID is absent from run inventory.',
    });
    await expect(outOfInventoryClaim.getByText(/Unknown support/)).toBeVisible();
    await expect(
      outOfInventoryClaim.getByText(
        '1 linked evidence record is missing, so the reported support cannot be independently verified.',
      ),
    ).toBeVisible();
    await expect(
      page.getByText(
        'Claim claim-out-of-inventory references missing evidence ev-unmatched-99; its reported support cannot be independently verified.',
      ),
    ).toBeVisible();

    const zeroEvidenceClaim = page.locator('li.run-claim').filter({
      hasText: 'Zero linked evidence cannot earn an unqualified supported badge.',
    });
    await expect(zeroEvidenceClaim.getByText(/Unknown support/)).toBeVisible();
    await expect(zeroEvidenceClaim.getByText('Supported', { exact: true })).toHaveCount(0);
    await expect(
      page.getByText(/A positive support status requires at least one evidence reference/i),
    ).toBeVisible();

    await expect(
      page.getByText('Artifact claim ID absent from v2 report findings must be rejected.'),
    ).toHaveCount(0);
    await expect(
      page.getByText('Live overlay claim ID absent from v2 report findings must be rejected.'),
    ).toHaveCount(0);
    await expect(
      page.getByText(
        'Claim claim-unlisted-artifact is not listed in the v2 report findings; its reported support cannot be independently verified.',
      ),
    ).toBeVisible();
    await expect(
      page.getByText(
        'Claim claim-unlisted-live is not listed in the v2 report findings; its reported support cannot be independently verified.',
      ),
    ).toBeVisible();
    expect(excerptRequests).toEqual([]);
  });

  n5Test('requires a resolvable inline citation for the claim supporting evidence ID on v2 runs', async ({
    page,
  }) => {
    const runId = 'run-n5-v2-claim-citation-match';
    const excerptRequests: string[] = [];

    const runPayload = {
      run_id: runId,
      status: 'completed',
      dry_run: true,
      objective: 'Verify v2 claim support requires a resolvable finding citation for the actual supporting evidence ID.',
      workflow_id: 'literature-review',
      workflow_version: '2.0.0',
      routing_policy_version: '1.0.0',
      created_at: '2026-12-30T09:00:00Z',
      updated_at: '2026-12-30T09:01:00Z',
      started_at: '2026-12-30T09:00:01Z',
      completed_at: '2026-12-30T09:01:00Z',
      artifact_ids: [`art-${runId}`],
      evidence_ids: ['ev-a', 'ev-b', 'ev-c'],
    };

    const finding1Text = 'Finding one cites source A only.';
    const finding2Text = 'Finding two cites source B for a different claim.';
    const finding3Text = 'Finding three has an unresolved citation for source C.';
    const displayText = `${finding1Text}\n\n${finding2Text}\n\n${finding3Text}`;
    const f1End = Array.from(finding1Text).length;
    const f2Start = f1End + 2;
    const f2End = f2Start + Array.from(finding2Text).length;
    const f3Start = f2End + 2;
    const f3End = Array.from(displayText).length;

    const artifactPayload = {
      artifact_id: `art-${runId}`,
      run_id: runId,
      type: 'research_report',
      schema_version: '2.0.0',
      workflow_id: 'literature-review',
      workflow_version: '2.0.0',
      status: 'final',
      content_sha256: 'a'.repeat(64),
      report_status: 'v2',
      content: { title: 'Unused legacy fallback', summary: 'Unused' },
      report_view: {
        report_version: 'v2',
        inventory_version: 'material-claim:1.0',
        prose_sha256: 'b'.repeat(64),
        display_text: displayText,
        findings: [
          {
            finding_id: 'finding-1',
            ordinal: 0,
            text: finding1Text,
            prose_span: [0, f1End],
            claim_ids: ['claim-matching', 'claim-mismatched'],
            citations: [
              {
                handle: 'cit:f1-ev-a',
                evidence_id: 'ev-a',
                source_ref: 'Source A',
                resolvable: true,
              },
            ],
            unresolved_refs: [],
          },
          {
            finding_id: 'finding-2',
            ordinal: 1,
            text: finding2Text,
            prose_span: [f2Start, f2End],
            claim_ids: ['claim-other'],
            citations: [
              {
                handle: 'cit:f2-ev-b',
                evidence_id: 'ev-b',
                source_ref: 'Source B',
                resolvable: true,
              },
            ],
            unresolved_refs: [],
          },
          {
            finding_id: 'finding-3',
            ordinal: 2,
            text: finding3Text,
            prose_span: [f3Start, f3End],
            claim_ids: ['claim-unresolved'],
            citations: [
              {
                handle: 'cit:f3-ev-c',
                evidence_id: 'ev-c',
                source_ref: 'Source C',
                resolvable: false,
              },
            ],
            unresolved_refs: [],
          },
        ],
      },
      evidence_ids: ['ev-a', 'ev-b', 'ev-c'],
      claims: [
        {
          claim_id: 'claim-matching',
          claim_text: 'Positive matching claim cites resolvable evidence A.',
          artifact_id: `art-${runId}`,
          evidence_ids: ['ev-a'],
          support_status: 'supported',
          explanation: 'Backed by resolvable citation for ev-a in finding-1.',
        },
        {
          claim_id: 'claim-mismatched',
          claim_text: 'Mismatched claim references available evidence B while finding cites only A.',
          artifact_id: `art-${runId}`,
          evidence_ids: ['ev-b'],
          support_status: 'supported',
          explanation: 'References ev-b which is only cited on another finding.',
        },
        {
          claim_id: 'claim-unresolved',
          claim_text: 'Unresolved citation claim references available evidence C with resolvable false.',
          artifact_id: `art-${runId}`,
          evidence_ids: ['ev-c'],
          support_status: 'supported',
          explanation: 'References ev-c whose finding citation is not resolvable.',
        },
      ],
    };

    await installN5RunRouter(page, {
      runId,
      getRun: () => runPayload,
      getArtifacts: () => [artifactPayload],
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
      }),
      onEvidence: async (route) => {
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: 'ev-a',
              source_type: 'search_result',
              source_uri: 'https://example.test/source-a',
              locator: 'section:1',
              content_sha256: '1'.repeat(64),
              trust: 'external_untrusted',
              acquired_at: '2026-12-30T09:00:10Z',
              source_status: 'available',
            },
            {
              evidence_id: 'ev-b',
              source_type: 'search_result',
              source_uri: 'https://example.test/source-b',
              locator: 'section:2',
              content_sha256: '2'.repeat(64),
              trust: 'external_untrusted',
              acquired_at: '2026-12-30T09:00:11Z',
              source_status: 'available',
            },
            {
              evidence_id: 'ev-c',
              source_type: 'search_result',
              source_uri: 'https://example.test/source-c',
              locator: 'section:3',
              content_sha256: '3'.repeat(64),
              trust: 'external_untrusted',
              acquired_at: '2026-12-30T09:00:12Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, evidenceId) => {
        excerptRequests.push(evidenceId);
        await route.fulfill({ status: 404, body: '{}' });
      },
    });

    await page.goto(`/app/runs/${runId}`);

    // 1. Positive matching: finding-1 has a resolvable citation for ev-a.
    const matchingClaim = page.locator('li.run-claim').filter({
      hasText: 'Positive matching claim cites resolvable evidence A.',
    });
    await expect(matchingClaim.getByText('Supported', { exact: true })).toBeVisible();
    await expect(
      matchingClaim.getByText(
        'Linked evidence excerpts load on demand from the inline report citations above.',
      ),
    ).toBeVisible();
    await expect(page.getByText(/Claim claim-matching/i)).toHaveCount(0);

    // 2. Mismatched B: finding-1 cites only ev-a (ev-b is cited only in finding-2 for another claim).
    const mismatchedClaim = page.locator('li.run-claim').filter({
      hasText: 'Mismatched claim references available evidence B while finding cites only A.',
    });
    await expect(mismatchedClaim.getByText(/Unknown support/)).toBeVisible();
    await expect(mismatchedClaim.getByText('Supported', { exact: true })).toHaveCount(0);
    await expect(
      mismatchedClaim.getByText(
        'Linked evidence excerpts load on demand from the inline report citations above.',
      ),
    ).toHaveCount(0);
    await expect(
      mismatchedClaim.getByText(
        '1 linked evidence record has no resolvable inline report citation for this claim, so the reported support cannot be independently verified.',
      ),
    ).toBeVisible();
    await expect(
      page.getByText(
        'Claim claim-mismatched references evidence ev-b, which has no resolvable citation in the corresponding report finding; reported support cannot be independently verified.',
      ),
    ).toBeVisible();

    // 3. Unresolved citation: finding-3 cites ev-c with resolvable: false.
    const unresolvedClaim = page.locator('li.run-claim').filter({
      hasText: 'Unresolved citation claim references available evidence C with resolvable false.',
    });
    await expect(unresolvedClaim.getByText(/Unknown support/)).toBeVisible();
    await expect(unresolvedClaim.getByText('Supported', { exact: true })).toHaveCount(0);
    await expect(
      unresolvedClaim.getByText(
        'Linked evidence excerpts load on demand from the inline report citations above.',
      ),
    ).toHaveCount(0);
    await expect(
      unresolvedClaim.getByText(
        '1 linked evidence record has no resolvable inline report citation for this claim, so the reported support cannot be independently verified.',
      ),
    ).toBeVisible();
    await expect(
      page.getByText(
        'Claim claim-unresolved references evidence ev-c, which has no resolvable citation in the corresponding report finding; reported support cannot be independently verified.',
      ),
    ).toBeVisible();

    expect(excerptRequests).toEqual([]);
  });

  n5Test('active run with empty cached evidence recovers v2 evidence metadata after failed terminal artifacts retry without fetching excerpts', async ({
    page,
  }) => {
    const runId = 'run-n5-empty-running-retry-v2';
    let isCompleted = false;
    let artifactsShouldFail = true;
    let lastFailedArtifactAt = 0;
    const excerptRequests: string[] = [];

    const completedRun = {
      run_id: runId,
      status: 'completed',
      dry_run: true,
      objective: 'Verify v2 evidence metadata updates after retrying a failed terminal artifacts refresh from an empty running cache.',
      workflow_id: 'literature-review',
      workflow_version: '2.0.0',
      routing_policy_version: '1.0.0',
      created_at: '2026-12-30T09:00:00Z',
      updated_at: '2026-12-30T09:01:00Z',
      started_at: '2026-12-30T09:00:01Z',
      completed_at: '2026-12-30T09:01:00Z',
      artifact_ids: [`art-${runId}`],
      evidence_ids: ['ev-v2-terminal'],
    };

    const v2FindingText = 'Terminal v2 evidence metadata should populate without excerpt reads.';
    const v2Artifact = {
      artifact_id: `art-${runId}`,
      run_id: runId,
      type: 'research_report',
      schema_version: '2.0.0',
      workflow_id: 'literature-review',
      workflow_version: '2.0.0',
      status: 'final',
      content_sha256: 'd'.repeat(64),
      report_status: 'v2',
      content: { title: 'Unused legacy fallback', summary: 'Unused' },
      report_view: {
        report_version: 'v2',
        inventory_version: 'material-claim:1.0',
        prose_sha256: 'e'.repeat(64),
        display_text: v2FindingText,
        findings: [
          {
            finding_id: 'finding-1',
            ordinal: 0,
            text: v2FindingText,
            prose_span: [0, Array.from(v2FindingText).length],
            claim_ids: [],
            citations: [
              {
                handle: 'cit:f1-terminal',
                evidence_id: 'ev-v2-terminal',
                source_ref: 'Terminal V2 Source',
                resolvable: true,
              },
            ],
            unresolved_refs: [],
          },
        ],
      },
      evidence_ids: ['ev-v2-terminal'],
      claims: [],
    };

    let runningEvidenceCount = 0;
    await installN5RunRouter(page, {
      runId,
      getRun: () =>
        isCompleted
          ? completedRun
          : {
              ...completedRun,
              status: 'running',
              completed_at: null,
              artifact_ids: [],
              evidence_ids: [],
            },
      getArtifacts: () => (isCompleted ? [v2Artifact] : []),
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
      }),
      onEvidence: async (route) => {
        if (!isCompleted || artifactsShouldFail) {
          runningEvidenceCount += 1;
          await fulfillJson(route, {
            run_id: runId,
            items: [],
            next_cursor: null,
            has_more: false,
          });
          return;
        }
        await fulfillJson(route, {
          run_id: runId,
          items: [
            {
              evidence_id: 'ev-v2-terminal',
              source_type: 'uploaded_document',
              source_uri: 'uploaded://terminal-v2-doc',
              locator: 'section:4',
              content_sha256: '4'.repeat(64),
              trust: 'user_supplied',
              acquired_at: '2026-12-30T09:00:50Z',
              source_status: 'available',
            },
          ],
          next_cursor: null,
          has_more: false,
        });
      },
      onExcerpt: async (route, evidenceId) => {
        excerptRequests.push(evidenceId);
        await fulfillJson(route, {
          evidence_id: evidenceId,
          run_id: runId,
          locator: 'section:4',
          content_sha256: '4'.repeat(64),
          availability: 'available',
          excerpt: 'Unexpected automatic v2 excerpt read.',
        });
      },
    });

    await page.route(`**/runs/${runId}/artifacts*`, async (route) => {
      if (isCompleted && artifactsShouldFail) {
        lastFailedArtifactAt = Date.now();
        await route.fulfill({
          status: 503,
          contentType: 'application/json',
          body: JSON.stringify({ detail: 'terminal artifacts temporarily unavailable' }),
        });
        return;
      }
      await route.fallback();
    });

    await page.goto(`/app/runs/${runId}`);
    await page.getByRole('heading', { name: 'Run detail' }).click();
    await expect.poll(() => page.evaluate(() => document.hasFocus())).toBe(true);
    await expect(page.getByText('Running', { exact: true }).first()).toBeVisible();
    await expect.poll(() => runningEvidenceCount).toBeGreaterThanOrEqual(1);

    isCompleted = true;
    const retryArtifactsButton = page.getByRole('button', { name: 'Retry artifacts' });
    await expect(page.getByText('Completed', { exact: true }).first()).toBeVisible({
      timeout: 10_000,
    });
    await expect(retryArtifactsButton).toBeVisible({ timeout: 10_000 });
    await expect
      .poll(() => Date.now() - lastFailedArtifactAt, { timeout: 12_000 })
      .toBeGreaterThanOrEqual(2_500);
    await expect(page.getByRole('article', { name: 'section:4' })).toHaveCount(0);
    expect(excerptRequests).toEqual([]);

    artifactsShouldFail = false;
    await retryArtifactsButton.dispatchEvent('click');

    await expect(page.getByText(v2FindingText)).toBeVisible({ timeout: 5_000 });
    await expect(page.getByRole('article', { name: 'section:4' })).toBeVisible({ timeout: 5_000 });
    expect(excerptRequests).toEqual([]);
  });

  n5Test('active run with empty cached evidence recovers legacy evidence metadata and excerpt after failed terminal artifacts retry', async ({
    page,
  }) => {
    const runId = 'run-n5-empty-running-retry-legacy';
    const fixtures = buildLegacyCompletionFixtures(runId, {
      dryRun: false,
      objective: 'Verify legacy evidence metadata and excerpts update after retrying a failed terminal artifacts refresh from an empty running cache.',
      title: 'Recovered Legacy Terminal Report',
      summary: 'Legacy report recovered after empty running cache and terminal artifact retry.',
    });
    let isCompleted = false;
    let artifactsShouldFail = true;
    let lastFailedArtifactAt = 0;
    let runningEvidenceCount = 0;
    let excerptCalls = 0;

    await installN5RunRouter(page, {
      runId,
      getRun: () =>
        isCompleted
          ? fixtures.run
          : {
              ...fixtures.run,
              status: 'running',
              completed_at: null,
              artifact_ids: [],
              evidence_ids: [],
            },
      getArtifacts: () => (isCompleted ? [fixtures.artifact] : []),
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
      }),
      onEvidence: async (route) => {
        if (!isCompleted || artifactsShouldFail) {
          runningEvidenceCount += 1;
          await fulfillJson(route, {
            run_id: runId,
            items: [],
            next_cursor: null,
            has_more: false,
          });
          return;
        }
        await fulfillJson(route, fixtures.evidencePage);
      },
      onExcerpt: async (route) => {
        excerptCalls += 1;
        await fulfillJson(route, {
          evidence_id: 'ev-legacy-1',
          run_id: runId,
          locator: 'section:1',
          content_sha256: '5'.repeat(64),
          availability: 'available',
          excerpt: 'Recovered legacy excerpt after empty running cache.',
        });
      },
    });

    await page.route(`**/runs/${runId}/artifacts*`, async (route) => {
      if (isCompleted && artifactsShouldFail) {
        lastFailedArtifactAt = Date.now();
        await route.fulfill({
          status: 503,
          contentType: 'application/json',
          body: JSON.stringify({ detail: 'terminal artifacts temporarily unavailable' }),
        });
        return;
      }
      await route.fallback();
    });

    await page.goto(`/app/runs/${runId}`);
    await page.getByRole('heading', { name: 'Run detail' }).click();
    await expect.poll(() => page.evaluate(() => document.hasFocus())).toBe(true);
    await expect(page.getByText('Running', { exact: true }).first()).toBeVisible();
    await expect.poll(() => runningEvidenceCount).toBeGreaterThanOrEqual(1);

    isCompleted = true;
    const retryArtifactsButton = page.getByRole('button', { name: 'Retry artifacts' });
    await expect(page.getByText('Completed', { exact: true }).first()).toBeVisible({
      timeout: 10_000,
    });
    await expect(retryArtifactsButton).toBeVisible({ timeout: 10_000 });
    await expect
      .poll(() => Date.now() - lastFailedArtifactAt, { timeout: 12_000 })
      .toBeGreaterThanOrEqual(2_500);
    await expect(page.getByText('Recovered legacy excerpt after empty running cache.')).toHaveCount(0);
    expect(excerptCalls).toBe(0);

    artifactsShouldFail = false;
    await retryArtifactsButton.dispatchEvent('click');

    await expect(page.getByText('Recovered Legacy Terminal Report')).toBeVisible({
      timeout: 5_000,
    });
    await expect(page.getByText('Recovered legacy excerpt after empty running cache.')).toBeVisible({
      timeout: 5_000,
    });
    expect(excerptCalls).toBeGreaterThanOrEqual(1);
  });
});
