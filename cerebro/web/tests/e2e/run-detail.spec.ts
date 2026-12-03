import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';
import { installRunDetailContractApi, type RunDetailScenario } from './helpers/run-detail-contract-api';

const routeFor = (scenario: RunDetailScenario) => `/app/runs/run-detail-${scenario}`;

function createDeferred(): { promise: Promise<void>; resolve: () => void } {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => {
    resolve = done;
  });
  return { promise, resolve };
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

  test('hides uploaded-document excerpt during transient 503 and recovers on 200 without navigation', async ({
    page,
  }) => {
    const runId = 'run-upload-transient-503';
    const evidenceId = 'ev-upload-503';
    const contentSha256 = 'e'.repeat(64);
    const secretExcerpt = 'Transiently unavailable uploaded excerpt that recovers automatically.';
    let excerptMode: 'available' | 'transient-503' | 'confirmed-unavailable' = 'available';
    const tracker = await installUploadRevalidationRoutes(page, {
      runId,
      evidenceId,
      contentSha256,
      objective: 'Verify upload excerpt revalidation survives transient 503 errors.',
      sourceUri: 'urn:cerebro:upload:manuscript-503',
      locator: 'char:0-69',
      getExcerptResponse: () =>
        excerptMode === 'transient-503'
          ? { status: 503, body: { detail: 'Temporary upstream outage' } }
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
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts()).toEqual({ evidence: 1, excerpt: 1 });

    excerptMode = 'transient-503';
    await page.clock.runFor(30_000);
    await expect(page.getByText(secretExcerpt)).toHaveCount(0);
    await expect(page.getByText(contentSha256.slice(0, 12))).toBeVisible();
    expect(tracker.getCounts().excerpt).toBeGreaterThanOrEqual(2);

    excerptMode = 'available';
    await page.clock.runFor(30_000);
    await expect(page.getByText(secretExcerpt)).toBeVisible();
    expect(tracker.getCounts().excerpt).toBeGreaterThanOrEqual(3);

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
    const slowRequested = createDeferred();
    const slowGate = createDeferred();
    let fastAvailable = true;
    let slowAvailable = true;

    const tracker = await installDualUploadRevalidationRoutes(page, {
      runId,
      objective: 'Verify a slow sibling upload does not publish an already-expired upload excerpt.',
      uploads: [
        {
          evidenceId: fastId,
          contentSha256: fastSha,
          sourceUri: 'urn:cerebro:upload:fast-doc',
          locator: 'char:0-61',
          getExcerpt: () => (fastAvailable ? fastExcerpt : null),
        },
        {
          evidenceId: slowId,
          contentSha256: slowSha,
          sourceUri: 'urn:cerebro:upload:slow-doc',
          locator: 'char:0-57',
          getExcerpt: async (count) => {
            if (count === 1) {
              slowRequested.resolve();
              await slowGate.promise;
            }
            return slowAvailable ? slowExcerpt : null;
          },
        },
      ],
    });

    await page.clock.install();
    const fastFirstResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${fastId}/excerpt`),
    );
    const slowFirstResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${slowId}/excerpt`),
    );
    await page.goto(`/app/runs/${runId}`);

    await fastFirstResponse;
    await slowRequested.promise;
    await page.clock.runFor(100);
    await page.clock.runFor(60_000);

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

    slowGate.resolve();
    await slowFirstResponse;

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
    expect(tracker.getCounts().excerpts).toEqual({ [fastId]: 1, [slowId]: 1 });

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
    const lateExcerpt = 'Late sibling upload excerpt arriving 40s later.';
    const lateRequested = createDeferred();
    const lateGate = createDeferred();

    await installDualUploadRevalidationRoutes(page, {
      runId,
      objective:
        'Verify an upload excerpt keeps its own arrival deadline even when a sibling resolves later.',
      uploads: [
        {
          evidenceId: earlyId,
          contentSha256: earlySha,
          sourceUri: 'urn:cerebro:upload:early-doc',
          locator: 'char:0-48',
          getExcerpt: () => earlyExcerpt,
        },
        {
          evidenceId: lateId,
          contentSha256: lateSha,
          sourceUri: 'urn:cerebro:upload:late-doc',
          locator: 'char:0-47',
          getExcerpt: async (count) => {
            if (count === 1) {
              lateRequested.resolve();
              await lateGate.promise;
            }
            return lateExcerpt;
          },
        },
      ],
    });

    await page.clock.install();
    const earlyFirstResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${earlyId}/excerpt`),
    );
    const lateFirstResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${lateId}/excerpt`),
    );
    await page.goto(`/app/runs/${runId}`);

    await earlyFirstResponse;
    await lateRequested.promise;
    await page.clock.runFor(100);
    await page.clock.runFor(40_000);

    lateGate.resolve();
    await lateFirstResponse;

    await expect(page.getByText(earlyExcerpt)).toBeVisible();
    await expect(page.getByText(lateExcerpt)).toBeVisible();

    await page.context().setOffline(true);
    await page.clock.runFor(20_000);

    await expect(page.getByText(earlyExcerpt)).toHaveCount(0);
    await expect(page.getByText(lateExcerpt)).toBeVisible();

    await page.clock.runFor(40_000);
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
    const fastExcerpt = 'Fast upload excerpt renewed at 30s while slow sibling hangs.';
    const slowExcerpt = 'Slow sibling upload excerpt whose 30s revalidation stays pending.';
    const slowSecondRequested = createDeferred();
    const slowSecondGate = createDeferred();

    const tracker = await installDualUploadRevalidationRoutes(page, {
      runId,
      objective: 'Verify upload A renews independently while upload B revalidation is pending.',
      uploads: [
        {
          evidenceId: fastId,
          contentSha256: fastSha,
          sourceUri: 'urn:cerebro:upload:fast-renew',
          locator: 'char:0-60',
          getExcerpt: () => fastExcerpt,
        },
        {
          evidenceId: slowId,
          contentSha256: slowSha,
          sourceUri: 'urn:cerebro:upload:slow-renew',
          locator: 'char:0-65',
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
    await expect(page.getByText(fastExcerpt)).toBeVisible();
    await expect(page.getByText(slowExcerpt)).toBeVisible();
    expect(tracker.getCounts().excerpts).toEqual({ [fastId]: 1, [slowId]: 1 });

    const fastSecondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${fastId}/excerpt`),
    );
    await page.clock.runFor(30_000);
    await fastSecondResponse;
    await slowSecondRequested.promise;

    await page.clock.runFor(30_000);
    await expect(page.getByText(slowExcerpt)).toHaveCount(0);
    await expect(page.getByText(fastExcerpt)).toBeVisible();

    await page.clock.runFor(30_000);
    await expect(page.getByText(fastExcerpt)).toHaveCount(0);

    const slowSecondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${slowId}/excerpt`),
    );
    slowSecondGate.resolve();
    await slowSecondResponse;

    await expect(page.getByText(slowExcerpt)).toBeVisible();
    await expect(page.getByText(fastExcerpt)).toHaveCount(0);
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

    const beforeSleep = await page.evaluate(() => Date.now());
    await page.clock.pauseAt(beforeSleep);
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
    const lateFirstRequested = createDeferred();
    const lateFirstGate = createDeferred();
    const lateSecondRequested = createDeferred();
    const lateSecondGate = createDeferred();

    await installDualUploadRevalidationRoutes(page, {
      runId,
      objective:
        'Verify paused-monotonic sleep fails closed on all pre-suspend uploads while fresh post-wake uploads keep independent awake deadlines.',
      uploads: [
        {
          evidenceId: earlyId,
          contentSha256: earlySha,
          sourceUri: 'urn:cerebro:upload:sleep-early',
          locator: 'char:0-60',
          getExcerpt: () => earlyExcerpt,
        },
        {
          evidenceId: lateId,
          contentSha256: lateSha,
          sourceUri: 'urn:cerebro:upload:sleep-late',
          locator: 'char:0-78',
          getExcerpt: async (count) => {
            if (count === 1) {
              lateFirstRequested.resolve();
              await lateFirstGate.promise;
            }
            if (count === 2) {
              lateSecondRequested.resolve();
              await lateSecondGate.promise;
            }
            return lateExcerpt;
          },
        },
      ],
    });

    await page.clock.install({ time: new Date('2026-12-03T12:00:00Z') });
    const earlyFirstResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${earlyId}/excerpt`),
    );
    const lateFirstResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${lateId}/excerpt`),
    );
    await page.goto(`/app/runs/${runId}`);

    await earlyFirstResponse;
    await lateFirstRequested.promise;
    await page.clock.runFor(100);
    await page.clock.runFor(40_000);

    lateFirstGate.resolve();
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
    const earlySecondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${earlyId}/excerpt`),
    );
    const lateSecondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${lateId}/excerpt`),
    );
    await page.context().setOffline(false);
    await earlySecondResponse;
    await lateSecondRequested.promise;
    await page.clock.runFor(100);
    await page.clock.runFor(40_000);

    lateSecondGate.resolve();
    await lateSecondResponse;

    await expect(page.getByText(earlyExcerpt)).toBeVisible();
    await expect(page.getByText(lateExcerpt)).toBeVisible();

    await page.context().setOffline(true);
    await page.clock.runFor(20_000);
    await expect(page.getByText(earlyExcerpt)).toHaveCount(0);
    await expect(page.getByText(lateExcerpt)).toBeVisible();

    await page.clock.runFor(40_000);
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

    const beforeSleep = await page.evaluate(() => Date.now());
    await page.clock.pauseAt(beforeSleep);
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

    const beforeSleep = await page.evaluate(() => ({
      wall: Date.now(),
      mono: performance.now(),
    }));
    await page.clock.pauseAt(beforeSleep.wall);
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
    const lateFirstRequested = createDeferred();
    const lateFirstGate = createDeferred();
    const lateSecondRequested = createDeferred();
    const lateSecondGate = createDeferred();

    await installDualUploadRevalidationRoutes(page, {
      runId,
      objective:
        'Verify pre-rollback uploads fail closed on rollback and post-rollback awake per-upload deadlines hold until suspend.',
      uploads: [
        {
          evidenceId: earlyId,
          contentSha256: earlySha,
          sourceUri: 'urn:cerebro:upload:rollback-early',
          locator: 'char:0-85',
          getExcerpt: () => earlyExcerpt,
        },
        {
          evidenceId: lateId,
          contentSha256: lateSha,
          sourceUri: 'urn:cerebro:upload:rollback-late',
          locator: 'char:0-76',
          getExcerpt: async (count) => {
            if (count === 1) {
              lateFirstRequested.resolve();
              await lateFirstGate.promise;
            }
            if (count === 2) {
              lateSecondRequested.resolve();
              await lateSecondGate.promise;
            }
            return lateExcerpt;
          },
        },
      ],
    });

    await page.clock.install({ time: new Date('2026-12-03T12:00:00Z') });
    const earlyFirstResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${earlyId}/excerpt`),
    );
    const lateFirstResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${lateId}/excerpt`),
    );
    await page.goto(`/app/runs/${runId}`);

    await earlyFirstResponse;
    await lateFirstRequested.promise;
    await page.clock.runFor(100);
    await page.clock.runFor(40_000);

    lateFirstGate.resolve();
    await lateFirstResponse;

    await expect(page.getByText(earlyExcerpt)).toBeVisible();
    await expect(page.getByText(lateExcerpt)).toBeVisible();

    await page.context().setOffline(true);
    const beforeRollback = await page.evaluate(() => Date.now());
    await page.clock.setSystemTime(beforeRollback - 300_000);
    await page.clock.runFor(1_000);
    await expect(page.getByText(earlyExcerpt)).toHaveCount(0);
    await expect(page.getByText(lateExcerpt)).toHaveCount(0);

    // Go back online to establish fresh post-rollback receipts staggered by 40s.
    const earlySecondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${earlyId}/excerpt`),
    );
    const lateSecondResponse = page.waitForResponse((response) =>
      response.url().includes(`/runs/${runId}/evidence/${lateId}/excerpt`),
    );
    await page.context().setOffline(false);
    await earlySecondResponse;
    await lateSecondRequested.promise;
    await page.clock.runFor(100);
    await page.clock.runFor(40_000);

    lateSecondGate.resolve();
    await lateSecondResponse;

    await expect(page.getByText(earlyExcerpt)).toBeVisible();
    await expect(page.getByText(lateExcerpt)).toBeVisible();

    // Awake progression expires early at 60s while late remains visible with 40s left.
    await page.context().setOffline(true);
    await page.clock.runFor(20_000);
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

    const tracker = await installDualUploadRevalidationRoutes(page, {
      runId,
      objective:
        'Verify a 503 upload excerpt retries independently while a sibling excerpt request hangs.',
      uploads: [
        {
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
        {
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
      ],
    });

    await page.clock.install();
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(initialRetryExcerpt)).toBeVisible();
    await expect(page.getByText(slowExcerpt)).toBeVisible();
    expect(tracker.getCounts().excerpts).toEqual({ [retryId]: 1, [slowId]: 1 });

    const retry503Response = page.waitForResponse(
      (response) =>
        response.url().includes(`/runs/${runId}/evidence/${retryId}/excerpt`) &&
        response.status() === 503,
    );
    await page.clock.runFor(30_000);
    await retry503Response;
    await slowSecondRequested.promise;

    await expect(page.getByText(initialRetryExcerpt)).toHaveCount(0);
    await expect(page.getByText(retrySha.slice(0, 12))).toBeVisible();
    await expect(page.getByText(slowExcerpt)).toBeVisible();
    expect(tracker.getCounts().excerpts).toEqual({ [retryId]: 2, [slowId]: 2 });

    const retryRecoveredResponse = page.waitForResponse(
      (response) =>
        response.url().includes(`/runs/${runId}/evidence/${retryId}/excerpt`) &&
        response.status() === 200,
    );
    await page.clock.runFor(30_000);
    await retryRecoveredResponse;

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

    const tracker = await installDualUploadRevalidationRoutes(page, {
      runId,
      objective:
        'Verify independent retry stops when confirmed unavailable while sibling stays pending.',
      uploads: [
        {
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
        {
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
      ],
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
    await slowSecondRequested.promise;
    await expect(page.getByText(initialRetryExcerpt)).toHaveCount(0);

    const confirmedUnavailableResponse = page.waitForResponse(
      (response) =>
        response.url().includes(`/runs/${runId}/evidence/${retryId}/excerpt`) &&
        response.status() === 200,
    );
    await page.clock.runFor(30_000);
    await confirmedUnavailableResponse;
    await page.clock.runFor(1_000);
    expect(tracker.getCounts().excerpts[retryId]).toBe(3);

    await page.clock.runFor(30_000);
    await page.clock.runFor(1_000);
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
    const retryItems = Array.from({ length: 12 }, (_, idx) => {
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
    const staticResponses = buildUploadRunStaticResponses(
      runId,
      'Verify 12 transient 503 upload retries share the 4-request concurrency cap with a pending sibling.',
    );

    const buildEvidenceItems = () => [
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
    ];

    const fulfillRetryExcerpt = async (
      route: Parameters<Parameters<typeof page.route>[1]>[0],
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

    const handleExcerptRoute = async (
      route: Parameters<Parameters<typeof page.route>[1]>[0],
      evidenceId: string,
    ) => {
      const count = (requestCounts.get(evidenceId) ?? 0) + 1;
      requestCounts.set(evidenceId, count);
      inFlight += 1;
      peakInFlight = Math.max(peakInFlight, inFlight);
      try {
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

    await page.route('**/api/v1/runs**', async (route) => {
      const path = new URL(route.request().url()).pathname.replace('/api/v1', '');
      if (path in staticResponses) {
        await fulfillJson(route, staticResponses[path]);
        return;
      }
      if (path === `/runs/${runId}/evidence`) {
        await fulfillJson(route, {
          run_id: runId,
          items: buildEvidenceItems(),
          next_cursor: null,
          has_more: false,
        });
        return;
      }
      const evidenceId = /^\/runs\/[^/]+\/evidence\/([^/]+)\/excerpt$/.exec(path)?.[1];
      if (evidenceId !== undefined) {
        await handleExcerptRoute(route, evidenceId);
        return;
      }
      await route.fulfill({ status: 404, body: '{}' });
    });

    await page.clock.install();
    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText(slowInitialExcerpt)).toBeVisible();
    await expect(page.getByText(firstRetry.initialExcerpt)).toBeVisible();
    await expect(page.getByText(lastRetry.initialExcerpt)).toBeVisible();
    expect(peakInFlight).toBeLessThanOrEqual(4);

    // Trigger 30s revalidation: slow sibling stays pending while all 12 siblings hit 503.
    await page.clock.runFor(30_000);
    await slowSecondRequested.promise;
    await allSecondWave503Done.promise;
    expect(peakInFlight).toBeLessThanOrEqual(4);
    await expect.poll(() => inFlight).toBe(1);

    // Advance 30s so all 12 independent retry timers fire while slow sibling still holds 1 slot.
    await page.clock.runFor(30_000);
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

});
