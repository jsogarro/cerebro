import { execFile } from 'node:child_process';
import crypto from 'node:crypto';
import process from 'node:process';
import { promisify } from 'node:util';
import {
  expect,
  test,
  type Locator,
  type Page,
  type Request,
  type Response,
  type TestInfo,
} from '@playwright/test';
import { finishRuntime, observeRuntime } from '../helpers/runtime-observer';
import {
  assertFixtureBackend,
  backendUrl,
  registerAccount,
  sessionOutsideTrace,
  shot,
  SIGNED_OUT,
  skipUnlessRealBackend,
} from './helpers';

const FIXTURE_ARTIFACT_QUOTE = 'reduced quarterly revenue forecast error by 14 percent';
const FIXTURE_V2_PASSAGE_1_QUOTE =
  'spatiotemporal graph cohorts reduced quarterly revenue forecast error by 14 percent';
const FIXTURE_V2_PASSAGE_2_QUOTE =
  'rolling calibration held median absolute deviation below 2.1 percent across volatile quarters';
const FIXTURE_V2_SHARED_QUOTE =
  'hierarchical cross-company pooling stabilized forecast variance during supply shocks';
const FIXTURE_V2_CONTRADICTION_QUOTE =
  'spatiotemporal graph cohorts increased quarterly revenue forecast error by 9 percent under regime breaks';
const FIXTURE_V2_METADATA_SENTINEL =
  'Metadata sentinel sentence must never appear as a material claim.';
const OWNER_ISOLATION_OBJECTIVE = 'Tenant isolation check for Playwright';
const LIVE_RUN_OBJECTIVE = 'Summarize recent literature on sleep and memory.';
const RESTART_COMMAND = process.env.PLAYWRIGHT_RESTART_CMD ?? '';
const execFileAsync = promisify(execFile);

interface DetailedFixtureStatus {
  fixture_providers: boolean;
  provider_mode: string;
  research_report_v2_enabled: boolean;
  claim_support_fixture_manifest_set: boolean;
  claim_support_fixture_manifest_sha256_set: boolean;
  check_password_breaches: boolean;
  outbound_blocked: boolean;
  model_call_count: number;
  external_request_count: number;
  fixture_mutation: string;
}

interface ReportCitationSummary {
  evidence_id: string;
}

interface ReportFindingSummary {
  finding_id: string;
  text: string;
  prose_span: [number, number];
  citations: ReportCitationSummary[];
}

interface ResearchArtifactItem {
  type: string;
  content_sha256?: string;
  report_view?: {
    display_text: string;
    findings: ReportFindingSummary[];
  };
}

function extractVerifiedFindingSpans(report: ResearchArtifactItem): {
  id: string;
  text: string;
  prose_span: [number, number];
}[] {
  const view = report.report_view;
  expect(view, 'report_view must be present').toBeDefined();
  if (!view) throw new Error('report_view missing');
  expect(typeof view.display_text).toBe('string');
  expect(view.findings.length).toBeGreaterThan(0);

  const displayCodePoints = Array.from(view.display_text);
  let cursor = 0;
  const spans = view.findings.map((f, index) => {
    if (index > 0) {
      expect(
        displayCodePoints.slice(cursor, cursor + 2).join(''),
        `separator before ${f.finding_id}`,
      ).toBe('\n\n');
      cursor += 2;
    }
    expect(Array.isArray(f.prose_span), `prose_span array for ${f.finding_id}`).toBe(
      true,
    );
    expect(f.prose_span, `prose_span tuple length for ${f.finding_id}`).toHaveLength(2);
    const [start, end] = f.prose_span;
    expect(Number.isInteger(start) && Number.isInteger(end)).toBe(true);
    expect(start).toBe(cursor);
    expect(end).toBeGreaterThan(start);
    expect(end).toBeLessThanOrEqual(displayCodePoints.length);
    expect(displayCodePoints.slice(start, end).join('')).toBe(f.text);
    cursor = end;
    return {
      id: f.finding_id,
      text: f.text,
      prose_span: f.prose_span,
    };
  });
  expect(cursor).toBe(displayCodePoints.length);
  return spans;
}

async function fetchRunResearchReport(
  accessToken: string,
  runId: string,
): Promise<ResearchArtifactItem> {
  const resp = await fetch(
    `${backendUrl}/api/v1/runs/${encodeURIComponent(runId)}/artifacts`,
    { headers: { Authorization: `Bearer ${accessToken}` } },
  );
  expect(resp.status, `GET /api/v1/runs/${runId}/artifacts`).toBe(200);
  const body = (await resp.json()) as { items: ResearchArtifactItem[] };
  const report = body.items.find((item) => item.type === 'research_report');
  expect(report, `research_report artifact for ${runId}`).toBeDefined();
  return report as ResearchArtifactItem;
}

async function fetchDetailedFixtureStatus(): Promise<DetailedFixtureStatus> {
  const resp = await fetch(`${backendUrl}/_e2e/fixture-status?detail=1`, {
    headers: { Connection: 'close' },
  });
  expect(resp.status, 'detailed fixture status HTTP status').toBe(200);
  return (await resp.json()) as DetailedFixtureStatus;
}

async function launchApiRun(
  accessToken: string,
  objective: string,
  idemPrefix: string,
): Promise<string> {
  const resp = await fetch(`${backendUrl}/api/v1/runs`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${accessToken}`,
      'Idempotency-Key': `${idemPrefix}-${crypto.randomBytes(6).toString('hex')}`,
    },
    body: JSON.stringify({
      workflow_id: 'research.single-worker',
      objective,
      dry_run: false,
    }),
  });
  expect(resp.status, `POST /api/v1/runs (${idemPrefix})`).toBe(201);
  const body = (await resp.json()) as { run_id?: string; id?: string };
  const runId = body.run_id ?? body.id ?? '';
  expect(runId).toBeTruthy();
  return runId;
}

async function waitForRunTerminalStatus(
  accessToken: string,
  runId: string,
): Promise<string> {
  let finalStatus = '';
  await expect
    .poll(
      async () => {
        const resp = await fetch(
          `${backendUrl}/api/v1/runs/${encodeURIComponent(runId)}`,
          { headers: { Authorization: `Bearer ${accessToken}` } },
        );
        if (resp.status !== 200) return '';
        const body = (await resp.json()) as { status?: string };
        finalStatus = body.status ?? '';
        return ['succeeded', 'failed', 'cancelled'].includes(finalStatus)
          ? finalStatus
          : '';
      },
      { timeout: 90_000, intervals: [500, 1_000] },
    )
    .not.toBe('');
  return finalStatus;
}

async function tabTo(page: Page, target: Locator, maxTabs = 120): Promise<void> {
  await expect(target).toBeVisible({ timeout: 15_000 });
  for (let step = 0; step < maxTabs; step += 1) {
    const direction = await target.evaluate((el) => {
      const active = document.activeElement;
      if (el === active) return 'focused';
      if (!active || active === document.body || active === document.documentElement) {
        return 'Tab';
      }
      return el.compareDocumentPosition(active) & Node.DOCUMENT_POSITION_FOLLOWING
        ? 'Shift+Tab'
        : 'Tab';
    });
    if (direction === 'focused') return;
    await page.keyboard.press(direction);
  }
  await expect(target).toBeFocused();
}

async function signInByKeyboard(
  page: Page,
  email: string,
  password: string,
): Promise<Response> {
  const emailInput = page.getByLabel('Email');
  const passwordInput = page.getByLabel('Password');
  const signInButton = page.getByRole('button', { name: 'Sign in' });

  await tabTo(page, emailInput);
  await page.keyboard.type(email);
  await tabTo(page, passwordInput);
  await page.keyboard.type(password);
  await tabTo(page, signInButton);

  const [response] = await Promise.all([
    page.waitForResponse(
      (resp) =>
        resp.request().method() === 'POST' &&
        new URL(resp.url()).pathname === '/api/v1/auth/login',
    ),
    page.keyboard.press('Enter'),
  ]);
  return response;
}

async function enterLiveObjectiveByKeyboard(
  page: Page,
  objective: string,
): Promise<Locator> {
  const objectiveInput = page.getByLabel('Research objective');
  await expect(objectiveInput).toBeVisible({ timeout: 15_000 });
  await expect(objectiveInput).toHaveValue('');
  await expect(page.getByText('Blocked — Research objective')).toBeVisible();
  await expect(
    page.getByRole('button', { name: 'Resolve blocked checks' }),
  ).toBeDisabled();

  await tabTo(page, objectiveInput);
  await page.keyboard.type(objective);
  await expect(objectiveInput).toHaveValue(objective);

  const startButton = page.getByRole('button', { name: 'Start live run' });
  await expect(startButton).toBeEnabled({ timeout: 15_000 });
  return startButton;
}

async function expectRunDetailLedgers(page: Page, runId: string): Promise<void> {
  const artifactSection = page.locator('section[aria-labelledby="run-artifact-heading"]');
  await expect(
    artifactSection.getByRole('heading', { name: 'Research artifact', exact: true }),
  ).toBeVisible({ timeout: 90_000 });
  const artifactSheet = artifactSection.locator('article.run-artifact-sheet');
  await expect(artifactSheet).toBeVisible({ timeout: 90_000 });
  await expect(artifactSheet).toContainText('research_report');
  await expect(artifactSheet).toContainText(FIXTURE_ARTIFACT_QUOTE);
  await expect(
    artifactSection.getByRole('heading', { name: 'Artifacts are unavailable' }),
  ).toHaveCount(0);

  const evaluationSection = page.locator('section[aria-labelledby="run-evaluation-heading"]');
  await expect(
    evaluationSection.getByRole('heading', { name: 'Evaluation ledger', exact: true }),
  ).toBeVisible({ timeout: 30_000 });
  await expect(
    evaluationSection.getByRole('heading', { name: /fixture\.claim_support/ }),
  ).toBeVisible({ timeout: 60_000 });
  await expect(evaluationSection).toContainText(/passed/i);
  await expect(
    evaluationSection.getByRole('heading', { name: 'Evaluations are unavailable' }),
  ).toHaveCount(0);

  const operationalSection = page.locator('section[aria-labelledby="run-operations-heading"]');
  await expect(
    operationalSection.getByRole('heading', {
      name: 'Provider and cost ledger',
      exact: true,
    }),
  ).toBeVisible({ timeout: 30_000 });
  await expect(operationalSection.locator('dl.run-operational-ledger')).toBeVisible({
    timeout: 30_000,
  });
  await expect(operationalSection).toContainText(`Run ID: ${runId}`);
  await expect(
    operationalSection.getByRole('heading', {
      name: 'Operational provenance is unavailable',
    }),
  ).toHaveCount(0);
}

async function attachN6Screenshot(
  target: Page,
  testInfo: TestInfo,
  name: string,
): Promise<void> {
  const body = await target.screenshot({
    fullPage: true,
    mask: [
      target.locator('#login-password'),
      target.locator('#login-totp'),
      target.locator('input[type="password"]'),
    ],
  });
  await testInfo.attach(`screenshot-${name}`, {
    body,
    contentType: 'image/png',
  });
}

test.use({ video: 'on' });

test.describe('real-backend workflows and runs', () => {
  test.use({ storageState: SIGNED_OUT });
  skipUnlessRealBackend();

  test('a launched run appears in the list and opens with its ledgers', async ({
    context,
    page,
  }, testInfo) => {
    test.setTimeout(180_000);
    await assertFixtureBackend();
    await sessionOutsideTrace(context, backendUrl, 'pw_wf');
    const runtime = observeRuntime(page);

    await page.goto('/app/workflows');
    await expect(
      page.getByRole('heading', { name: 'Workflow catalog', exact: true }),
    ).toBeVisible({ timeout: 15_000 });
    const startButton = await enterLiveObjectiveByKeyboard(page, LIVE_RUN_OBJECTIVE);
    await shot(page, testInfo, 'workflows');

    await startButton.click();
    await expect(page).toHaveURL(/\/app\/runs\/[^/]+$/, { timeout: 15_000 });
    const runId = decodeURIComponent(new URL(page.url()).pathname.split('/').pop() ?? '');
    expect(runId).toBeTruthy();

    await expect(page.getByText('Completed', { exact: true }).first()).toBeVisible({
      timeout: 90_000,
    });
    await expectRunDetailLedgers(page, runId);
    await shot(page, testInfo, 'run-detail');

    await page.goto('/app/runs');
    await expect(
      page.getByRole('heading', { name: 'Run ledger', exact: true }),
    ).toBeVisible({ timeout: 15_000 });
    const runRow = page.locator('tbody tr', { hasText: runId });
    await expect(runRow).toBeVisible({ timeout: 15_000 });
    await expect(runRow.getByText('Completed', { exact: true }).first()).toBeVisible();
    await shot(page, testInfo, 'runs-list');

    await runRow.getByRole('link', { name: /Open run/ }).click();
    await expect(page).toHaveURL(new RegExp(`/app/runs/${encodeURIComponent(runId)}$`), {
      timeout: 15_000,
    });
    await expectRunDetailLedgers(page, runId);

    await finishRuntime(runtime, testInfo);
  });

  test('another tenant sees no runs and cannot open the run', async ({
    context,
    page,
  }, testInfo) => {
    test.setTimeout(180_000);
    await assertFixtureBackend();

    // Launch a run for Tenant A out-of-band so Tenant B's trace stays free of auth calls.
    const owner = await registerAccount('pw_owner');
    const createResp = await fetch(`${backendUrl}/api/v1/runs`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${owner.accessToken}`,
        'Idempotency-Key': `pw-iso-${crypto.randomBytes(6).toString('hex')}`,
      },
      body: JSON.stringify({
        workflow_id: 'research.single-worker',
        objective: OWNER_ISOLATION_OBJECTIVE,
        dry_run: false,
      }),
    });
    expect(
      createResp.status,
      `Tenant A run launch status: ${createResp.status}`,
    ).toBe(201);
    const created = (await createResp.json()) as { run_id?: string; id?: string };
    const runId = created.run_id ?? created.id ?? '';
    expect(runId).toBeTruthy();

    const encodedRunId = encodeURIComponent(runId);

    // Wait for the owner's fixture artifact to persist so the absence check below proves isolation.
    await expect
      .poll(
        async () => {
          const statusResp = await fetch(`${backendUrl}/api/v1/runs/${encodedRunId}`, {
            headers: { Authorization: `Bearer ${owner.accessToken}` },
          });
          if (statusResp.status !== 200) return '';
          const body = (await statusResp.json()) as { status?: string };
          return body.status ?? '';
        },
        { timeout: 90_000, intervals: [500, 1_000] },
      )
      .toBe('succeeded');
    const ownerArtifactsResp = await fetch(
      `${backendUrl}/api/v1/runs/${encodedRunId}/artifacts`,
      { headers: { Authorization: `Bearer ${owner.accessToken}` } },
    );
    expect(ownerArtifactsResp.status, 'owner artifacts status').toBe(200);
    expect(await ownerArtifactsResp.text()).toContain(FIXTURE_ARTIFACT_QUOTE);

    await sessionOutsideTrace(context, backendUrl, 'pw_other');

    const notFoundPaths = [
      `/api/v1/runs/${encodedRunId}`,
      `/api/v1/runs/${encodedRunId}/tasks`,
      `/api/v1/runs/${encodedRunId}/event-history`,
      `/api/v1/runs/${encodedRunId}/evidence`,
      `/api/v1/runs/${encodedRunId}/artifacts`,
      `/api/v1/runs/${encodedRunId}/evaluations`,
    ];
    const runtime = observeRuntime(
      page,
      notFoundPaths.map((p) => ({ method: 'GET', path: p, status: 404 })),
    );

    await page.goto('/app/runs');
    await expect(
      page.getByRole('heading', { name: 'No run history has been loaded' }),
    ).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText(runId)).toHaveCount(0);
    await shot(page, testInfo, 'runs-empty-other-tenant');

    await page.goto(`/app/runs/${encodedRunId}`);
    for (const unavailableHeading of [
      'This run is unavailable',
      'Artifacts are unavailable',
      'Evidence is unavailable',
      'Evaluations are unavailable',
      'Tasks are unavailable',
      'Events are unavailable',
      'Operational provenance is unavailable',
    ]) {
      await expect(
        page.getByRole('heading', { name: unavailableHeading }),
      ).toBeVisible({ timeout: 30_000 });
    }
    await expect(page.getByText(FIXTURE_ARTIFACT_QUOTE)).toHaveCount(0);
    await expect(page.getByText(OWNER_ISOLATION_OBJECTIVE)).toHaveCount(0);
    await expect(page.locator('article.run-artifact-sheet')).toHaveCount(0);

    // Every RunDetail query retries twice (3 attempts total) before settling in its error state.
    const expectedObserved = notFoundPaths.flatMap((p) => [
      `GET ${p} — 404`,
      `GET ${p} — 404`,
      `GET ${p} — 404`,
    ]);
    await finishRuntime(runtime, testInfo, expectedObserved);
  });

  test('@n6-reopen cold browser reopen, keyboard walkthrough, multi-passage and unresolved citations', async ({
    browser,
    context,
    page,
  }, testInfo) => {
    test.setTimeout(240_000);
    await assertFixtureBackend();
    expect(
      RESTART_COMMAND,
      'PLAYWRIGHT_RESTART_CMD must be set for N6 cold reopen verification',
    ).toBeTruthy();

    const initialStatus = await fetchDetailedFixtureStatus();
    expect(initialStatus.fixture_providers).toBe(true);
    expect(initialStatus.provider_mode).toBe('fixture');
    expect(initialStatus.research_report_v2_enabled).toBe(true);
    expect(initialStatus.claim_support_fixture_manifest_set).toBe(false);
    expect(initialStatus.claim_support_fixture_manifest_sha256_set).toBe(false);
    expect(initialStatus.check_password_breaches).toBe(false);
    expect(initialStatus.outbound_blocked).toBe(true);
    expect(initialStatus.external_request_count).toBe(0);

    const account = await registerAccount('pw_n6_reopen');
    const runtime = observeRuntime(page);

    await page.goto('/app/workflows');
    await expect(page).toHaveURL(/\/login$/);
    const loginResp = await signInByKeyboard(page, account.email, account.password);
    expect(loginResp.status()).toBe(200);
    await expect(page).toHaveURL(/\/app\/workflows$/, { timeout: 15_000 });
    await expect(
      page.getByRole('heading', { name: 'Workflow catalog', exact: true }),
    ).toBeVisible({ timeout: 15_000 });
    const startButton = await enterLiveObjectiveByKeyboard(page, LIVE_RUN_OBJECTIVE);

    const excerptRequests: string[] = [];
    page.on('request', (req) => {
      if (req.url().includes('/excerpt')) {
        excerptRequests.push(req.url());
      }
    });

    let launchToTerminalRequestCount = 0;
    const onLaunchRequest = (req: Request) => {
      if (new URL(req.url()).pathname.startsWith('/api/')) {
        launchToTerminalRequestCount += 1;
      }
    };

    await tabTo(page, startButton);
    page.on('request', onLaunchRequest);
    const launchStartedAt = Date.now();
    await page.keyboard.press('Enter');
    await expect(page).toHaveURL(/\/app\/runs\/[^/]+$/, { timeout: 15_000 });
    const runId = decodeURIComponent(new URL(page.url()).pathname.split('/').pop() ?? '');
    expect(runId).toBeTruthy();

    await expect(page.getByText('Completed', { exact: true }).first()).toBeVisible({
      timeout: 90_000,
    });
    const launchToTerminalMs = Date.now() - launchStartedAt;
    page.off('request', onLaunchRequest);
    expect(launchToTerminalRequestCount).toBeGreaterThan(0);

    const artifactSheet = page.locator('article.run-artifact-sheet');
    await expect(artifactSheet).toBeVisible({ timeout: 30_000 });
    await expect(
      artifactSheet.getByText('Verified report findings', { exact: true }),
    ).toBeVisible({ timeout: 15_000 });

    const findingItems = artifactSheet.locator('li[data-finding-id]');
    await expect(findingItems).toHaveCount(3, { timeout: 15_000 });
    await expect(findingItems.nth(0)).toContainText(FIXTURE_V2_PASSAGE_1_QUOTE);
    await expect(findingItems.nth(0)).toContainText(FIXTURE_V2_SHARED_QUOTE);
    await expect(findingItems.nth(1)).toContainText(FIXTURE_V2_PASSAGE_2_QUOTE);
    await expect(findingItems.nth(1)).toContainText(FIXTURE_V2_SHARED_QUOTE);

    // Bare source Ref for two shown passages remains visible as unresolved with 0 excerpt requests & no support badge.
    await expect(findingItems.nth(2)).toContainText('Unresolved reference:');
    await expect(findingItems.nth(2)).toContainText('ambiguous_source_ref');
    await expect(
      findingItems.nth(2).getByRole('button', { name: /Inspect citation:/ }),
    ).toHaveCount(1);
    await expect(page.getByText(FIXTURE_V2_METADATA_SENTINEL)).toHaveCount(0);
    await expect(
      page.getByRole('heading', { name: 'Uncited retrievals', exact: true }),
    ).toBeVisible({ timeout: 15_000 });
    const evidenceResp = await fetch(
      `${backendUrl}/api/v1/runs/${encodeURIComponent(runId)}/evidence`,
      { headers: { Authorization: `Bearer ${account.accessToken}` } },
    );
    expect(evidenceResp.status).toBe(200);
    const evidenceBody = (await evidenceResp.json()) as {
      items: { evidence_id: string; locator: string; content_sha256: string }[];
    };
    const uncitedSection = page.locator('section[aria-labelledby="uncited-retrievals-heading"]');
    const citedSection = page.locator('section[aria-labelledby="cited-sources-heading"]');
    const uncitedItem = evidenceBody.items.find((item) => item.locator === 'bytes:0-167');
    expect(uncitedItem, 'uncited retrieval evidence record (bytes:0-167)').toBeDefined();
    if (!uncitedItem) throw new Error('uncited retrieval evidence record missing');
    await expect(uncitedSection).toContainText(uncitedItem.content_sha256);
    await expect(citedSection).not.toContainText(uncitedItem.content_sha256);
    await expect(artifactSheet.getByText('Supported', { exact: true })).toHaveCount(0);

    // Verify N7/N8 backend cost_summary and completed no-manifest evaluation delivery state match UI.
    // EVALUATION_DISPATCH_ENABLED=true without a claim-support manifest dispatches claims.coverage
    // (which abstains) while leaving claim support verdicts unassessed (not_attempted).
    const evalSection = page.locator('section[aria-labelledby="run-evaluation-heading"]');
    await expect(evalSection).toBeVisible({ timeout: 30_000 });
    await expect(evalSection).toContainText('claims.coverage', { timeout: 30_000 });
    await expect(evalSection).toContainText(/abstained/i);
    await expect(evalSection).not.toContainText('Disabled · Unexamined');
    await expect(evalSection).not.toContainText('Queued');
    await expect(evalSection).not.toContainText('Delivery failed');
    await expect(evalSection).not.toContainText('fixture.claim_support');
    await expect(evalSection).not.toContainText(/passed/i);
    await expect(artifactSheet).toContainText('absent_evidence_reason not_attempted');

    const runDetailResp = await fetch(
      `${backendUrl}/api/v1/runs/${encodeURIComponent(runId)}`,
      { headers: { Authorization: `Bearer ${account.accessToken}` } },
    );
    expect(runDetailResp.status).toBe(200);
    const runDetailBody = (await runDetailResp.json()) as {
      status?: string;
      evaluation_delivery_state?: string;
      cost_summary?: {
        status: string;
        total_cost_usd: string | null;
        settled_known_cost_usd: string;
        known_calls: number;
        open_calls: number;
        unknown_calls: number;
        total_calls: number;
      };
    };
    expect(runDetailBody.status).toBe('succeeded');
    expect(runDetailBody.evaluation_delivery_state).toBe('completed');
    expect(runDetailBody.cost_summary?.status).toBe('known');
    expect(runDetailBody.cost_summary?.total_cost_usd).not.toBeNull();
    expect(Number(runDetailBody.cost_summary?.total_cost_usd)).toBe(0);
    expect(runDetailBody.cost_summary?.total_cost_usd).toBe(
      runDetailBody.cost_summary?.settled_known_cost_usd,
    );
    expect(runDetailBody.cost_summary?.known_calls).toBeGreaterThanOrEqual(1);
    expect(runDetailBody.cost_summary?.total_calls).toBe(
      runDetailBody.cost_summary?.known_calls,
    );
    expect(runDetailBody.cost_summary?.open_calls).toBe(0);
    expect(runDetailBody.cost_summary?.unknown_calls).toBe(0);

    const costJournal = page.locator('section[aria-label="Recorded cost journal"]');
    await expect(costJournal).toBeVisible();
    await expect(costJournal).toContainText('Recorded (true zero)');
    await expect(costJournal).toContainText('$0.00 (recorded)');
    await expect(costJournal).not.toContainText('Cost unknown');
    await expect(costJournal).not.toContainText('Pending settlement');
    await expect(costJournal).not.toContainText('No cost journal records');

    // Zero excerpt requests of any kind before activation.
    expect(excerptRequests).toHaveLength(0);

    // Keyboard-only walkthrough: open Finding 1 Passage 1, verify locator & text, return focus.
    const f1Cite1 = findingItems
      .nth(0)
      .getByRole('button', { name: /Inspect citation:/ })
      .nth(0);
    const f1CiteShared = findingItems
      .nth(0)
      .getByRole('button', { name: /Inspect citation:/ })
      .nth(1);
    const f2Cite1 = findingItems
      .nth(1)
      .getByRole('button', { name: /Inspect citation:/ })
      .nth(0);
    await expect(f1Cite1).toBeVisible();
    await expect(f1CiteShared).toBeVisible();
    await expect(f2Cite1).toBeVisible();

    await tabTo(page, f1Cite1);
    await page.keyboard.press('Enter');
    const drawer = artifactSheet.locator('section[aria-label*="Cited passage"]');
    await expect(drawer).toBeVisible({ timeout: 15_000 });
    await expect(drawer).toContainText(FIXTURE_V2_PASSAGE_1_QUOTE);
    const p1Locator = (
      await drawer.locator('dl.run-evidence-meta dd').nth(0).textContent()
    )?.trim();
    expect(p1Locator).toBeTruthy();

    const returnBtn = drawer.getByRole('button', { name: /Return to citation/ });
    await tabTo(page, returnBtn);
    await page.keyboard.press('Enter');
    await expect(drawer).toHaveCount(0);
    await expect(f1Cite1).toBeFocused();

    // Keyboard-only open Finding 2 Passage 2 (distinct locator under the same source).
    await tabTo(page, f2Cite1);
    await page.keyboard.press('Enter');
    await expect(drawer).toBeVisible({ timeout: 15_000 });
    await expect(drawer).toContainText(FIXTURE_V2_PASSAGE_2_QUOTE);
    const p2Locator = (
      await drawer.locator('dl.run-evidence-meta dd').nth(0).textContent()
    )?.trim();
    expect(p2Locator).toBeTruthy();
    expect(p2Locator).not.toBe(p1Locator);

    await tabTo(page, f1CiteShared);
    await page.keyboard.press('Enter');
    await expect(drawer).toContainText(FIXTURE_V2_SHARED_QUOTE);
    await attachN6Screenshot(page, testInfo, 'n6-before-restart');

    // Record report hash, spans, and model call count before restart.
    const beforeReport = await fetchRunResearchReport(account.accessToken, runId);
    expect(beforeReport.content_sha256).toBeTruthy();
    const beforeSpans = extractVerifiedFindingSpans(beforeReport);
    const beforeStatus = await fetchDetailedFixtureStatus();
    expect(beforeStatus.model_call_count).toBeGreaterThan(0);
    expect(beforeStatus.external_request_count).toBe(0);

    await finishRuntime(runtime, testInfo);
    await context.clearCookies();

    // Restart API retaining storage without blocking the Node event loop so
    // pooled keep-alive sockets closed by the old server are drained cleanly.
    await execFileAsync('bash', [RESTART_COMMAND]);
    const afterRestartStatus = await fetchDetailedFixtureStatus();
    expect(afterRestartStatus.model_call_count).toBe(0);
    expect(afterRestartStatus.external_request_count).toBe(0);

    // Cold browser context: clear client state, sign in again, reopen via history.
    const coldContext = await browser.newContext({
      storageState: SIGNED_OUT,
      recordVideo: { dir: testInfo.outputDir },
    });
    const coldPage = await coldContext.newPage();
    const coldRuntime = observeRuntime(coldPage);
    const coldExcerptRequests: string[] = [];
    coldPage.on('request', (req) => {
      if (req.url().includes('/excerpt')) {
        coldExcerptRequests.push(req.url());
      }
    });

    try {
      await coldPage.goto('/app/runs');
      await expect(coldPage).toHaveURL(/\/login$/);
      const coldLoginResp = await signInByKeyboard(
        coldPage,
        account.email,
        account.password,
      );
      expect(coldLoginResp.status()).toBe(200);
      await expect(coldPage).toHaveURL(/\/app\/runs$/, { timeout: 15_000 });
      const runRow = coldPage.locator('tbody tr', { hasText: runId });
      await expect(runRow).toBeVisible({ timeout: 15_000 });
      const reopenLink = runRow.getByRole('link', { name: /Open run/ });
      await tabTo(coldPage, reopenLink);
      await coldPage.keyboard.press('Enter');
      await expect(coldPage).toHaveURL(
        new RegExp(`/app/runs/${encodeURIComponent(runId)}$`),
        { timeout: 15_000 },
      );

      const coldSheet = coldPage.locator('article.run-artifact-sheet');
      await expect(
        coldSheet.getByText('Verified report findings', { exact: true }),
      ).toBeVisible({ timeout: 30_000 });
      const coldFindings = coldSheet.locator('li[data-finding-id]');
      await expect(coldFindings).toHaveCount(3);
      await expect(coldFindings.nth(0)).toContainText(FIXTURE_V2_PASSAGE_1_QUOTE);
      await expect(coldFindings.nth(1)).toContainText(FIXTURE_V2_PASSAGE_2_QUOTE);
      await expect(coldFindings.nth(2)).toContainText('Unresolved reference:');
      expect(coldExcerptRequests).toHaveLength(0);

      const coldCite1 = coldFindings
        .nth(0)
        .getByRole('button', { name: /Inspect citation:/ })
        .nth(0);
      await tabTo(coldPage, coldCite1);
      await coldPage.keyboard.press('Enter');
      const coldDrawer = coldSheet.locator('section[aria-label*="Cited passage"]');
      await expect(coldDrawer).toContainText(FIXTURE_V2_PASSAGE_1_QUOTE);
      expect(coldExcerptRequests).toHaveLength(1);

      const coldCite2 = coldFindings
        .nth(1)
        .getByRole('button', { name: /Inspect citation:/ })
        .nth(0);
      await tabTo(coldPage, coldCite2);
      await coldPage.keyboard.press('Enter');
      await expect(coldDrawer).toContainText(FIXTURE_V2_PASSAGE_2_QUOTE);
      expect(coldExcerptRequests).toHaveLength(2);
      await attachN6Screenshot(coldPage, testInfo, 'n6-after-cold-reopen');

      const afterReport = await fetchRunResearchReport(account.accessToken, runId);
      expect(afterReport.content_sha256).toBe(beforeReport.content_sha256);
      expect(afterReport.report_view?.display_text).toBe(
        beforeReport.report_view?.display_text,
      );
      const afterSpans = extractVerifiedFindingSpans(afterReport);
      expect(afterSpans).toEqual(beforeSpans);

      const finalStatus = await fetchDetailedFixtureStatus();
      expect(finalStatus.model_call_count).toBe(0);
      expect(finalStatus.external_request_count).toBe(0);

      await testInfo.attach('n6-timing-receipt', {
        body: JSON.stringify({
          runId,
          reportSha256: beforeReport.content_sha256,
          launchToTerminalMs,
          requestCount: launchToTerminalRequestCount,
          modelCallsBeforeRestart: beforeStatus.model_call_count,
          modelCallsAfterRestart: finalStatus.model_call_count,
          externalRequestCount: finalStatus.external_request_count,
        }),
        contentType: 'application/json',
      });

      await finishRuntime(coldRuntime, testInfo);
    } finally {
      await coldContext.close();
    }
  });

  test('@n6-reopen open source purge, expiry, and delayed response after invalidation', async ({
    context,
    page,
  }, testInfo) => {
    test.setTimeout(240_000);
    await assertFixtureBackend();
    const account = await sessionOutsideTrace(context, backendUrl, 'pw_n6_purge');
    const runId = await launchApiRun(
      account.accessToken,
      'Summarize recent literature on sleep and memory for purge and expiry.',
      'n6-purge',
    );
    expect(await waitForRunTerminalStatus(account.accessToken, runId)).toBe('succeeded');

    const report = await fetchRunResearchReport(account.accessToken, runId);
    const firstEvidenceId = report.report_view?.findings[0]?.citations[0]?.evidence_id ?? '';
    const sharedEvidenceId =
      report.report_view?.findings[0]?.citations[1]?.evidence_id ?? '';
    expect(firstEvidenceId).toBeTruthy();
    expect(sharedEvidenceId).toBeTruthy();

    const loadRuntime = observeRuntime(page);
    await page.goto(`/app/runs/${encodeURIComponent(runId)}`);
    const sheet = page.locator('article.run-artifact-sheet');
    await expect(
      sheet.getByText('Verified report findings', { exact: true }),
    ).toBeVisible({ timeout: 30_000 });
    await finishRuntime(loadRuntime, testInfo);
    const findings = sheet.locator('li[data-finding-id]');
    const cite1 = findings.nth(0).getByRole('button', { name: /Inspect citation:/ }).nth(0);
    const citeShared = findings
      .nth(0)
      .getByRole('button', { name: /Inspect citation:/ })
      .nth(1);
    const drawer = sheet.locator('section[aria-label*="Cited passage"]');

    // 1. Delay a real citation-handle response on the server past invalidation (close) and assert it cannot restore text.
    const delayedRuntime = observeRuntime(page);
    const armResp = await fetch(`${backendUrl}/_e2e/excerpt-delay/arm`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run_id: runId, evidence_id: firstEvidenceId }),
    });
    expect(armResp.status).toBe(200);

    try {
      await cite1.click();
      await expect(drawer).toBeVisible({ timeout: 15_000 });

      const waitResp = await fetch(`${backendUrl}/_e2e/excerpt-delay/wait`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          run_id: runId,
          evidence_id: firstEvidenceId,
          timeout_s: 10,
        }),
      });
      expect(waitResp.status).toBe(200);
      expect(((await waitResp.json()) as { held: boolean }).held).toBe(true);

      await drawer.getByRole('button', { name: /Close/ }).click();
      await expect(drawer).toHaveCount(0);
    } finally {
      const releaseResp = await fetch(`${backendUrl}/_e2e/excerpt-delay/release`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ run_id: runId, evidence_id: firstEvidenceId }),
      });
      expect(releaseResp.status).toBe(200);
    }

    await expect(drawer).toHaveCount(0);
    delayedRuntime.stop();
    expect(delayedRuntime.nonExpectedHttpConsoleErrors()).toEqual([]);
    expect(delayedRuntime.evidence.pageErrors).toEqual([]);
    expect(delayedRuntime.evidence.unexpectedHttpFailures).toEqual([]);
    expect(delayedRuntime.evidence.requestFailures.length).toBeLessThanOrEqual(1);
    for (const failure of delayedRuntime.evidence.requestFailures) {
      expect(failure).toContain(
        `/api/v1/runs/${encodeURIComponent(runId)}/evidence/${encodeURIComponent(firstEvidenceId)}/excerpt`,
      );
      expect(failure).toContain('net::ERR_ABORTED');
    }

    const runtime = observeRuntime(page);

    // 2. Observed purge: open citation, invalidate the actual snapshot on backend,
    // and verify the open drawer clears via metadata polling without navigation or reload.
    await cite1.click();
    await expect(drawer).toContainText(FIXTURE_V2_PASSAGE_1_QUOTE);
    const purge1 = await fetch(`${backendUrl}/_e2e/purge-evidence`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        run_id: runId,
        evidence_id: firstEvidenceId,
        organization_id: account.organizationId,
        mark_upload_purged: true,
      }),
    });
    expect(purge1.status).toBe(200);
    expect(((await purge1.json()) as { removed_file: boolean }).removed_file).toBe(true);
    await expect(drawer).not.toContainText(FIXTURE_V2_PASSAGE_1_QUOTE, {
      timeout: 15_000,
    });
    await expect(drawer.locator('blockquote.run-evidence-excerpt')).toHaveCount(0);
    await expect(drawer).toContainText('Source was purged or is no longer available.');

    // 2b. Unavailable after reopen: reload and re-activate the purged citation.
    await page.reload();
    await expect(
      sheet.getByText('Verified report findings', { exact: true }),
    ).toBeVisible({ timeout: 30_000 });
    await expect(page.getByText('(reported as "source_purged")')).toBeVisible({
      timeout: 15_000,
    });
    await findings.nth(0).getByRole('button', { name: /Inspect citation:/ }).nth(0).click();
    await expect(drawer).toBeVisible({ timeout: 15_000 });
    await expect(drawer).not.toContainText(FIXTURE_V2_PASSAGE_1_QUOTE);
    await expect(drawer.locator('blockquote.run-evidence-excerpt')).toHaveCount(0);
    await expect(drawer).toContainText('Source was purged or is no longer available.');

    // 3. Real 30s expiry after deletion elsewhere, then fresh activation fails unavailable.
    await citeShared.click();
    await expect(drawer).toContainText(FIXTURE_V2_SHARED_QUOTE);
    const purgeShared = await fetch(`${backendUrl}/_e2e/purge-evidence`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        run_id: runId,
        evidence_id: sharedEvidenceId,
        organization_id: account.organizationId,
        mark_upload_purged: false,
      }),
    });
    expect(purgeShared.status).toBe(200);
    expect(((await purgeShared.json()) as { removed_file: boolean }).removed_file).toBe(
      true,
    );
    await expect(drawer).not.toContainText(FIXTURE_V2_SHARED_QUOTE, {
      timeout: 35_000,
    });
    await expect(drawer).toContainText(/expired|re-open|reopen/i);

    await citeShared.click();
    await expect(drawer).not.toContainText(FIXTURE_V2_SHARED_QUOTE);
    await expect(drawer.locator('blockquote.run-evidence-excerpt')).toHaveCount(0);
    await expect(drawer).toContainText(
      'The cited passage could not be verified or is no longer available.',
    );

    const statusAfter = await fetchDetailedFixtureStatus();
    expect(statusAfter.external_request_count).toBe(0);
    await finishRuntime(runtime, testInfo);
  });

  test('@n6-reopen contradictory, insufficient evidence, and provider failure cases', async ({
    context,
    page,
  }, testInfo) => {
    test.setTimeout(240_000);
    await assertFixtureBackend();
    const account = await sessionOutsideTrace(context, backendUrl, 'pw_n6_cases');

    const contraRunId = await launchApiRun(
      account.accessToken,
      'Summarize recent literature on sleep and memory [fixture:contradictory]',
      'n6-contra',
    );
    const insuffRunId = await launchApiRun(
      account.accessToken,
      'Summarize recent literature on sleep and memory [fixture:insufficient]',
      'n6-insuff',
    );
    const failRunId = await launchApiRun(
      account.accessToken,
      'Summarize recent literature on sleep and memory [fixture:provider-failure]',
      'n6-fail',
    );

    expect(await waitForRunTerminalStatus(account.accessToken, contraRunId)).toBe('succeeded');
    expect(await waitForRunTerminalStatus(account.accessToken, insuffRunId)).toBe('failed');
    expect(await waitForRunTerminalStatus(account.accessToken, failRunId)).toBe('failed');

    const runtime = observeRuntime(page);

    const waitForRunGet = (path: string) =>
      page.waitForResponse(
        (response) =>
          response.request().method() === 'GET' &&
          new URL(response.url()).pathname === path,
      );

    const visitSettledRun = async (runId: string): Promise<void> => {
      const encodedId = encodeURIComponent(runId);
      const artifactsPath = `/api/v1/runs/${encodedId}/artifacts`;
      const evidencePath = `/api/v1/runs/${encodedId}/evidence`;
      const [artifactsResponse, evidenceResponse] = await Promise.all([
        waitForRunGet(artifactsPath),
        waitForRunGet(evidencePath),
        page.goto(`/app/runs/${encodedId}`),
      ]);
      expect(artifactsResponse.status(), `GET ${artifactsPath}`).toBe(200);
      expect(evidenceResponse.status(), `GET ${evidencePath}`).toBe(200);
      await expect(page.getByText('Loading artifacts', { exact: true })).toHaveCount(0);
      await expect(page.getByText('Loading evidence', { exact: true })).toHaveCount(0);
    };

    const assertFailedRunClosed = async (runId: string): Promise<void> => {
      await visitSettledRun(runId);
      await expect(page.getByText('Failed', { exact: true }).first()).toBeVisible({
        timeout: 30_000,
      });
      await expect(page.locator('li[data-finding-id]')).toHaveCount(0);
      await expect(page.getByText('Supported', { exact: true })).toHaveCount(0);
    };

    // 1. Contradictory passage: inspectable excerpt shows contradiction, zero false Supported badges.
    await visitSettledRun(contraRunId);
    const sheet = page.locator('article.run-artifact-sheet');
    await expect(
      sheet.getByText('Verified report findings', { exact: true }),
    ).toBeVisible({ timeout: 30_000 });
    await expect(sheet.getByText('Supported', { exact: true })).toHaveCount(0);
    await sheet.getByRole('button', { name: /Inspect citation:/ }).first().click();
    await expect(sheet.locator('section[aria-label*="Cited passage"]')).toContainText(
      FIXTURE_V2_CONTRADICTION_QUOTE,
    );

    // 2. Insufficient evidence: fails closed with zero fabricated findings and zero Supported badges.
    await assertFailedRunClosed(insuffRunId);

    // 3. Provider failure: failed status, zero fabricated findings or Supported badges.
    await assertFailedRunClosed(failRunId);

    const statusAfter = await fetchDetailedFixtureStatus();
    expect(statusAfter.external_request_count).toBe(0);
    await finishRuntime(runtime, testInfo);
  });

  test('@n6-legacy-late manifest-backed late assessment updates after deferred evaluation', async ({
    context,
    page,
  }, testInfo) => {
    test.setTimeout(180_000);
    await assertFixtureBackend();
    const status = await fetchDetailedFixtureStatus();
    expect(status.research_report_v2_enabled).toBe(false);
    expect(status.claim_support_fixture_manifest_set).toBe(true);
    expect(status.claim_support_fixture_manifest_sha256_set).toBe(true);

    const account = await sessionOutsideTrace(context, backendUrl, 'pw_n6_late');
    const runtime = observeRuntime(page);

    await page.goto('/app/workflows');
    await expect(
      page.getByRole('heading', { name: 'Workflow catalog', exact: true }),
    ).toBeVisible({ timeout: 15_000 });
    const startButton = await enterLiveObjectiveByKeyboard(
      page,
      'Summarize recent literature on sleep and memory [fixture:late-assessment]',
    );
    await startButton.focus();
    await page.keyboard.press('Enter');
    await expect(page).toHaveURL(/\/app\/runs\/[^/]+$/, { timeout: 15_000 });
    const runId = decodeURIComponent(new URL(page.url()).pathname.split('/').pop() ?? '');
    expect(runId).toBeTruthy();

    await expect(page.getByText('Completed', { exact: true }).first()).toBeVisible({
      timeout: 90_000,
    });
    const artifactSheet = page.locator('article.run-artifact-sheet');
    await expect(artifactSheet).toBeVisible({ timeout: 30_000 });
    await expect(artifactSheet).toContainText(FIXTURE_ARTIFACT_QUOTE);

    const beforeEvalsResp = await fetch(
      `${backendUrl}/api/v1/runs/${encodeURIComponent(runId)}/evaluations`,
      { headers: { Authorization: `Bearer ${account.accessToken}` } },
    );
    expect(beforeEvalsResp.status).toBe(200);
    const beforeEvals = (await beforeEvalsResp.json()) as {
      items: { evaluator_id: string; status: string }[];
    };
    expect(
      beforeEvals.items.filter((item) => item.evaluator_id === 'fixture.claim_support'),
    ).toHaveLength(0);

    const evalSection = page.locator('section[aria-labelledby="run-evaluation-heading"]');
    await expect(evalSection).toContainText(
      'No evaluation verdict has been recorded for this dimension yet.',
    );
    await expect(evalSection).toContainText(/not attempted/i);
    await expect(evalSection).not.toContainText(/passed/i);
    await expect(artifactSheet.getByText('Supported', { exact: true })).toHaveCount(0);

    // Trigger delayed assessment on backend and verify it appears cleanly on reload.
    const triggerResp = await fetch(`${backendUrl}/_e2e/evaluate-run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        run_id: runId,
        organization_id: account.organizationId,
      }),
    });
    expect(triggerResp.status).toBe(200);
    const triggerBody = (await triggerResp.json()) as { written: number };
    expect(triggerBody.written).toBeGreaterThanOrEqual(1);

    await page.reload();
    await expect(
      evalSection.getByRole('heading', { name: /fixture\.claim_support/ }),
    ).toBeVisible({ timeout: 30_000 });
    await expect(evalSection).toContainText(/passed/i);
    await expect(
      artifactSheet.getByText('Supported', { exact: true }).first(),
    ).toBeVisible({ timeout: 30_000 });

    const afterRunResp = await fetch(
      `${backendUrl}/api/v1/runs/${encodeURIComponent(runId)}`,
      { headers: { Authorization: `Bearer ${account.accessToken}` } },
    );
    expect(afterRunResp.status).toBe(200);
    const afterRunBody = (await afterRunResp.json()) as {
      evaluation_delivery_state?: string;
    };
    expect(afterRunBody.evaluation_delivery_state).toBe('completed');

    const statusAfter = await fetchDetailedFixtureStatus();
    expect(statusAfter.external_request_count).toBe(0);
    await finishRuntime(runtime, testInfo);
  });
});
