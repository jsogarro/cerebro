import { execFileSync, spawn } from 'node:child_process';
import crypto from 'node:crypto';
import { existsSync } from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';
import { expect, test, type Locator, type Page, type Route } from '@playwright/test';
import { assertFixtureProviderBackend } from './helpers/fixture-backend-guard';
import { finishRuntime, observeRuntime } from './helpers/runtime-observer';
import {
  recordAuthResponseTokens,
  recordSecret,
  signInThroughUi,
} from './real/helpers';

const realBackendEnabled = process.env.PLAYWRIGHT_REAL_BACKEND === '1';
const backendUrl =
  process.env.PLAYWRIGHT_BACKEND_URL ??
  process.env.VITE_API_URL ??
  'http://127.0.0.1:8000';
const restartCommand = process.env.PLAYWRIGHT_RESTART_CMD ?? '';

const SIGNED_OUT = { cookies: [], origins: [] };
const FIXTURE_PASSWORD = 'FixtureUser9!Pass';
const FIXTURE_LIVE_OBJECTIVE = 'Summarize recent literature on sleep and memory.';
const FIXTURE_HOLD_OBJECTIVE =
  'Summarize recent literature on held cancellation [fixture:hold-for-cancel]';
const PRICED_LIVE_OBJECTIVE =
  'Evaluate fractional-cent budget settlement with a deterministic priced provider.';
const FIXTURE_EXPECTED_QUOTE =
  'reduced quarterly revenue forecast error by 14 percent';

const requiredOperations = {
  '/api/v1/workflows': ['get'],
  '/api/v1/workflows/{workflow_id}': ['get'],
  '/api/v1/runs': ['get', 'post'],
  '/api/v1/runs/{run_id}': ['get'],
  '/api/v1/runs/{run_id}/cancel': ['post'],
  '/api/v1/runs/{run_id}/tasks': ['get'],
  '/api/v1/runs/{run_id}/event-history': ['get'],
  '/api/v1/runs/{run_id}/evidence': ['get'],
  '/api/v1/runs/{run_id}/evidence/{evidence_id}/excerpt': ['get'],
  '/api/v1/runs/{run_id}/artifacts': ['get'],
  '/api/v1/runs/{run_id}/evaluations': ['get'],
} as const;

const requiredSchemaFamilies = [
  'workflow',
  'run',
  'task',
  'runevent',
  'evidence',
  'claimsupport',
  'artifact',
  'evaluation',
] as const;

interface StoredEvidenceItem {
  evidence_id: string;
  locator: string;
  content_sha256: string;
}

interface StoredClaimSupportItem {
  claim_support_id: string;
  claim_text: string;
  status: string;
  evidence_ids: string[];
  evaluator_id: string;
  producer_kind: string;
  explanation: string;
}

interface BackendCostSummary {
  status: string;
  total_cost_usd: string | null;
  settled_known_cost_usd: string;
  settled_known_tokens: number;
  known_calls: number;
  unknown_calls: number;
  open_calls: number;
  released_unsent_calls: number;
  total_calls: number;
}

interface SettledRunDetail {
  status: string;
  dry_run: boolean;
  evaluation_delivery_state?: string;
  cost_summary?: BackendCostSummary;
}

interface ExpectedCostJournalCounts {
  totalCalls: number;
  settledKnown: number;
  open: number;
  unknown: number;
}

async function expectCostJournalCounts(
  costJournal: Locator,
  expected: ExpectedCostJournalCounts,
): Promise<void> {
  const entries = [
    ['Total calls', /^Total calls\s*$/, expected.totalCalls],
    ['Settled known', /^Settled known\s*$/, expected.settledKnown],
    ['Open', /^Open\s*$/, expected.open],
    ['Unknown', /^Unknown\s*$/, expected.unknown],
  ] as const;
  const page = costJournal.page();
  for (const [label, pattern, count] of entries) {
    const row = costJournal.locator('dl > div', {
      has: page.locator('dt', { hasText: pattern }),
    });
    await expect(row).toHaveCount(1);
    await expect(row.locator('dt')).toHaveText(label);
    await expect(row.locator('dd')).toHaveText(String(count));
  }
}

function formatExpectedUsd(value: string): string {
  const [whole, rawFraction = ''] = value.trim().split('.');
  const trimmedFraction = rawFraction.replace(/0+$/, '');
  const fraction =
    trimmedFraction.length <= 2 ? trimmedFraction.padEnd(2, '0') : trimmedFraction;
  return `$${whole}.${fraction}`;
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

  await objectiveInput.focus();
  await page.keyboard.type(objective);
  await expect(objectiveInput).toHaveValue(objective);

  const startButton = page.getByRole('button', { name: 'Start live run' });
  await expect(startButton).toBeEnabled({ timeout: 15_000 });
  return startButton;
}

test.describe('real-backend Golden Run', () => {
  test.use({ storageState: SIGNED_OUT });
  test.skip(
    !realBackendEnabled,
    'Set PLAYWRIGHT_REAL_BACKEND=1 only after the backend startup and OpenAPI handoff is ready.',
  );

  test('backend is reachable', async ({ playwright }, testInfo) => {
    const backend = await playwright.request.newContext({ baseURL: backendUrl });
    try {
      const response = await backend.get('/health', { timeout: 10_000 });
      const status = response.status();
      expect(status, `health at ${backendUrl}/health`).toBe(200);
      await testInfo.attach('http-receipt', {
        body: JSON.stringify({ method: 'GET', path: '/health', status }),
        contentType: 'application/json',
      });
    } finally {
      await backend.dispose();
    }
  });

  test('starts and inspects the fixture-backed Golden Run without intercepted workbench APIs', async ({
    page,
    playwright,
  }, testInfo) => {
    test.setTimeout(180_000);
    const runtime = observeRuntime(page);
    const suffix = crypto.randomBytes(4).toString('hex');
    const email = `golden_${suffix}@example.com`;
    const username = `golden_${suffix}`;
    recordSecret(FIXTURE_PASSWORD);

    const backend = await playwright.request.newContext({ baseURL: backendUrl });
    try {
      // 0. Fail closed unless the target backend proves fixture-provider mode before any write or launch.
      await assertFixtureProviderBackend(backend, backendUrl);

      // 1. Register a fresh tenant account via real /api/v1/auth/register.
      const registerResponse = await backend.post('/api/v1/auth/register', {
        data: {
          email,
          username,
          password: FIXTURE_PASSWORD,
          confirm_password: FIXTURE_PASSWORD,
          accept_terms: true,
        },
        timeout: 15_000,
      });
      expect(
        registerResponse.status(),
        `register test account at ${backendUrl}/api/v1/auth/register`,
      ).toBe(201);
      const registerBody = (await registerResponse.json()) as {
        tokens?: { access_token?: string; refresh_token?: string };
      };
      if (registerBody.tokens?.access_token) {
        recordSecret(registerBody.tokens.access_token);
      }
      if (registerBody.tokens?.refresh_token) {
        recordSecret(registerBody.tokens.refresh_token);
      }

      // 2. Sign in through the real /login UI (verifying the route guard).
      await page.goto('/app/workflows');
      await expect(page).toHaveURL(/\/login$/);
      const loginResponse = await signInThroughUi(page, email, FIXTURE_PASSWORD);
      const { accessToken: loginAccessToken } = await recordAuthResponseTokens(loginResponse);
      await expect(page).toHaveURL(/\/app\/workflows$/, { timeout: 15_000 });

      const accessToken = await page.evaluate(() =>
        window.localStorage.getItem('cerebro.access_token'),
      );
      expect(accessToken, 'signed-in access token stored in localStorage').toBe(
        loginAccessToken,
      );
      if (!accessToken) {
        throw new Error('signed-in access token missing from localStorage');
      }
      const authHeaders = { Authorization: `Bearer ${accessToken}` };

      // 3. Verify authenticated OpenAPI handoff exposes every required route & schema family.
      const openApiResponse = await backend.get('/openapi.json', {
        headers: authHeaders,
        timeout: 10_000,
      });
      expect(
        openApiResponse.status(),
        `Expected backend OpenAPI readiness at ${backendUrl}/openapi.json.`,
      ).toBe(200);
      const openApi = (await openApiResponse.json()) as {
        paths?: Record<string, Record<string, unknown>>;
        components?: { schemas?: Record<string, unknown> };
      };

      const missingOperations = Object.entries(requiredOperations).flatMap(
        ([path, methods]) =>
          methods
            .filter((method) => !(method in (openApi.paths?.[path] ?? {})))
            .map((method) => `${method.toUpperCase()} ${path}`),
      );
      expect(
        missingOperations,
        `Backend OpenAPI handoff is incomplete. Missing required workbench operations: ${missingOperations.join(', ')}`,
      ).toEqual([]);

      const schemaNames = Object.keys(openApi.components?.schemas ?? {}).map((name) =>
        name.toLowerCase().replaceAll('_', ''),
      );
      const missingSchemaFamilies = requiredSchemaFamilies.filter(
        (family) => !schemaNames.some((name) => name.includes(family)),
      );
      expect(
        missingSchemaFamilies,
        `Backend OpenAPI handoff is incomplete. Missing workbench schema families: ${missingSchemaFamilies.join(', ')}`,
      ).toEqual([]);

      // 4. Re-verify fixture-provider mode, then launch a live-mode workflow from /app/workflows.
      await assertFixtureProviderBackend(backend, backendUrl);
      await expect(
        page.getByRole('heading', { name: 'Workflow catalog', exact: true }),
      ).toBeVisible();
      const startButton = await enterLiveObjectiveByKeyboard(page, FIXTURE_LIVE_OBJECTIVE);
      await startButton.click();
      await expect(page).toHaveURL(/\/app\/runs\/[^/]+$/, { timeout: 15_000 });
      await expect(page.getByText('Live', { exact: true }).first()).toBeVisible({
        timeout: 15_000,
      });
      const runId = decodeURIComponent(new URL(page.url()).pathname.split('/').pop() ?? '');
      expect(runId).toBeTruthy();

      // 5. Wait for persisted research_report, containment evaluation pass, and bound citation.
      await expect(
        page.getByRole('heading', { name: 'Research artifact', exact: true }),
      ).toBeVisible({ timeout: 90_000 });
      await expect(page.getByText('Completed', { exact: true }).first()).toBeVisible({
        timeout: 90_000,
      });
      await expect(page.getByText('fixture.claim_support').first()).toBeVisible({
        timeout: 60_000,
      });
      await expect(page.getByText('Supported', { exact: true }).first()).toBeVisible({
        timeout: 60_000,
      });

      const citation = page.getByRole('button', { name: /Inspect exact evidence/ }).first();
      await expect(citation).toBeVisible({ timeout: 30_000 });

      // Cross-check the exact stored claim verdict and evidence digest/locator via the API.
      const evalResponse = await backend.get(`/api/v1/runs/${encodeURIComponent(runId)}/evaluations`, {
        headers: authHeaders,
      });
      expect(evalResponse.status()).toBe(200);
      const evalBody = (await evalResponse.json()) as {
        items: Array<{ evaluator_id: string; status: string }>;
        claim_supports: StoredClaimSupportItem[];
      };
      const fixtureEval = evalBody.items.find(
        (item) => item.evaluator_id === 'fixture.claim_support',
      );
      expect(fixtureEval?.status).toBe('passed');
      const supportedVerdict = evalBody.claim_supports.find(
        (item) => item.status === 'supported' && item.evidence_ids.length > 0,
      );
      expect(supportedVerdict).toBeDefined();
      expect(supportedVerdict?.producer_kind).toBe('system');
      expect(supportedVerdict?.explanation).toContain('method=containment');

      const evidenceResponse = await backend.get(
        `/api/v1/runs/${encodeURIComponent(runId)}/evidence`,
        { headers: authHeaders },
      );
      expect(evidenceResponse.status()).toBe(200);
      const evidenceBody = (await evidenceResponse.json()) as {
        items: StoredEvidenceItem[];
      };
      const boundEvidence = evidenceBody.items.find(
        (item) => item.evidence_id === supportedVerdict?.evidence_ids[0],
      );
      expect(boundEvidence).toBeDefined();

      // Click citation and verify exact excerpt focus, digest, and locator in the UI.
      await citation.click();
      const excerpt = page.getByRole('blockquote', { name: /Exact evidence excerpt/ }).first();
      await expect(excerpt).toBeFocused();
      await expect(excerpt).toContainText(FIXTURE_EXPECTED_QUOTE);
      await expect(
        page.getByRole('definition').getByText(boundEvidence!.content_sha256, { exact: true }),
      ).toBeVisible();
      await expect(
        page.getByRole('definition').getByText(boundEvidence!.locator, { exact: true }),
      ).toBeVisible();
      await expect(page.getByRole('heading', { name: 'Evaluation ledger' })).toBeVisible();
      await expect(page.getByRole('heading', { name: 'Provider and cost ledger' })).toBeVisible();

      // 6. Restart the API (when runner provides PLAYWRIGHT_RESTART_CMD) and verify durable reload.
      if (restartCommand) {
        execFileSync('bash', ['-c', restartCommand], {
          stdio: 'inherit',
          timeout: 60_000,
        });
        const readyAfterRestart = await backend.get('/ready', { timeout: 15_000 });
        expect(readyAfterRestart.status()).toBe(200);
      }

      await page.reload();
      await expect(
        page.getByRole('heading', { name: 'Research artifact', exact: true }),
      ).toBeVisible({ timeout: 30_000 });
      await expect(page.getByText('fixture.claim_support').first()).toBeVisible({
        timeout: 30_000,
      });
      await expect(page.getByText('Supported', { exact: true }).first()).toBeVisible({
        timeout: 30_000,
      });
      await expect(
        page.getByRole('definition').getByText(boundEvidence!.content_sha256, { exact: true }),
      ).toBeVisible({
        timeout: 30_000,
      });
      await expect(
        page.getByRole('definition').getByText(boundEvidence!.locator, { exact: true }),
      ).toBeVisible();
      await expect(
        page.getByRole('blockquote', { name: /Exact evidence excerpt/ }).first(),
      ).toContainText(FIXTURE_EXPECTED_QUOTE, { timeout: 30_000 });

      // 7. Re-verify fixture-provider mode (especially after restart) before launching the held live run.
      await assertFixtureProviderBackend(backend, backendUrl);
      await page.goto('/app/workflows');
      await expect(
        page.getByRole('heading', { name: 'Workflow catalog', exact: true }),
      ).toBeVisible();
      const holdStartButton = await enterLiveObjectiveByKeyboard(page, FIXTURE_HOLD_OBJECTIVE);
      await holdStartButton.click();
      await expect(page).toHaveURL(/\/app\/runs\/[^/]+$/, { timeout: 15_000 });

      const cancelButton = page.getByRole('button', { name: 'Cancel run' });
      await expect(cancelButton).toBeVisible({ timeout: 15_000 });
      await cancelButton.click();
      await expect(
        page.getByText(/^(Cancelling|Cancelled)$/).first(),
      ).toBeVisible({ timeout: 15_000 });
      await expect(page.getByText('Cancelled', { exact: true }).first()).toBeVisible({
        timeout: 30_000,
      });
    } finally {
      await backend.dispose();
    }

    await finishRuntime(runtime, testInfo);
  });
});

async function allocateFreePort(): Promise<number> {
  return await new Promise<number>((resolve, reject) => {
    const server = net.createServer();
    server.unref();
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const address = server.address();
      if (address === null || typeof address === 'string') {
        server.close(() => reject(new Error('Could not allocate ephemeral port')));
        return;
      }
      const { port } = address;
      server.close(() => resolve(port));
    });
  });
}

function resolveRepoPython(repoRoot: string): string {
  if (process.env.PYTHON_BIN) return process.env.PYTHON_BIN;
  const venvPython = path.join(repoRoot, '.venv', 'bin', 'python');
  if (existsSync(venvPython)) return venvPython;
  return 'python3';
}

test.describe('real-backend Golden Run: form to priced provider', () => {
  test('submits the browser form default fractional-cent ceiling to a positive-priced recording provider', async ({
    page,
    playwright,
  }) => {
    test.setTimeout(90_000);
    const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../../..');
    const port = await allocateFreePort();
    const stackUrl = `http://127.0.0.1:${port}`;
    const expectedCeiling = '0.124999999999999999';
    const serverLogs: string[] = [];

    const child = spawn(resolveRepoPython(repoRoot), ['-m', 'tests.e2e.priced_provider_stack'], {
      cwd: repoRoot,
      env: {
        ...process.env,
        PYTHONPATH: repoRoot,
        PRICED_STACK_PORT: String(port),
        PRICED_WORKFLOW_CEILING: expectedCeiling,
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    child.stdout?.on('data', (chunk: Buffer) => serverLogs.push(chunk.toString()));
    child.stderr?.on('data', (chunk: Buffer) => serverLogs.push(chunk.toString()));

    const api = await playwright.request.newContext({ baseURL: stackUrl });
    let closing = false;
    const inFlightRoutes = new Set<Promise<void>>();
    const forwardRoute = async (route: Route) => {
      if (closing) {
        await Promise.allSettled([route.abort()]);
        return;
      }
      const task = (async () => {
        const reqUrl = new URL(route.request().url());
        const targetUrl = `${stackUrl}${reqUrl.pathname}${reqUrl.search}`;
        const response = await route.fetch({ url: targetUrl });
        await route.fulfill({ response });
      })();
      inFlightRoutes.add(task);
      try {
        await task;
      } finally {
        inFlightRoutes.delete(task);
      }
    };
    try {
      await expect
        .poll(
          async () => {
            if (child.exitCode !== null) {
              throw new Error(
                `priced_provider_stack exited early (${child.exitCode}):\n${serverLogs.join('')}`,
              );
            }
            try {
              const resp = await api.get('/health', { timeout: 1_000 });
              return resp.status();
            } catch {
              return 0;
            }
          },
          { timeout: 30_000, intervals: [200, 500] },
        )
        .toBe(200);

      // Forward every /api/v1 request verbatim to the real FastAPI stack (no mocked responses).
      await page.route('**/api/v1/**', forwardRoute);

      await page.goto('/app/workflows');
      const costInput = page.getByLabel('Cost limit');
      await expect(costInput).toHaveValue(expectedCeiling, { timeout: 15_000 });
      const startButton = await enterLiveObjectiveByKeyboard(page, PRICED_LIVE_OBJECTIVE);

      const [createResponse] = await Promise.all([
        page.waitForResponse(
          (resp) =>
            resp.request().method() === 'POST' &&
            new URL(resp.url()).pathname === '/api/v1/runs',
        ),
        startButton.click(),
      ]);
      expect(
        createResponse.status(),
        `Expected 201 from real POST /api/v1/runs, got ${createResponse.status()}: ${await createResponse.text()}`,
      ).toBe(201);

      await expect(page).toHaveURL(/\/app\/runs\/[^/]+$/, { timeout: 15_000 });
      await expect(page.getByText('Live', { exact: true }).first()).toBeVisible({
        timeout: 15_000,
      });
      const runId = decodeURIComponent(new URL(page.url()).pathname.split('/').pop() ?? '');
      expect(runId).toBeTruthy();

      let recordedCount = 0;
      await expect
        .poll(
          async () => {
            const resp = await api.get('/_test/recorded-calls');
            expect(resp.status()).toBe(200);
            const body = (await resp.json()) as {
              count: number;
              calls: { provider: string; model: string }[];
            };
            recordedCount = body.count;
            return body.count;
          },
          { timeout: 30_000, intervals: [200, 500] },
        )
        .toBeGreaterThanOrEqual(1);

      const captured: { settledRun: SettledRunDetail | null } = { settledRun: null };
      await expect
        .poll(
          async () => {
            const resp = await api.get(`/api/v1/runs/${encodeURIComponent(runId)}`, {
              headers: { Authorization: 'Bearer e2e.signed-in.token' },
            });
            expect(resp.status()).toBe(200);
            const body = (await resp.json()) as SettledRunDetail;
            expect(body.dry_run).toBe(false);
            captured.settledRun = body;
            return body.status;
          },
          { timeout: 30_000, intervals: [200, 500] },
        )
        .toBe('succeeded');

      // Re-fetch recorded call count after terminal status so cost_summary matches all settled calls.
      const finalCallsResp = await api.get('/_test/recorded-calls');
      expect(finalCallsResp.status()).toBe(200);
      recordedCount = ((await finalCallsResp.json()) as { count: number }).count;
      expect(recordedCount).toBeGreaterThanOrEqual(1);

      const settledRun = captured.settledRun;
      expect(settledRun, 'settled run detail must be captured').toBeDefined();
      if (!settledRun) {
        throw new Error('Expected settled run detail to be captured');
      }
      const costSummary = settledRun.cost_summary;
      expect(costSummary, 'cost_summary must be present on run detail').toBeDefined();
      if (!costSummary || costSummary.total_cost_usd === null) {
        throw new Error('Expected cost_summary with non-null total_cost_usd');
      }
      expect(costSummary.status).toBe('known');
      expect(costSummary.total_calls).toBe(recordedCount);
      expect(costSummary.known_calls).toBe(recordedCount);
      expect(costSummary.open_calls).toBe(0);
      expect(costSummary.unknown_calls).toBe(0);
      expect(costSummary.total_cost_usd).toBe(costSummary.settled_known_cost_usd);
      const expectedTotalUsd = Number((recordedCount * 0.005).toFixed(6));
      expect(Number(costSummary.total_cost_usd)).toBeCloseTo(expectedTotalUsd, 6);
      expect(settledRun.evaluation_delivery_state).toBe('disabled');

      // Verify the UI displays the settled priced cost journal and disabled evaluation notice.
      await expect(page.getByText('Completed', { exact: true }).first()).toBeVisible({
        timeout: 15_000,
      });
      const expectedAmountText = formatExpectedUsd(costSummary.total_cost_usd);
      const expectedCounts: ExpectedCostJournalCounts = {
        totalCalls: recordedCount,
        settledKnown: recordedCount,
        open: 0,
        unknown: 0,
      };
      const costJournal = page.locator('section[aria-label="Recorded cost journal"]');
      await expect(costJournal).toBeVisible({ timeout: 15_000 });
      await expect(costJournal).toContainText('Settled');
      await expect(costJournal).toContainText(expectedAmountText);
      await expectCostJournalCounts(costJournal, expectedCounts);
      await expect(costJournal).not.toContainText('$0.00 (recorded)');
      await expect(costJournal).not.toContainText('Cost unknown');
      await expect(
        page.locator('section[aria-labelledby="run-evaluation-heading"]'),
      ).toContainText('Disabled · Unexamined');

      // Confirm post-terminal polling stops when evaluation_delivery_state is disabled.
      await expect(page.getByText('Loading artifacts', { exact: true })).toHaveCount(0);
      await expect(page.getByText('Loading evidence', { exact: true })).toHaveCount(0);
      await expect(page.getByText('Loading tasks', { exact: true })).toHaveCount(0);
      await expect(page.getByText('Loading events', { exact: true })).toHaveCount(0);
      const encodedRunPath = `/api/v1/runs/${encodeURIComponent(runId)}`;
      const idleRunRequests: string[] = [];
      const onIdleRequest = (req: { url: () => string }) => {
        const pathname = new URL(req.url()).pathname;
        if (pathname === encodedRunPath || pathname === `${encodedRunPath}/evaluations`) {
          idleRunRequests.push(pathname);
        }
      };
      page.on('request', onIdleRequest);
      try {
        await new Promise((resolve) => setTimeout(resolve, 3_500));
      } finally {
        page.off('request', onIdleRequest);
      }
      expect(idleRunRequests).toEqual([]);

      // Reopen via run history and confirm identical amount, call count, and zero new adapter calls.
      await page.goto('/app/runs');
      await expect(
        page.getByRole('heading', { name: 'Run ledger', exact: true }),
      ).toBeVisible({ timeout: 15_000 });
      const reopenLink = page
        .getByRole('link', { name: `Open run: ${PRICED_LIVE_OBJECTIVE}`, exact: true })
        .first();
      await expect(reopenLink).toBeVisible({ timeout: 15_000 });
      await expect(reopenLink).toHaveAttribute('href', `/app/runs/${encodeURIComponent(runId)}`);
      await reopenLink.click();

      await expect(page).toHaveURL(
        new RegExp(`/app/runs/${encodeURIComponent(runId)}$`),
        { timeout: 15_000 },
      );
      await expect(page.getByText('Completed', { exact: true }).first()).toBeVisible({
        timeout: 15_000,
      });
      const reopenedCostJournal = page.locator('section[aria-label="Recorded cost journal"]');
      await expect(reopenedCostJournal).toBeVisible({ timeout: 15_000 });
      await expect(reopenedCostJournal).toContainText('Settled');
      await expect(reopenedCostJournal).toContainText(expectedAmountText);
      await expectCostJournalCounts(reopenedCostJournal, expectedCounts);
      await expect(reopenedCostJournal).not.toContainText('$0.00 (recorded)');
      await expect(reopenedCostJournal).not.toContainText('Cost unknown');

      const reopenedRunResp = await api.get(encodedRunPath, {
        headers: { Authorization: 'Bearer e2e.signed-in.token' },
      });
      expect(reopenedRunResp.status()).toBe(200);
      const reopenedRun = (await reopenedRunResp.json()) as SettledRunDetail;
      expect(reopenedRun.cost_summary).toEqual(costSummary);

      const callsAfterReopenResp = await api.get('/_test/recorded-calls');
      expect(callsAfterReopenResp.status()).toBe(200);
      const callsAfterReopen = (await callsAfterReopenResp.json()) as { count: number };
      expect(callsAfterReopen.count).toBe(recordedCount);
    } finally {
      // Drain in-flight forwarded routes and unmount page polls before stopping the local server.
      closing = true;
      await Promise.allSettled([page.unrouteAll({ behavior: 'wait' })]);
      await Promise.allSettled(inFlightRoutes);
      await Promise.allSettled([page.goto('about:blank', { waitUntil: 'commit' })]);
      await api.dispose();
      if (child.exitCode === null) {
        child.kill('SIGTERM');
        await new Promise<void>((resolve) => {
          const timer = setTimeout(() => {
            if (child.exitCode === null) child.kill('SIGKILL');
            resolve();
          }, 5_000);
          child.once('exit', () => {
            clearTimeout(timer);
            resolve();
          });
        });
      }
    }
  });
});
