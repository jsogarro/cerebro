import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import process from 'node:process';
import { expect, test } from '@playwright/test';
import { observeRuntime } from './helpers/runtime-observer';

const realBackendEnabled = process.env.PLAYWRIGHT_REAL_BACKEND === '1';
const backendUrl =
  process.env.PLAYWRIGHT_BACKEND_URL ??
  process.env.VITE_API_URL ??
  'http://127.0.0.1:8000';
const restartCommand = process.env.PLAYWRIGHT_RESTART_CMD ?? '';

const SIGNED_OUT = { cookies: [], origins: [] };
const FIXTURE_PASSWORD = 'FixtureUser9!Pass';
const FIXTURE_HOLD_OBJECTIVE =
  'Summarize recent literature on held cancellation [fixture:hold-for-cancel]';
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

test.describe('real-backend Golden Run', () => {
  test.use({ storageState: SIGNED_OUT });
  test.skip(
    !realBackendEnabled,
    'Set PLAYWRIGHT_REAL_BACKEND=1 only after the backend startup and OpenAPI handoff is ready.',
  );

  test('backend is reachable', async ({ playwright }) => {
    const backend = await playwright.request.newContext({ baseURL: backendUrl });
    try {
      const response = await backend.get('/health', { timeout: 10_000 });
      expect(response.status(), `health at ${backendUrl}/health`).toBe(200);
    } finally {
      await backend.dispose();
    }
  });

  test('starts and inspects the fixture-backed Golden Run without intercepted workbench APIs', async ({
    page,
    playwright,
  }) => {
    test.setTimeout(180_000);
    const runtime = observeRuntime(page);
    const suffix = crypto.randomBytes(4).toString('hex');
    const email = `golden_${suffix}@example.com`;
    const username = `golden_${suffix}`;

    const backend = await playwright.request.newContext({ baseURL: backendUrl });
    try {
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

      // 2. Sign in through the real /login UI (verifying the route guard).
      await page.goto('/app/workflows');
      await expect(page).toHaveURL(/\/login$/);
      await page.getByLabel('Email').fill(email);
      await page.getByLabel('Password').fill(FIXTURE_PASSWORD);
      await page.getByRole('button', { name: 'Sign in' }).click();
      await expect(page).toHaveURL(/\/app\/workflows$/, { timeout: 15_000 });

      const accessToken = await page.evaluate(() =>
        window.localStorage.getItem('cerebro.access_token'),
      );
      expect(accessToken, 'signed-in access token stored in localStorage').toBeTruthy();
      const authHeaders = { Authorization: `Bearer ${accessToken!}` };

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

      // 4. Launch a live-mode workflow against the fixture-backed test stack from /app/workflows.
      await expect(
        page.getByRole('heading', { name: 'Workflow catalog', exact: true }),
      ).toBeVisible();
      const startButton = page.getByRole('button', { name: 'Start live run' });
      await expect(startButton).toBeEnabled({ timeout: 15_000 });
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

      // 7. Launch a held live run against the fixture-backed stack and verify cancellation.
      await page.goto('/app/workflows');
      await expect(
        page.getByRole('heading', { name: 'Workflow catalog', exact: true }),
      ).toBeVisible();
      const holdStartButton = page.getByRole('button', { name: 'Start live run' });
      await expect(holdStartButton).toBeEnabled({ timeout: 15_000 });
      await page.getByLabel('Research objective').fill(FIXTURE_HOLD_OBJECTIVE);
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

    runtime.stop();
    expect(runtime.evidence, 'real-backend browser console and network evidence').toEqual({
      consoleErrors: [],
      pageErrors: [],
      requestFailures: [],
      unexpectedHttpFailures: [],
      expectedHttpFailures: [],
    });
  });
});
