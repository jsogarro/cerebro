import crypto from 'node:crypto';
import { expect, test } from '@playwright/test';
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
    const startButton = page.getByRole('button', { name: 'Start live run' });
    await expect(startButton).toBeEnabled({ timeout: 15_000 });
    await shot(page, testInfo, 'workflows');

    await startButton.click();
    await expect(page).toHaveURL(/\/app\/runs\/[^/]+$/, { timeout: 15_000 });
    const runId = decodeURIComponent(new URL(page.url()).pathname.split('/').pop() ?? '');
    expect(runId).toBeTruthy();

    await expect(
      page.getByRole('heading', { name: 'Research artifact', exact: true }),
    ).toBeVisible({ timeout: 90_000 });
    await expect(page.getByText('Completed', { exact: true }).first()).toBeVisible({
      timeout: 90_000,
    });
    await expect(
      page.getByRole('heading', { name: 'Evaluation ledger' }),
    ).toBeVisible({ timeout: 30_000 });
    await expect(
      page.getByRole('heading', { name: 'Provider and cost ledger' }),
    ).toBeVisible({ timeout: 30_000 });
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
    await expect(
      page.getByRole('heading', { name: 'Research artifact', exact: true }),
    ).toBeVisible({ timeout: 30_000 });
    await expect(
      page.getByRole('heading', { name: 'Evaluation ledger' }),
    ).toBeVisible({ timeout: 30_000 });
    await expect(
      page.getByRole('heading', { name: 'Provider and cost ledger' }),
    ).toBeVisible({ timeout: 30_000 });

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
        objective: 'Tenant isolation check for Playwright',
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

    await sessionOutsideTrace(context, backendUrl, 'pw_other');

    const encodedRunId = encodeURIComponent(runId);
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
    ]) {
      await expect(
        page.getByRole('heading', { name: unavailableHeading }),
      ).toBeVisible({ timeout: 30_000 });
    }
    await expect(
      page.getByRole('heading', { name: 'Research artifact', exact: true }),
    ).toHaveCount(0);

    // Every RunDetail query retries twice (3 attempts total) before settling in its error state.
    const expectedObserved = notFoundPaths.flatMap((p) => [
      `GET ${p} — 404`,
      `GET ${p} — 404`,
      `GET ${p} — 404`,
    ]);
    await finishRuntime(runtime, testInfo, expectedObserved);
  });
});
