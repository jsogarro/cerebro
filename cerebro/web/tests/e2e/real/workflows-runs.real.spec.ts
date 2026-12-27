import crypto from 'node:crypto';
import { expect, test, type Page } from '@playwright/test';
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
const OWNER_ISOLATION_OBJECTIVE = 'Tenant isolation check for Playwright';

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
});
