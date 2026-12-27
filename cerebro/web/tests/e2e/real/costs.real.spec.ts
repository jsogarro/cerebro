import crypto from 'node:crypto';
import { expect, test } from '@playwright/test';
import { finishRuntime, observeRuntime } from '../helpers/runtime-observer';
import {
  backendUrl,
  seedCost,
  sessionOutsideTrace,
  shot,
  SIGNED_OUT,
  skipUnlessRealBackend,
} from './helpers';

function formatExpectedUsd(raw: string): string {
  const numeric = Number(raw);
  if (!Number.isFinite(numeric)) return `$${raw}`;
  if (numeric > 0 && numeric < 0.01) return `$${numeric.toFixed(4)}`;
  return `$${numeric.toFixed(2)}`;
}

test.describe('real-backend costs', () => {
  test.use({ storageState: SIGNED_OUT });
  skipUnlessRealBackend();

  test('the seeded spend row is shown with its run and amount', async ({
    browser,
    context,
    page,
  }, testInfo) => {
    const account = await sessionOutsideTrace(context, backendUrl, 'pw_costs');
    const runId = `pw-cost-${crypto.randomBytes(4).toString('hex')}`;
    await seedCost({
      organization_id: account.organizationId,
      run_id: runId,
      cost_usd: '1.37',
    });

    const apiCostsResp = await fetch(`${backendUrl}/api/v1/costs`, {
      headers: { Authorization: `Bearer ${account.accessToken}` },
    });
    expect(apiCostsResp.status).toBe(200);
    const apiCosts = (await apiCostsResp.json()) as {
      daily_budget_limit_usd: string;
    };
    const expectedLimit = formatExpectedUsd(apiCosts.daily_budget_limit_usd);

    const runtime = observeRuntime(page);

    await page.goto('/app/costs');
    await expect(
      page.getByRole('heading', { name: 'Daily Spend & Budget Cap', exact: true }),
    ).toBeVisible({ timeout: 15_000 });

    const seededRow = page.locator('tbody tr', { hasText: runId });
    await expect(seededRow).toBeVisible({ timeout: 15_000 });
    await expect(seededRow).toContainText('$1.37');
    await expect(page.getByText(`of ${expectedLimit} limit`)).toBeVisible();

    const refreshResponsePromise = page.waitForResponse(
      (resp) =>
        resp.request().method() === 'GET' &&
        new URL(resp.url()).pathname === '/api/v1/costs',
    );
    await page.getByRole('button', { name: 'Refresh' }).click();
    const refreshResponse = await refreshResponsePromise;
    expect(refreshResponse.status()).toBe(200);
    await expect(seededRow).toBeVisible();

    await shot(page, testInfo, 'costs');

    const otherContext = await browser.newContext({ storageState: SIGNED_OUT });
    try {
      await sessionOutsideTrace(otherContext, backendUrl, 'pw_costs_other');
      const otherPage = await otherContext.newPage();
      const otherRuntime = observeRuntime(otherPage);

      await otherPage.goto('/app/costs');
      await expect(
        otherPage.getByRole('heading', { name: 'Daily Spend & Budget Cap', exact: true }),
      ).toBeVisible({ timeout: 15_000 });
      await expect(
        otherPage.getByRole('heading', { name: 'No model calls recorded today' }),
      ).toBeVisible({ timeout: 15_000 });
      await expect(otherPage.getByText(runId)).toHaveCount(0);

      otherRuntime.stop();
      expect(otherRuntime.evidence, 'other-tenant costs runtime evidence').toEqual({
        consoleErrors: [],
        pageErrors: [],
        requestFailures: [],
        unexpectedHttpFailures: [],
        expectedHttpFailures: [],
      });
    } finally {
      await otherContext.close();
    }

    await finishRuntime(runtime, testInfo);
  });
});
