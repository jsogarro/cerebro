import crypto from 'node:crypto';
import { expect, test } from '@playwright/test';
import { finishRuntime, observeRuntime } from '../helpers/runtime-observer';
import {
  backendUrl,
  registerAccount,
  sessionOutsideTrace,
  shot,
  SIGNED_OUT,
  skipUnlessRealBackend,
} from './helpers';

async function seedMemoryEntry(
  accessToken: string,
  content: string,
  tier: 'working' | 'semantic',
): Promise<void> {
  const response = await fetch(`${backendUrl}/api/v1/memory`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${accessToken}`,
    },
    body: JSON.stringify({
      tier,
      content,
      domain: 'e2e',
      tags: ['playwright'],
    }),
  });
  if (response.status !== 201) {
    throw new Error(
      `POST ${backendUrl}/api/v1/memory failed (${response.status}): ${await response.text()}`,
    );
  }
}

test.describe('real-backend memory', () => {
  test.use({ storageState: SIGNED_OUT });
  skipUnlessRealBackend();

  test('a stored entry is listed and filtered', async ({ context, page }, testInfo) => {
    const account = await sessionOutsideTrace(context, backendUrl, 'pw_mem');
    const marker = `pw-memory-${crypto.randomBytes(4).toString('hex')}`;
    const content = `Real-backend memory verification entry ${marker}`;
    // Working memory applies literal substring matching on q (semantic search uses min_similarity=0.0).
    await seedMemoryEntry(account.accessToken, content, 'working');

    const runtime = observeRuntime(page);

    await page.goto('/app/memory');
    await expect(
      page.getByRole('heading', { name: 'Memory', exact: true }),
    ).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText(content)).toBeVisible({ timeout: 15_000 });
    await shot(page, testInfo, 'memory-list');

    const filterInput = page.getByPlaceholder('Filter by keyword or concept…');
    await filterInput.fill(`no-match-${crypto.randomBytes(4).toString('hex')}`);
    await expect(
      page.getByRole('heading', { name: 'No memory entries found' }),
    ).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText(content)).toHaveCount(0);
    await shot(page, testInfo, 'memory-empty');

    await finishRuntime(runtime, testInfo);
  });

  test('another tenant never sees the entry', async ({ context, page }, testInfo) => {
    const owner = await registerAccount('pw_mem_owner');
    const marker = `pw-memory-iso-${crypto.randomBytes(4).toString('hex')}`;
    const content = `Tenant-private memory entry ${marker}`;
    await seedMemoryEntry(owner.accessToken, content, 'semantic');

    await sessionOutsideTrace(context, backendUrl, 'pw_mem_other');
    const runtime = observeRuntime(page);

    await page.goto('/app/memory');
    await expect(
      page.getByRole('heading', { name: 'Memory', exact: true }),
    ).toBeVisible({ timeout: 15_000 });
    await expect(
      page.getByRole('heading', { name: 'No memory entries found' }),
    ).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText(content)).toHaveCount(0);

    await finishRuntime(runtime, testInfo);
  });
});
