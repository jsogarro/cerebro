import { expect, test } from '@playwright/test';
import { finishRuntime, observeRuntime } from '../helpers/runtime-observer';

test.describe('runtime observer contract', () => {
  test('finishRuntime rejects when a declared 401 is never observed', async ({
    page,
  }, testInfo) => {
    const runtime = observeRuntime(page, [
      { method: 'POST', path: '/api/v1/auth/login', status: 401 },
    ]);

    await expect(
      finishRuntime(runtime, testInfo, ['POST /api/v1/auth/login — 401']),
    ).rejects.toThrow(/POST \/api\/v1\/auth\/login — 401/);

    const evidenceAttachment = testInfo.attachments.find(
      (attachment) => attachment.name === 'runtime-evidence',
    );
    expect(evidenceAttachment?.contentType).toBe('application/json');
  });
});
