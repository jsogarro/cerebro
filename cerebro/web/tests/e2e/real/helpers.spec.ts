import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { expect, test, type Response } from '@playwright/test';
import { recordAuthResponseTokens } from './helpers';

function fakeLoginResponse(status: number, body: unknown): Response {
  return {
    status: () => status,
    json: async () => body,
  } as unknown as Response;
}

test.describe('real-backend helper contracts', () => {
  test('recordAuthResponseTokens registers both access and refresh tokens', async () => {
    const previousDir = process.env.E2E_NEEDLES_DIR;
    const needlesDir = mkdtempSync(path.join(os.tmpdir(), 'pw-needles-'));
    process.env.E2E_NEEDLES_DIR = needlesDir;
    try {
      const response = fakeLoginResponse(200, {
        tokens: {
          access_token: 'ui-login-access-token-sample',
          refresh_token: 'ui-login-refresh-token-sample',
        },
      });

      const tokens = await recordAuthResponseTokens(response);
      expect(tokens).toEqual({
        accessToken: 'ui-login-access-token-sample',
        refreshToken: 'ui-login-refresh-token-sample',
      });

      const needles = readFileSync(path.join(needlesDir, 'playwright.txt'), 'utf-8')
        .trim()
        .split('\n');
      expect(needles).toEqual([
        'ui-login-access-token-sample',
        'ui-login-refresh-token-sample',
      ]);
    } finally {
      if (previousDir === undefined) {
        delete process.env.E2E_NEEDLES_DIR;
      } else {
        process.env.E2E_NEEDLES_DIR = previousDir;
      }
      rmSync(needlesDir, { recursive: true, force: true });
    }
  });

  test('recordAuthResponseTokens rejects when refresh_token is missing', async () => {
    const response = fakeLoginResponse(200, {
      tokens: {
        access_token: 'ui-login-access-only',
      },
    });

    await expect(recordAuthResponseTokens(response)).rejects.toThrow(
      /refresh_token/i,
    );
  });
});
