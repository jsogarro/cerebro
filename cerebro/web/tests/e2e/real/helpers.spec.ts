import crypto from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { expect, test, type Response } from '@playwright/test';
import { buildRegistrationPassword, recordAuthResponseTokens, shot } from './helpers';

const ASCII_PUNCTUATION = '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~';
const COMMON_PASSWORD_PATTERNS = [
  '123456',
  'password',
  'qwerty',
  'abc123',
  '111111',
  '123123',
  'admin',
  'letmein',
] as const;

function hasSequentialChars(password: string): boolean {
  for (let i = 0; i <= password.length - 3; i += 1) {
    const a = password.codePointAt(i) ?? -1;
    const b = password.codePointAt(i + 1) ?? -1;
    const c = password.codePointAt(i + 2) ?? -1;
    if ((b === a + 1 && c === b + 1) || (b === a - 1 && c === b - 1)) {
      return true;
    }
  }
  return false;
}

function hasRepeatingChars(password: string): boolean {
  for (let i = 0; i <= password.length - 3; i += 1) {
    if (password[i] === password[i + 1] && password[i + 1] === password[i + 2]) {
      return true;
    }
  }
  return false;
}

const PASSWORD_POLICY_CHECKS: readonly {
  label: string;
  passes: (password: string) => boolean;
}[] = [
  { label: 'length >= 12', passes: (pw) => pw.length >= 12 },
  { label: 'uppercase', passes: (pw) => /[A-Z]/.test(pw) },
  { label: 'lowercase', passes: (pw) => /[a-z]/.test(pw) },
  { label: 'digit', passes: (pw) => /\d/.test(pw) },
  {
    label: 'special',
    passes: (pw) => [...pw].some((ch) => ASCII_PUNCTUATION.includes(ch)),
  },
  { label: 'no sequential run', passes: (pw) => !hasSequentialChars(pw) },
  { label: 'no repeating run', passes: (pw) => !hasRepeatingChars(pw) },
  {
    label: 'no common pattern',
    passes: (pw) => {
      const lower = pw.toLowerCase();
      return !COMMON_PASSWORD_PATTERNS.some((pattern) => lower.includes(pattern));
    },
  },
];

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

  test('shot attaches a receipt carrying the digest of the file it wrote', async ({
    page,
  }, testInfo) => {
    await page.setContent('<p>receipt probe</p>');
    const name = `receipt-probe-${crypto.randomBytes(4).toString('hex')}`;
    const written = await shot(page, testInfo, name);
    try {
      const receipt = testInfo.attachments.find(
        (attachment) => attachment.name === `screenshot-receipt:${name}`,
      );
      expect(receipt?.contentType).toBe('application/json');
      expect(JSON.parse(receipt?.body?.toString('utf-8') ?? 'null')).toEqual({
        name: `${name}.png`,
        sha256: crypto.createHash('sha256').update(readFileSync(written)).digest('hex'),
      });
    } finally {
      rmSync(written, { force: true });
      expect(existsSync(written)).toBe(false);
    }
  });

  test('buildRegistrationPassword satisfies backend password policy across 5,000 samples', () => {
    const violations: string[] = [];

    for (let i = 0; i < 5000; i += 1) {
      const password = buildRegistrationPassword();
      for (const check of PASSWORD_POLICY_CHECKS) {
        if (!check.passes(password)) {
          violations.push(`${check.label}: ${password}`);
        }
      }
    }

    expect(violations).toEqual([]);
  });
});
