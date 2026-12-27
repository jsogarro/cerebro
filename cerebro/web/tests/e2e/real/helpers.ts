import crypto from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';
import {
  expect,
  test,
  type BrowserContext,
  type Page,
  type Response,
  type TestInfo,
} from '@playwright/test';

const THIS_DIR = path.dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = path.resolve(THIS_DIR, '../../..');
const REPO_ROOT = path.resolve(THIS_DIR, '../../../../..');
const SCREENSHOTS_DIR = path.join(WEB_ROOT, 'test-results', 'real-backend', 'screenshots');
const BASE32_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ234567';

export const SIGNED_OUT = { cookies: [], origins: [] };
export const realBackendEnabled = process.env.PLAYWRIGHT_REAL_BACKEND === '1';
export const backendUrl =
  process.env.PLAYWRIGHT_BACKEND_URL ??
  process.env.VITE_API_URL ??
  'http://127.0.0.1:8000';

let cachedControlToken: string | null = null;

export function skipUnlessRealBackend(): void {
  test.skip(
    !realBackendEnabled,
    'Set PLAYWRIGHT_REAL_BACKEND=1 to run real-backend Playwright specs.',
  );
}

export function controlToken(): string {
  if (cachedControlToken !== null) return cachedControlToken;

  const envToken = process.env.E2E_CONTROL_TOKEN?.trim();
  if (envToken) {
    cachedControlToken = envToken;
    return cachedControlToken;
  }

  const tokenFile =
    process.env.E2E_CONTROL_TOKEN_FILE?.trim() ||
    path.join(REPO_ROOT, '.e2e-run', 'token');
  if (existsSync(tokenFile)) {
    const fileToken = readFileSync(tokenFile, 'utf-8').trim();
    if (fileToken) {
      cachedControlToken = fileToken;
      return cachedControlToken;
    }
  }

  throw new Error(
    `E2E control token unavailable: E2E_CONTROL_TOKEN is unset and ${tokenFile} does not exist or is empty`,
  );
}

export function controlHeaders(): Record<string, string> {
  return { 'X-E2E-Control-Token': controlToken() };
}

export function recordSecret(value: string): void {
  const needlesDir = process.env.E2E_NEEDLES_DIR?.trim();
  if (!needlesDir || !value) return;
  mkdirSync(needlesDir, { recursive: true });
  appendFileSync(path.join(needlesDir, 'playwright.txt'), `${value}\n`, 'utf-8');
}

function decodeBase32(input: string): Buffer {
  const cleaned = input.toUpperCase().replace(/[\s=]+/g, '');
  let bits = 0;
  let value = 0;
  const bytes: number[] = [];

  for (const ch of cleaned) {
    const idx = BASE32_ALPHABET.indexOf(ch);
    if (idx === -1) throw new Error(`Invalid base32 character in TOTP secret: ${ch}`);
    value = (value << 5) | idx;
    bits += 5;
    if (bits >= 8) {
      bits -= 8;
      bytes.push((value >>> bits) & 0xff);
    }
  }
  return Buffer.from(bytes);
}

export function totp(
  secretBase32: string,
  step = Math.floor(Date.now() / 30_000),
): string {
  const key = decodeBase32(secretBase32);
  const counter = Buffer.alloc(8);
  counter.writeBigUInt64BE(BigInt(step), 0);
  const digest = crypto.createHmac('sha1', key).update(counter).digest();
  const offset = digest[digest.length - 1] & 0x0f;
  const binary =
    ((digest[offset] & 0x7f) << 24) |
    ((digest[offset + 1] & 0xff) << 16) |
    ((digest[offset + 2] & 0xff) << 8) |
    (digest[offset + 3] & 0xff);
  return String(binary % 1_000_000).padStart(6, '0');
}

export async function shot(
  page: Page,
  testInfo: TestInfo,
  name: string,
): Promise<string> {
  mkdirSync(SCREENSHOTS_DIR, { recursive: true });
  const targetPath = path.join(SCREENSHOTS_DIR, `${name}.png`);
  await page.screenshot({
    path: targetPath,
    fullPage: true,
    mask: [
      page.locator('#login-password'),
      page.locator('#login-totp'),
      page.locator('input[type="password"]'),
    ],
  });
  await testInfo.attach(`screenshot-${name}`, {
    path: targetPath,
    contentType: 'image/png',
  });
  // The packager publishes a screenshot only when the owning spec recorded its digest inline.
  await testInfo.attach(`screenshot-receipt:${name}`, {
    body: JSON.stringify({
      name: `${name}.png`,
      sha256: crypto.createHash('sha256').update(readFileSync(targetPath)).digest('hex'),
    }),
    contentType: 'application/json',
  });
  return targetPath;
}

export interface RealAccount {
  email: string;
  username: string;
  password: string;
  userId: string;
  organizationId: string;
  accessToken: string;
  refreshToken: string | null;
}

interface AuthResponseBody {
  user: { id: string; email: string };
  tokens: { access_token: string; refresh_token?: string | null };
}

function decodeJwtOrganizationId(token: string): string {
  const payload = token.split('.')[1];
  if (!payload) throw new Error('JWT access token is missing its payload segment');
  const normalized = payload.replace(/-/g, '+').replace(/_/g, '/');
  const padded = normalized + '='.repeat((4 - (normalized.length % 4)) % 4);
  const claims = JSON.parse(Buffer.from(padded, 'base64').toString('utf-8')) as {
    organization_id?: unknown;
  };
  if (typeof claims.organization_id !== 'string' || !claims.organization_id) {
    throw new Error('JWT access token does not include an organization_id claim');
  }
  return claims.organization_id;
}

export function buildRegistrationPassword(): string {
  // Interleave hex chars with 'x' (non-adjacent to [0-9a-f] in ASCII) so backend
  // sequential, repeating, and common-pattern checks cannot reject generated passwords.
  const interleaved = [...crypto.randomBytes(4).toString('hex')].join('x');
  return `RealPw9!${interleaved}`;
}

export async function registerAccount(
  prefix: string,
  targetBackendUrl = backendUrl,
): Promise<RealAccount> {
  const suffix = crypto.randomBytes(4).toString('hex');
  const email = `${prefix}_${suffix}@example.com`;
  const username = `${prefix}_${suffix}`;
  const password = buildRegistrationPassword();
  recordSecret(password);

  const response = await fetch(`${targetBackendUrl}/api/v1/auth/register`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      email,
      username,
      password,
      confirm_password: password,
      accept_terms: true,
    }),
  });
  if (response.status !== 201) {
    throw new Error(
      `POST ${targetBackendUrl}/api/v1/auth/register failed (${response.status}): ${await response.text()}`,
    );
  }
  const body = (await response.json()) as AuthResponseBody;
  const accessToken = body.tokens.access_token;
  const refreshToken = body.tokens.refresh_token ?? null;
  recordSecret(accessToken);
  if (refreshToken) recordSecret(refreshToken);

  return {
    email: body.user.email,
    username,
    password,
    userId: body.user.id,
    organizationId: decodeJwtOrganizationId(accessToken),
    accessToken,
    refreshToken,
  };
}

export async function submitSignInForm(page: Page): Promise<Response> {
  const [response] = await Promise.all([
    page.waitForResponse(
      (resp) =>
        resp.request().method() === 'POST' &&
        new URL(resp.url()).pathname === '/api/v1/auth/login',
    ),
    page.getByRole('button', { name: 'Sign in' }).click(),
  ]);
  return response;
}

export async function signInThroughUi(
  page: Page,
  email: string,
  password: string,
): Promise<Response> {
  await page.getByLabel('Email').fill(email);
  await page.getByLabel('Password').fill(password);
  return submitSignInForm(page);
}

export async function recordAuthResponseTokens(response: Response): Promise<{
  accessToken: string;
  refreshToken: string;
}> {
  expect(response.status(), 'UI login response status').toBe(200);
  const body = (await response.json()) as Partial<AuthResponseBody>;
  const accessToken = body.tokens?.access_token ?? '';
  const refreshToken = body.tokens?.refresh_token ?? '';
  expect(accessToken, 'UI login response access_token').toBeTruthy();
  expect(refreshToken, 'UI login response refresh_token').toBeTruthy();
  recordSecret(accessToken);
  recordSecret(refreshToken);
  return { accessToken, refreshToken };
}

export async function sessionOutsideTrace(
  context: BrowserContext,
  targetBackendUrl = backendUrl,
  prefix = 'pw',
): Promise<RealAccount> {
  // Use Node's global fetch (never Playwright's request fixture) so auth calls never enter trace.zip.
  const registered = await registerAccount(prefix, targetBackendUrl);

  const loginResponse = await fetch(`${targetBackendUrl}/api/v1/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email: registered.email, password: registered.password }),
  });
  if (loginResponse.status !== 200) {
    throw new Error(
      `POST ${targetBackendUrl}/api/v1/auth/login failed (${loginResponse.status}): ${await loginResponse.text()}`,
    );
  }
  const loginBody = (await loginResponse.json()) as AuthResponseBody;
  const accessToken = loginBody.tokens.access_token;
  const refreshToken = loginBody.tokens.refresh_token ?? null;
  recordSecret(accessToken);
  if (refreshToken) recordSecret(refreshToken);

  await context.addInitScript((token: string) => {
    window.localStorage.setItem('cerebro.access_token', token);
  }, accessToken);

  return {
    ...registered,
    accessToken,
    refreshToken,
    organizationId: decodeJwtOrganizationId(accessToken),
  };
}

export async function seedCost(
  body: { organization_id: string; run_id: string; cost_usd: string },
  targetBackendUrl = backendUrl,
): Promise<void> {
  const response = await fetch(`${targetBackendUrl}/__e2e__/seed-cost`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...controlHeaders() },
    body: JSON.stringify(body),
  });
  if (response.status !== 201) {
    throw new Error(
      `POST ${targetBackendUrl}/__e2e__/seed-cost failed (${response.status}): ${await response.text()}`,
    );
  }
}

export async function assertFixtureBackend(targetBackendUrl = backendUrl): Promise<void> {
  const response = await fetch(`${targetBackendUrl}/_e2e/fixture-status`);
  expect(response.status, `${targetBackendUrl}/_e2e/fixture-status status`).toBe(200);
  expect(await response.json()).toEqual({
    fixture_providers: true,
    provider_mode: 'fixture',
  });
}
