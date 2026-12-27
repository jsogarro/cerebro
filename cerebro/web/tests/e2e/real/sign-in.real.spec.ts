import { expect, test } from '@playwright/test';
import { finishRuntime, observeRuntime } from '../helpers/runtime-observer';
import {
  backendUrl,
  recordSecret,
  registerAccount,
  shot,
  SIGNED_OUT,
  signInThroughUi,
  skipUnlessRealBackend,
  totp,
} from './helpers';

test.use({ trace: 'off' });

test.describe('real-backend sign-in', () => {
  test.use({ storageState: SIGNED_OUT });
  skipUnlessRealBackend();

  test('password sign-in lands on the workflow catalogue', async ({ page }, testInfo) => {
    const runtime = observeRuntime(page);
    const account = await registerAccount('pw_signin');

    await page.goto('/app/workflows');
    await expect(page).toHaveURL(/\/login$/);

    await signInThroughUi(page, account.email, account.password);
    await expect(page).toHaveURL(/\/app\/workflows$/, { timeout: 15_000 });
    await expect(
      page.getByRole('heading', { name: 'Workflow catalog', exact: true }),
    ).toBeVisible({ timeout: 15_000 });

    const token = await page.evaluate(() =>
      window.localStorage.getItem('cerebro.access_token'),
    );
    expect(token, 'access token stored after password sign-in').toBeTruthy();
    if (!token) throw new Error('access token missing after password sign-in');
    recordSecret(token);

    await shot(page, testInfo, 'sign-in-success');
    await finishRuntime(runtime, testInfo);
  });

  test('a wrong password shows an error and stores no token', async ({ page }, testInfo) => {
    const runtime = observeRuntime(page, [
      { method: 'POST', path: '/api/v1/auth/login', status: 401 },
    ]);
    const account = await registerAccount('pw_wrongpw');
    const wrongPassword = `${account.password}Wrong`;
    recordSecret(wrongPassword);

    await page.goto('/login');
    await signInThroughUi(page, account.email, wrongPassword);

    await expect(page.getByRole('alert')).toContainText(/Invalid email or password/i, {
      timeout: 15_000,
    });
    await expect(page).toHaveURL(/\/login$/);
    expect(
      await page.evaluate(() => window.localStorage.getItem('cerebro.access_token')),
    ).toBeNull();

    await shot(page, testInfo, 'sign-in-rejected');
    await finishRuntime(runtime, testInfo, ['POST /api/v1/auth/login — 401']);
  });

  test('TOTP sign-in requires and accepts a code', async ({ page, request }, testInfo) => {
    const runtime = observeRuntime(page, [
      { method: 'POST', path: '/api/v1/auth/login', status: 401 },
    ]);
    const account = await registerAccount('pw_totp');
    const authHeaders = { Authorization: `Bearer ${account.accessToken}` };

    const enrollResponse = await request.post(`${backendUrl}/api/v1/auth/mfa/enroll`, {
      headers: authHeaders,
      data: { current_password: account.password },
    });
    expect(enrollResponse.status(), 'MFA enrollment status').toBe(200);
    const enrollBody = (await enrollResponse.json()) as { secret: string };
    const seed = enrollBody.secret;
    expect(seed).toBeTruthy();
    recordSecret(seed);

    const enrollStep = Math.floor(Date.now() / 30_000) - 1;
    const verifyResponse = await request.post(`${backendUrl}/api/v1/auth/mfa/verify`, {
      headers: authHeaders,
      data: { code: totp(seed, enrollStep) },
    });
    expect(verifyResponse.status(), 'MFA verification status').toBe(200);
    const verifyBody = (await verifyResponse.json()) as { recovery_codes: string[] };
    expect(verifyBody.recovery_codes.length).toBeGreaterThan(0);
    for (const recoveryCode of verifyBody.recovery_codes) {
      recordSecret(recoveryCode);
    }

    // First sign-in attempt without a code must prompt for the second factor.
    await page.goto('/login');
    await signInThroughUi(page, account.email, account.password);

    await expect(page.getByRole('alert')).toContainText(/MFA/i, { timeout: 15_000 });
    const totpInput = page.getByLabel(/Authenticator or recovery code/i);
    await expect(totpInput).toHaveAttribute('required', '');
    await shot(page, testInfo, 'totp-challenge');

    // Submit the current TOTP step (strictly newer than enrollStep) to complete sign-in.
    const loginStep = Math.max(Math.floor(Date.now() / 30_000), enrollStep + 1);
    const loginCode = totp(seed, loginStep);
    await totpInput.fill(loginCode);
    await page.getByRole('button', { name: 'Sign in' }).click();

    await expect(page).toHaveURL(/\/app\/workflows$/, { timeout: 15_000 });
    const token = await page.evaluate(() =>
      window.localStorage.getItem('cerebro.access_token'),
    );
    expect(token, 'access token stored after TOTP sign-in').toBeTruthy();
    if (!token) throw new Error('access token missing after TOTP sign-in');
    recordSecret(token);
    await shot(page, testInfo, 'totp-success');

    // Replaying the same TOTP code on a second sign-in must be refused.
    await page.evaluate(() => window.localStorage.removeItem('cerebro.access_token'));
    await page.goto('/login');
    await page.getByLabel('Email').fill(account.email);
    await page.getByLabel('Password').fill(account.password);
    await page.getByLabel(/Authenticator or recovery code/i).fill(loginCode);
    await page.getByRole('button', { name: 'Sign in' }).click();

    await expect(page.getByRole('alert')).toContainText(/MFA/i, { timeout: 15_000 });
    await expect(page).toHaveURL(/\/login$/);
    expect(
      await page.evaluate(() => window.localStorage.getItem('cerebro.access_token')),
    ).toBeNull();

    await finishRuntime(runtime, testInfo, [
      'POST /api/v1/auth/login — 401',
      'POST /api/v1/auth/login — 401',
    ]);
  });
});
