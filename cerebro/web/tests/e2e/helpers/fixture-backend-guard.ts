import { expect, type APIRequestContext } from '@playwright/test';

export async function assertFixtureProviderBackend(
  backend: APIRequestContext,
  backendUrl: string,
): Promise<void> {
  const response = await backend.get('/_e2e/fixture-status', { timeout: 10_000 });
  expect(
    response.status(),
    `Refusing to submit runs: ${backendUrl}/_e2e/fixture-status did not confirm fixture-provider mode (status ${response.status()}).`,
  ).toBe(200);
  const body = (await response.json()) as {
    fixture_providers?: unknown;
    provider_mode?: unknown;
  };
  expect(
    body,
    `Refusing to submit runs: ${backendUrl}/_e2e/fixture-status did not report active fixture providers.`,
  ).toEqual({
    fixture_providers: true,
    provider_mode: 'fixture',
  });
}
