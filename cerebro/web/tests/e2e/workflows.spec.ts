import http from 'node:http';
import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';
import { assertFixtureProviderBackend } from './helpers/fixture-backend-guard';
import { installWorkflowsContractApi } from './helpers/workbench-contract-api';

test.describe('workflow discovery and controlled start', () => {
  test('presents catalog outcome, version, requirements, limits, and unavailable values', async ({
    page,
  }) => {
    await installWorkflowsContractApi(page);
    await page.goto('/app/workflows');

    const workflow = page.getByRole('article', { name: 'Comparative Research Brief' });
    await expect(workflow).toContainText('version 1.0.0');
    await expect(workflow).toContainText('Experimental');
    await expect(workflow).toContainText('Live');
    await expect(workflow).toContainText('Input: objective');
    await expect(workflow).toContainText('Research Brief');
    await expect(workflow).toContainText('No catalog result reported');
    await expect(workflow).toContainText('Not available');

    await expect(page.getByRole('heading', { name: 'Start a live research run' })).toBeVisible();
    await expect(page.getByLabel('Fixed objective')).toHaveValue(/ST-GNNs/);
    await expect(page.getByLabel('Approved source pack')).toHaveValue(
      'golden-run.corporate-revenue-stgnn-viability.v1',
    );
    await expect(page.getByRole('heading', { name: 'Ready to submit' })).toBeVisible();
    await expect(page.getByText('Ready — Model-call budget')).toBeVisible();
    await expect(page.getByLabel('Time limit')).toHaveCount(0);
    await expect(page.getByLabel('Execution mode')).toHaveCount(0);
    await expect(page.getByText('Fixture context')).toHaveCount(0);
    await expect(page.getByText(/Hard (run )?budget/i)).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Start live run' })).toBeEnabled();
  });

  test('allows live-only workflows to submit without fixture support', async ({
    page,
  }) => {
    await installWorkflowsContractApi(page, { catalog: 'blocked' });
    await page.goto('/app/workflows');

    await expect(page.getByRole('heading', { name: 'Ready to submit' })).toBeVisible();
    await expect(page.getByText('Blocked — Fixture execution')).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Start live run' })).toBeEnabled();

    const createRequest = page.waitForRequest(
      (request) =>
        request.method() === 'POST' && new URL(request.url()).pathname === '/api/v1/runs',
    );
    await page.getByRole('button', { name: 'Start live run' }).click();
    const request = await createRequest;
    expect(request.postDataJSON()).toMatchObject({
      workflow_id: 'comparative-research-live-only',
      dry_run: false,
      budget: { max_cost_usd: '1.00' },
    });
    await expect(page).toHaveURL(/\/app\/runs\/run-controlled-fixture-001$/);
    await expect(page.getByText('Live', { exact: true }).first()).toBeVisible();
  });

  test('blocks the pinned corpus for a different immutable workflow version', async ({ page }) => {
    await installWorkflowsContractApi(page, { catalog: 'incompatible-fixture' });
    await page.goto('/app/workflows');

    const priorVersion = page.getByRole('article', {
      name: 'Comparative Research Brief — prior fixture version',
    });
    await priorVersion.getByRole('button', { name: 'Configure controlled run' }).click();
    await expect(priorVersion.getByRole('button', { name: 'Selected for preflight' })).toBeVisible();
    await expect(
      page
        .getByRole('article', { name: 'Comparative Research Brief', exact: true })
        .getByRole('button', { name: 'Configure controlled run' }),
    ).toBeVisible();
    await expect(page.getByText('Blocked — Canonical workflow version')).toBeVisible();
    await expect(page.getByText(/requires comparative-research\.corporate-revenue-stgnn@1\.0\.0/)).toBeVisible();
    await expect(page.getByText('Blocked — Approved source pack')).toBeVisible();
    await expect(page.getByRole('button', { name: 'Resolve blocked checks' })).toBeDisabled();
  });

  test('offers local retry when the workflow service is unavailable without substituting data', async ({
    page,
  }) => {
    await installWorkflowsContractApi(page, { catalog: 'unavailable-once' });
    await page.goto('/app/workflows');

    await expect(page.getByRole('heading', { name: 'Workflow service is unavailable' })).toBeVisible();
    await expect(page.getByText('No workflow or run data has been substituted.')).toBeVisible();
    await expect(page.getByText('API Error')).toHaveCount(0);

    await page.getByRole('button', { name: 'Retry workflow service' }).click();
    await expect(page.getByRole('heading', { name: 'Comparative Research Brief' })).toBeVisible();
  });

  test('shows submission progress and navigates only to the returned run identifier', async ({
    page,
  }) => {
    const contractApi = await installWorkflowsContractApi(page, {
      createRun: 'delayed-success',
    });
    await page.goto('/app/workflows');

    const createRequest = page.waitForRequest(
      (request) =>
        request.method() === 'POST' && new URL(request.url()).pathname === '/api/v1/runs',
    );
    await page.getByRole('button', { name: 'Start live run' }).click();
    const request = await createRequest;
    await expect(page.getByRole('button', { name: 'Submitting live run…' })).toBeDisabled();
    await expect(page.getByRole('button', { name: 'Selected for preflight' })).toBeDisabled();
    await expect(page.getByLabel('Cost limit')).toBeDisabled();
    expect(request.headers()['idempotency-key']).toBeTruthy();
    expect(request.postDataJSON()).toEqual({
      workflow_id: 'comparative-research.corporate-revenue-stgnn',
      workflow_version: '1.0.0',
      objective:
        'Assess whether spatiotemporal graph neural networks (ST-GNNs) are viable for predicting corporate revenue, using only the approved source corpus.',
      inputs: {
        source_pack_id: 'golden-run.corporate-revenue-stgnn-viability.v1',
        source_count: 5,
      },
      dry_run: false,
      budget: {
        max_cost_usd: '1.00',
      },
    });
    contractApi.releaseCreateRun();
    await expect(page).toHaveURL(/\/app\/runs\/run-controlled-fixture-001$/);
    await expect(page.getByText('Live', { exact: true }).first()).toBeVisible();
  });

  test('does not navigate when run creation omits a normalized run identifier', async ({ page }) => {
    await installWorkflowsContractApi(page, { createRun: 'malformed-success' });
    await page.goto('/app/workflows');

    await page.getByRole('button', { name: 'Start live run' }).click();

    await expect(page.getByRole('alert').filter({ hasText: 'Run was not created' })).toBeVisible();
    await expect(page).toHaveURL(/\/app\/workflows$/);
    await expect(page.getByText('API Error')).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Start live run' })).toBeEnabled();
  });

  test('keeps submission failure in the preflight surface and permits retry', async ({ page }) => {
    await installWorkflowsContractApi(page, { createRun: 'failure' });
    await page.goto('/app/workflows');

    await page.getByRole('button', { name: 'Start live run' }).click();
    const alert = page.getByRole('alert', { name: '' }).filter({ hasText: 'Run submission failed' });
    await expect(alert).toContainText('contract fixture rejected this run submission');
    await expect(page.getByText('API Error')).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Start live run' })).toBeEnabled();
  });

  test('reuses the same idempotency key on retry of an unchanged submission and rotates it when inputs change', async ({
    page,
  }) => {
    const observedKeys: string[] = [];
    let attempt = 0;
    await page.route('**/api/v1/workflows', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          catalog_hash: '0'.repeat(64),
          workflows: [
            {
              workflow_id: 'research.idempotent-retry',
              workflow_version: '1',
              name: 'Retryable Live Workflow',
              description: 'Workflow used to verify idempotency key reuse on retry.',
              task_types: ['research'],
              input_schema: { type: 'object', properties: { objective: { type: 'string' } } },
              output_schema: { type: 'object' },
              routing_policy_id: 'research.retry.policy',
              supports_dry_run: false,
              max_cost_usd: '1.00',
            },
          ],
        }),
      });
    });
    await page.route('**/api/v1/runs**', async (route) => {
      const req = route.request();
      const path = new URL(req.url()).pathname.replace('/api/v1', '');
      if (req.method() === 'POST' && path === '/runs') {
        attempt += 1;
        observedKeys.push(req.headers()['idempotency-key'] ?? '');
        if (attempt === 1) {
          await route.fulfill({
            status: 503,
            contentType: 'application/json',
            body: JSON.stringify({ detail: 'Transient gateway failure.' }),
          });
          return;
        }
        if (attempt === 2) {
          await route.fulfill({
            status: 201,
            contentType: 'application/json',
            body: JSON.stringify({ status: 'pending', dry_run: false }),
          });
          return;
        }
        if (attempt === 3) {
          await route.fulfill({
            status: 503,
            contentType: 'application/json',
            body: JSON.stringify({ detail: 'Still failing before input edit.' }),
          });
          return;
        }
        await route.fulfill({
          status: 201,
          contentType: 'application/json',
          body: JSON.stringify({
            run_id: 'run-retry-ok-001',
            workflow_id: 'research.idempotent-retry',
            workflow_version: '1',
            objective: 'Summarize recent literature on sleep and memory.',
            inputs: {},
            dry_run: false,
            status: 'pending',
            created_at: '2026-12-24T00:00:00Z',
            started_at: null,
            updated_at: '2026-12-24T00:00:00Z',
            completed_at: null,
            provider_policy_snapshot: null,
            task_ids: [],
            artifact_ids: [],
            evidence_ids: [],
            evaluation_ids: [],
            warnings: [],
            failure_summary: null,
          }),
        });
        return;
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ items: [] }),
      });
    });

    await page.goto('/app/workflows');
    const startButton = page.getByRole('button', { name: 'Start live run' });

    // Attempt 1: 503 transient failure.
    await startButton.click();
    await expect(page.getByRole('alert').filter({ hasText: 'Run submission failed' })).toBeVisible();

    // Attempt 2: retry unchanged -> must reuse Attempt 1 key; returns malformed 201 (ambiguous outcome).
    await startButton.click();
    await expect(page.getByRole('alert').filter({ hasText: 'Run was not created' })).toBeVisible();

    // Attempt 3: retry unchanged again -> must still reuse Attempt 1 key.
    await startButton.click();
    await expect(page.getByRole('alert').filter({ hasText: 'Run submission failed' })).toBeVisible();

    // Edit budget -> new submission intent must rotate to a fresh idempotency key.
    await page.getByLabel('Cost limit').fill('0.50');
    await startButton.click();
    await expect(page).toHaveURL(/\/app\/runs\/run-retry-ok-001$/);

    expect(observedKeys).toHaveLength(4);
    expect(observedKeys[0]).toBeTruthy();
    expect(observedKeys[1]).toBe(observedKeys[0]);
    expect(observedKeys[2]).toBe(observedKeys[0]);
    expect(observedKeys[3]).toBeTruthy();
    expect(observedKeys[3]).not.toBe(observedKeys[0]);
  });

  test('exposes a single primary run CTA while the card control stays secondary', async ({
    page,
  }) => {
    await installWorkflowsContractApi(page);
    await page.goto('/app/workflows');

    // Exactly one primary/submit CTA on the page (the review's CTA-hierarchy fix).
    await expect(page.getByRole('button', { name: 'Start live run' })).toHaveCount(1);

    // The auto-selected card's control is present but must not be a competing filled primary.
    const control = page.getByRole('button', { name: 'Selected for preflight' });
    await expect(control).toBeVisible();
    await expect(control).not.toHaveClass(/bg-primary(?![\w-])/);
    await expect(control).not.toHaveClass(/workflow-card-action-selected/);
  });

  test('renders provenance chips for typical operation metrics without fabricating values', async ({
    page,
  }) => {
    await installWorkflowsContractApi(page);
    await page.goto('/app/workflows');

    const workflow = page.getByRole('article', { name: 'Comparative Research Brief' });
    // The canonical fixture reports every typical metric as unavailable — each renders an
    // "Unavailable" provenance chip, never a fabricated $0.00 / 0 ms.
    await expect(workflow.getByText('Unavailable', { exact: true })).toHaveCount(3);
    await expect(workflow.getByText('$0.00')).toHaveCount(0);
  });

  test('preflight checklist renders all four checks', async ({ page }) => {
    await installWorkflowsContractApi(page);
    await page.goto('/app/workflows');

    const preflight = page.locator('aside[aria-labelledby="preflight-heading"] ul > li');
    await expect(preflight).toHaveCount(4);
  });

  test('initializes model-call budget from fractional-cent catalog ceiling and submits a live run', async ({
    page,
  }) => {
    const fractionalWorkflow = {
      workflow_id: 'research.fractional-ceiling',
      workflow_version: '1',
      name: 'Fractional Ceiling Live Workflow',
      description: 'Live research workflow with a fractional-cent budget ceiling.',
      task_types: ['research'],
      input_schema: {
        type: 'object',
        properties: { objective: { type: 'string' } },
      },
      output_schema: { type: 'object' },
      routing_policy_id: 'research.fractional.policy',
      supports_dry_run: false,
      max_cost_usd: '0.125',
    };
    const createdLiveRun = {
      run_id: 'run-live-fractional-001',
      workflow_id: fractionalWorkflow.workflow_id,
      workflow_version: fractionalWorkflow.workflow_version,
      objective: 'Summarize recent literature on sleep and memory.',
      inputs: {},
      dry_run: false,
      status: 'pending',
      created_at: '2026-12-24T00:00:00Z',
      started_at: null,
      updated_at: '2026-12-24T00:00:00Z',
      completed_at: null,
      provider_policy_snapshot: null,
      task_ids: [],
      artifact_ids: [],
      evidence_ids: [],
      evaluation_ids: [],
      warnings: [],
      failure_summary: null,
    };

    await page.route('**/api/v1/workflows', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          catalog_hash: '0'.repeat(64),
          workflows: [fractionalWorkflow],
        }),
      });
    });
    await page.route('**/api/v1/runs**', async (route) => {
      const req = route.request();
      const path = new URL(req.url()).pathname.replace('/api/v1', '');
      if (req.method() === 'POST' && path === '/runs') {
        await route.fulfill({
          status: 201,
          contentType: 'application/json',
          body: JSON.stringify(createdLiveRun),
        });
        return;
      }
      if (req.method() === 'GET' && path === `/runs/${createdLiveRun.run_id}`) {
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify(createdLiveRun),
        });
        return;
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ items: [] }),
      });
    });

    await page.goto('/app/workflows');

    await expect(page.getByRole('heading', { name: 'Start a live research run' })).toBeVisible();
    await expect(page.getByText('Model-call budget').first()).toBeVisible();
    await expect(page.getByText(/Hard (run )?budget/i)).toHaveCount(0);
    await expect(page.getByLabel('Time limit')).toHaveCount(0);
    await expect(page.getByLabel('Execution mode')).toHaveCount(0);
    await expect(page.getByText(/no external provider credentials/i)).toHaveCount(0);
    await expect(page.getByText('Fixture context')).toHaveCount(0);

    const costInput = page.getByLabel('Cost limit');
    await expect(costInput).toHaveValue('0.125');
    expect(await costInput.evaluate((el: HTMLInputElement) => el.checkValidity())).toBe(true);

    const startButton = page.getByRole('button', { name: 'Start live run' });
    await expect(startButton).toBeEnabled();

    const createRequest = page.waitForRequest(
      (req) => req.method() === 'POST' && new URL(req.url()).pathname === '/api/v1/runs',
    );
    await startButton.click();
    const request = await createRequest;
    expect(request.postDataJSON()).toEqual({
      workflow_id: 'research.fractional-ceiling',
      workflow_version: '1',
      objective: 'Summarize recent literature on sleep and memory.',
      inputs: {},
      dry_run: false,
      budget: {
        max_cost_usd: '0.125',
      },
    });

    await expect(page).toHaveURL(/\/app\/runs\/run-live-fractional-001$/);
    await expect(page.getByText('Live', { exact: true }).first()).toBeVisible();
  });

  test('preserves high-precision decimal budget ceilings beyond JS float precision without rounding', async ({
    page,
  }) => {
    const highPrecisionCeiling = '0.124999999999999999';
    const workflow = {
      workflow_id: 'research.high-precision-ceiling',
      workflow_version: '1',
      name: 'High Precision Ceiling Workflow',
      description: 'Live workflow with a decimal ceiling beyond IEEE-754 double precision.',
      task_types: ['research'],
      input_schema: { type: 'object', properties: { objective: { type: 'string' } } },
      output_schema: { type: 'object' },
      routing_policy_id: 'research.precision.policy',
      supports_dry_run: false,
      max_cost_usd: highPrecisionCeiling,
    };
    const createdRun = {
      run_id: 'run-high-precision-001',
      workflow_id: workflow.workflow_id,
      workflow_version: workflow.workflow_version,
      objective: 'Summarize recent literature on sleep and memory.',
      inputs: {},
      dry_run: false,
      status: 'pending',
      created_at: '2026-12-24T00:00:00Z',
      started_at: null,
      updated_at: '2026-12-24T00:00:00Z',
      completed_at: null,
      provider_policy_snapshot: null,
      task_ids: [],
      artifact_ids: [],
      evidence_ids: [],
      evaluation_ids: [],
      warnings: [],
      failure_summary: null,
    };

    await page.route('**/api/v1/workflows', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ catalog_hash: '0'.repeat(64), workflows: [workflow] }),
      });
    });
    await page.route('**/api/v1/runs**', async (route) => {
      const req = route.request();
      const path = new URL(req.url()).pathname.replace('/api/v1', '');
      if (req.method() === 'POST' && path === '/runs') {
        await route.fulfill({
          status: 201,
          contentType: 'application/json',
          body: JSON.stringify(createdRun),
        });
        return;
      }
      if (req.method() === 'GET' && path === `/runs/${createdRun.run_id}`) {
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify(createdRun),
        });
        return;
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ items: [] }),
      });
    });

    await page.goto('/app/workflows');

    const costInput = page.getByLabel('Cost limit');
    await expect(costInput).toHaveValue(highPrecisionCeiling);

    // 0.125 exceeds 0.124999999999999999 even though JS Number() rounds both to 0.125.
    await costInput.fill('0.125');
    await expect(costInput).toHaveAttribute('aria-invalid', 'true');
    await expect(page.getByRole('button', { name: 'Resolve blocked checks' })).toBeDisabled();

    await costInput.fill(highPrecisionCeiling);
    await expect(costInput).toHaveAttribute('aria-invalid', 'false');

    const createRequest = page.waitForRequest(
      (req) => req.method() === 'POST' && new URL(req.url()).pathname === '/api/v1/runs',
    );
    await page.getByRole('button', { name: 'Start live run' }).click();
    const request = await createRequest;
    expect(request.postDataJSON()).toEqual({
      workflow_id: 'research.high-precision-ceiling',
      workflow_version: '1',
      objective: 'Summarize recent literature on sleep and memory.',
      inputs: {},
      dry_run: false,
      budget: {
        max_cost_usd: highPrecisionCeiling,
      },
    });
    await expect(page).toHaveURL(/\/app\/runs\/run-high-precision-001$/);
  });

  test('fails closed when verifying fixture-provider mode against a non-fixture backend', async ({
    playwright,
  }) => {
    let mode: 'not-found' | 'disabled' | 'live' | 'fixture' = 'not-found';
    const server = http.createServer((_req, res) => {
      res.setHeader('Content-Type', 'application/json');
      if (mode === 'not-found') {
        res.writeHead(404);
        res.end(JSON.stringify({ detail: 'Not Found' }));
        return;
      }
      if (mode === 'disabled') {
        res.writeHead(200);
        res.end(JSON.stringify({ fixture_providers: false, provider_mode: 'fixture' }));
        return;
      }
      if (mode === 'live') {
        res.writeHead(200);
        res.end(JSON.stringify({ fixture_providers: true, provider_mode: 'live' }));
        return;
      }
      res.writeHead(200);
      res.end(JSON.stringify({ fixture_providers: true, provider_mode: 'fixture' }));
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const address = server.address();
    const port = typeof address === 'object' && address !== null ? address.port : 0;
    const baseURL = `http://127.0.0.1:${port}`;
    const ctx = await playwright.request.newContext({ baseURL });
    try {
      await expect(assertFixtureProviderBackend(ctx, baseURL)).rejects.toThrow(/404/);
      mode = 'disabled';
      await expect(assertFixtureProviderBackend(ctx, baseURL)).rejects.toThrow();
      mode = 'live';
      await expect(assertFixtureProviderBackend(ctx, baseURL)).rejects.toThrow();
      mode = 'fixture';
      await assertFixtureProviderBackend(ctx, baseURL);
    } finally {
      await ctx.dispose();
      server.close();
    }
  });

  for (const viewport of [
    { name: 'desktop', width: 1280, height: 900 },
    { name: '390px', width: 390, height: 844 },
  ]) {
    test(`${viewport.name} workflow setup has no WCAG A/AA axe violations`, async ({ page }) => {
      await page.setViewportSize({ width: viewport.width, height: viewport.height });
      await installWorkflowsContractApi(page);
      await page.goto('/app/workflows');
      await expect(page.getByRole('heading', { name: 'Ready to submit' })).toBeVisible();

      const results = await new AxeBuilder({ page })
        .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
        .analyze();

      expect(results.violations).toEqual([]);
      if (viewport.width === 390) {
        const widths = await page.evaluate(() => ({
          document: document.documentElement.scrollWidth,
          viewport: document.documentElement.clientWidth,
        }));
        expect(widths.document).toBeLessThanOrEqual(widths.viewport);
      }
    });
  }
});
