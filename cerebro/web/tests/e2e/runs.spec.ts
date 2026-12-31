import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Locator, type Page } from '@playwright/test';
import { completedRunFixture } from './fixtures/workbench-contract-fixtures';
import {
  blockedWorkflowFixture,
  createdRunFixture,
} from './fixtures/workflows-contract-fixtures';
import { installRunsContractApi } from './helpers/runs-contract-api';
import { installWorkflowsContractApi } from './helpers/workbench-contract-api';

async function tabTo(page: Page, target: Locator, maxTabs = 150): Promise<void> {
  await expect(target).toBeVisible({ timeout: 15_000 });
  for (let step = 0; step < maxTabs; step += 1) {
    const direction = await target.evaluate((el) => {
      const active = document.activeElement;
      if (el === active) return 'focused';
      if (!active || active === document.body || active === document.documentElement) {
        return 'Tab';
      }
      return el.compareDocumentPosition(active) & Node.DOCUMENT_POSITION_FOLLOWING
        ? 'Shift+Tab'
        : 'Tab';
    });
    if (direction === 'focused') return;
    await page.keyboard.press(direction);
  }
  await expect(target).toBeFocused();
}

function makeBoundaryHistoryRun(num: number, status: 'running' | 'completed' = 'completed') {
  return {
    ...completedRunFixture,
    run_id: `run-boundary-${String(num).padStart(2, '0')}`,
    objective: `Boundary history run #${String(num).padStart(2, '0')}`,
    status,
    mode: 'live',
    dry_run: false,
    evaluation_delivery_state: 'disabled',
  };
}

test.describe('runs ledger and lifecycle observation', () => {
  test('scans every lifecycle with truthful metadata and cancellation eligibility', async ({
    page,
  }) => {
    await installRunsContractApi(page);
    await page.goto('/app/runs');

    for (const state of [
      'Pending',
      'Running',
      'Completed with warnings',
      'Failed',
      'Cancelled',
      'Completed',
      'Unknown state',
    ]) {
      await expect(page.getByText(new RegExp(`^${state}`)).filter({ visible: true }).first()).toBeVisible();
    }

    await expect(page.getByText('Fixture', { exact: true }).first()).toBeVisible();
    await expect(page.getByText('version 1.0.0-test').first()).toBeVisible();
    await expect(page.getByText('Not available').first()).toBeVisible();
    await expect(page.getByText('Unavailable').first()).toBeVisible();
    await expect(page.getByText(/1 evaluation record linked/).first()).toBeVisible();
    await expect(page.getByText(/\d+%/)).toHaveCount(0);

    const cancelButtons = page.getByRole('button', { name: 'Cancel run' });
    await expect(cancelButtons).toHaveCount(2);

    for (const objective of [
      'Inspect a completed fixture artifact and its linked evaluation.',
      'Reopen a partial fixture record with an unknown future lifecycle state.',
    ]) {
      await expect(page.getByRole('link', { name: `Open run: ${objective}` })).toHaveAttribute(
        'href',
        /\/app\/runs\/run-/,
      );
    }
  });

  test('shows a deterministic loading state', async ({ page }) => {
    const contractApi = await installRunsContractApi(page, { ledger: 'loading' });
    await page.goto('/app/runs');
    await expect(page.getByRole('heading', { name: 'Loading the run ledger' })).toBeVisible();
    contractApi.releaseLedger();
    await expect(page.getByText(/^Pending/).filter({ visible: true }).first()).toBeVisible();
  });

  test('shows an empty ledger without substituting runs', async ({ page }) => {
    await installRunsContractApi(page, { ledger: 'empty' });
    await page.goto('/app/runs');
    await expect(page.getByRole('heading', { name: 'No run history has been loaded' })).toBeVisible();
    await expect(page.getByRole('link', { name: /Open run/ })).toHaveCount(0);
  });

  test('surfaces a fully malformed ledger', async ({ page }) => {
    await installRunsContractApi(page, { ledger: 'malformed' });
    await page.goto('/app/runs');
    await expect(
      page.getByRole('heading', { name: 'The run ledger response could not be interpreted' }),
    ).toBeVisible();
    await expect(page.getByText(/run_id is missing or invalid/)).toBeVisible();
  });

  test('keeps valid partial records reopenable while identifying malformed peers', async ({
    page,
  }) => {
    await installRunsContractApi(page, { ledger: 'partial' });
    await page.goto('/app/runs');
    await expect(page.getByText('Some run fields could not be interpreted.')).toBeVisible();
    await expect(
      page.getByRole('link', {
        name: 'Open run: Keep this valid run reopenable when another ledger record is malformed.',
      }),
    ).toBeVisible();
  });

  test('offers route-local retry after backend unavailability', async ({ page }) => {
    await installRunsContractApi(page, { ledger: 'unavailable-once' });
    await page.goto('/app/runs');
    await expect(page.getByRole('heading', { name: 'Run ledger is unavailable' })).toBeVisible();
    await expect(page.getByText('No run history has been substituted.')).toBeVisible();
    await expect(page.getByText('API Error')).toHaveCount(0);
    await page.getByRole('button', { name: 'Retry run ledger' }).click();
    await expect(page.getByText(/^Pending/).filter({ visible: true }).first()).toBeVisible();
  });

  test('disables cancellation while pending and updates the row on success', async ({ page }) => {
    const contractApi = await installRunsContractApi(page, {
      cancellation: 'delayed-success',
    });
    await page.goto('/app/runs');

    const pendingRow = page.getByRole('row').filter({
      hasText: 'Await a controlled source pack before beginning fixture research.',
    });
    const runningRow = page.getByRole('row').filter({
      hasText: 'Observe reported task changes for an active fixture research run.',
    });
    await pendingRow.getByRole('button', { name: 'Cancel run' }).click();
    await expect(pendingRow.getByRole('button', { name: 'Cancelling…' })).toBeDisabled();
    await expect(runningRow.getByRole('button', { name: 'Cancel run' })).toBeDisabled();
    contractApi.releaseCancellation();
    await expect(pendingRow.getByText('Cancelled', { exact: true })).toBeVisible();
    await expect(pendingRow.getByRole('button', { name: 'Cancel run' })).toHaveCount(0);
    await expect(pendingRow.getByRole('link', { name: /Open run/ })).toBeVisible();
  });

  test('keeps cancellation failure local and permits retry', async ({ page }) => {
    await installRunsContractApi(page, { cancellation: 'failure' });
    await page.goto('/app/runs');

    const pendingRow = page.getByRole('row').filter({
      hasText: 'Await a controlled source pack before beginning fixture research.',
    });
    await pendingRow.getByRole('button', { name: 'Cancel run' }).click();
    await expect(pendingRow.getByRole('alert')).toContainText(
      'contract fixture rejected cancellation',
    );
    await expect(page.getByText('API Error')).toHaveCount(0);
    await expect(pendingRow.getByRole('button', { name: 'Cancel run' })).toBeEnabled();
    const ids = await page.locator('[id]').evaluateAll((elements) =>
      elements.map((element) => element.id),
    );
    expect(new Set(ids).size).toBe(ids.length);
  });

  test('reports a malformed cancellation success instead of silently accepting it', async ({
    page,
  }) => {
    await installRunsContractApi(page, { cancellation: 'malformed-success' });
    await page.goto('/app/runs');

    const pendingRow = page.getByRole('row').filter({
      hasText: 'Await a controlled source pack before beginning fixture research.',
    });
    await pendingRow.getByRole('button', { name: 'Cancel run' }).click();
    await expect(pendingRow.getByRole('alert')).toContainText(
      'cancellation response did not include an interpretable run',
    );
    await expect(pendingRow.getByRole('button', { name: 'Cancel run' })).toBeEnabled();
  });

  test('does not roll a confirmed cancellation back after a stale ledger read', async ({
    page,
  }) => {
    const contractApi = await installRunsContractApi(page, {
      cancellation: 'stale-ledger-after-success',
    });
    await page.goto('/app/runs');

    const pendingRow = page.getByRole('row').filter({
      hasText: 'Await a controlled source pack before beginning fixture research.',
    });
    await pendingRow.getByRole('button', { name: 'Cancel run' }).click();
    await expect(pendingRow.getByText('Cancelled', { exact: true })).toBeVisible();
    await expect
      .poll(contractApi.getLedgerRequests, { timeout: 5_000 })
      .toBeGreaterThanOrEqual(2);
    await expect(pendingRow.getByText('Cancelled', { exact: true })).toBeVisible();
    await expect(pendingRow.getByRole('button', { name: 'Cancel run' })).toHaveCount(0);
  });

  test('keeps a long cancellation failure associated and within 390px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await installRunsContractApi(page, { cancellation: 'failure-long-detail' });
    await page.goto('/app/runs');

    const pendingCard = page.getByRole('article', {
      name: 'Run: Await a controlled source pack before beginning fixture research.',
    });
    const cancelButton = pendingCard.getByRole('button', { name: 'Cancel run' });
    await cancelButton.click();

    const alert = pendingCard.getByRole('alert');
    await expect(alert).toContainText('CancellationFailure_');
    const alertId = await alert.getAttribute('id');
    expect(alertId).not.toBeNull();
    await expect(cancelButton).toHaveAttribute('aria-describedby', alertId!);

    const widths = await page.evaluate(() => ({
      document: document.documentElement.scrollWidth,
      viewport: document.documentElement.clientWidth,
    }));
    expect(widths.document).toBeLessThanOrEqual(widths.viewport);
  });

  for (const viewport of [
    { name: 'desktop', width: 1280, height: 900 },
    { name: '390px', width: 390, height: 844 },
  ]) {
    test(`${viewport.name} ledger has no WCAG A/AA axe violations or page overflow`, async ({
      page,
    }) => {
      await page.setViewportSize({ width: viewport.width, height: viewport.height });
      await installRunsContractApi(page);
      await page.goto('/app/runs');
      await expect(
        page
          .getByRole('link', {
            name: 'Open run: Inspect a completed fixture artifact and its linked evaluation.',
          })
          .filter({ visible: true }),
      ).toBeVisible();

      const results = await new AxeBuilder({ page })
        .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
        .analyze();
      expect(results.violations).toEqual([]);

      const widths = await page.evaluate(() => ({
        document: document.documentElement.scrollWidth,
        viewport: document.documentElement.clientWidth,
      }));
      expect(widths.document).toBeLessThanOrEqual(widths.viewport);

      if (viewport.width === 390) {
        const completedCard = page.getByRole('article', {
          name: 'Run: Inspect a completed fixture artifact and its linked evaluation.',
        });
        await expect(completedCard.getByText('Workflow / version')).toBeVisible();
        await expect(completedCard.getByText('Evaluation result')).toBeVisible();
        await expect(completedCard.getByText('Cost', { exact: true })).toBeVisible();
        await expect(completedCard.getByText('Fixture-derived').first()).toBeVisible();
        await expect(completedCard.getByRole('link', { name: /Open run/ })).toBeVisible();
      }
    });
  }
});

function baseDetailPayload(
  runId: string,
  overrides: Record<string, unknown> = {},
): Record<string, unknown> {
  return {
    run_id: runId,
    workflow_id: 'research.single-worker',
    workflow_version: '1.0.0',
    objective: 'Verify N8 cost summary, outcome, and evaluation delivery',
    status: 'completed',
    dry_run: false,
    inputs: { query: 'Verify N8 cost summary, outcome, and evaluation delivery' },
    created_at: '2026-12-30T23:59:50Z',
    updated_at: '2026-12-31T00:00:15Z',
    started_at: '2026-12-30T23:59:55Z',
    completed_at: '2026-12-31T00:00:15Z',
    ...overrides,
  };
}

function resolveRunsLedgerPage(
  cursor: string | null,
  state: {
    launchedRun: Record<string, unknown>;
    newerRuns: Record<string, unknown>[];
    requestedCursors: (string | null)[];
  },
): Record<string, unknown> | null {
  state.requestedCursors.push(cursor);
  if (cursor === null) {
    return { items: state.newerRuns, has_more: true, next_cursor: 'cursor-page-2' };
  }
  if (cursor === 'cursor-page-2') {
    return { items: [state.launchedRun], has_more: false, next_cursor: null };
  }
  return null;
}

function buildLaunchedRunGetResponses(
  launchedRunId: string,
  launchedRun: Record<string, unknown>,
): Map<string, Record<string, unknown>> {
  const emptyCollection = {
    run_id: launchedRunId,
    items: [],
    has_more: false,
    next_cursor: null,
  };
  return new Map<string, Record<string, unknown>>([
    [`/runs/${launchedRunId}`, launchedRun],
    [
      `/runs/${launchedRunId}/evaluations`,
      {
        run_id: launchedRunId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
        evaluation_delivery_state: 'disabled',
      },
    ],
    [`/runs/${launchedRunId}/tasks`, emptyCollection],
    [`/runs/${launchedRunId}/event-history`, emptyCollection],
    [`/runs/${launchedRunId}/artifacts`, emptyCollection],
    [`/runs/${launchedRunId}/evidence`, emptyCollection],
  ]);
}

async function installDetailRoutes(
  page: Parameters<typeof installRunsContractApi>[0],
  config: {
    runId: string;
    run: Record<string, unknown>;
    getEvaluations: () => Record<string, unknown>;
    onRunRequest?: () => void;
    onEvalRequest?: () => void;
  },
) {
  const emptyCollection = { run_id: config.runId, items: [], has_more: false, next_cursor: null };
  await page.route('**/api/v1/runs**', async (route) => {
    const path = new URL(route.request().url()).pathname.replace('/api/v1', '');
    if (path === `/runs/${config.runId}`) {
      config.onRunRequest?.();
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(config.run),
      });
      return;
    }
    if (path === `/runs/${config.runId}/evaluations`) {
      config.onEvalRequest?.();
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(config.getEvaluations()),
      });
      return;
    }
    if (
      path === `/runs/${config.runId}/tasks` ||
      path === `/runs/${config.runId}/event-history` ||
      path === `/runs/${config.runId}/artifacts` ||
      path === `/runs/${config.runId}/evidence`
    ) {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(emptyCollection),
      });
      return;
    }
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ items: [] }) });
  });
}

test.describe('run detail N8 cost, safe outcomes, delivery state, and polling', () => {

  test('renders N7 cost states distinctly and shows safe outcome recovery action', async ({
    page,
  }) => {
    const cases = [
      {
        id: 'run-cost-priced',
        cost: {
          status: 'known',
          total_cost_usd: '0.00125000',
          settled_known_cost_usd: '0.00125000',
          settled_known_tokens: 420,
          settled_unknown_reserved_cost_usd: '0.00000000',
          settled_unknown_reserved_tokens: 0,
          open_reserved_cost_usd: '0.00000000',
          open_reserved_tokens: 0,
          known_calls: 2,
          unknown_calls: 0,
          open_calls: 0,
          released_unsent_calls: 0,
          total_calls: 2,
        },
        expectedText: '$0.00125',
      },
      {
        id: 'run-cost-zero',
        cost: {
          status: 'known',
          total_cost_usd: '0.00000000',
          settled_known_cost_usd: '0.00000000',
          settled_known_tokens: 100,
          settled_unknown_reserved_cost_usd: '0.00000000',
          settled_unknown_reserved_tokens: 0,
          open_reserved_cost_usd: '0.00000000',
          open_reserved_tokens: 0,
          known_calls: 1,
          unknown_calls: 0,
          open_calls: 0,
          released_unsent_calls: 0,
          total_calls: 1,
        },
        expectedText: '$0.00 (recorded)',
      },
      {
        id: 'run-cost-pending',
        cost: {
          status: 'pending',
          total_cost_usd: null,
          settled_known_cost_usd: '0.00050000',
          settled_known_tokens: 80,
          settled_unknown_reserved_cost_usd: '0.00000000',
          settled_unknown_reserved_tokens: 0,
          open_reserved_cost_usd: '0.05000000',
          open_reserved_tokens: 1000,
          known_calls: 1,
          unknown_calls: 0,
          open_calls: 1,
          released_unsent_calls: 0,
          total_calls: 2,
        },
        expectedText: 'Pending settlement (open)',
      },
      {
        id: 'run-cost-unknown',
        cost: {
          status: 'unknown',
          total_cost_usd: null,
          settled_known_cost_usd: '0.00050000',
          settled_known_tokens: 80,
          settled_unknown_reserved_cost_usd: '0.02000000',
          settled_unknown_reserved_tokens: 500,
          open_reserved_cost_usd: '0.00000000',
          open_reserved_tokens: 0,
          known_calls: 1,
          unknown_calls: 1,
          open_calls: 0,
          released_unsent_calls: 0,
          total_calls: 2,
        },
        expectedText: 'Cost unknown',
      },
      {
        id: 'run-cost-absent',
        cost: {
          status: 'absent',
          total_cost_usd: null,
          settled_known_cost_usd: '0.00000000',
          settled_known_tokens: 0,
          settled_unknown_reserved_cost_usd: '0.00000000',
          settled_unknown_reserved_tokens: 0,
          open_reserved_cost_usd: '0.00000000',
          open_reserved_tokens: 0,
          known_calls: 0,
          unknown_calls: 0,
          open_calls: 0,
          released_unsent_calls: 1,
          total_calls: 1,
        },
        expectedText: 'No cost journal records',
      },
    ];

    for (const item of cases) {
      await page.unrouteAll({ behavior: 'ignoreErrors' });
      await installDetailRoutes(page, {
        runId: item.id,
        run: baseDetailPayload(item.id, {
          status: 'failed',
          terminal_outcome_code: 'BUDGET_EXCEEDED',
          evaluation_delivery_state: 'disabled',
          cost_summary: item.cost,
        }),
        getEvaluations: () => ({
          run_id: item.id,
          items: [],
          evaluator_states: [],
          claim_supports: [],
          evaluation_delivery_state: 'disabled',
        }),
      });
      await page.goto(`/app/runs/${item.id}`);
      await expect(page.getByText(item.expectedText, { exact: true })).toBeVisible();
      await expect(page.getByText('Budget limit reached')).toBeVisible();
      await expect(page.getByRole('button', { name: 'Adjust budget in Workflows' })).toBeVisible();
      await expect(page.getByText('Disabled · Unexamined')).toHaveCount(0);
    }
  });

  test('stops polling immediately when evaluation delivery is disabled', async ({ page }) => {
    await page.clock.install();
    let evalRequests = 0;
    const runId = 'run-eval-disabled';
    await installDetailRoutes(page, {
      runId,
      run: baseDetailPayload(runId, { evaluation_delivery_state: 'disabled' }),
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [
          {
            evaluator_id: 'claim_support',
            evaluator_version: '1.0.0',
            dimension: 'claim_support',
            status: 'not_attempted',
          },
        ],
        claim_supports: [],
        evaluation_delivery_state: 'disabled',
      }),
      onEvalRequest: () => {
        evalRequests += 1;
      },
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Disabled · Unexamined')).toBeVisible();
    const initialCount = evalRequests;
    await page.clock.runFor(60_000);
    expect(evalRequests).toBe(initialCount);
  });

  test('caps post-terminal queued evaluation polling at 6 rounds over 60s and allows manual refresh', async ({
    page,
  }) => {
    await page.clock.install();
    let evalRequests = 0;
    let settled = false;
    const runId = 'run-eval-queued';
    await installDetailRoutes(page, {
      runId,
      run: baseDetailPayload(runId, { evaluation_delivery_state: 'queued' }),
      getEvaluations: () =>
        settled
          ? {
              run_id: runId,
              items: [
                {
                  evaluation_id: 'eval-late-1',
                  run_id: runId,
                  evaluator_id: 'claim_support',
                  evaluator_version: '1.0.0',
                  method: 'deterministic',
                  status: 'passed',
                  severity: 'info',
                  explanation: 'Late verdict recorded.',
                },
              ],
              evaluator_states: [],
              claim_supports: [],
              evaluation_delivery_state: 'completed',
            }
          : {
              run_id: runId,
              items: [],
              evaluator_states: [
                {
                  evaluator_id: 'claim_support',
                  evaluator_version: '1.0.0',
                  dimension: 'claim_support',
                  status: 'not_attempted',
                },
              ],
              claim_supports: [],
              evaluation_delivery_state: 'queued',
            },
      onEvalRequest: () => {
        evalRequests += 1;
      },
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Queued', { exact: true })).toBeVisible();
    const initialCount = evalRequests;

    await page.clock.runFor(60_000);
    await expect(page.getByText('Queued · Auto-refresh paused')).toBeVisible();
    const afterWindowCount = evalRequests;
    expect(afterWindowCount - initialCount).toBeLessThanOrEqual(6);

    await page.clock.runFor(60_000);
    expect(evalRequests).toBe(afterWindowCount);

    settled = true;
    await page.getByRole('button', { name: 'Refresh evaluations' }).click();
    await expect(page.getByText('Late verdict recorded.')).toBeVisible();
  });

  test('keeps active running lifecycle polling past 61 seconds', async ({ page }) => {
    await page.clock.install();
    let runRequests = 0;
    const runId = 'run-active-61s';
    await installDetailRoutes(page, {
      runId,
      run: baseDetailPayload(runId, { status: 'running', completed_at: null }),
      getEvaluations: () => ({
        run_id: runId,
        items: [],
        evaluator_states: [],
        claim_supports: [],
        evaluation_delivery_state: 'queued',
      }),
      onRunRequest: () => {
        runRequests += 1;
      },
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Running', { exact: true }).first()).toBeVisible();
    await page.clock.runFor(60_000);
    const countAt60s = runRequests;
    await page.clock.runFor(3_000);
    expect(runRequests).toBeGreaterThan(countAt60s);
  });

  test('does not let stale running-phase disabled evaluations mask newer queued terminal run after failed transition refresh', async ({
    page,
  }) => {
    await page.clock.install();
    const runId = 'run-transition-stale-disabled';
    let phase: 'running' | 'completed-eval-failing' | 'completed-eval-settled' = 'running';
    let evalRequests = 0;

    await page.route('**/api/v1/runs**', async (route) => {
      const path = new URL(route.request().url()).pathname.replace('/api/v1', '');
      if (path === `/runs/${runId}`) {
        const body =
          phase === 'running'
            ? baseDetailPayload(runId, {
                status: 'running',
                completed_at: null,
                evaluation_delivery_state: 'disabled',
              })
            : baseDetailPayload(runId, {
                status: 'completed',
                evaluation_delivery_state: 'queued',
              });
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify(body),
        });
        return;
      }
      if (path === `/runs/${runId}/evaluations`) {
        evalRequests += 1;
        if (phase === 'running') {
          await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
              run_id: runId,
              items: [],
              evaluator_states: [],
              claim_supports: [],
              evaluation_delivery_state: 'disabled',
            }),
          });
          return;
        }
        if (phase === 'completed-eval-failing') {
          await route.fulfill({
            status: 503,
            contentType: 'application/json',
            body: JSON.stringify({
              error: {
                code: 'SERVICE_UNAVAILABLE',
                message: 'Evaluation service temporarily unavailable',
                details: {},
              },
            }),
          });
          return;
        }
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify({
            run_id: runId,
            items: [
              {
                evaluation_id: 'eval-after-transition-1',
                run_id: runId,
                evaluator_id: 'claim_support',
                evaluator_version: '1.0.0',
                method: 'deterministic',
                status: 'passed',
                severity: 'info',
                explanation: 'Recovered verdict after transition failure.',
              },
            ],
            evaluator_states: [],
            claim_supports: [],
            evaluation_delivery_state: 'completed',
          }),
        });
        return;
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ run_id: runId, items: [], has_more: false, next_cursor: null }),
      });
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Running', { exact: true }).first()).toBeVisible();
    await expect(page.getByText('Disabled · Unexamined')).toHaveCount(0);

    // Run transitions to completed with queued evaluations while /evaluations refresh fails (503).
    phase = 'completed-eval-failing';
    await page.clock.runFor(2_500);

    await expect(page.getByText('Completed', { exact: true }).first()).toBeVisible();
    await expect(page.getByText('Disabled · Unexamined')).toHaveCount(0);
    await expect(page.getByText('Queued', { exact: true })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Refresh evaluations' })).toBeVisible();

    // Bounded polling caps at 6 rounds over 60s and stops idle polling while retaining manual retry.
    const countBeforeWindow = evalRequests;
    await page.clock.runFor(60_000);
    await expect(page.getByText('Queued · Auto-refresh paused')).toBeVisible();
    expect(evalRequests).toBeGreaterThan(countBeforeWindow);
    const countAfterWindow = evalRequests;
    await page.clock.runFor(60_000);
    expect(evalRequests).toBe(countAfterWindow);

    // Manual retry recovers and displays the completed evaluation.
    phase = 'completed-eval-settled';
    await page.getByRole('button', { name: 'Refresh evaluations' }).click();
    await expect(page.getByText('Recovered verdict after transition failure.')).toBeVisible();
  });

  test('reconciles stale queued cached evaluations on 1.5s fast remount without manual refresh and stops idle polling for 60s', async ({
    page,
  }) => {
    const startTime = new Date('2026-12-31T00:00:00.000Z');
    await page.clock.install({ time: startTime });
    const runId = 'run-fast-remount-1500ms';
    const objective = 'Reconcile queued evaluations after fast 1.5s route remount';
    let settled = false;
    let totalRunApiRequests = 0;
    let evalRequests = 0;

    await page.route('**/api/v1/runs**', async (route) => {
      const path = new URL(route.request().url()).pathname.replace('/api/v1', '');
      totalRunApiRequests += 1;

      if (path === '/runs') {
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify({
            items: [
              baseDetailPayload(runId, {
                objective,
                evaluation_delivery_state: settled ? 'completed' : 'queued',
              }),
            ],
            has_more: false,
            next_cursor: null,
          }),
        });
        return;
      }

      if (path === `/runs/${runId}`) {
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify(
            baseDetailPayload(runId, {
              objective,
              evaluation_delivery_state: settled ? 'completed' : 'queued',
            }),
          ),
        });
        return;
      }

      if (path === `/runs/${runId}/evaluations`) {
        evalRequests += 1;
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify(
            settled
              ? {
                  run_id: runId,
                  items: [
                    {
                      evaluation_id: 'eval-remount-committed-1',
                      run_id: runId,
                      evaluator_id: 'claim_support',
                      evaluator_version: '1.0.0',
                      method: 'deterministic',
                      status: 'passed',
                      severity: 'info',
                      explanation: 'Committed verdict reconciled after fast remount.',
                    },
                  ],
                  evaluator_states: [],
                  claim_supports: [],
                  evaluation_delivery_state: 'completed',
                }
              : {
                  run_id: runId,
                  items: [],
                  evaluator_states: [
                    {
                      evaluator_id: 'claim_support',
                      evaluator_version: '1.0.0',
                      dimension: 'claim_support',
                      status: 'not_attempted',
                    },
                  ],
                  claim_supports: [],
                  evaluation_delivery_state: 'queued',
                },
          ),
        });
        return;
      }

      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ run_id: runId, items: [], has_more: false, next_cursor: null }),
      });
    });

    await page.goto(`/app/runs/${runId}`);
    await expect(page.getByText('Queued', { exact: true })).toBeVisible();
    const evalsAfterInitialMount = evalRequests;
    expect(evalsAfterInitialMount).toBeGreaterThanOrEqual(1);

    // Freeze Date.now() at the exact post-load timestamp so the remount window is deterministically 1.5s
    // without blocking SPA route transitions.
    const frozenAfterInitialMs = await page.evaluate(() => Date.now());
    await page.clock.setFixedTime(frozenAfterInitialMs);

    // Navigate away via SPA route so TanStack Query cache stays warm.
    await page.getByRole('button', { name: 'Back to run ledger' }).click();
    await expect(page.getByRole('link', { name: `Open run: ${objective}` })).toBeVisible();

    // Advance 1.5s: detail staleTime (1s) has expired, evaluations staleTime (2s) has not.
    await page.clock.setFixedTime(frozenAfterInitialMs + 1_500);
    settled = true;

    // Remount RunDetail via SPA link; fresh terminal detail reports completed while cached evals are queued.
    await page.getByRole('link', { name: `Open run: ${objective}` }).click();
    await expect(
      page.getByText('Committed verdict reconciled after fast remount.'),
    ).toBeVisible({ timeout: 4_000 });
    expect(evalRequests).toBeGreaterThan(evalsAfterInitialMount);

    // Let any post-settlement artifact/evidence sync settle, then verify zero idle requests for 60s.
    await page.clock.runFor(250);
    const requestsAfterSettlement = totalRunApiRequests;
    const evalsAfterSettlement = evalRequests;
    await page.clock.runFor(60_000);
    expect(evalRequests).toBe(evalsAfterSettlement);
    expect(totalRunApiRequests).toBe(requestsAfterSettlement);
  });

  test('launches via keyboard from live workflow form, loads 51st run via next_cursor with no duplicates, and reopens oldest via keyboard', async ({
    page,
  }) => {
    const explicitObjective =
      'Compare sleep consolidation findings across longitudinal cohorts.';
    const launchedRunId = createdRunFixture.run_id;
    const requestedCursors: (string | null)[] = [];
    let postedBody: Record<string, unknown> | null = null;

    const launchedRun = {
      ...completedRunFixture,
      run_id: launchedRunId,
      workflow_id: blockedWorkflowFixture.workflow_id,
      workflow_version: blockedWorkflowFixture.version,
      objective: explicitObjective,
      mode: 'live',
      dry_run: false,
      inputs: {},
      evaluation_delivery_state: 'disabled',
    };

    const newerRuns = Array.from({ length: 50 }, (_, index) => {
      const ordinal = String(50 - index).padStart(2, '0');
      return {
        ...completedRunFixture,
        run_id: `run-history-newer-${ordinal}`,
        objective: `Newer completed history run #${ordinal}`,
        mode: 'live',
        dry_run: false,
        evaluation_delivery_state: 'disabled',
      };
    });

    const runGetResponses = buildLaunchedRunGetResponses(launchedRunId, launchedRun);
    await installWorkflowsContractApi(page, { catalog: 'blocked' });
    await page.route('**/api/v1/runs**', async (route) => {
      const request = route.request();
      const url = new URL(request.url());
      const path = url.pathname.replace('/api/v1', '');
      const method = request.method();

      if (method === 'POST' && path === '/runs') {
        postedBody = request.postDataJSON() as Record<string, unknown>;
        await route.fulfill({
          status: 201,
          contentType: 'application/json',
          body: JSON.stringify(launchedRun),
        });
        return;
      }

      if (method === 'GET') {
        const body =
          path === '/runs'
            ? resolveRunsLedgerPage(url.searchParams.get('cursor'), {
                launchedRun,
                newerRuns,
                requestedCursors,
              })
            : (runGetResponses.get(path) ?? null);
        if (body !== null) {
          await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify(body),
          });
          return;
        }
      }

      await route.fulfill({
        status: 500,
        contentType: 'application/json',
        body: JSON.stringify({ detail: `Unexpected runs request: ${method} ${path}` }),
      });
    });

    await page.goto('/app/workflows');
    const objectiveInput = page.getByLabel('Research objective');
    await expect(objectiveInput).toHaveValue('');
    await expect(page.getByText('Blocked — Research objective')).toBeVisible();
    await expect(page.getByRole('button', { name: 'Resolve blocked checks' })).toBeDisabled();

    await tabTo(page, objectiveInput);
    await page.keyboard.type(explicitObjective);
    await expect(objectiveInput).toHaveValue(explicitObjective);

    const startButton = page.getByRole('button', { name: 'Start live run' });
    await expect(startButton).toBeEnabled();
    await tabTo(page, startButton);
    await page.keyboard.press('Enter');

    await expect(page).toHaveURL(new RegExp(`/app/runs/${encodeURIComponent(launchedRunId)}$`));
    expect(postedBody).toMatchObject({
      workflow_id: blockedWorkflowFixture.workflow_id,
      objective: explicitObjective,
      dry_run: false,
    });
    await expect(page.getByText(explicitObjective).first()).toBeVisible();

    const runsNavLink = page
      .getByRole('navigation', { name: 'Primary navigation' })
      .getByRole('link', { name: 'Runs' });
    await tabTo(page, runsNavLink);
    await page.keyboard.press('Enter');
    await expect(page).toHaveURL(/\/app\/runs$/);

    const rows = page.locator('tbody tr');
    await expect(rows).toHaveCount(50);
    await expect(page.locator('tbody tr', { hasText: launchedRunId })).toHaveCount(0);

    const loadOlderButton = page.getByRole('button', { name: 'Load older runs' });
    await tabTo(page, loadOlderButton, 150);
    await page.keyboard.press('Enter');

    await expect(rows).toHaveCount(51);
    await expect(loadOlderButton).toHaveCount(0);
    expect(requestedCursors[0]).toBeNull();
    expect(requestedCursors).toContain('cursor-page-2');

    const hrefs = await page
      .locator('tbody tr a[href^="/app/runs/"]')
      .evaluateAll((elements) => elements.map((element) => element.getAttribute('href')));
    expect(hrefs).toHaveLength(51);
    expect(new Set(hrefs).size).toBe(51);
    expect(hrefs[50]).toBe(`/app/runs/${encodeURIComponent(launchedRunId)}`);

    const oldestRow = page.locator('tbody tr', { hasText: launchedRunId });
    await expect(oldestRow).toContainText(explicitObjective);
    const reopenOldestLink = oldestRow.getByRole('link', {
      name: `Open run: ${explicitObjective}`,
    });
    await expect(reopenOldestLink).toBeFocused();
    await page.keyboard.press('Enter');

    await expect(page).toHaveURL(new RegExp(`/app/runs/${encodeURIComponent(launchedRunId)}$`));
    await expect(page.getByText(explicitObjective).first()).toBeVisible();
  });

  test('retains boundary item on first-page advance after real disjoint older page loaded and focuses first newly loaded run', async ({
    page,
  }) => {
    await page.clock.install();
    let page1Advanced = false;

    await page.route('**/api/v1/runs**', async (route) => {
      const url = new URL(route.request().url());
      const cursor = url.searchParams.get('cursor');
      if (cursor === 'cursor-after-49') {
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify({
            items: [makeBoundaryHistoryRun(48), makeBoundaryHistoryRun(47)],
            next_cursor: null,
          }),
        });
        return;
      }
      const items = page1Advanced
        ? [makeBoundaryHistoryRun(52), makeBoundaryHistoryRun(51), makeBoundaryHistoryRun(50)]
        : [
            makeBoundaryHistoryRun(51, 'running'),
            makeBoundaryHistoryRun(50),
            makeBoundaryHistoryRun(49),
          ];
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          items,
          next_cursor: page1Advanced ? 'cursor-after-50' : 'cursor-after-49',
        }),
      });
    });

    await page.goto('/app/runs');
    await expect(page.locator('tbody tr')).toHaveCount(3);

    const loadOlderButton = page.getByRole('button', { name: 'Load older runs' });
    await tabTo(page, loadOlderButton, 50);
    await page.keyboard.press('Enter');

    await expect(page.locator('tbody tr')).toHaveCount(5);
    await expect(
      page.getByRole('link', { name: 'Open run: Boundary history run #48' }),
    ).toBeFocused();

    // Advance page 1 so #49 falls off page 1 while #52 enters.
    page1Advanced = true;
    await page.clock.runFor(3_000);

    await expect(page.locator('tbody tr')).toHaveCount(6);
    const ids = await page
      .locator('tbody tr a[href^="/app/runs/"]')
      .evaluateAll((elements) => elements.map((el) => el.getAttribute('href')));
    expect(ids).toEqual([
      '/app/runs/run-boundary-52',
      '/app/runs/run-boundary-51',
      '/app/runs/run-boundary-50',
      '/app/runs/run-boundary-49',
      '/app/runs/run-boundary-48',
      '/app/runs/run-boundary-47',
    ]);
  });
});
