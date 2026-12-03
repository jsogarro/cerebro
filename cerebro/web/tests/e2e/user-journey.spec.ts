import { test, expect } from '@playwright/test';

import { mockApi, workflows } from './helpers/mock-api';

test.describe('Cerebro Web Application E2E User Journeys', () => {
    test('should load the workflows workbench successfully', async ({ page }) => {
        await mockApi(page);
        // '/' is the marketing landing page; the app shell lives under /app.
        await page.goto('/app/workflows');

        await expect(page).toHaveTitle(/Cerebro/i);
        await expect(page.getByRole('heading', { name: 'Workflows' }).first()).toBeVisible();

        const main = page.getByRole('main');
        await expect(main.getByRole('heading', { level: 2, name: 'Workflow catalog' })).toBeVisible();
        const workflow = main.getByRole('article', { name: workflows[0].name });
        await expect(workflow).toBeVisible();
        await expect(workflow).toContainText(`version ${workflows[0].version}`);
    });

    test('should navigate to research and agents pages', async ({ page }) => {
        await mockApi(page);
        await page.goto('/app/workflows');
        const nav = page.getByRole('navigation', { name: 'Legacy and developer navigation' });

        await nav.getByRole('link', { name: 'Research' }).click();
        await expect(page).toHaveURL(/\/app\/research/);

        await nav.getByRole('link', { name: 'Agents' }).click();
        await expect(page).toHaveURL(/\/app\/agents/);
    });

    test('should handle mock API failures gracefully', async ({ page }) => {
        await mockApi(page);
        let failedRequests = 0;
        await page.route('**/api/v1/workflows', async (route) => {
            failedRequests += 1;
            await route.fulfill({
                status: 500,
                contentType: 'application/json',
                body: JSON.stringify({ detail: 'Internal Server Error' }),
            });
        });

        const failureResponse = page.waitForResponse(
            (response) =>
                new URL(response.url()).pathname === '/api/v1/workflows' &&
                response.status() === 500,
        );

        await page.goto('/app/workflows');
        await failureResponse;

        expect(failedRequests).toBeGreaterThan(0);
        const main = page.getByRole('main');
        const alert = main.getByRole('alert');
        await expect(alert).toBeVisible();
        await expect(alert).toContainText('Workflow service is unavailable');
        await expect(alert).toContainText('No workflow or run data has been substituted.');
        await expect(main.getByRole('button', { name: 'Retry workflow service' })).toBeVisible();
        await expect(page.locator('body')).not.toBeEmpty();
    });
});
