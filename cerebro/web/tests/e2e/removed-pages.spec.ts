import { expect, test } from '@playwright/test';

import { mockApi } from './helpers/mock-api';

const removedRoutes = [
    '/app/dashboard',
    '/app/qa',
    '/app/benchmarks',
    '/app/settings',
] as const;

const removedLinkNames = ['Dashboard', 'QA', 'Benchmarks', 'Settings'] as const;

test.describe('removed placeholder pages', () => {
    test.beforeEach(async ({ page }) => {
        await mockApi(page);
    });

    for (const route of removedRoutes) {
        test(`${route} redirects to /app/workflows`, async ({ page }) => {
            await page.goto(route);

            await expect(page).toHaveURL(/\/app\/workflows$/);
            await expect(page.getByRole('heading', { level: 1, name: 'Workflows' })).toBeVisible();
        });
    }

    test('sidebar omits removed placeholder links and lists only backed pages', async ({ page }) => {
        await page.goto('/app/workflows');

        const sidebar = page.getByRole('complementary', { name: 'Workbench sidebar' });
        for (const name of removedLinkNames) {
            await expect(sidebar.getByRole('link', { name, exact: true })).toHaveCount(0);
        }

        const primaryNav = sidebar.getByRole('navigation', { name: 'Primary navigation' });
        await expect(primaryNav.getByRole('link')).toHaveText([/Workflows/, /Runs/, /Memory/]);

        const legacyNav = sidebar.getByRole('navigation', { name: 'Legacy and developer navigation' });
        await expect(legacyNav.getByRole('link')).toHaveText([/Research/, /Agents/, /Costs/]);
    });
});
