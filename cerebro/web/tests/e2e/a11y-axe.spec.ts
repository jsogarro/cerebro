import AxeBuilder from '@axe-core/playwright';
import { expect, type Locator, type Page, test } from '@playwright/test';

import {
    agents,
    initialMemoryEntries,
    mockApi,
    projects,
    runs,
    workflows,
} from './helpers/mock-api';

interface AxeRouteCheck {
    route: string;
    waitForContent: (main: Locator) => Promise<void>;
}

const appRoutes: readonly AxeRouteCheck[] = [
    {
        route: '/app/workflows',
        waitForContent: async (main) => {
            await expect(
                main.getByRole('article', { name: workflows[0].name }),
            ).toBeVisible();
        },
    },
    {
        route: '/app/runs',
        waitForContent: async (main) => {
            await expect(
                main.getByRole('link', { name: `Open run: ${runs[0].objective}` }),
            ).toBeVisible();
        },
    },
    {
        route: '/app/research',
        waitForContent: async (main) => {
            await expect(main.getByText(projects[0].title)).toBeVisible();
        },
    },
    {
        route: '/app/research/RES-101',
        waitForContent: async (main) => {
            await expect(
                main.getByRole('heading', { level: 2, name: projects[0].title }),
            ).toBeVisible();
            await expect(main.getByText(projects[0].query.text)).toBeVisible();
        },
    },
    {
        route: '/app/agents',
        waitForContent: async (main) => {
            await expect(main.getByText(agents[0].name)).toBeVisible();
        },
    },
    {
        route: '/app/memory',
        waitForContent: async (main) => {
            await expect(main.getByText(initialMemoryEntries[0].content)).toBeVisible();
        },
    },
    {
        route: '/app/costs',
        waitForContent: async (main) => {
            await expect(main.getByText('of $250.00 limit (0.0%)')).toBeVisible();
        },
    },
];

async function waitForPageAnimations(page: Page) {
    await page.evaluate(async () => {
        const finiteAnimations = document
            .getAnimations()
            .filter((animation) => animation.effect?.getComputedTiming().iterations !== Infinity);
        await Promise.allSettled(finiteAnimations.map((animation) => animation.finished));
    });
}

test.describe('axe accessibility checks', () => {
    test.beforeEach(async ({ page }) => {
        await mockApi(page);
    });

    for (const { route, waitForContent } of appRoutes) {
        test(`${route} has no WCAG A/AA axe violations`, async ({ page }) => {
            await page.goto(route);
            const main = page.getByRole('main');
            await expect(main).toBeVisible();
            await waitForContent(main);
            await waitForPageAnimations(page);

            const results = await new AxeBuilder({ page })
                .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
                .analyze();

            expect(results.violations).toEqual([]);
        });
    }

    test('mobile navigation dialog has no WCAG A/AA axe violations', async ({ page }) => {
        await page.setViewportSize({ width: 390, height: 844 });
        await page.goto('/app/workflows');
        const main = page.getByRole('main');
        await expect(main).toBeVisible();
        await expect(
            main.getByRole('article', { name: workflows[0].name }),
        ).toBeVisible();
        await page.getByRole('button', { name: 'Open navigation menu' }).click();
        const dialog = page.getByRole('dialog', { name: 'Navigation menu' });
        await expect(dialog).toBeVisible();
        await expect(dialog.getByRole('link', { name: 'Workflows', exact: true })).toBeVisible();
        await waitForPageAnimations(page);

        const results = await new AxeBuilder({ page })
            .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
            .analyze();

        expect(results.violations).toEqual([]);
    });
});
