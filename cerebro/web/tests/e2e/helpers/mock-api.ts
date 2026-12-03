import type { Page } from '@playwright/test';

import { completedRunFixture } from '../fixtures/workbench-contract-fixtures';
import { canonicalWorkflowFixture } from '../fixtures/workflows-contract-fixtures';

export const workflows = [canonicalWorkflowFixture];

export const runs = [completedRunFixture];

export const agents = [
    {
        agent_type: 'A-01',
        name: 'Researcher Alpha',
        description: 'Research',
    },
];

export const projects = [
    {
        id: 'RES-101',
        title: 'Supply Chain Optimization',
        status: 'running',
        progress: 42,
        time: '1d ago',
        created_at: '2026-05-03T00:00:00Z',
        query: { text: 'Optimize supplier routing.' },
    },
];

export const initialMemoryEntries = [
    {
        id: 'MEM-101',
        tier: 'semantic' as const,
        content: 'Supplier risk threshold updated',
        domain: 'research',
        tags: ['supply-chain'],
        created_at: '2026-05-03T00:00:00Z',
        trust_classification: 'derived_untrusted',
        metadata: { source: 'api' },
    },
];

export async function mockApi(page: Page) {
    const memoryEntries = initialMemoryEntries.map((entry) => ({ ...entry }));

    await page.route('**/api/v1/**', async (route) => {
        const request = route.request();
        const url = new URL(request.url());
        const path = url.pathname;
        const method = request.method();

        if (path === '/api/v1/workflows' && method === 'GET') {
            await route.fulfill({ json: { items: workflows } });
            return;
        }

        if (path === '/api/v1/runs' && method === 'GET') {
            await route.fulfill({ json: { items: runs } });
            return;
        }

        if (path.endsWith('/research/projects/RES-101')) {
            await route.fulfill({ json: projects[0] });
            return;
        }

        if (path.endsWith('/research/projects')) {
            await route.fulfill({ json: projects });
            return;
        }

        if (path.endsWith('/agents')) {
            await route.fulfill({
                json: {
                    agents,
                    total_agents: agents.length,
                },
            });
            return;
        }

        if (path.endsWith('/agents/A-01/logs')) {
            await route.fulfill({ json: ['INFO Agent ready'] });
            return;
        }

        if (path.endsWith('/costs')) {
            await route.fulfill({
                json: {
                    window_start: '2026-11-28T00:00:00Z',
                    window_end: '2026-11-29T00:00:00Z',
                    daily_budget_limit_usd: '250.00000000',
                    settled_cost_usd: '0.00000000',
                    unknown_cost_usd: '0.00000000',
                    open_reserved_cost_usd: '0.00000000',
                    unsettled_cost_usd: '0.00000000',
                    total_counted_cost_usd: '0.00000000',
                    remaining_budget_usd: '250.00000000',
                    utilization_ratio: 0,
                    cap_exceeded: false,
                    settled_tokens: 0,
                    unknown_tokens: 0,
                    open_reserved_tokens: 0,
                    total_counted_tokens: 0,
                    known_calls: 0,
                    unknown_calls: 0,
                    open_calls: 0,
                    released_unsent_calls: 0,
                    alert_enabled: true,
                    alert_threshold_ratio: 0.8,
                    alert_threshold_usd: '200.00000000',
                    alert_triggered: false,
                    alert_emitted_today: false,
                    cost_optimization_enabled: true,
                    runs: [],
                },
            });
            return;
        }

        if (path === '/api/v1/memory' && method === 'GET') {
            const tierFilter = url.searchParams.get('tier');
            const queryFilter = url.searchParams.get('q')?.trim().toLowerCase();
            const items = memoryEntries.filter((entry) => {
                if (tierFilter && entry.tier !== tierFilter) return false;
                if (queryFilter && !entry.content.toLowerCase().includes(queryFilter)) return false;
                return true;
            });
            await route.fulfill({
                json: {
                    items,
                    total: items.length,
                    trust_classification: 'derived_untrusted',
                },
            });
            return;
        }

        const memoryDetailMatch = path.match(/^\/api\/v1\/memory\/([^/]+)$/);
        if (memoryDetailMatch) {
            const targetId = decodeURIComponent(memoryDetailMatch[1]);
            const tierParam = url.searchParams.get('tier');
            const index = memoryEntries.findIndex(
                (entry) => entry.id === targetId && (!tierParam || entry.tier === tierParam),
            );
            if (method === 'GET') {
                if (index === -1) {
                    await route.fulfill({ status: 404, json: { detail: 'Memory entry not found' } });
                    return;
                }
                await route.fulfill({ json: memoryEntries[index] });
                return;
            }
            if (method === 'DELETE') {
                if (index === -1) {
                    await route.fulfill({ status: 404, json: { detail: 'Memory entry not found' } });
                    return;
                }
                memoryEntries.splice(index, 1);
                await route.fulfill({ status: 204 });
                return;
            }
        }

        await route.fulfill({ json: [] });
    });
}
