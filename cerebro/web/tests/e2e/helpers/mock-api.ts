import type { Page } from '@playwright/test';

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
                    agents: [
                        {
                            agent_type: 'A-01',
                            name: 'Researcher Alpha',
                            description: 'Research',
                        },
                    ],
                    total_agents: 1,
                },
            });
            return;
        }

        if (path.endsWith('/agents/A-01/logs')) {
            await route.fulfill({ json: ['INFO Agent ready'] });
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
