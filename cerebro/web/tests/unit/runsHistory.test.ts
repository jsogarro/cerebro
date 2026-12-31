import assert from 'node:assert/strict';
import fs from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import type { EffectCallback, ReactElement, ReactNode } from 'react';
import { AxiosError, type AxiosAdapter, type InternalAxiosRequestConfig } from 'axios';
import ts from 'typescript';

const currentDir = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(currentDir, '../..');
const srcRoot = path.join(webRoot, 'src');

function resolveTsTarget(basePath: string): string | null {
  const candidates = [
    basePath,
    `${basePath}.ts`,
    `${basePath}.tsx`,
    path.join(basePath, 'index.ts'),
    path.join(basePath, 'index.tsx'),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
      return candidate;
    }
  }
  return null;
}

interface HarnessHooks {
  useState: <T>(initial: T | (() => T)) => [T, (next: T | ((prev: T) => T)) => void];
  useRef: <T>(initial: T) => { current: T };
  useEffect: (effect: EffectCallback, deps?: readonly unknown[]) => void;
  useMemo: <T>(factory: () => T) => T;
  useCallback: <T extends (...args: never[]) => unknown>(fn: T) => T;
  useId: () => string;
}

interface RunsQueryState {
  data: unknown;
  isPending: boolean;
  isError: boolean;
  isFetching: boolean;
  error: unknown;
  refetch: () => Promise<unknown>;
}

let activeHarnessHooks: HarnessHooks | null = null;
let activeQueryState: RunsQueryState | null = null;
let activeCancelMutateAsync: ((runId: string) => Promise<unknown>) | null = null;

const harnessReactUrl = pathToFileURL(path.join(webRoot, 'runs-harness-react.mjs')).href;
const harnessRunsApiUrl = pathToFileURL(path.join(webRoot, 'runs-harness-runs-api.mjs')).href;

function resolveRelativeTsUrl(specifier: string, parentUrl: string): string | null {
  if (!parentUrl || (!specifier.startsWith('./') && !specifier.startsWith('../'))) {
    return null;
  }
  const cleanParent = parentUrl.split('?')[0];
  const parentDir = path.dirname(fileURLToPath(cleanParent));
  const cleanSpecifier = specifier.split('?')[0];
  let suffix = '';
  if (specifier.includes('?')) {
    suffix = specifier.slice(specifier.indexOf('?'));
  } else if (parentUrl.includes('?harness=1') && cleanSpecifier === './useRunsHistory') {
    suffix = '?harness=1';
  }
  const target = resolveTsTarget(path.resolve(parentDir, cleanSpecifier));
  return target ? `${pathToFileURL(target).href}${suffix}` : null;
}

registerHooks({
  resolve(specifier, context, nextResolve) {
    const parentUrl = context.parentURL ?? '';
    if (parentUrl.includes('?harness=1')) {
      if (specifier === 'react') return { url: harnessReactUrl, shortCircuit: true };
      if (specifier === '@/api/runs') return { url: harnessRunsApiUrl, shortCircuit: true };
    }
    if (specifier.startsWith('@/')) {
      const target = resolveTsTarget(path.join(srcRoot, specifier.slice(2)));
      if (target) return { url: pathToFileURL(target).href, shortCircuit: true };
    }
    const relativeUrl = resolveRelativeTsUrl(specifier, parentUrl);
    if (relativeUrl) return { url: relativeUrl, shortCircuit: true };
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    if (url === harnessReactUrl) {
      return {
        format: 'module',
        shortCircuit: true,
        source: `
          import * as React from 'react';
          export * from 'react';
          export default React;
          export function useState(initial) { return globalThis.runsHarnessHooks.useState(initial); }
          export function useRef(initial) { return globalThis.runsHarnessHooks.useRef(initial); }
          export function useEffect(effect, deps) { return globalThis.runsHarnessHooks.useEffect(effect, deps); }
          export function useMemo(factory) { return globalThis.runsHarnessHooks.useMemo(factory); }
          export function useCallback(fn) { return globalThis.runsHarnessHooks.useCallback(fn); }
          export function useId() { return globalThis.runsHarnessHooks.useId(); }
        `,
      };
    }
    if (url === harnessRunsApiUrl) {
      const runsApiUrl = pathToFileURL(path.join(srcRoot, 'api/runs.ts')).href;
      return {
        format: 'module',
        shortCircuit: true,
        source: `
          export * from ${JSON.stringify(runsApiUrl)};
          export function useRuns() { return globalThis.runsHarnessQueryState; }
          export function useCancelRun() {
            return {
              mutateAsync: (runId) => globalThis.runsHarnessCancelMutateAsync(runId),
            };
          }
        `,
      };
    }
    const cleanUrl = url.split('?')[0];
    if (cleanUrl.startsWith('file://') && cleanUrl.endsWith('.tsx')) {
      const filePath = fileURLToPath(cleanUrl);
      const sourceText = fs.readFileSync(filePath, 'utf8');
      const transpiled = ts.transpileModule(sourceText, {
        fileName: filePath,
        compilerOptions: {
          module: ts.ModuleKind.ESNext,
          target: ts.ScriptTarget.ES2022,
          jsx: ts.JsxEmit.ReactJSX,
          esModuleInterop: true,
        },
      });
      return {
        format: 'module',
        shortCircuit: true,
        source: transpiled.outputText,
      };
    }
    return nextLoad(url, context);
  },
});

const React = await import('react');
const { renderToStaticMarkup } = await import('react-dom/server');
const { QueryClient, QueryClientProvider } = await import('@tanstack/react-query');
const { MemoryRouter } = await import('react-router-dom');
const { apiClient } = await import('../../src/api/client.ts');
const runsApi = await import('../../src/api/runs.ts');
const { Button } = await import('../../src/components/ui/button.tsx');
const { mergeUniqueRuns } = await import('../../src/pages/runsHistoryHelpers.ts');
const { RunHistoryControls } = await import('../../src/pages/RunHistoryControls.tsx');
const { Runs } = await import('../../src/pages/Runs.tsx');
const { Runs: HarnessRuns } = await import('../../src/pages/Runs.tsx?harness=1');

function makeRunDto(index: number, overrides: Record<string, unknown> = {}) {
  const padded = String(index).padStart(2, '0');
  return {
    run_id: `run-history-${padded}`,
    workflow_id: 'research.single-worker',
    workflow_version: '1.0.0',
    objective: `Historical literature run #${padded}`,
    status: 'completed',
    dry_run: false,
    inputs: { query: `Historical literature run #${padded}` },
    created_at: `2026-12-30T10:${padded}:00Z`,
    updated_at: `2026-12-30T10:${padded}:30Z`,
    started_at: `2026-12-30T10:${padded}:05Z`,
    completed_at: `2026-12-30T10:${padded}:30Z`,
    ...overrides,
  };
}

function buildAxiosResponse(config: InternalAxiosRequestConfig, data: unknown) {
  return {
    data,
    status: 200,
    statusText: 'OK',
    headers: {},
    config,
  };
}

function buildAxiosStatusError(
  config: InternalAxiosRequestConfig,
  status: number,
  detail: string,
): AxiosError {
  return new AxiosError(
    `Request failed with status code ${status}`,
    AxiosError.ERR_BAD_RESPONSE,
    config,
    undefined,
    { data: { detail }, status, statusText: 'Error', headers: {}, config },
  );
}

async function withMockApiAdapter<T>(adapter: AxiosAdapter, fn: () => Promise<T>): Promise<T> {
  const previous = apiClient.defaults.adapter;
  apiClient.defaults.adapter = adapter;
  try {
    return await fn();
  } finally {
    apiClient.defaults.adapter = previous;
  }
}

async function flushAsync(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

function renderRunsStatic(contract: unknown): string {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(runsApi.runKeys.list({}), contract);
  return renderToStaticMarkup(
    React.createElement(
      QueryClientProvider,
      { client: queryClient },
      React.createElement(MemoryRouter, null, React.createElement(Runs)),
    ),
  );
}

type ElementNode = ReactElement<Record<string, unknown>>;

function isElementNode(node: unknown): node is ElementNode {
  return typeof node === 'object' && node !== null && 'type' in node && 'props' in node;
}

function extractText(node: ReactNode): string {
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map((child) => extractText(child)).join('');
  if (isElementNode(node)) {
    return extractText(node.props.children as ReactNode);
  }
  return '';
}

function findElements(
  node: ReactNode,
  predicate: (el: ElementNode) => boolean,
  acc: ElementNode[] = [],
): ElementNode[] {
  if (Array.isArray(node)) {
    for (const child of node) findElements(child, predicate, acc);
    return acc;
  }
  if (!isElementNode(node)) return acc;
  if (predicate(node)) acc.push(node);
  if (node.type === RunHistoryControls) {
    findElements(
      RunHistoryControls(node.props as Parameters<typeof RunHistoryControls>[0]),
      predicate,
      acc,
    );
    return acc;
  }
  findElements(node.props.children as ReactNode, predicate, acc);
  return acc;
}

function createRunsHarness(
  initialData: unknown,
  options: {
    onCancel?: (runId: string) => Promise<unknown>;
  } = {},
) {
  const states: unknown[] = [];
  const refs: { current: unknown }[] = [];
  const effects: { deps?: readonly unknown[]; cleanup?: ReturnType<EffectCallback> }[] = [];
  const pendingEffects: { index: number; effect: EffectCallback }[] = [];
  let stateCursor = 0;
  let refCursor = 0;
  let effectCursor = 0;
  let idCursor = 0;
  let stateUpdateCount = 0;
  let mounted = true;

  const queryState: RunsQueryState = {
    data: initialData,
    isPending: false,
    isError: false,
    isFetching: false,
    error: null,
    refetch: async () => queryState,
  };

  const hooks: HarnessHooks = {
    useState<T>(initial: T | (() => T)) {
      const idx = stateCursor++;
      if (!(idx in states)) {
        states[idx] = typeof initial === 'function' ? (initial as () => T)() : initial;
      }
      const setState = (next: T | ((prev: T) => T)) => {
        if (!mounted) return;
        const prev = states[idx] as T;
        const resolved = typeof next === 'function' ? (next as (p: T) => T)(prev) : next;
        if (!Object.is(prev, resolved)) {
          stateUpdateCount += 1;
        }
        states[idx] = resolved;
      };
      return [states[idx] as T, setState];
    },
    useRef<T>(initial: T) {
      const idx = refCursor++;
      if (!(idx in refs)) {
        refs[idx] = { current: initial };
      }
      return refs[idx] as { current: T };
    },
    useEffect(effect, deps) {
      const idx = effectCursor++;
      const prev = effects[idx];
      const changed =
        prev === undefined ||
        deps === undefined ||
        prev.deps === undefined ||
        deps.length !== prev.deps.length ||
        deps.some((dep, i) => !Object.is(dep, prev.deps?.[i]));
      if (changed) {
        effects[idx] = { deps, cleanup: prev?.cleanup };
        pendingEffects.push({ index: idx, effect });
      }
    },
    useMemo<T>(factory: () => T) {
      return factory();
    },
    useCallback<T extends (...args: never[]) => unknown>(fn: T) {
      return fn;
    },
    useId() {
      const idx = idCursor++;
      return `:r${idx}:`;
    },
  };

  let lastTree: ReactNode = null;

  const render = () => {
    stateCursor = 0;
    refCursor = 0;
    effectCursor = 0;
    idCursor = 0;
    pendingEffects.length = 0;

    activeHarnessHooks = hooks;
    activeQueryState = queryState;
    activeCancelMutateAsync =
      options.onCancel ??
      (async () => ({ value: null, presentation: { state: 'malformed', issues: [] } }));

    (globalThis as Record<string, unknown>).runsHarnessHooks = activeHarnessHooks;
    (globalThis as Record<string, unknown>).runsHarnessQueryState = activeQueryState;
    (globalThis as Record<string, unknown>).runsHarnessCancelMutateAsync =
      activeCancelMutateAsync;

    lastTree = HarnessRuns();

    for (const pending of pendingEffects) {
      const existing = effects[pending.index];
      if (typeof existing?.cleanup === 'function') {
        existing.cleanup();
      }
      const cleanup = pending.effect();
      effects[pending.index] = { ...existing, cleanup };
    }

    return lastTree;
  };

  const getRenderedRuns = (): { id: string; objective: string; status: string }[] => {
    const tables = findElements(
      lastTree,
      (el) => typeof el.type === 'function' && el.type.name === 'RunLedgerTable',
    );
    assert.equal(tables.length, 1, 'Expected RunLedgerTable to be rendered');
    return tables[0].props.runs as { id: string; objective: string; status: string }[];
  };

  const getLoadMoreButton = (): ElementNode | undefined => {
    const buttons = findElements(
      lastTree,
      (el) =>
        (el.type === 'button' || el.type === Button) && /older runs/i.test(extractText(el)),
    );
    return buttons[0];
  };

  const getAlerts = (): ElementNode[] =>
    findElements(lastTree, (el) => el.props.role === 'alert');

  const getStatuses = (): ElementNode[] =>
    findElements(lastTree, (el) => el.props.role === 'status');

  const unmount = () => {
    mounted = false;
    for (const eff of effects) {
      if (typeof eff?.cleanup === 'function') eff.cleanup();
    }
  };

  const renderUntilSettled = (maxRenders = 10): number => {
    let renders = 0;
    while (renders < maxRenders) {
      const before = stateUpdateCount;
      render();
      renders += 1;
      if (stateUpdateCount === before) return renders;
    }
    throw new Error(`Render loop detected: state kept changing after ${maxRenders} renders`);
  };

  return {
    render,
    renderUntilSettled,
    getStateUpdateCount: () => stateUpdateCount,
    setQueryData(nextData: unknown) {
      queryState.data = nextData;
    },
    getRenderedRuns,
    getLoadMoreButton,
    getAlerts,
    getStatuses,
    unmount,
  };
}

test('SSR: Runs page renders keyboard-accessible Load older runs button when next_cursor is present for 51 runs', () => {
  const page1 = runsApi.adaptRunCollection({
    items: Array.from({ length: 50 }, (_, i) => makeRunDto(51 - i)),
    next_cursor: 'cursor-page-2',
  });

  const html = renderRunsStatic(page1);
  assert.match(html, /<button[^>]*type="button"[^>]*>.*Load older runs.*<\/button>/s);
  assert.match(html, /Open run: Historical literature run #51/);
  assert.match(html, /Open run: Historical literature run #02/);
  assert.doesNotMatch(html, /Some run fields could not be interpreted\./);
});

test('51 runs: follows next_cursor on activation, appends oldest run without duplicates, and hides button at end', async () => {
  const page1 = runsApi.adaptRunCollection({
    items: Array.from({ length: 50 }, (_, i) => makeRunDto(51 - i)),
    next_cursor: 'cursor-page-2',
  });
  const requestedCursors: string[] = [];

  await withMockApiAdapter(
    async (config) => {
      assert.equal(config.url, '/runs');
      const cursor = (config.params as Record<string, unknown> | undefined)?.cursor;
      requestedCursors.push(String(cursor));
      assert.equal(cursor, 'cursor-page-2');
      return buildAxiosResponse(config, {
        items: [makeRunDto(1)],
        next_cursor: null,
      });
    },
    async () => {
      const harness = createRunsHarness(page1);
      harness.render();
      assert.equal(harness.getRenderedRuns().length, 50);

      const loadMoreButton = harness.getLoadMoreButton();
      assert.ok(loadMoreButton, 'Expected Load older runs button');
      assert.equal(loadMoreButton.props.type, 'button');
      assert.equal(loadMoreButton.props.disabled, false);

      (loadMoreButton.props.onClick as () => void)();
      await flushAsync();
      harness.render();

      const runs = harness.getRenderedRuns();
      assert.equal(runs.length, 51);
      assert.equal(new Set(runs.map((r) => r.id)).size, 51);
      assert.equal(runs[0].id, 'run-history-51');
      assert.equal(runs[50].id, 'run-history-01');
      assert.deepEqual(requestedCursors, ['cursor-page-2']);
      assert.equal(harness.getLoadMoreButton(), undefined);
      harness.unmount();
    },
  );
});

test('deduplication: overlapping runs across pages and page-1 polling do not duplicate runs or reset loaded cursor', async () => {
  const page1 = runsApi.adaptRunCollection({
    items: [makeRunDto(51), makeRunDto(50), makeRunDto(49)],
    next_cursor: 'cursor-page-2',
  });

  await withMockApiAdapter(
    async (config) => {
      return buildAxiosResponse(config, {
        // Intentional overlap on run-history-49 plus oldest run-history-01
        items: [makeRunDto(49), makeRunDto(1)],
        next_cursor: null,
      });
    },
    async () => {
      const harness = createRunsHarness(page1);
      harness.render();

      const loadMoreButton = harness.getLoadMoreButton();
      assert.ok(loadMoreButton);
      (loadMoreButton.props.onClick as () => void)();
      await flushAsync();
      harness.render();

      let runs = harness.getRenderedRuns();
      assert.deepEqual(
        runs.map((r) => r.id),
        ['run-history-51', 'run-history-50', 'run-history-49', 'run-history-01'],
      );
      assert.equal(harness.getLoadMoreButton(), undefined);

      // Simulate page-1 poll refresh returning a newer run-52 and still carrying next_cursor
      const refreshedPage1 = runsApi.adaptRunCollection({
        items: [makeRunDto(52), makeRunDto(51), makeRunDto(50)],
        next_cursor: 'cursor-page-2',
      });
      harness.setQueryData(refreshedPage1);
      harness.render();

      runs = harness.getRenderedRuns();
      assert.deepEqual(
        runs.map((r) => r.id),
        ['run-history-52', 'run-history-51', 'run-history-50', 'run-history-49', 'run-history-01'],
      );
      assert.equal(
        harness.getLoadMoreButton(),
        undefined,
        'Page-1 poll must not re-open an already-exhausted cursor',
      );
      harness.unmount();
    },
  );
});

test('error handling: cursor fetch failure preserves loaded runs, shows linked alert, and allows retry', async () => {
  const page1 = runsApi.adaptRunCollection({
    items: [makeRunDto(51), makeRunDto(50)],
    next_cursor: 'cursor-page-2',
  });
  let attempt = 0;

  await withMockApiAdapter(
    async (config) => {
      attempt += 1;
      if (attempt === 1) {
        throw buildAxiosStatusError(config, 503, 'Run history store temporarily unavailable');
      }
      return buildAxiosResponse(config, {
        items: [makeRunDto(1)],
        next_cursor: null,
      });
    },
    async () => {
      const harness = createRunsHarness(page1);
      harness.render();

      const loadMoreButton = harness.getLoadMoreButton();
      assert.ok(loadMoreButton);
      (loadMoreButton.props.onClick as () => void)();
      await flushAsync();
      harness.render();

      // Existing runs are preserved
      assert.deepEqual(
        harness.getRenderedRuns().map((r) => r.id),
        ['run-history-51', 'run-history-50'],
      );
      // Error alert is shown and linked via aria-describedby
      const alerts = harness.getAlerts();
      assert.equal(alerts.length, 1);
      assert.match(extractText(alerts[0]), /Run history store temporarily unavailable/);
      const retryButton = harness.getLoadMoreButton();
      assert.ok(retryButton);
      assert.match(extractText(retryButton), /Retry loading older runs/);
      assert.equal(retryButton.props['aria-describedby'], alerts[0].props.id);

      // Retry succeeds and clears alert
      (retryButton.props.onClick as () => void)();
      await flushAsync();
      harness.render();
      assert.deepEqual(
        harness.getRenderedRuns().map((r) => r.id),
        ['run-history-51', 'run-history-50', 'run-history-01'],
      );
      assert.equal(harness.getAlerts().length, 0);
      assert.equal(harness.getLoadMoreButton(), undefined);
      harness.unmount();
    },
  );
});

test('error handling: repeated cursor loop halts pagination and prevents duplicate requests', async () => {
  const page1 = runsApi.adaptRunCollection({
    items: [makeRunDto(51)],
    next_cursor: 'cursor-loop',
  });

  await withMockApiAdapter(
    async (config) =>
      buildAxiosResponse(config, {
        items: [makeRunDto(50)],
        next_cursor: 'cursor-loop',
      }),
    async () => {
      const harness = createRunsHarness(page1);
      harness.render();

      const loadMoreButton = harness.getLoadMoreButton();
      assert.ok(loadMoreButton);
      (loadMoreButton.props.onClick as () => void)();
      await flushAsync();
      harness.render();

      assert.deepEqual(
        harness.getRenderedRuns().map((r) => r.id),
        ['run-history-51', 'run-history-50'],
      );
      const alerts = harness.getAlerts();
      assert.equal(alerts.length, 1);
      assert.match(extractText(alerts[0]), /repeated|cursor/i);
      assert.equal(harness.getLoadMoreButton(), undefined);
      harness.unmount();
    },
  );
});

test('concurrency guard: rapid double-activation dispatches only one cursor request', async () => {
  const page1 = runsApi.adaptRunCollection({
    items: [makeRunDto(51)],
    next_cursor: 'cursor-page-2',
  });
  let requestCount = 0;
  let releaseFetch!: () => void;
  const gate = new Promise<void>((resolve) => {
    releaseFetch = resolve;
  });

  await withMockApiAdapter(
    async (config) => {
      requestCount += 1;
      await gate;
      return buildAxiosResponse(config, {
        items: [makeRunDto(1)],
        next_cursor: null,
      });
    },
    async () => {
      const harness = createRunsHarness(page1);
      harness.render();

      const loadMoreButton = harness.getLoadMoreButton();
      assert.ok(loadMoreButton);
      const onClick = loadMoreButton.props.onClick as () => void;
      onClick();
      onClick();
      releaseFetch();
      await flushAsync();
      harness.render();

      assert.equal(requestCount, 1);
      assert.deepEqual(
        harness.getRenderedRuns().map((r) => r.id),
        ['run-history-51', 'run-history-01'],
      );
      harness.unmount();
    },
  );
});

test('cancellation on an older loaded page updates that run status locally', async () => {
  const page1 = runsApi.adaptRunCollection({
    items: [makeRunDto(51)],
    next_cursor: 'cursor-page-2',
  });

  await withMockApiAdapter(
    async (config) =>
      buildAxiosResponse(config, {
        items: [makeRunDto(1, { status: 'running' })],
        next_cursor: null,
      }),
    async () => {
      const harness = createRunsHarness(page1, {
        onCancel: async (runId) =>
          runsApi.adaptRun(makeRunDto(1, { run_id: runId, status: 'cancelled' })),
      });
      harness.render();

      const loadMoreButton = harness.getLoadMoreButton();
      assert.ok(loadMoreButton);
      (loadMoreButton.props.onClick as () => void)();
      await flushAsync();
      harness.render();

      assert.equal(harness.getRenderedRuns()[1].status, 'running');

      const tables = findElements(
        harness.render(),
        (el) => typeof el.type === 'function' && el.type.name === 'RunLedgerTable',
      );
      const onCancel = tables[0].props.onCancel as (run: { id: string }) => void;
      onCancel({ id: 'run-history-01' });
      await new Promise((resolve) => setTimeout(resolve, 0));
      harness.render();

      assert.equal(harness.getRenderedRuns()[1].status, 'cancelled');
      harness.unmount();
    },
  );
});

test('error handling: malformed cursor page preserves loaded runs, shows alert, and allows retry', async () => {
  const page1 = runsApi.adaptRunCollection({
    items: [makeRunDto(51), makeRunDto(50)],
    next_cursor: 'cursor-page-2',
  });
  let attempt = 0;

  await withMockApiAdapter(
    async (config) => {
      attempt += 1;
      if (attempt === 1) {
        return buildAxiosResponse(config, { items: 'not-an-array' });
      }
      return buildAxiosResponse(config, {
        items: [makeRunDto(1)],
        next_cursor: null,
      });
    },
    async () => {
      const harness = createRunsHarness(page1);
      harness.render();

      const loadMoreButton = harness.getLoadMoreButton();
      assert.ok(loadMoreButton);
      (loadMoreButton.props.onClick as () => void)();
      await flushAsync();
      harness.render();

      assert.deepEqual(
        harness.getRenderedRuns().map((r) => r.id),
        ['run-history-51', 'run-history-50'],
      );
      const alerts = harness.getAlerts();
      assert.equal(alerts.length, 1);
      assert.match(extractText(alerts[0]), /Could not interpret the next page of run history/);

      const retryButton = harness.getLoadMoreButton();
      assert.ok(retryButton);
      (retryButton.props.onClick as () => void)();
      await flushAsync();
      harness.render();

      assert.deepEqual(
        harness.getRenderedRuns().map((r) => r.id),
        ['run-history-51', 'run-history-50', 'run-history-01'],
      );
      assert.equal(harness.getAlerts().length, 0);
      assert.equal(harness.getLoadMoreButton(), undefined);
      harness.unmount();
    },
  );
});

test('missing cursor with has_more=true shows alert and omits broken load-more button', () => {
  const page1 = runsApi.adaptRunCollection({
    items: [makeRunDto(51)],
    has_more: true,
    next_cursor: null,
  });

  const harness = createRunsHarness(page1);
  harness.render();

  assert.equal(harness.getRenderedRuns().length, 1);
  assert.equal(harness.getLoadMoreButton(), undefined);
  const alerts = harness.getAlerts();
  assert.equal(alerts.length, 1);
  assert.match(extractText(alerts[0]), /no next cursor/i);
  harness.unmount();
});

test('empty cursor page stops pagination cleanly while keeping previously loaded runs', async () => {
  const page1 = runsApi.adaptRunCollection({
    items: [makeRunDto(51)],
    next_cursor: 'cursor-page-2',
  });

  await withMockApiAdapter(
    async (config) =>
      buildAxiosResponse(config, {
        items: [],
        next_cursor: null,
      }),
    async () => {
      const harness = createRunsHarness(page1);
      harness.render();

      const loadMoreButton = harness.getLoadMoreButton();
      assert.ok(loadMoreButton);
      (loadMoreButton.props.onClick as () => void)();
      await flushAsync();
      harness.render();

      assert.deepEqual(
        harness.getRenderedRuns().map((r) => r.id),
        ['run-history-51'],
      );
      assert.equal(harness.getAlerts().length, 0);
      assert.equal(harness.getLoadMoreButton(), undefined);
      harness.unmount();
    },
  );
});

test('first page advance after real disjoint older page loaded preserves boundary item without losing runs', async () => {
  const page1 = runsApi.adaptRunCollection({
    items: [makeRunDto(51), makeRunDto(50), makeRunDto(49)],
    next_cursor: 'cursor-after-49',
  });

  await withMockApiAdapter(
    async (config) => {
      const cursor = (config.params as Record<string, unknown> | undefined)?.cursor;
      assert.equal(cursor, 'cursor-after-49');
      // Real disjoint older page: does NOT overlap run-history-49
      return buildAxiosResponse(config, {
        items: [makeRunDto(48), makeRunDto(47)],
        next_cursor: null,
      });
    },
    async () => {
      const harness = createRunsHarness(page1);
      harness.render();

      const loadMoreButton = harness.getLoadMoreButton();
      assert.ok(loadMoreButton);
      (loadMoreButton.props.onClick as () => void)();
      await flushAsync();
      harness.render();

      assert.deepEqual(
        harness.getRenderedRuns().map((r) => r.id),
        ['run-history-51', 'run-history-50', 'run-history-49', 'run-history-48', 'run-history-47'],
      );

      // Page 1 advances by one new run (52): run-history-49 falls off page 1!
      const refreshedPage1 = runsApi.adaptRunCollection({
        items: [makeRunDto(52), makeRunDto(51), makeRunDto(50)],
        next_cursor: 'cursor-after-50',
      });
      harness.setQueryData(refreshedPage1);
      harness.render();

      assert.deepEqual(
        harness.getRenderedRuns().map((r) => r.id),
        [
          'run-history-52',
          'run-history-51',
          'run-history-50',
          'run-history-49',
          'run-history-48',
          'run-history-47',
        ],
        'Boundary item run-history-49 must not be lost when page 1 advances',
      );
      harness.unmount();
    },
  );
});

test('disjoint first page jump after older page loaded resets safely and exposes fresh next_cursor', async () => {
  const page1 = runsApi.adaptRunCollection({
    items: [makeRunDto(51)],
    next_cursor: 'cursor-after-51',
  });
  const requestedCursors: string[] = [];

  await withMockApiAdapter(
    async (config) => {
      const cursor = String((config.params as Record<string, unknown> | undefined)?.cursor);
      requestedCursors.push(cursor);
      if (cursor === 'cursor-after-51') {
        return buildAxiosResponse(config, {
          items: [makeRunDto(50)],
          next_cursor: null,
        });
      }
      if (cursor === 'cursor-after-52') {
        return buildAxiosResponse(config, {
          items: [makeRunDto(51)],
          next_cursor: 'cursor-after-51',
        });
      }
      throw new Error(`Unexpected cursor ${cursor}`);
    },
    async () => {
      const harness = createRunsHarness(page1);
      harness.render();

      const loadMoreButton = harness.getLoadMoreButton();
      assert.ok(loadMoreButton);
      (loadMoreButton.props.onClick as () => void)();
      await flushAsync();
      harness.render();

      assert.deepEqual(
        harness.getRenderedRuns().map((r) => r.id),
        ['run-history-51', 'run-history-50'],
      );
      assert.equal(harness.getLoadMoreButton(), undefined);

      // Page 1 jumps to completely disjoint head [52] with a new cursor
      harness.setQueryData(
        runsApi.adaptRunCollection({
          items: [makeRunDto(52)],
          next_cursor: 'cursor-after-52',
        }),
      );
      harness.render();

      assert.deepEqual(
        harness.getRenderedRuns().map((r) => r.id),
        ['run-history-52'],
      );
      const nextButton = harness.getLoadMoreButton();
      assert.ok(nextButton, 'Fresh next_cursor must not be hidden after disjoint page-1 jump');

      (nextButton.props.onClick as () => void)();
      await flushAsync();
      harness.render();

      assert.deepEqual(requestedCursors, ['cursor-after-51', 'cursor-after-52']);
      assert.deepEqual(
        harness.getRenderedRuns().map((r) => r.id),
        ['run-history-52', 'run-history-51'],
      );
      harness.unmount();
    },
  );
});

test('auth scope change discards in-flight older page and resets loaded history', async () => {
  const storage = new Map<string, string>();
  const originalWindow = globalThis.window;
  (globalThis as unknown as { window: unknown }).window = {
    localStorage: {
      getItem: (key: string) => storage.get(key) ?? null,
      setItem: (key: string, val: string) => {
        storage.set(key, val);
      },
      removeItem: (key: string) => {
        storage.delete(key);
      },
    },
  };
  storage.set('cerebro.access_token', 'token-account-a');

  let releaseFetch!: () => void;
  const gate = new Promise<void>((resolve) => {
    releaseFetch = resolve;
  });

  try {
    const page1AccountA = runsApi.adaptRunCollection({
      items: [makeRunDto(51)],
      next_cursor: 'cursor-a-2',
    });

    await withMockApiAdapter(
      async (config) => {
        await gate;
        return buildAxiosResponse(config, {
          items: [makeRunDto(1, { objective: 'Account A secret run' })],
          next_cursor: null,
        });
      },
      async () => {
        const harness = createRunsHarness(page1AccountA);
        harness.render();

        const loadMoreButton = harness.getLoadMoreButton();
        assert.ok(loadMoreButton);
        (loadMoreButton.props.onClick as () => void)();

        // Switch auth token to Account B while Account A's cursor fetch is in flight
        storage.set('cerebro.access_token', 'token-account-b');
        harness.setQueryData(
          runsApi.adaptRunCollection({
            items: [makeRunDto(90, { objective: 'Account B run' })],
            next_cursor: null,
          }),
        );
        harness.render();

        releaseFetch();
        await flushAsync();
        harness.render();

        assert.deepEqual(
          harness.getRenderedRuns().map((r) => r.id),
          ['run-history-90'],
          'Stale Account A older page must not leak into Account B history',
        );
        harness.unmount();
      },
    );
  } finally {
    (globalThis as unknown as { window: unknown }).window = originalWindow;
  }
});

async function withDisjointBoundaryHistory(
  olderDtos: readonly Record<string, unknown>[],
  fn: (harness: ReturnType<typeof createRunsHarness>) => void | Promise<void>,
): Promise<void> {
  const page1Initial = runsApi.adaptRunCollection({
    items: [
      makeRunDto(51),
      makeRunDto(50),
      makeRunDto(49, { status: 'running', completed_at: null }),
    ],
    next_cursor: 'cursor-after-49',
  });

  await withMockApiAdapter(
    async (config) => {
      const cursor = (config.params as Record<string, unknown> | undefined)?.cursor;
      assert.equal(cursor, 'cursor-after-49');
      return buildAxiosResponse(config, {
        items: olderDtos,
        next_cursor: null,
      });
    },
    async () => {
      const harness = createRunsHarness(page1Initial);
      try {
        harness.renderUntilSettled();
        const loadMoreButton = harness.getLoadMoreButton();
        assert.ok(loadMoreButton);
        (loadMoreButton.props.onClick as () => void)();
        await flushAsync();
        harness.renderUntilSettled();
        await fn(harness);
      } finally {
        harness.unmount();
      }
    },
  );
}

test('retained page boundary syncs changed record on same page-1 IDs before displacement by a new run', async () => {
  await withDisjointBoundaryHistory([makeRunDto(48), makeRunDto(47)], (harness) => {
    assert.deepEqual(
      harness.getRenderedRuns().map((r) => [r.id, r.status]),
      [
        ['run-history-51', 'completed'],
        ['run-history-50', 'completed'],
        ['run-history-49', 'running'],
        ['run-history-48', 'completed'],
        ['run-history-47', 'completed'],
      ],
    );

    // Same page-1 IDs [51, 50, 49], but run 49 transitions from running to completed
    harness.setQueryData(
      runsApi.adaptRunCollection({
        items: [
          makeRunDto(51),
          makeRunDto(50),
          makeRunDto(49, {
            status: 'completed',
            updated_at: '2026-12-30T10:49:45Z',
            completed_at: '2026-12-30T10:49:45Z',
          }),
        ],
        next_cursor: 'cursor-after-49',
      }),
    );
    harness.renderUntilSettled();
    assert.equal(
      harness.getRenderedRuns().find((r) => r.id === 'run-history-49')?.status,
      'completed',
    );

    // New run 52 arrives and displaces run 49 off page 1
    harness.setQueryData(
      runsApi.adaptRunCollection({
        items: [makeRunDto(52), makeRunDto(51), makeRunDto(50)],
        next_cursor: 'cursor-after-50',
      }),
    );
    harness.renderUntilSettled();

    assert.deepEqual(
      harness.getRenderedRuns().map((r) => [r.id, r.status]),
      [
        ['run-history-52', 'completed'],
        ['run-history-51', 'completed'],
        ['run-history-50', 'completed'],
        ['run-history-49', 'completed'],
        ['run-history-48', 'completed'],
        ['run-history-47', 'completed'],
      ],
      'Displaced boundary run 49 must retain completed status instead of reverting to stale running',
    );
  });
});

test('merge preserves terminal status over stale active status for rendering and stored history', async () => {
  const activeRun = runsApi.adaptRun(makeRunDto(49, { status: 'running', completed_at: null })).value;
  const terminalRun = runsApi.adaptRun(makeRunDto(49, { status: 'completed' })).value;
  assert.ok(activeRun && terminalRun);

  const mergedStalePrimary = mergeUniqueRuns([activeRun], [terminalRun]);
  assert.equal(mergedStalePrimary.length, 1);
  assert.equal(mergedStalePrimary[0].status, 'completed');

  const mergedTerminalPrimary = mergeUniqueRuns([terminalRun], [activeRun]);
  assert.equal(mergedTerminalPrimary.length, 1);
  assert.equal(mergedTerminalPrimary[0].status, 'completed');

  await withDisjointBoundaryHistory([makeRunDto(48), makeRunDto(47)], (harness) => {
    // Run 49 completes on page 1
    harness.setQueryData(
      runsApi.adaptRunCollection({
        items: [makeRunDto(51), makeRunDto(50), makeRunDto(49, { status: 'completed' })],
        next_cursor: 'cursor-after-49',
      }),
    );
    harness.renderUntilSettled();

    // Stale page-1 poll arrives claiming run 49 is still running
    harness.setQueryData(
      runsApi.adaptRunCollection({
        items: [
          makeRunDto(51),
          makeRunDto(50),
          makeRunDto(49, { status: 'running', completed_at: null }),
        ],
        next_cursor: 'cursor-after-49',
      }),
    );
    harness.renderUntilSettled();
    assert.equal(
      harness.getRenderedRuns().find((r) => r.id === 'run-history-49')?.status,
      'completed',
      'Rendering must preserve terminal status over stale active page-1 record',
    );

    // New run 52 displaces run 49 off page 1; stored cursor history must still hold completed
    harness.setQueryData(
      runsApi.adaptRunCollection({
        items: [makeRunDto(52), makeRunDto(51), makeRunDto(50)],
        next_cursor: 'cursor-after-50',
      }),
    );
    harness.renderUntilSettled();
    assert.equal(
      harness.getRenderedRuns().find((r) => r.id === 'run-history-49')?.status,
      'completed',
      'Stored cursor state must preserve terminal status over stale active page-1 record',
    );
  });
});

test('sync effect settles without render loops on unchanged or stale active page-1 refreshes', async () => {
  await withDisjointBoundaryHistory([makeRunDto(48)], (harness) => {
    // Update run 49 to completed; should settle in 2 renders (1 update + 1 settle)
    harness.setQueryData(
      runsApi.adaptRunCollection({
        items: [makeRunDto(51), makeRunDto(50), makeRunDto(49, { status: 'completed' })],
        next_cursor: 'cursor-after-49',
      }),
    );
    assert.equal(harness.renderUntilSettled(), 2);

    // Freshly adapted structurally identical page-1 refresh must trigger 0 state updates
    const updatesBeforeIdentical = harness.getStateUpdateCount();
    harness.setQueryData(
      runsApi.adaptRunCollection({
        items: [makeRunDto(51), makeRunDto(50), makeRunDto(49, { status: 'completed' })],
        next_cursor: 'cursor-after-49',
      }),
    );
    assert.equal(harness.renderUntilSettled(), 1);
    assert.equal(harness.getStateUpdateCount(), updatesBeforeIdentical);

    // Stale active page-1 refresh against stored terminal run 49 must trigger 0 state updates
    const updatesBeforeStale = harness.getStateUpdateCount();
    harness.setQueryData(
      runsApi.adaptRunCollection({
        items: [
          makeRunDto(51),
          makeRunDto(50),
          makeRunDto(49, { status: 'running', completed_at: null }),
        ],
        next_cursor: 'cursor-after-49',
      }),
    );
    assert.equal(harness.renderUntilSettled(), 1);
    assert.equal(harness.getStateUpdateCount(), updatesBeforeStale);
  });
});

test('first cursor request in flight preserves boundary completion after displacement before response arrives', async () => {
  const page1Initial = runsApi.adaptRunCollection({
    items: [
      makeRunDto(51),
      makeRunDto(50),
      makeRunDto(49, { status: 'running', completed_at: null }),
    ],
    next_cursor: 'cursor-after-49',
  });

  let releaseFetch!: () => void;
  const gate = new Promise<void>((resolve) => {
    releaseFetch = resolve;
  });

  await withMockApiAdapter(
    async (config) => {
      assert.equal((config.params as Record<string, unknown> | undefined)?.cursor, 'cursor-after-49');
      await gate;
      return buildAxiosResponse(config, {
        items: [makeRunDto(48), makeRunDto(47)],
        next_cursor: null,
      });
    },
    async () => {
      const harness = createRunsHarness(page1Initial);
      try {
        harness.renderUntilSettled();
        const loadMoreButton = harness.getLoadMoreButton();
        assert.ok(loadMoreButton);
        (loadMoreButton.props.onClick as () => void)();
        harness.renderUntilSettled();

        // While first cursor request is in flight, boundary run 49 completes on page 1
        harness.setQueryData(
          runsApi.adaptRunCollection({
            items: [
              makeRunDto(51),
              makeRunDto(50),
              makeRunDto(49, {
                status: 'completed',
                updated_at: '2026-12-30T10:49:45Z',
                completed_at: '2026-12-30T10:49:45Z',
              }),
            ],
            next_cursor: 'cursor-after-49',
          }),
        );
        harness.renderUntilSettled();

        // New run 52 arrives and displaces run 49 off page 1 before cursor response arrives
        harness.setQueryData(
          runsApi.adaptRunCollection({
            items: [makeRunDto(52), makeRunDto(51), makeRunDto(50)],
            next_cursor: 'cursor-after-50',
          }),
        );
        harness.renderUntilSettled();

        releaseFetch();
        await flushAsync();
        harness.renderUntilSettled();

        assert.deepEqual(
          harness.getRenderedRuns().map((r) => [r.id, r.status]),
          [
            ['run-history-52', 'completed'],
            ['run-history-51', 'completed'],
            ['run-history-50', 'completed'],
            ['run-history-49', 'completed'],
            ['run-history-48', 'completed'],
            ['run-history-47', 'completed'],
          ],
          'First-page response must merge latest retained state instead of reverting displaced boundary run 49 to running',
        );
      } finally {
        harness.unmount();
      }
    },
  );
});

test('first cursor request in flight is invalidated by disjoint or unrenderable head before response arrives', async () => {
  const page1Initial = runsApi.adaptRunCollection({
    items: [makeRunDto(51), makeRunDto(50)],
    next_cursor: 'cursor-after-50',
  });

  // Case 1: disjoint head jump during first cursor load
  let releaseDisjoint!: () => void;
  const disjointGate = new Promise<void>((resolve) => {
    releaseDisjoint = resolve;
  });

  await withMockApiAdapter(
    async (config) => {
      await disjointGate;
      return buildAxiosResponse(config, {
        items: [makeRunDto(49), makeRunDto(48)],
        next_cursor: null,
      });
    },
    async () => {
      const harness = createRunsHarness(page1Initial);
      try {
        harness.renderUntilSettled();
        const loadMoreButton = harness.getLoadMoreButton();
        assert.ok(loadMoreButton);
        (loadMoreButton.props.onClick as () => void)();
        harness.renderUntilSettled();

        harness.setQueryData(
          runsApi.adaptRunCollection({
            items: [makeRunDto(99)],
            next_cursor: 'cursor-after-99',
          }),
        );
        harness.renderUntilSettled();

        // While the stale first-page request is still in flight, the disjoint head must already
        // have invalidated it so pagination is not stuck loading on the new head.
        const freshButton = harness.getLoadMoreButton();
        assert.ok(freshButton, 'Fresh next_cursor must be shown immediately after disjoint head jump');
        assert.equal(
          freshButton.props.disabled,
          false,
          'Disjoint head jump during first load must clear in-flight loading state immediately',
        );

        releaseDisjoint();
        await flushAsync();
        harness.renderUntilSettled();

        assert.deepEqual(
          harness.getRenderedRuns().map((r) => r.id),
          ['run-history-99'],
          'Stale first-page cursor response must be discarded after disjoint head jump during load',
        );
        assert.ok(harness.getLoadMoreButton(), 'Fresh next_cursor must remain available after reset');
      } finally {
        harness.unmount();
      }
    },
  );

  // Case 2: unrenderable head during first cursor load
  let releaseUnrenderable!: () => void;
  const unrenderableGate = new Promise<void>((resolve) => {
    releaseUnrenderable = resolve;
  });

  await withMockApiAdapter(
    async (config) => {
      await unrenderableGate;
      return buildAxiosResponse(config, {
        items: [makeRunDto(49), makeRunDto(48)],
        next_cursor: null,
      });
    },
    async () => {
      const harness = createRunsHarness(page1Initial);
      try {
        harness.renderUntilSettled();
        const loadMoreButton = harness.getLoadMoreButton();
        assert.ok(loadMoreButton);
        (loadMoreButton.props.onClick as () => void)();
        harness.renderUntilSettled();

        harness.setQueryData(runsApi.adaptRunCollection({ items: 'malformed-payload' }));
        harness.renderUntilSettled();

        // Recover to the same head [51, 50] before the stale response resolves; the prior
        // unrenderable transition must have invalidated the in-flight request.
        harness.setQueryData(page1Initial);
        harness.renderUntilSettled();

        releaseUnrenderable();
        await flushAsync();
        harness.renderUntilSettled();

        assert.deepEqual(
          harness.getRenderedRuns().map((r) => r.id),
          ['run-history-51', 'run-history-50'],
          'Stale first-page cursor response must be discarded after unrenderable head during load',
        );
      } finally {
        harness.unmount();
      }
    },
  );
});

test('later-page request in flight preserves older-page cancellation completed before delayed page arrival', async () => {
  const page1 = runsApi.adaptRunCollection({
    items: [makeRunDto(51), makeRunDto(50)],
    next_cursor: 'cursor-page-2',
  });

  let releasePage3!: () => void;
  const page3Gate = new Promise<void>((resolve) => {
    releasePage3 = resolve;
  });

  await withMockApiAdapter(
    async (config) => {
      const cursor = (config.params as Record<string, unknown> | undefined)?.cursor;
      if (cursor === 'cursor-page-2') {
        return buildAxiosResponse(config, {
          items: [makeRunDto(49, { status: 'running', completed_at: null }), makeRunDto(48)],
          next_cursor: 'cursor-page-3',
        });
      }
      if (cursor === 'cursor-page-3') {
        await page3Gate;
        return buildAxiosResponse(config, {
          items: [makeRunDto(47), makeRunDto(46)],
          next_cursor: null,
        });
      }
      throw new Error(`Unexpected cursor ${String(cursor)}`);
    },
    async () => {
      const harness = createRunsHarness(page1, {
        onCancel: async (runId) =>
          runsApi.adaptRun(makeRunDto(49, { run_id: runId, status: 'cancelled' })),
      });
      try {
        harness.renderUntilSettled();
        const page2Button = harness.getLoadMoreButton();
        assert.ok(page2Button);
        (page2Button.props.onClick as () => void)();
        await flushAsync();
        harness.renderUntilSettled();

        const page3Button = harness.getLoadMoreButton();
        assert.ok(page3Button);
        (page3Button.props.onClick as () => void)();
        harness.renderUntilSettled();

        // Cancel older run 49 while page 3 request is still in flight
        const tables = findElements(
          harness.render(),
          (el) => typeof el.type === 'function' && el.type.name === 'RunLedgerTable',
        );
        const onCancel = tables[0].props.onCancel as (run: { id: string }) => void;
        onCancel({ id: 'run-history-49' });
        await flushAsync();
        harness.renderUntilSettled();

        assert.equal(
          harness.getRenderedRuns().find((r) => r.id === 'run-history-49')?.status,
          'cancelled',
        );

        // Delayed page 3 response arrives
        releasePage3();
        await flushAsync();
        harness.renderUntilSettled();

        assert.deepEqual(
          harness.getRenderedRuns().map((r) => [r.id, r.status]),
          [
            ['run-history-51', 'completed'],
            ['run-history-50', 'completed'],
            ['run-history-49', 'cancelled'],
            ['run-history-48', 'completed'],
            ['run-history-47', 'completed'],
            ['run-history-46', 'completed'],
          ],
          'Delayed page 3 arrival must preserve run 49 cancellation and existing run order',
        );
      } finally {
        harness.unmount();
      }
    },
  );
});

test('delayed cancelling response does not downgrade an already-observed terminal run', async () => {
  let releaseCancel!: () => void;
  const cancelGate = new Promise<void>((resolve) => {
    releaseCancel = resolve;
  });

  const page1Initial = runsApi.adaptRunCollection({
    items: [
      makeRunDto(51),
      makeRunDto(50),
      makeRunDto(49, { status: 'running', completed_at: null }),
    ],
    next_cursor: 'cursor-after-49',
  });

  await withMockApiAdapter(
    async (config) =>
      buildAxiosResponse(config, {
        items: [makeRunDto(48)],
        next_cursor: null,
      }),
    async () => {
      const harness = createRunsHarness(page1Initial, {
        onCancel: async (runId) => {
          await cancelGate;
          return runsApi.adaptRun(
            makeRunDto(49, { run_id: runId, status: 'cancelling', completed_at: null }),
          );
        },
      });
      try {
        harness.renderUntilSettled();
        const loadMoreButton = harness.getLoadMoreButton();
        assert.ok(loadMoreButton);
        (loadMoreButton.props.onClick as () => void)();
        await flushAsync();
        harness.renderUntilSettled();

        // Start cancelling run 49 (delayed non-terminal 'cancelling' response)
        const tables = findElements(
          harness.render(),
          (el) => typeof el.type === 'function' && el.type.name === 'RunLedgerTable',
        );
        const onCancel = tables[0].props.onCancel as (run: { id: string }) => void;
        onCancel({ id: 'run-history-49' });

        // Before cancel resolves, poll observes run 49 reached terminal 'completed',
        // and then a newer run 52 displaces run 49 off page 1 into retained history.
        harness.setQueryData(
          runsApi.adaptRunCollection({
            items: [makeRunDto(51), makeRunDto(50), makeRunDto(49, { status: 'completed' })],
            next_cursor: 'cursor-after-49',
          }),
        );
        harness.renderUntilSettled();
        harness.setQueryData(
          runsApi.adaptRunCollection({
            items: [makeRunDto(52), makeRunDto(51), makeRunDto(50)],
            next_cursor: 'cursor-after-50',
          }),
        );
        harness.renderUntilSettled();
        assert.equal(
          harness.getRenderedRuns().find((r) => r.id === 'run-history-49')?.status,
          'completed',
        );

        // Delayed non-terminal 'cancelling' response now arrives
        releaseCancel();
        await flushAsync();
        harness.renderUntilSettled();

        assert.equal(
          harness.getRenderedRuns().find((r) => r.id === 'run-history-49')?.status,
          'completed',
          'Delayed cancelling response must not downgrade retained terminal run in cursor state',
        );
      } finally {
        harness.unmount();
      }
    },
  );
});
