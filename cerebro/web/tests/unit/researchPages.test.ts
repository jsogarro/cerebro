import assert from 'node:assert/strict';
import fs from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import axios from 'axios';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import ts from 'typescript';

const currentDir = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(currentDir, '../..');
const srcRoot = path.join(webRoot, 'src');

interface MockQueryState {
  data: unknown;
  isLoading: boolean;
  isError: boolean;
  error: unknown;
  isFetching: boolean;
  refetch: () => Promise<unknown>;
}

interface MockMutationState {
  isPending: boolean;
  isError: boolean;
  error: unknown;
  mutate: (...args: unknown[]) => void;
  reset: () => void;
}

interface RecordedButton {
  text: string;
  type?: string;
  disabled?: boolean;
  onClick?: () => void;
}

const noop = (): void => {
  /* Read-only unit tests do not invoke mutation callbacks. */
};

const noopAsync = (): Promise<void> => Promise.resolve();

const mockState: {
  projectsQuery: MockQueryState;
  projectQuery: MockQueryState;
  createMutation: MockMutationState;
  recordedButtons: RecordedButton[];
} = {
  projectsQuery: {
    data: [],
    isLoading: false,
    isError: false,
    error: null,
    isFetching: false,
    refetch: noopAsync,
  },
  projectQuery: {
    data: undefined,
    isLoading: false,
    isError: false,
    error: null,
    isFetching: false,
    refetch: noopAsync,
  },
  createMutation: {
    isPending: false,
    isError: false,
    error: null,
    mutate: noop,
    reset: noop,
  },
  recordedButtons: [],
};

(globalThis as Record<string, unknown>).researchTestMocks = mockState;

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

const researchApiFile = path.join(srcRoot, 'api', 'research.ts');
const websocketApiFile = path.join(srcRoot, 'api', 'websocket.ts');
const buttonUiFile = path.join(srcRoot, 'components', 'ui', 'button.tsx');

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === 'mock:real-button') {
      return { url: `${pathToFileURL(buttonUiFile).href}?real=1`, shortCircuit: true };
    }
    if (specifier.startsWith('@/')) {
      const target = resolveTsTarget(path.join(srcRoot, specifier.slice(2)));
      if (target) {
        return { url: pathToFileURL(target).href, shortCircuit: true };
      }
    }
    if ((specifier.startsWith('./') || specifier.startsWith('../')) && context.parentURL) {
      const parentPath = fileURLToPath(context.parentURL.split('?')[0]);
      const parentDir = path.dirname(parentPath);
      const target = resolveTsTarget(path.resolve(parentDir, specifier));
      if (target) {
        return { url: pathToFileURL(target).href, shortCircuit: true };
      }
    }
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    const cleanUrl = url.split('?')[0];
    if (cleanUrl === pathToFileURL(researchApiFile).href) {
      return {
        format: 'module',
        shortCircuit: true,
        source: `
          const state = globalThis.researchTestMocks;
          export const useResearchProjects = () => state.projectsQuery;
          export const useResearchProject = () => state.projectQuery;
          export const useCreateResearch = () => state.createMutation;
        `,
      };
    }
    if (cleanUrl === pathToFileURL(websocketApiFile).href) {
      return {
        format: 'module',
        shortCircuit: true,
        source: `
          export const wsManager = {
            connect() {},
            disconnect() {},
            subscribe() { return () => {}; },
            onOpen() { return () => {}; },
            send() {},
          };
        `,
      };
    }
    if (cleanUrl === pathToFileURL(buttonUiFile).href && !url.includes('?real=1')) {
      return {
        format: 'module',
        shortCircuit: true,
        source: `
          import React from 'react';
          import { Button as RealButton, buttonVariants } from 'mock:real-button';
          function extractText(node) {
            if (typeof node === 'string' || typeof node === 'number') return String(node);
            if (Array.isArray(node)) return node.map(extractText).join('');
            if (node && typeof node === 'object' && node.props && node.props.children) {
              return extractText(node.props.children);
            }
            return '';
          }
          export { buttonVariants };
          export const Button = React.forwardRef((props, ref) => {
            globalThis.researchTestMocks.recordedButtons.push({
              text: extractText(props.children).trim(),
              type: props.type,
              disabled: props.disabled,
              onClick: props.onClick,
            });
            return React.createElement(RealButton, { ...props, ref });
          });
          Button.displayName = 'ButtonSpy';
        `,
      };
    }
    if (cleanUrl.endsWith('.tsx')) {
      const filePath = fileURLToPath(cleanUrl);
      const raw = fs.readFileSync(filePath, 'utf8');
      const transpiled = ts.transpileModule(raw, {
        fileName: filePath,
        compilerOptions: {
          module: ts.ModuleKind.ESNext,
          target: ts.ScriptTarget.ES2022,
          jsx: ts.JsxEmit.ReactJSX,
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

const { Research } = await import('../../src/pages/Research.tsx');
const { ResearchDetail } = await import('../../src/pages/ResearchDetail.tsx');

function resetMocks() {
  mockState.projectsQuery = {
    data: [],
    isLoading: false,
    isError: false,
    error: null,
    isFetching: false,
    refetch: noopAsync,
  };
  mockState.projectQuery = {
    data: undefined,
    isLoading: false,
    isError: false,
    error: null,
    isFetching: false,
    refetch: noopAsync,
  };
  mockState.createMutation = {
    isPending: false,
    isError: false,
    error: null,
    mutate: noop,
    reset: noop,
  };
  mockState.recordedButtons = [];
}

function makeAxiosStatusError(status: number, message: string): unknown {
  return new axios.AxiosError(
    message,
    axios.AxiosError.ERR_BAD_RESPONSE,
    undefined,
    undefined,
    {
      status,
      statusText: String(status),
      headers: {},
      config: { headers: new axios.AxiosHeaders() },
      data: { detail: 'raw internal detail should not leak' },
    },
  );
}

function renderResearchList(): string {
  return renderToStaticMarkup(
    React.createElement(
      MemoryRouter,
      { initialEntries: ['/app/research'] },
      React.createElement(
        Routes,
        null,
        React.createElement(Route, {
          path: '/app/research',
          element: React.createElement(Research),
        }),
      ),
    ),
  );
}

function renderResearchDetail(id: string): string {
  return renderToStaticMarkup(
    React.createElement(
      MemoryRouter,
      { initialEntries: [`/app/research/${id}`] },
      React.createElement(ResearchDetail, { id }),
    ),
  );
}

test('Research list GET failure shows unavailable alert with safe retry instead of empty state and preserves draft trigger', () => {
  resetMocks();
  let refetchCalls = 0;
  mockState.projectsQuery = {
    data: undefined,
    isLoading: false,
    isError: true,
    error: makeAxiosStatusError(503, 'Request failed with status code 503'),
    isFetching: false,
    refetch: async () => {
      refetchCalls += 1;
    },
  };

  const html = renderResearchList();

  assert.doesNotMatch(html, /No research drafts found/i);
  assert.match(html, /role="alert"/);
  assert.match(html, /Research drafts are unavailable/);
  assert.match(html, /Request failed with status code 503/);
  assert.doesNotMatch(html, /raw internal detail should not leak/);
  assert.match(html, /New Research Draft/);
  assert.match(html, /Go to Workflows/);

  const retryButton = mockState.recordedButtons.find((btn) =>
    /Retry research drafts/i.test(btn.text),
  );
  assert.ok(retryButton, 'Expected a Retry research drafts button');
  assert.equal(retryButton.type, 'button');
  assert.equal(retryButton.disabled, false);
  assert.equal(typeof retryButton.onClick, 'function');
  retryButton.onClick?.();
  assert.equal(refetchCalls, 1);
});

test('Research list retry button disables while refetch is in flight', () => {
  resetMocks();
  mockState.projectsQuery = {
    data: undefined,
    isLoading: false,
    isError: true,
    error: new Error('Network Error'),
    isFetching: true,
    refetch: noopAsync,
  };

  const html = renderResearchList();
  assert.match(html, /Retrying research drafts/);
  const retryButton = mockState.recordedButtons.find((btn) =>
    /Retrying research drafts/i.test(btn.text),
  );
  assert.ok(retryButton);
  assert.equal(retryButton.disabled, true);
});

test('Research list preserves empty state when GET succeeds with an empty array', () => {
  resetMocks();
  mockState.projectsQuery = {
    data: [],
    isLoading: false,
    isError: false,
    error: null,
    isFetching: false,
    refetch: noopAsync,
  };

  const html = renderResearchList();
  assert.match(html, /No research drafts found\./);
  assert.doesNotMatch(html, /Research drafts are unavailable/);
  assert.match(html, /New Research Draft/);
  assert.match(html, /href="\/app\/workflows"/);
  assert.doesNotMatch(html, /Researcher Alpha|Gathering Q1 reports|Research in progress\.\.\.|Start Research/);
});

test('Research list treats missing non-array response as unavailable rather than empty', () => {
  resetMocks();
  mockState.projectsQuery = {
    data: undefined,
    isLoading: false,
    isError: false,
    error: null,
    isFetching: false,
    refetch: noopAsync,
  };

  const html = renderResearchList();
  assert.doesNotMatch(html, /No research drafts found/i);
  assert.match(html, /Research drafts are unavailable/);
  assert.match(html, /Retry research drafts/);
});

test('ResearchDetail non-404 GET failure shows unavailable alert with safe retry instead of Project not found', () => {
  resetMocks();
  let refetchCalls = 0;
  mockState.projectQuery = {
    data: undefined,
    isLoading: false,
    isError: true,
    error: makeAxiosStatusError(500, 'Request failed with status code 500'),
    isFetching: false,
    refetch: async () => {
      refetchCalls += 1;
    },
  };

  const html = renderResearchDetail('RES-101');

  assert.doesNotMatch(html, /Project not found/i);
  assert.match(html, /role="alert"/);
  assert.match(html, /Research draft is unavailable/);
  assert.match(html, /Request failed with status code 500/);
  assert.doesNotMatch(html, /raw internal detail should not leak/);
  assert.match(html, /Back to Research Drafts/);

  const retryButton = mockState.recordedButtons.find((btn) =>
    /Retry research draft/i.test(btn.text),
  );
  assert.ok(retryButton, 'Expected a Retry research draft button');
  assert.equal(retryButton.type, 'button');
  assert.equal(retryButton.disabled, false);
  assert.equal(typeof retryButton.onClick, 'function');
  retryButton.onClick?.();
  assert.equal(refetchCalls, 1);
});

test('ResearchDetail retry button disables while refetch is in flight', () => {
  resetMocks();
  mockState.projectQuery = {
    data: undefined,
    isLoading: false,
    isError: true,
    error: new Error('Network Error'),
    isFetching: true,
    refetch: noopAsync,
  };

  const html = renderResearchDetail('RES-101');
  assert.match(html, /Retrying research draft/);
  const retryButton = mockState.recordedButtons.find((btn) =>
    /Retrying research draft/i.test(btn.text),
  );
  assert.ok(retryButton);
  assert.equal(retryButton.disabled, true);
});

test('ResearchDetail preserves actual 404 Project not found behavior', () => {
  resetMocks();
  mockState.projectQuery = {
    data: undefined,
    isLoading: false,
    isError: true,
    error: makeAxiosStatusError(404, 'Request failed with status code 404'),
    isFetching: false,
    refetch: noopAsync,
  };

  const html = renderResearchDetail('RES-404');

  assert.match(html, /Project not found/);
  assert.doesNotMatch(html, /Research draft is unavailable/);
  assert.doesNotMatch(html, /Retry research draft/);
});

test('ResearchDetail preserves draft detail view when GET succeeds', () => {
  resetMocks();
  mockState.projectQuery = {
    data: {
      id: 'RES-101',
      title: 'Q2 Competitor Analysis',
      status: 'draft',
      query: { text: 'Compare open-source evaluation harnesses.' },
    },
    isLoading: false,
    isError: false,
    error: null,
    isFetching: false,
    refetch: noopAsync,
  };

  const html = renderResearchDetail('RES-101');

  assert.match(html, /Q2 Competitor Analysis/);
  assert.match(html, /RES-101/);
  assert.match(html, /Draft Project Status/);
  assert.match(html, /Compare open-source evaluation harnesses\./);
  assert.match(html, /Launch live run in Workflows/);
});
