import {
  expect,
  type ConsoleMessage,
  type Page,
  type Request,
  type Response,
  type TestInfo,
} from '@playwright/test';

export interface ExpectedHttpFailure {
  method: string;
  path: string;
  status: number;
}

export interface RuntimeEvidence {
  consoleErrors: string[];
  pageErrors: string[];
  requestFailures: string[];
  unexpectedHttpFailures: string[];
  expectedHttpFailures: string[];
}

const CHROMIUM_HTTP_CONSOLE_RE =
  /^Failed to load resource: the server responded with a status of (\d+)\b/;

function isExpectedHttpConsoleError(
  message: ConsoleMessage,
  expectedHttpFailures: readonly ExpectedHttpFailure[],
): boolean {
  if (expectedHttpFailures.length === 0) return false;
  const match = CHROMIUM_HTTP_CONSOLE_RE.exec(message.text());
  if (!match) return false;
  const status = Number(match[1]);
  const location = message.location();
  if (!location.url || location.lineNumber !== 0 || location.columnNumber !== 0) {
    return false;
  }
  try {
    const pathname = new URL(location.url).pathname;
    return expectedHttpFailures.some(
      (failure) => failure.path === pathname && failure.status === status,
    );
  } catch {
    return false;
  }
}

export function observeRuntime(
  page: Page,
  expectedHttpFailures: readonly ExpectedHttpFailure[] = [],
) {
  const evidence: RuntimeEvidence = {
    consoleErrors: [],
    pageErrors: [],
    requestFailures: [],
    unexpectedHttpFailures: [],
    expectedHttpFailures: [],
  };
  const appConsoleErrors: string[] = [];

  const onConsole = (message: ConsoleMessage) => {
    if (message.type() !== 'error') return;
    const text = message.text();
    evidence.consoleErrors.push(text);
    if (!isExpectedHttpConsoleError(message, expectedHttpFailures)) {
      appConsoleErrors.push(text);
    }
  };
  const onPageError = (error: Error) => {
    evidence.pageErrors.push(error.message);
  };
  const onRequestFailed = (request: Request) => {
    evidence.requestFailures.push(
      `${request.method()} ${request.url()} — ${request.failure()?.errorText ?? 'unknown failure'}`,
    );
  };
  const onResponse = (response: Response) => {
    if (response.status() < 400) return;
    const request = response.request();
    const path = new URL(response.url()).pathname;
    const summary = `${request.method()} ${path} — ${response.status()}`;
    const expected = expectedHttpFailures.some(
      (failure) =>
        failure.method === request.method() &&
        failure.path === path &&
        failure.status === response.status(),
    );
    (expected ? evidence.expectedHttpFailures : evidence.unexpectedHttpFailures).push(summary);
  };

  page.on('console', onConsole);
  page.on('pageerror', onPageError);
  page.on('requestfailed', onRequestFailed);
  page.on('response', onResponse);

  return {
    evidence,
    nonExpectedHttpConsoleErrors(): string[] {
      return [...appConsoleErrors];
    },
    stop() {
      page.off('console', onConsole);
      page.off('pageerror', onPageError);
      page.off('requestfailed', onRequestFailed);
      page.off('response', onResponse);
    },
  };
}

export type RuntimeObserver = ReturnType<typeof observeRuntime>;

export async function finishRuntime(
  runtime: RuntimeObserver,
  testInfo: TestInfo,
  expectedObserved: readonly string[] = [],
): Promise<void> {
  runtime.stop();
  const evidence: RuntimeEvidence = {
    consoleErrors: runtime.nonExpectedHttpConsoleErrors(),
    pageErrors: [...runtime.evidence.pageErrors],
    requestFailures: [...runtime.evidence.requestFailures],
    unexpectedHttpFailures: [...runtime.evidence.unexpectedHttpFailures],
    expectedHttpFailures: runtime.evidence.expectedHttpFailures.toSorted(),
  };

  await testInfo.attach('runtime-evidence', {
    body: JSON.stringify(evidence, null, 2),
    contentType: 'application/json',
  });

  expect(evidence, 'real-backend browser console and network evidence').toEqual({
    consoleErrors: [],
    pageErrors: [],
    requestFailures: [],
    unexpectedHttpFailures: [],
    expectedHttpFailures: expectedObserved.toSorted(),
  });
}
