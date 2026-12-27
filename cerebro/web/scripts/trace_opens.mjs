#!/usr/bin/env node
import { spawn } from 'node:child_process';
import { existsSync, realpathSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

function resolvePlaywrightCli() {
  const require = createRequire(import.meta.url);
  return path.join(
    path.dirname(require.resolve('playwright/package.json')),
    'cli.js',
  );
}

export function startTraceServer(tracePath) {
  const playwrightCli = resolvePlaywrightCli();
  return new Promise((resolve, reject) => {
    // PWTEST_UNDER_TEST=1 suppresses openTraceInBrowser's desktop window launch
    // while keeping the real Playwright trace viewer HTTP server active.
    const child = spawn(
      process.execPath,
      [playwrightCli, 'show-trace', '--host', '127.0.0.1', '--port', '0', tracePath],
      {
        env: { ...process.env, PWTEST_UNDER_TEST: '1' },
        stdio: ['ignore', 'pipe', 'pipe'],
      },
    );

    let stdout = '';
    let stderr = '';
    let settled = false;

    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        child.kill('SIGKILL');
        reject(new Error(`timed out starting trace server for ${tracePath}: ${stderr}`));
      }
    }, 15_000);

    child.stdout.on('data', (chunk) => {
      stdout += chunk.toString();
      const match = stdout.match(/Listening on (https?:\/\/[^\s]+)/);
      if (match && !settled) {
        settled = true;
        clearTimeout(timer);
        resolve({ child, url: match[1] });
      }
    });

    child.stderr.on('data', (chunk) => {
      stderr += chunk.toString();
    });

    child.once('exit', (code) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        reject(new Error(`show-trace exited (${code}) for ${tracePath}: ${stderr || stdout}`));
      }
    });
  });
}

export async function stopChild(child) {
  if (child.exitCode !== null || child.signalCode !== null) return;
  child.kill('SIGTERM');
  await new Promise((resolve) => {
    const t = setTimeout(() => {
      if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL');
      resolve();
    }, 3_000);
    child.once('exit', () => {
      clearTimeout(t);
      resolve();
    });
  });
}

async function checkTraceViewerPage(page, url, absPath) {
  const pageErrors = [];
  page.on('pageerror', (err) => pageErrors.push(err.message));

  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 20_000 });

  const actionLocator = page.locator('.actions-tree-view .action-title');
  const errorLocator = page
    .locator('.drop-target-error, .error-message')
    .or(
      page.getByText(
        /Could not load trace|Cannot load trace|Failed to load trace|Corrupted zip|End of central directory|Can't find end of central directory/i,
      ),
    );

  const outcome = await Promise.race([
    actionLocator
      .first()
      .waitFor({ state: 'visible', timeout: 20_000 })
      .then(() => 'loaded'),
    errorLocator
      .first()
      .waitFor({ state: 'visible', timeout: 20_000 })
      .then(async () => {
        const txt = await errorLocator.first().textContent().catch(() => '');
        return `error:${(txt || '').trim()}`;
      }),
  ]);

  if (outcome !== 'loaded') {
    throw new Error(`trace viewer reported error for ${absPath}: ${outcome}`);
  }
  if (pageErrors.length > 0) {
    throw new Error(`page errors loading ${absPath}: ${pageErrors.join('; ')}`);
  }
  if ((await actionLocator.count()) < 1) {
    throw new Error(`trace viewer rendered no actions for ${absPath}`);
  }
}

export async function verifyTrace(browser, rawPath, startServer = startTraceServer) {
  const absPath = path.resolve(rawPath);
  if (!existsSync(absPath)) {
    throw new Error(`trace file not found: ${absPath}`);
  }

  const { child, url } = await startServer(absPath);
  let context = null;
  try {
    context = await browser.newContext();
    const page = await context.newPage();
    await checkTraceViewerPage(page, url, absPath);
  } finally {
    try {
      if (context !== null) {
        await context.close();
      }
    } finally {
      await stopChild(child);
    }
  }
}

async function main() {
  const traceArgs = process.argv.slice(2);
  if (traceArgs.length === 0) {
    console.error('Usage: node scripts/trace_opens.mjs <trace.zip>...');
    process.exit(2);
  }

  const { chromium } = await import('playwright');
  const browser = await chromium.launch({ headless: true });
  const failures = [];
  try {
    for (const rawPath of traceArgs) {
      const absPath = path.resolve(rawPath);
      try {
        await verifyTrace(browser, rawPath);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        failures.push(`TRACE_OPEN_FAILED\t${absPath}\t${msg}`);
      }
    }
  } finally {
    await browser.close();
  }

  if (failures.length > 0) {
    for (const line of failures) {
      console.error(line);
    }
    process.exit(1);
  }
}

const isMain =
  Boolean(process.argv[1]) &&
  realpathSync(path.resolve(process.argv[1])) ===
    realpathSync(fileURLToPath(import.meta.url));
if (isMain) {
  await main();
}
