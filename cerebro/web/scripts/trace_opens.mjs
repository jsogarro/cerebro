#!/usr/bin/env node
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import process from 'node:process';
import { chromium } from 'playwright';

const require = createRequire(import.meta.url);
const playwrightCli = path.join(
  path.dirname(require.resolve('playwright/package.json')),
  'cli.js',
);

const traceArgs = process.argv.slice(2);
if (traceArgs.length === 0) {
  console.error('Usage: node scripts/trace_opens.mjs <trace.zip>...');
  process.exit(2);
}

function startTraceServer(tracePath) {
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

async function stopChild(child) {
  if (child.exitCode !== null) return;
  child.kill('SIGTERM');
  await new Promise((resolve) => {
    const t = setTimeout(() => {
      if (child.exitCode === null) child.kill('SIGKILL');
      resolve();
    }, 3_000);
    child.once('exit', () => {
      clearTimeout(t);
      resolve();
    });
  });
}

async function verifyTrace(browser, rawPath) {
  const absPath = path.resolve(rawPath);
  if (!existsSync(absPath)) {
    throw new Error(`trace file not found: ${absPath}`);
  }

  const { child, url } = await startTraceServer(absPath);
  const context = await browser.newContext();
  const page = await context.newPage();
  const pageErrors = [];
  page.on('pageerror', (err) => pageErrors.push(err.message));

  try {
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
    const actionCount = await actionLocator.count();
    if (actionCount < 1) {
      throw new Error(`trace viewer rendered no actions for ${absPath}`);
    }
  } finally {
    await context.close();
    await stopChild(child);
  }
}

const browser = await chromium.launch({ headless: true });
const failures = [];
try {
  for (const rawPath of traceArgs) {
    try {
      await verifyTrace(browser, rawPath);
    } catch (err) {
      failures.push(`${rawPath}: ${err instanceof Error ? err.message : String(err)}`);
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
