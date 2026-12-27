import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test } from '@playwright/test';

const REAL_DIR = path.dirname(fileURLToPath(import.meta.url));
const EXPECTED_INPUTS = [
  'costs.real.spec.ts',
  'helpers.ts',
  'memory.real.spec.ts',
  'sign-in.real.spec.ts',
  'workflows-runs.real.spec.ts',
];

const FORBIDDEN_STUB_PATTERNS = [
  'page.route(',
  'context.route(',
  'routeFromHAR',
  'mock-api',
] as const;

const SCREENSHOT_CALL_PATTERNS = [
  'page.screenshot(',
  'locator.screenshot(',
] as const;

function scanInputNames(): string[] {
  return readdirSync(REAL_DIR)
    .filter((name) => name.endsWith('.real.spec.ts') || name === 'helpers.ts')
    .toSorted();
}

test.describe('real-backend Playwright guard', () => {
  test('every real-backend spec and helper is scanned and contains no network stubbing', () => {
    const inputs = scanInputNames();
    expect(inputs, 'scanned real-backend spec files plus helpers.ts').toEqual(
      EXPECTED_INPUTS,
    );

    const violations: string[] = [];
    for (const fileName of inputs) {
      const source = readFileSync(path.join(REAL_DIR, fileName), 'utf-8');
      for (const forbidden of FORBIDDEN_STUB_PATTERNS) {
        if (source.includes(forbidden)) {
          violations.push(`${fileName}: contains ${forbidden}`);
        }
      }
    }
    expect(violations, 'forbidden network stubbing in real-backend specs').toEqual(
      [],
    );
  });

  test('no real-backend spec turns tracing off', () => {
    const violations: string[] = [];
    for (const fileName of scanInputNames()) {
      const source = readFileSync(path.join(REAL_DIR, fileName), 'utf-8');
      if (/\btrace\s*:\s*['"]off['"]/.test(source)) {
        violations.push(`${fileName}: sets trace: 'off'`);
      }
    }
    // The packager withholds sign-in traces by content and fails the
    // browser_artifacts receipt when one was never recorded.
    expect(violations, 'real-backend specs that disable tracing').toEqual([]);
  });

  test('only helpers.ts invokes Playwright screenshot APIs directly', () => {
    const inputs = scanInputNames();
    expect(inputs, 'scanned real-backend spec files plus helpers.ts').toEqual(
      EXPECTED_INPUTS,
    );

    const violations: string[] = [];
    for (const fileName of inputs) {
      if (fileName === 'helpers.ts') continue;
      const source = readFileSync(path.join(REAL_DIR, fileName), 'utf-8');
      for (const pattern of SCREENSHOT_CALL_PATTERNS) {
        if (source.includes(pattern)) {
          violations.push(`${fileName}: calls ${pattern} directly instead of shot()`);
        }
      }
    }
    expect(violations, 'direct screenshot calls outside helpers.ts').toEqual([]);
  });
});
