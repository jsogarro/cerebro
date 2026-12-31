import axios from 'axios';
import type { RunRecord } from '@/api/runs';
import { lifecycleSemantics, type CollectionContract } from '@/api/workbench';
import { describeQueryError } from '@/components/runs/format';

export const REPEATED_CURSOR_ERROR =
  'The server repeated an already-loaded history cursor. Stopped loading to prevent duplicate runs.';

export function describeApiError(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const data: unknown = error.response?.data;
    if (
      typeof data === 'object' &&
      data !== null &&
      'detail' in data &&
      typeof data.detail === 'string'
    ) {
      return data.detail;
    }
  }
  return describeQueryError(error);
}

function isTerminalRun(run: RunRecord): boolean {
  return lifecycleSemantics[run.status].isTerminal;
}

function isDeepEqual(left: unknown, right: unknown): boolean {
  if (Object.is(left, right)) return true;
  if (typeof left !== 'object' || left === null || typeof right !== 'object' || right === null) {
    return false;
  }
  if (Array.isArray(left) || Array.isArray(right)) {
    return (
      Array.isArray(left) &&
      Array.isArray(right) &&
      left.length === right.length &&
      left.every((item, index) => isDeepEqual(item, right[index]))
    );
  }
  const leftObj = left as Record<string, unknown>;
  const rightObj = right as Record<string, unknown>;
  const leftKeys = Object.keys(leftObj);
  if (leftKeys.length !== Object.keys(rightObj).length) return false;
  return leftKeys.every(
    (key) => Object.hasOwn(rightObj, key) && isDeepEqual(leftObj[key], rightObj[key]),
  );
}

export function areRunListsEquivalent(
  left: readonly RunRecord[],
  right: readonly RunRecord[],
): boolean {
  if (left.length !== right.length) return false;
  return left.every((run, index) => isDeepEqual(run, right[index]));
}

export function mergeUniqueRuns(
  primaryRuns: readonly RunRecord[],
  extraRuns: readonly RunRecord[],
): RunRecord[] {
  const indexById = new Map<string, number>();
  const merged: RunRecord[] = [];
  for (const run of [...primaryRuns, ...extraRuns]) {
    const existingIndex = indexById.get(run.id);
    if (existingIndex === undefined) {
      indexById.set(run.id, merged.length);
      merged.push(run);
      continue;
    }
    if (!isTerminalRun(merged[existingIndex]) && isTerminalRun(run)) {
      merged[existingIndex] = run;
    }
  }
  return merged;
}

export function mergeUniqueIssues(
  primaryIssues: readonly string[],
  extraIssues: readonly string[],
): string[] {
  return Array.from(new Set([...primaryIssues, ...extraIssues]));
}

export function loadMoreButtonLabel(isLoadingMore: boolean, hasError: boolean): string {
  if (isLoadingMore) return 'Loading older runs…';
  if (hasError) return 'Retry loading older runs';
  return 'Load older runs';
}

export function historySummaryText(visibleCount: number, hasNextCursor: boolean): string {
  const formattedCount = visibleCount.toLocaleString('en-US');
  if (hasNextCursor) {
    return `Showing ${formattedCount} runs. More older runs are available.`;
  }
  return `Showing all ${formattedCount} loaded runs.`;
}

export interface EvaluatedHistoryPage {
  kind: 'malformed' | 'empty' | 'cursor-loop' | 'loaded';
  items: readonly RunRecord[];
  issues: readonly string[];
  hasMore: boolean;
  nextCursor: string | null;
  error: string | null;
  announcement: string | null;
}

function buildEmptyHistoryOutcome(
  kind: 'malformed' | 'empty',
  error: string | null,
  announcement: string | null,
): EvaluatedHistoryPage {
  return { kind, items: [], issues: [], hasMore: false, nextCursor: null, error, announcement };
}

export function evaluateLoadedHistoryPage(
  page: CollectionContract<RunRecord>,
  existingIds: ReadonlySet<string>,
  loadedCursors: ReadonlySet<string>,
): EvaluatedHistoryPage {
  if (page.presentation.state === 'malformed') {
    const detail = page.presentation.issues[0] ?? page.presentation.message;
    return buildEmptyHistoryOutcome(
      'malformed',
      `Could not interpret the next page of run history: ${detail}`,
      null,
    );
  }
  if (page.presentation.state === 'empty' || page.items.length === 0) {
    return buildEmptyHistoryOutcome('empty', null, 'No additional older runs were returned.');
  }
  const nextCursor = page.nextCursor ?? null;
  if (nextCursor && loadedCursors.has(nextCursor)) {
    return {
      kind: 'cursor-loop',
      items: page.items,
      issues: page.presentation.issues,
      hasMore: false,
      nextCursor: null,
      error: REPEATED_CURSOR_ERROR,
      announcement: null,
    };
  }
  const addedCount = page.items.filter((run) => !existingIds.has(run.id)).length;
  const suffix = nextCursor ? 'More older runs are available.' : 'All run history is now loaded.';
  return {
    kind: 'loaded',
    items: page.items,
    issues: page.presentation.issues,
    hasMore: Boolean(page.hasMore),
    nextCursor,
    error: null,
    announcement: `Loaded ${String(addedCount)} older ${addedCount === 1 ? 'run' : 'runs'}. ${suffix}`,
  };
}

export function computeLifecycleUpdate(
  previous: ReadonlyMap<string, string> | null,
  runs: readonly RunRecord[],
): { nextLifecycle: Map<string, string>; announcement: string | null } {
  const nextLifecycle = new Map(
    runs.map((run) => [run.id, lifecycleSemantics[run.status].label]),
  );
  if (!previous) {
    return { nextLifecycle, announcement: null };
  }
  const updates = runs
    .map((run) => {
      const label = lifecycleSemantics[run.status].label;
      const priorLabel = previous.get(run.id);
      return priorLabel === undefined || priorLabel === label
        ? null
        : `${run.objective} is now ${label}.`;
    })
    .filter((update): update is string => update !== null);
  const announcement = updates.length > 0 ? `Run status updated. ${updates.join(' ')}` : null;
  return { nextLifecycle, announcement };
}

export interface CursorPageState {
  authScope: string | null;
  runs: RunRecord[];
  issues: string[];
  hasLoadedExtra: boolean;
  hasMore: boolean;
  nextCursor: string | null;
  isLoadingMore: boolean;
  error: string | null;
}

export function createInitialCursorState(authScope: string | null): CursorPageState {
  return {
    authScope,
    runs: [],
    issues: [],
    hasLoadedExtra: false,
    hasMore: false,
    nextCursor: null,
    isLoadingMore: false,
    error: null,
  };
}

export function hasRunOverlap(
  primaryRuns: readonly RunRecord[],
  retainedRuns: readonly RunRecord[],
): boolean {
  if (primaryRuns.length === 0 || retainedRuns.length === 0) return false;
  const retainedIds = new Set(retainedRuns.map((run) => run.id));
  return primaryRuns.some((run) => retainedIds.has(run.id));
}

export function applyCancelledRunUpdate(
  runs: readonly RunRecord[],
  runId: string,
  cancelledRun: RunRecord,
): RunRecord[] | null {
  const index = runs.findIndex((item) => item.id === runId);
  if (index === -1) return null;
  const existing = runs[index];
  if (isTerminalRun(existing) && !isTerminalRun(cancelledRun)) return null;
  if (isDeepEqual(existing, cancelledRun)) return null;
  return runs.map((item, idx) => (idx === index ? cancelledRun : item));
}

export function applyLoadedPageState(
  prev: CursorPageState,
  outcome: EvaluatedHistoryPage,
): CursorPageState {
  return {
    ...prev,
    runs: mergeUniqueRuns(prev.runs, outcome.items),
    issues:
      outcome.issues.length > 0 ? mergeUniqueIssues(prev.issues, outcome.issues) : prev.issues,
    hasLoadedExtra: true,
    hasMore: outcome.hasMore,
    nextCursor: outcome.nextCursor,
    error: outcome.error,
  };
}

export function deriveLedgerPagination(
  contract: CollectionContract<RunRecord> | undefined,
  cursorState: CursorPageState,
) {
  const isRenderableLedger =
    contract !== undefined &&
    (contract.presentation.state === 'ready' || contract.presentation.state === 'partial');
  const allIssues = isRenderableLedger
    ? mergeUniqueIssues(contract.presentation.issues, cursorState.issues)
    : [];
  const activeHasMore = cursorState.hasLoadedExtra
    ? cursorState.hasMore
    : Boolean(contract?.hasMore);
  const activeNextCursor = cursorState.hasLoadedExtra
    ? cursorState.nextCursor
    : (contract?.nextCursor ?? null);
  const hasLoadMoreError = cursorState.error !== null;
  const hasNextCursor = activeNextCursor !== null;
  return {
    isRenderableLedger,
    allIssues,
    activeNextCursor,
    hasNextCursor,
    missingCursorNotice: activeHasMore && !hasNextCursor && !hasLoadMoreError,
    showHistoryControls: activeHasMore || cursorState.hasLoadedExtra || hasLoadMoreError,
  };
}
