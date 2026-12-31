import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { getAccessToken } from '@/api/auth';
import { fetchRuns, useCancelRun, type RunRecord } from '@/api/runs';
import type { CollectionContract } from '@/api/workbench';
import {
  applyCancelledRunUpdate,
  applyLoadedPageState,
  areRunListsEquivalent,
  computeLifecycleUpdate,
  createInitialCursorState,
  deriveLedgerPagination,
  describeApiError,
  evaluateLoadedHistoryPage,
  hasRunOverlap,
  mergeUniqueRuns,
  REPEATED_CURSOR_ERROR,
  type CursorPageState,
} from './runsHistoryHelpers';

interface CancelState {
  cancellingRunId: string | null;
  cancellationError: { runId: string; message: string } | null;
  handleCancel: (run: { id: string }) => Promise<void>;
}

function useRunCancellation(
  isMountedRef: { current: boolean },
  onCancelled: (runId: string, cancelledRun: RunRecord) => void,
): CancelState {
  const cancelMutation = useCancelRun();
  const [cancellingRunId, setCancellingRunId] = useState<string | null>(null);
  const [cancellationError, setCancellationError] = useState<{ runId: string; message: string } | null>(null);
  const cancellationInFlightRef = useRef(false);

  const handleCancel = async (run: { id: string }) => {
    if (cancellationInFlightRef.current) return;
    cancellationInFlightRef.current = true;
    setCancellingRunId(run.id);
    setCancellationError(null);
    try {
      const cancelledContract = await cancelMutation.mutateAsync(run.id);
      if (isMountedRef.current && cancelledContract.value) {
        onCancelled(run.id, cancelledContract.value);
      }
    } catch (error) {
      if (isMountedRef.current) {
        setCancellationError({ runId: run.id, message: describeApiError(error) });
      }
    } finally {
      cancellationInFlightRef.current = false;
      if (isMountedRef.current) setCancellingRunId(null);
    }
  };

  return { cancellingRunId, cancellationError, handleCancel };
}

interface HistoryRefs {
  isMountedRef: { current: boolean };
  generationRef: { current: number };
  loadingMoreRef: { current: boolean };
  loadedCursorsRef: { current: Set<string> };
  latestVisibleRunsRef: { current: readonly RunRecord[] };
}

interface LoadMoreContext {
  activeNextCursor: string | null;
  initialVisibleRuns: readonly RunRecord[];
  focusFirstNewRun: boolean;
  refs: HistoryRefs;
  announce: (message: string) => void;
  setPendingFocusRunId: (runId: string | null) => void;
  setCursorState: (updater: (prev: CursorPageState) => CursorPageState) => void;
}

function applyFetchedHistoryPage(
  ctx: LoadMoreContext,
  page: CollectionContract<RunRecord>,
  requestedCursor: string,
): void {
  const { refs } = ctx;
  const existingIds = new Set(refs.latestVisibleRunsRef.current.map((run) => run.id));
  const nextLoaded = new Set(refs.loadedCursorsRef.current);
  if (page.presentation.state !== 'malformed') nextLoaded.add(requestedCursor);
  const outcome = evaluateLoadedHistoryPage(page, existingIds, nextLoaded);
  if (outcome.kind === 'malformed') {
    ctx.setCursorState((prev) => ({ ...prev, error: outcome.error }));
    return;
  }
  const firstNewRun = outcome.items.find((run) => !existingIds.has(run.id));
  refs.loadedCursorsRef.current = nextLoaded;
  ctx.setCursorState((prev) => applyLoadedPageState(prev, outcome));
  if (ctx.focusFirstNewRun && firstNewRun) ctx.setPendingFocusRunId(firstNewRun.id);
  if (outcome.announcement) ctx.announce(outcome.announcement);
}

async function loadNextHistoryPage(ctx: LoadMoreContext): Promise<void> {
  const { refs } = ctx;
  if (refs.loadingMoreRef.current || ctx.activeNextCursor === null) return;
  if (refs.loadedCursorsRef.current.has(ctx.activeNextCursor)) {
    ctx.setCursorState((prev) => ({
      ...prev,
      hasLoadedExtra: true,
      hasMore: false,
      nextCursor: null,
      error: REPEATED_CURSOR_ERROR,
    }));
    return;
  }

  const requestToken = getAccessToken();
  const generation = refs.generationRef.current;
  const isCurrentRequest = () =>
    refs.isMountedRef.current && refs.generationRef.current === generation && getAccessToken() === requestToken;

  refs.loadingMoreRef.current = true;
  ctx.setCursorState((prev) => ({
    ...prev,
    runs: mergeUniqueRuns(ctx.initialVisibleRuns, prev.runs),
    isLoadingMore: true,
    error: null,
  }));
  const requestedCursor = ctx.activeNextCursor;

  try {
    const page = await fetchRuns({ cursor: requestedCursor });
    if (isCurrentRequest()) applyFetchedHistoryPage(ctx, page, requestedCursor);
  } catch (error) {
    if (isCurrentRequest()) {
      ctx.setCursorState((prev) => ({ ...prev, error: describeApiError(error) }));
    }
  } finally {
    if (refs.generationRef.current === generation) refs.loadingMoreRef.current = false;
    if (isCurrentRequest()) {
      ctx.setCursorState((prev) => ({
        ...prev,
        isLoadingMore: false,
        runs: prev.hasLoadedExtra ? prev.runs : [],
      }));
    }
  }
}

function useLifecycleAnnouncer(isRenderableLedger: boolean, visibleRuns: readonly RunRecord[]) {
  const previousLifecycle = useRef<Map<string, string> | null>(null);
  const lifecycleAnnouncer = useRef<HTMLParagraphElement>(null);

  useEffect(() => {
    if (!isRenderableLedger) return;
    const { nextLifecycle, announcement } = computeLifecycleUpdate(previousLifecycle.current, visibleRuns);
    if (announcement && lifecycleAnnouncer.current) lifecycleAnnouncer.current.textContent = announcement;
    previousLifecycle.current = nextLifecycle;
  }, [isRenderableLedger, visibleRuns]);

  return lifecycleAnnouncer;
}

function useCursorResetAndSync(params: {
  authToken: string | null;
  contract: CollectionContract<RunRecord> | undefined;
  cursorState: CursorPageState;
  setCursorState: (next: CursorPageState | ((prev: CursorPageState) => CursorPageState)) => void;
  setPendingFocusRunId: (runId: string | null) => void;
  refs: HistoryRefs;
}): CursorPageState {
  const { authToken, contract, cursorState, setCursorState, setPendingFocusRunId, refs } = params;
  const { generationRef, loadingMoreRef, loadedCursorsRef } = refs;
  const isRetainingHistory = cursorState.hasLoadedExtra || cursorState.isLoadingMore;
  const authScopeChanged = cursorState.authScope !== authToken;
  const isContractRenderable =
    contract !== undefined &&
    (contract.presentation.state === 'ready' || contract.presentation.state === 'partial');
  const disjointHeadJump =
    !authScopeChanged &&
    isRetainingHistory &&
    (!isContractRenderable || !hasRunOverlap(contract.items, cursorState.runs));
  const shouldReset = authScopeChanged || disjointHeadJump;

  useEffect(() => {
    if (!shouldReset) return;
    generationRef.current += 1;
    loadingMoreRef.current = false;
    loadedCursorsRef.current = new Set();
    setPendingFocusRunId(null);
    setCursorState(createInitialCursorState(authToken));
  }, [authToken, generationRef, loadedCursorsRef, loadingMoreRef, setCursorState, setPendingFocusRunId, shouldReset]);

  useEffect(() => {
    if (shouldReset || !isRetainingHistory || !isContractRenderable) return;
    const nextRuns = mergeUniqueRuns(contract.items, cursorState.runs);
    if (!areRunListsEquivalent(cursorState.runs, nextRuns)) {
      setCursorState((prev) => {
        const mergedRuns = mergeUniqueRuns(contract.items, prev.runs);
        return areRunListsEquivalent(prev.runs, mergedRuns) ? prev : { ...prev, runs: mergedRuns };
      });
    }
  }, [contract, cursorState.runs, isContractRenderable, isRetainingHistory, setCursorState, shouldReset]);

  return shouldReset ? createInitialCursorState(authToken) : cursorState;
}

function useHistoryRefs(): HistoryRefs {
  const isMountedRef = useRef(true);
  const generationRef = useRef(0);
  const loadingMoreRef = useRef(false);
  const loadedCursorsRef = useRef<Set<string>>(new Set());
  const latestVisibleRunsRef = useRef<readonly RunRecord[]>([]);
  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      generationRef.current += 1;
    };
  }, []);
  return { isMountedRef, generationRef, loadingMoreRef, loadedCursorsRef, latestVisibleRunsRef };
}

export function useRunsHistory(contract: CollectionContract<RunRecord> | undefined) {
  const authToken = getAccessToken();
  const [cursorState, setCursorState] = useState<CursorPageState>(() =>
    createInitialCursorState(authToken),
  );
  const [pendingFocusRunId, setPendingFocusRunId] = useState<string | null>(null);
  const refs = useHistoryRefs();
  const { isMountedRef, latestVisibleRunsRef } = refs;
  const loadMoreErrorId = useId();
  const effectiveCursorState = useCursorResetAndSync({
    authToken, contract, cursorState, setCursorState, setPendingFocusRunId, refs,
  });
  const derived = deriveLedgerPagination(contract, effectiveCursorState);
  const visibleRuns = useMemo(
    () => (derived.isRenderableLedger && contract ? mergeUniqueRuns(contract.items, effectiveCursorState.runs) : []),
    [derived.isRenderableLedger, contract, effectiveCursorState.runs],
  );
  useEffect(() => { latestVisibleRunsRef.current = visibleRuns; }, [latestVisibleRunsRef, visibleRuns]);
  const lifecycleAnnouncer = useLifecycleAnnouncer(derived.isRenderableLedger, visibleRuns);
  const cancellation = useRunCancellation(isMountedRef, (runId, cancelledRun) => {
    setCursorState((prev) => {
      const nextRuns = applyCancelledRunUpdate(prev.runs, runId, cancelledRun);
      return nextRuns ? { ...prev, runs: nextRuns } : prev;
    });
  });
  const clearPendingFocusRunId = useCallback(() => { setPendingFocusRunId(null); }, []);
  const handleLoadMore = (fromKeyboard = false) =>
    loadNextHistoryPage({
      activeNextCursor: derived.activeNextCursor,
      initialVisibleRuns: visibleRuns,
      focusFirstNewRun: fromKeyboard,
      refs,
      announce: (message) => { if (lifecycleAnnouncer.current) lifecycleAnnouncer.current.textContent = message; },
      setPendingFocusRunId,
      setCursorState,
    });
  return {
    ...derived, ...cancellation, visibleRuns,
    isLoadingMore: effectiveCursorState.isLoadingMore,
    loadMoreError: effectiveCursorState.error,
    loadMoreErrorId, pendingFocusRunId, clearPendingFocusRunId, lifecycleAnnouncer, handleLoadMore,
  };
}
