import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type Dispatch,
  type SetStateAction,
} from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { CITATION_EXCERPT_TTL_MS, runKeys, type ReportCitationHandle } from '@/api/runs';
import type { Evidence } from '@/api/workbench';
import {
  CITATION_PURGE_POLL_INTERVAL_MS,
  emptyCitation,
  EXPIRED_MESSAGE,
  PURGED_MESSAGE,
  runCitedPassageFetch,
  scrollAndFocusElement,
  subscribeWindowClearListeners,
  type ActiveCitationState,
  type CitationActivationInput,
} from './citedPassageHelpers';

export type { ActiveCitationState, CitationActivationInput };

function useWindowClearListeners(clearCitation: (announcement?: string) => void) {
  useEffect(() => subscribeWindowClearListeners(clearCitation), [clearCitation]);
}

function usePurgeObservationPoll(runId: string, enabled: boolean) {
  const queryClient = useQueryClient();
  useEffect(() => {
    if (!enabled || runId.length === 0) return;
    const timer = window.setInterval(() => {
      if (queryClient.isFetching({ queryKey: runKeys.evidence(runId), exact: true }) > 0) return;
      void queryClient.refetchQueries(
        { queryKey: runKeys.evidence(runId), exact: true },
        { cancelRefetch: false },
      );
    }, CITATION_PURGE_POLL_INTERVAL_MS);
    return () => {
      window.clearInterval(timer);
    };
  }, [enabled, queryClient, runId]);
}

function usePassageFocus() {
  const focusFrameRef = useRef<number | null>(null);
  const buttonsRef = useRef(new Map<string, HTMLButtonElement>());
  const excerptRegionRef = useRef<HTMLElement | null>(null);

  const cancelFocusFrame = useCallback(() => {
    if (focusFrameRef.current !== null) {
      cancelAnimationFrame(focusFrameRef.current);
      focusFrameRef.current = null;
    }
  }, []);

  const focusExcerpt = useCallback(() => {
    cancelFocusFrame();
    focusFrameRef.current = requestAnimationFrame(() => {
      scrollAndFocusElement(excerptRegionRef.current, 'nearest');
      focusFrameRef.current = null;
    });
  }, [cancelFocusFrame]);

  const focusButton = useCallback((key: string) => {
    scrollAndFocusElement(buttonsRef.current.get(key) ?? null, 'center');
  }, []);

  const registerButton = useCallback((key: string, node: HTMLButtonElement | null) => {
    if (node) buttonsRef.current.set(key, node);
    else buttonsRef.current.delete(key);
  }, []);

  return { excerptRegionRef, cancelFocusFrame, focusExcerpt, focusButton, registerButton };
}

function usePassageLifecycle(cancelFocusFrame: () => void) {
  const generationRef = useRef(0);
  const abortControllerRef = useRef<AbortController | null>(null);
  const expiryTimerRef = useRef<number | null>(null);

  const clearExpiryTimer = useCallback(() => {
    if (expiryTimerRef.current !== null) {
      window.clearTimeout(expiryTimerRef.current);
      expiryTimerRef.current = null;
    }
  }, []);

  const cancelPending = useCallback(() => {
    generationRef.current += 1;
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    clearExpiryTimer();
    cancelFocusFrame();
  }, [cancelFocusFrame, clearExpiryTimer]);

  const beginOpening = useCallback(
    (onExpire: (gen: number) => void) => {
      cancelPending();
      const gen = generationRef.current;
      const controller = new AbortController();
      abortControllerRef.current = controller;
      expiryTimerRef.current = window.setTimeout(() => {
        onExpire(gen);
      }, CITATION_EXCERPT_TTL_MS);
      return { gen, signal: controller.signal };
    },
    [cancelPending],
  );

  const isCurrentGen = useCallback((gen: number) => generationRef.current === gen, []);
  useEffect(() => cancelPending, [cancelPending]);
  return { cancelPending, clearExpiryTimer, beginOpening, isCurrentGen };
}

interface UseCitedPassageControllerParams {
  runId: string;
  evidence: readonly Evidence[];
  runEvidenceReferencesReported: boolean;
  runOwnedEvidenceIds: readonly string[];
  onAnnounce: (message: string) => void;
}

function useEvidenceOwnership(params: UseCitedPassageControllerParams) {
  const { runId, evidence, runEvidenceReferencesReported, runOwnedEvidenceIds } = params;
  const runOwnedSet = useMemo(() => new Set(runOwnedEvidenceIds), [runOwnedEvidenceIds]);
  const evidenceById = useMemo(() => new Map(evidence.map((item) => [item.id, item])), [evidence]);
  const isRunOwned = useCallback(
    (evidenceId: string | null): boolean => {
      if (evidenceId === null) return false;
      if (runEvidenceReferencesReported && !runOwnedSet.has(evidenceId)) return false;
      const loaded = evidenceById.get(evidenceId);
      return loaded === undefined || loaded.runId === runId;
    },
    [evidenceById, runEvidenceReferencesReported, runId, runOwnedSet],
  );
  return { evidenceById, isRunOwned };
}

function isCitationPurged(
  active: ActiveCitationState | null,
  evidenceById: Map<string, Evidence>,
): boolean {
  return (
    active !== null &&
    active.status !== 'expired' &&
    active.status !== 'unavailable' &&
    active.citation.evidenceId !== null &&
    evidenceById.get(active.citation.evidenceId)?.availability === 'unavailable'
  );
}

interface ActivateCitationDeps {
  runId: string;
  evidenceById: Map<string, Evidence>;
  isRunOwned: (evidenceId: string | null) => boolean;
  cancelPending: () => void;
  clearExpiryTimer: () => void;
  beginOpening: (onExpire: (gen: number) => void) => { gen: number; signal: AbortSignal };
  isCurrentGen: (gen: number) => boolean;
  registerButton: (key: string, node: HTMLButtonElement | null) => void;
  focusExcerpt: () => void;
  setActive: Dispatch<SetStateAction<ActiveCitationState | null>>;
  clearCitation: (announcement?: string) => void;
  onAnnounce: (message: string) => void;
}

function useActivateCitation(deps: ActivateCitationDeps) {
  const {
    runId, evidenceById, isRunOwned, cancelPending, clearExpiryTimer, beginOpening,
    isCurrentGen, registerButton, focusExcerpt, setActive, clearCitation, onAnnounce,
  } = deps;

  const expireActiveKey = useCallback(
    (key: string, gen: number) => {
      if (!isCurrentGen(gen)) return;
      cancelPending();
      setActive((current) =>
        current?.key === key &&
        (current.status === 'loading' || current.status === 'available')
          ? emptyCitation(current, 'expired', EXPIRED_MESSAGE)
          : current,
      );
      onAnnounce(`Citation ${EXPIRED_MESSAGE.toLowerCase()}`);
    },
    [cancelPending, isCurrentGen, onAnnounce, setActive],
  );

  return useCallback(
    (input: CitationActivationInput) => {
      const { key, finding, citation, buttonEl } = input;
      if (!citation.resolvable || !isRunOwned(citation.evidenceId) || citation.evidenceId === null) {
        return;
      }
      registerButton(key, buttonEl);
      const base = { key, findingId: finding.findingId, citation };
      if (evidenceById.get(citation.evidenceId)?.availability === 'unavailable') {
        cancelPending();
        setActive(emptyCitation(base, 'unavailable', PURGED_MESSAGE));
        onAnnounce(`Cited passage from ${citation.sourceRef} is unavailable.`);
        focusExcerpt();
        return;
      }
      const { gen, signal } = beginOpening((g) => {
        expireActiveKey(key, g);
      });
      setActive(emptyCitation(base, 'loading'));
      onAnnounce(`Loading cited passage from ${citation.sourceRef}.`);
      runCitedPassageFetch({
        runId, input, evidenceId: citation.evidenceId, gen, signal, isCurrentGen,
        clearExpiryTimer, setActive, clearCitation, expireActiveKey, focusExcerpt, onAnnounce,
      });
    },
    [
      beginOpening, cancelPending, clearCitation, clearExpiryTimer, evidenceById, expireActiveKey,
      focusExcerpt, isCurrentGen, isRunOwned, onAnnounce, registerButton, runId, setActive,
    ],
  );
}

export function useCitedPassageController(params: UseCitedPassageControllerParams) {
  const { runId, onAnnounce } = params;
  const [active, setActive] = useState<ActiveCitationState | null>(null);
  const { excerptRegionRef, cancelFocusFrame, focusExcerpt, focusButton, registerButton } =
    usePassageFocus();
  const { cancelPending, clearExpiryTimer, beginOpening, isCurrentGen } =
    usePassageLifecycle(cancelFocusFrame);
  const { evidenceById, isRunOwned } = useEvidenceOwnership(params);

  const clearCitation = useCallback(
    (announcement?: string, returnFocusKey?: string | null) => {
      cancelPending();
      setActive(null);
      if (returnFocusKey) focusButton(returnFocusKey);
      if (announcement) onAnnounce(announcement);
    },
    [cancelPending, focusButton, onAnnounce],
  );
  useWindowClearListeners(clearCitation);

  const activePurged = isCitationPurged(active, evidenceById);
  if (active && activePurged) setActive(emptyCitation(active, 'unavailable', PURGED_MESSAGE));
  useEffect(() => {
    if (active?.status === 'unavailable') cancelPending();
  }, [active?.status, cancelPending]);

  const isLiveOrPending =
    active !== null &&
    (active.status === 'loading' || active.status === 'available') &&
    !activePurged;
  usePurgeObservationPoll(runId, isLiveOrPending);

  const displayedActive =
    active && activePurged ? emptyCitation(active, 'unavailable', PURGED_MESSAGE) : active;
  const activateCitation = useActivateCitation({
    runId, evidenceById, isRunOwned, cancelPending, clearExpiryTimer, beginOpening, isCurrentGen,
    registerButton, focusExcerpt, setActive, clearCitation, onAnnounce,
  });
  const canResolveCitation = useCallback(
    (citation: ReportCitationHandle) => citation.resolvable && isRunOwned(citation.evidenceId),
    [isRunOwned],
  );
  return {
    displayedActive, excerptRegionRef, canResolveCitation,
    registerButton, activateCitation, clearCitation,
  };
}
