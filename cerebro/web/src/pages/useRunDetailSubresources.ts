import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import {
  POST_TERMINAL_EVAL_MAX_ROUNDS,
  POST_TERMINAL_EVAL_WINDOW_MS,
  needsTerminalEvaluationReconciliation,
  postTerminalEvalNextDelayMs,
  resolveEvaluationDeliveryState,
  runKeys,
  shouldPollPostTerminalEvaluation,
  useRunArtifacts,
  useRunEvaluations,
  useRunEvents,
  useRunEvidence,
  useRunTasks,
  type RunArtifact,
  type RunRecord,
  type RunSubresourceOptions,
} from '@/api/runs';
import { lifecycleSemantics, type Run } from '@/api/workbench';
import {
  buildEvidenceSubresourceOptions,
  resolveRunArtifactSelection,
} from './runDetailArtifactHelpers';

export interface PostTerminalEvalPollerState {
  rounds: number;
  exhausted: boolean;
  activeTimers: number;
}

export interface PostTerminalEvalPoller {
  sync: (active: boolean) => void;
  stop: () => void;
  getState: () => PostTerminalEvalPollerState;
}

interface PostTerminalEvalPollerParams {
  onPoll: () => Promise<void>;
  onStateChange?: (state: { rounds: number; exhausted: boolean }) => void;
  now?: () => number;
}

class PostTerminalEvalPollerImpl implements PostTerminalEvalPoller {
  private readonly onPoll: () => Promise<void>;
  private readonly onStateChange?: (state: { rounds: number; exhausted: boolean }) => void;
  private readonly now: () => number;
  private active = false;
  private stopped = false;
  private inFlight = false;
  private rounds = 0;
  private exhausted = false;
  private windowStartedAt: number | null = null;
  private timerId: ReturnType<typeof setTimeout> | null = null;

  constructor(params: PostTerminalEvalPollerParams) {
    this.onPoll = params.onPoll;
    this.onStateChange = params.onStateChange;
    this.now = params.now ?? (() => Date.now());
  }

  private clearTimer(): void {
    if (this.timerId !== null) {
      clearTimeout(this.timerId);
      this.timerId = null;
    }
  }

  private notify(): void {
    this.onStateChange?.({ rounds: this.rounds, exhausted: this.exhausted });
  }

  private isWindowExhausted(): boolean {
    const postElapsedMs =
      this.windowStartedAt === null ? 0 : Math.max(0, this.now() - this.windowStartedAt);
    return (
      this.rounds >= POST_TERMINAL_EVAL_MAX_ROUNDS ||
      postElapsedMs >= POST_TERMINAL_EVAL_WINDOW_MS
    );
  }

  private scheduleNext(): void {
    if (this.stopped || !this.active || this.inFlight || this.exhausted || this.timerId !== null) {
      return;
    }
    this.windowStartedAt ??= this.now();
    const elapsedMs = Math.max(0, this.now() - this.windowStartedAt);
    const delayMs = postTerminalEvalNextDelayMs({
      awaitingPostTerminalEval: true,
      roundsCompleted: this.rounds,
      elapsedMs,
    });
    if (delayMs === false) {
      this.exhausted = true;
      this.notify();
      return;
    }
    this.timerId = setTimeout(() => {
      this.timerId = null;
      if (!this.stopped && this.active) {
        void this.runRound();
      }
    }, delayMs);
  }

  private async runRound(): Promise<void> {
    this.inFlight = true;
    this.rounds += 1;
    try {
      await this.onPoll();
    } catch {
      // Query error state surfaces polling failures without aborting remaining rounds.
    } finally {
      this.inFlight = false;
      if (!this.stopped) {
        if (this.active && this.isWindowExhausted()) {
          this.exhausted = true;
        }
        this.notify();
        if (this.active && !this.exhausted) {
          this.scheduleNext();
        }
      }
    }
  }

  sync(nextActive: boolean): void {
    if (this.stopped) return;
    this.active = nextActive;
    if (this.active) {
      this.scheduleNext();
    } else {
      this.clearTimer();
    }
  }

  stop(): void {
    this.stopped = true;
    this.active = false;
    this.clearTimer();
  }

  getState(): PostTerminalEvalPollerState {
    return {
      rounds: this.rounds,
      exhausted: this.exhausted,
      activeTimers: this.timerId === null ? 0 : 1,
    };
  }
}

export function createPostTerminalEvalPoller(
  params: PostTerminalEvalPollerParams,
): PostTerminalEvalPoller {
  return new PostTerminalEvalPollerImpl(params);
}

export interface RunDetailEvidenceOptionsParams {
  run: Run | null;
  runPending: boolean;
  artifactsPending: boolean;
  artifactsFetching?: boolean;
  artifactsError: boolean;
  artifactsConfirmedTerminal?: boolean;
  primaryArtifact: RunArtifact | null;
}

export interface UseRunDetailSubresourcesParams {
  id: string;
  run: RunRecord | null;
  runPending: boolean;
  runUpdatedAt?: number;
}

interface RefetchTargets {
  tasks: () => Promise<unknown>;
  events: () => Promise<unknown>;
  evaluations: () => Promise<unknown>;
  artifacts: () => Promise<{ isError: boolean }>;
  evidence: () => Promise<unknown>;
}

type NonCancellingRefetch<T> = (options?: { cancelRefetch?: boolean }) => Promise<T>;

export async function refetchAfterSettled<T>(
  isFetching: () => boolean,
  refetch: NonCancellingRefetch<T>,
): Promise<T> {
  if (isFetching()) {
    await refetch({ cancelRefetch: false });
  }
  return refetch({ cancelRefetch: false });
}

export function buildRunDetailEvidenceOptions(
  params: RunDetailEvidenceOptionsParams,
): RunSubresourceOptions {
  const base = buildEvidenceSubresourceOptions({
    runStatus: params.run?.status,
    artifactsPending: params.artifactsPending,
    primaryArtifact: params.primaryArtifact,
  });
  const runIsTerminal =
    params.run !== null && lifecycleSemantics[params.run.status].isTerminal;
  const hasConfirmedLegacyReport =
    params.primaryArtifact !== null &&
    params.primaryArtifact.type === 'research_report' &&
    params.primaryArtifact.reportMode === 'legacy';
  const hasConfirmedTerminalFallbackLegacy =
    params.artifactsFetching !== true &&
    params.artifactsConfirmedTerminal === true &&
    (params.primaryArtifact === null || params.primaryArtifact.reportMode === 'legacy');
  const confirmedLegacy =
    runIsTerminal &&
    !params.artifactsPending &&
    !params.artifactsError &&
    (hasConfirmedLegacyReport || hasConfirmedTerminalFallbackLegacy);
  return {
    ...base,
    enabled: base.enabled !== false && !params.runPending,
    skipExcerptHydration: base.skipExcerptHydration === true || !confirmedLegacy,
  };
}

export async function refetchArtifactsThenEvidence(
  artifactsRefetch: () => Promise<{ isError: boolean }>,
  evidenceRefetch: () => Promise<unknown>,
): Promise<unknown> {
  const result = await artifactsRefetch();
  if (result.isError) {
    return undefined;
  }
  return evidenceRefetch();
}

function useRunLifecycleSync(
  run: Run | null,
  awaitingPostTerminalEval: boolean,
  refetch: RefetchTargets,
) {
  const { tasks, events, evaluations, artifacts, evidence } = refetch;
  const lifecycleAnnouncer = useRef<HTMLParagraphElement>(null);
  const previousAwaitingPostTerminalEval = useRef(false);
  const previousLifecycle = useRef<{
    runId: string;
    status: Run['status'];
  } | null>(null);

  useEffect(() => {
    if (previousAwaitingPostTerminalEval.current && !awaitingPostTerminalEval) {
      void refetchArtifactsThenEvidence(artifacts, evidence);
    }
    previousAwaitingPostTerminalEval.current = awaitingPostTerminalEval;
  }, [artifacts, awaitingPostTerminalEval, evidence]);

  useEffect(() => {
    if (!run) {
      return;
    }
    const previous = previousLifecycle.current;
    if (previous?.runId === run.id && previous.status !== run.status) {
      if (lifecycleAnnouncer.current) {
        lifecycleAnnouncer.current.textContent = `Run status updated to ${lifecycleSemantics[run.status].label}.`;
      }
      if (
        !lifecycleSemantics[previous.status].isTerminal &&
        lifecycleSemantics[run.status].isTerminal
      ) {
        void Promise.all([
          tasks(),
          events(),
          evaluations(),
          refetchArtifactsThenEvidence(artifacts, evidence),
        ]);
      }
    }
    previousLifecycle.current = { runId: run.id, status: run.status };
  }, [artifacts, evaluations, events, evidence, run, tasks]);

  return lifecycleAnnouncer;
}

function useSafeRunRefetchTargets(
  id: string,
  raw: {
    tasks: NonCancellingRefetch<unknown>;
    events: NonCancellingRefetch<unknown>;
    evaluations: NonCancellingRefetch<unknown>;
    artifacts: NonCancellingRefetch<{ isError: boolean }>;
    evidence: NonCancellingRefetch<unknown>;
  },
): RefetchTargets {
  const queryClient = useQueryClient();
  const safeRefetch = useCallback(
    <T,>(queryKey: readonly unknown[], refetch: NonCancellingRefetch<T>) =>
      () =>
        refetchAfterSettled(
          () => queryClient.isFetching({ queryKey, exact: true }) > 0,
          refetch,
        ),
    [queryClient],
  );

  return useMemo<RefetchTargets>(
    () => ({
      tasks: safeRefetch(runKeys.tasks(id), raw.tasks),
      events: safeRefetch(runKeys.events(id), raw.events),
      evaluations: safeRefetch(runKeys.evaluations(id), raw.evaluations),
      artifacts: safeRefetch(runKeys.artifacts(id), raw.artifacts),
      evidence: safeRefetch(runKeys.evidence(id), raw.evidence),
    }),
    [id, raw.artifacts, raw.evaluations, raw.events, raw.evidence, raw.tasks, safeRefetch],
  );
}

function useConfirmTerminalArtifacts(params: {
  run: Run | null;
  artifactsQuery: Pick<ReturnType<typeof useRunArtifacts>, 'data' | 'isPending' | 'isFetching' | 'isError'>;
  rawPrimaryArtifactType: string | undefined;
  refetchTargets: RefetchTargets;
}) {
  const readyToConfirm =
    params.run !== null &&
    lifecycleSemantics[params.run.status].isTerminal &&
    !params.artifactsQuery.isPending &&
    !params.artifactsQuery.isFetching &&
    !params.artifactsQuery.isError &&
    params.artifactsQuery.data?.confirmedTerminal !== true &&
    params.rawPrimaryArtifactType !== 'research_report';
  const { artifacts, evidence } = params.refetchTargets;
  useEffect(() => {
    if (readyToConfirm) {
      void refetchArtifactsThenEvidence(artifacts, evidence);
    }
  }, [readyToConfirm, artifacts, evidence]);
}

function useRehydrateMetadataOnlyEvidence(
  skipExcerptHydration: boolean | undefined,
  evidenceQuery: Pick<ReturnType<typeof useRunEvidence>, 'data' | 'isFetching' | 'isError' | 'refetch'>,
) {
  const needsRehydration =
    !skipExcerptHydration &&
    evidenceQuery.data?.excerptHydrationSkipped === true &&
    !evidenceQuery.isFetching &&
    !evidenceQuery.isError;
  const { refetch } = evidenceQuery;
  useEffect(() => {
    if (needsRehydration) {
      void refetch({ cancelRefetch: false });
    }
  }, [needsRehydration, refetch]);
}

function useBoundedPostTerminalEvalPolling(params: {
  id: string;
  awaitingPostTerminalEval: boolean;
  refetchEvaluations: () => Promise<unknown>;
}) {
  const { id, awaitingPostTerminalEval, refetchEvaluations } = params;
  const [pollState, setPollState] = useState<{
    runId: string;
    rounds: number;
    exhausted: boolean;
  }>({ runId: id, rounds: 0, exhausted: false });
  const refetchRef = useRef(refetchEvaluations);
  useEffect(() => {
    refetchRef.current = refetchEvaluations;
  }, [refetchEvaluations]);

  const pollerRef = useRef<PostTerminalEvalPoller | null>(null);
  useEffect(() => {
    const poller = createPostTerminalEvalPoller({
      onPoll: async () => {
        await refetchRef.current();
      },
      onStateChange: ({ rounds, exhausted }) => {
        setPollState({ runId: id, rounds, exhausted });
      },
    });
    pollerRef.current = poller;
    return () => {
      poller.stop();
      if (pollerRef.current === poller) {
        pollerRef.current = null;
      }
    };
  }, [id]);

  useEffect(() => {
    pollerRef.current?.sync(awaitingPostTerminalEval);
  }, [awaitingPostTerminalEval, id]);

  return pollState.runId === id
    ? { rounds: pollState.rounds, exhausted: pollState.exhausted }
    : { rounds: 0, exhausted: false };
}

function useReconcileTerminalEvaluations(params: {
  id: string;
  needsReconciliation: boolean;
  runUpdatedAt?: number;
  evaluationsQuery: Pick<
    ReturnType<typeof useRunEvaluations>,
    'dataUpdatedAt' | 'isPending' | 'isFetching' | 'isError' | 'refetch'
  >;
}) {
  const queryClient = useQueryClient();
  const lastReconciledKeyRef = useRef<string | null>(null);
  const { id, needsReconciliation, runUpdatedAt, evaluationsQuery } = params;
  const { dataUpdatedAt, isPending, isFetching, isError, refetch } = evaluationsQuery;

  useEffect(() => {
    if (!needsReconciliation || isPending || isFetching || isError) {
      return;
    }
    if (queryClient.isFetching({ queryKey: runKeys.evaluations(id), exact: true }) > 0) {
      return;
    }
    const reconcileKey = `${id}:${String(dataUpdatedAt)}:${String(runUpdatedAt ?? 0)}`;
    if (lastReconciledKeyRef.current === reconcileKey) {
      return;
    }
    lastReconciledKeyRef.current = reconcileKey;
    void refetch({ cancelRefetch: false });
  }, [
    dataUpdatedAt,
    id,
    isError,
    isFetching,
    isPending,
    needsReconciliation,
    queryClient,
    refetch,
    runUpdatedAt,
  ]);
}

function resolveRunEvaluationPollingState(params: {
  run: RunRecord | null;
  runUpdatedAt?: number;
  evaluationsQuery: Pick<ReturnType<typeof useRunEvaluations>, 'data' | 'dataUpdatedAt'>;
}) {
  const { run, runUpdatedAt, evaluationsQuery } = params;
  const runIsTerminal = run !== null && lifecycleSemantics[run.status].isTerminal;
  const evaluationsConfirmedTerminal = evaluationsQuery.data?.confirmedTerminal;
  const needsEvaluationReconciliation =
    evaluationsQuery.data !== undefined &&
    needsTerminalEvaluationReconciliation({
      runStatus: run?.status,
      runDeliveryState: run?.evaluationDeliveryState,
      evalDeliveryState: evaluationsQuery.data.evaluationDeliveryState,
      hasPendingEvaluations: evaluationsQuery.data.hasPendingEvaluations,
      evaluationsConfirmedTerminal,
      runUpdatedAt,
      evaluationsUpdatedAt: evaluationsQuery.dataUpdatedAt,
    });
  const evaluationDeliveryState = resolveEvaluationDeliveryState(
    run?.evaluationDeliveryState,
    evaluationsQuery.data?.evaluationDeliveryState,
    {
      runStatus: run?.status,
      runIsTerminal,
      evaluationsConfirmedTerminal,
      runUpdatedAt,
      evaluationsUpdatedAt: evaluationsQuery.dataUpdatedAt,
    },
  );
  const awaitingPostTerminalEval = shouldPollPostTerminalEvaluation({
    runStatus: run?.status,
    deliveryState: evaluationDeliveryState,
    hasPendingEvaluations: evaluationsQuery.data?.hasPendingEvaluations,
  });
  return { evaluationDeliveryState, awaitingPostTerminalEval, needsEvaluationReconciliation };
}

function useRunDetailQueries(params: UseRunDetailSubresourcesParams) {
  const { id, run, runPending, runUpdatedAt } = params;
  const subresourceOptions = { runStatus: run?.status };
  const tasksQuery = useRunTasks(id, subresourceOptions);
  const eventsQuery = useRunEvents(id, subresourceOptions);
  const evaluationsQuery = useRunEvaluations(id, subresourceOptions);
  const evalState = resolveRunEvaluationPollingState({ run, runUpdatedAt, evaluationsQuery });
  const artifactsQuery = useRunArtifacts(id, { runStatus: run?.status, enabled: !runPending });
  const { artifactIntegrityIssues, rawPrimaryArtifact, hydrationPrimaryArtifact } =
    resolveRunArtifactSelection(artifactsQuery.data?.items ?? [], run);
  const evidenceOptions = buildRunDetailEvidenceOptions({
    run,
    runPending,
    artifactsPending: artifactsQuery.isPending,
    artifactsFetching: artifactsQuery.isFetching,
    artifactsError: artifactsQuery.isError,
    artifactsConfirmedTerminal: artifactsQuery.data?.confirmedTerminal === true,
    primaryArtifact: hydrationPrimaryArtifact,
  });
  const evidenceQuery = useRunEvidence(id, evidenceOptions);
  return {
    tasksQuery, eventsQuery, evaluationsQuery, artifactsQuery, evidenceQuery,
    artifactIntegrityIssues, rawPrimaryArtifact, evidenceOptions,
    ...evalState,
  };
}

export function useRunDetailSubresources(params: UseRunDetailSubresourcesParams) {
  const { id, run, runUpdatedAt } = params;
  const queries = useRunDetailQueries(params);
  const refetchTargets = useSafeRunRefetchTargets(id, {
    tasks: queries.tasksQuery.refetch,
    events: queries.eventsQuery.refetch,
    evaluations: queries.evaluationsQuery.refetch,
    artifacts: queries.artifactsQuery.refetch,
    evidence: queries.evidenceQuery.refetch,
  });
  const postTerminalEvalPoll = useBoundedPostTerminalEvalPolling({
    id,
    awaitingPostTerminalEval: queries.awaitingPostTerminalEval,
    refetchEvaluations: refetchTargets.evaluations,
  });
  useConfirmTerminalArtifacts({
    run,
    artifactsQuery: queries.artifactsQuery,
    rawPrimaryArtifactType: queries.rawPrimaryArtifact?.type,
    refetchTargets,
  });
  useRehydrateMetadataOnlyEvidence(queries.evidenceOptions.skipExcerptHydration, queries.evidenceQuery);
  const lifecycleAnnouncer = useRunLifecycleSync(run, queries.awaitingPostTerminalEval, refetchTargets);
  useReconcileTerminalEvaluations({
    id,
    needsReconciliation: queries.needsEvaluationReconciliation,
    runUpdatedAt,
    evaluationsQuery: queries.evaluationsQuery,
  });
  const { artifacts: refetchArtifacts, evaluations: refetchEvaluations, evidence: refetchEvidence } =
    refetchTargets;
  const retryArtifacts = useCallback(
    () => refetchArtifactsThenEvidence(refetchArtifacts, refetchEvidence),
    [refetchArtifacts, refetchEvidence],
  );
  const refreshEvaluations = useCallback(async () => {
    await refetchEvaluations();
    await refetchArtifactsThenEvidence(refetchArtifacts, refetchEvidence);
  }, [refetchArtifacts, refetchEvaluations, refetchEvidence]);
  return {
    ...queries,
    lifecycleAnnouncer,
    retryArtifacts,
    postTerminalEvalPollExhausted: postTerminalEvalPoll.exhausted,
    postTerminalEvalRounds: postTerminalEvalPoll.rounds,
    refreshEvaluations,
  };
}
