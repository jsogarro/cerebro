import { useCallback, useEffect, useMemo, useRef } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import {
  runKeys,
  useRunArtifacts,
  useRunEvaluations,
  useRunEvents,
  useRunEvidence,
  useRunTasks,
  type RunArtifact,
  type RunSubresourceOptions,
} from '@/api/runs';
import { lifecycleSemantics, type Run } from '@/api/workbench';
import {
  buildEvidenceSubresourceOptions,
  resolveRunArtifactSelection,
} from './runDetailArtifactHelpers';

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
  run: Run | null;
  runPending: boolean;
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

export function useRunDetailSubresources({ id, run, runPending }: UseRunDetailSubresourcesParams) {
  const subresourceOptions = { runStatus: run?.status };
  const tasksQuery = useRunTasks(id, subresourceOptions);
  const eventsQuery = useRunEvents(id, subresourceOptions);
  const evaluationsQuery = useRunEvaluations(id, subresourceOptions);
  const awaitingPostTerminalEval =
    run?.status === 'completed' && evaluationsQuery.data?.hasPendingEvaluations === true;
  const artifactsQuery = useRunArtifacts(id, {
    runStatus: run?.status,
    keepPolling: awaitingPostTerminalEval,
    enabled: !runPending,
  });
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
  const refetchTargets = useSafeRunRefetchTargets(id, {
    tasks: tasksQuery.refetch,
    events: eventsQuery.refetch,
    evaluations: evaluationsQuery.refetch,
    artifacts: artifactsQuery.refetch,
    evidence: evidenceQuery.refetch,
  });
  useConfirmTerminalArtifacts({
    run,
    artifactsQuery,
    rawPrimaryArtifactType: rawPrimaryArtifact?.type,
    refetchTargets,
  });
  useRehydrateMetadataOnlyEvidence(evidenceOptions.skipExcerptHydration, evidenceQuery);
  const lifecycleAnnouncer = useRunLifecycleSync(run, awaitingPostTerminalEval, refetchTargets);
  const retryArtifacts = useCallback(
    () => refetchArtifactsThenEvidence(refetchTargets.artifacts, refetchTargets.evidence),
    [refetchTargets.artifacts, refetchTargets.evidence],
  );
  return {
    tasksQuery, eventsQuery, evaluationsQuery, artifactsQuery, evidenceQuery,
    artifactIntegrityIssues, rawPrimaryArtifact, lifecycleAnnouncer, retryArtifacts,
  };
}
