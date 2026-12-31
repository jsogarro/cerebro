import type { RunArtifact, RunRecord } from '@/api/runs';
import type {
  ClaimSupport,
  Evaluation,
  Event,
  Evidence,
  PresentationState,
  Task,
} from '@/api/workbench';
import {
  collectClaimEvidenceIntegrityIssues,
  resolvePrimaryArtifactClaims,
} from './runDetailClaimIntegrity';

export interface HasPresentation {
  presentation: { state: PresentationState; message: string | null; issues: readonly string[] };
}

export interface QueryLike<T extends HasPresentation> {
  isPending: boolean;
  isError: boolean;
  error: unknown;
  data: T | undefined;
}

export function resolveState<T extends HasPresentation>(query: QueryLike<T>): PresentationState {
  if (query.isPending) return 'loading';
  if (query.isError || query.data === undefined) return 'unavailable';
  return query.data.presentation.state;
}

function resolvePrimaryArtifactOverlay(params: {
  rawPrimaryArtifact: RunArtifact | null;
  claimSupports: readonly ClaimSupport[];
  evaluationsUpdatedAt: number;
  artifactsUpdatedAt: number;
}): { primaryArtifact: RunArtifact | null; unmatchedClaimIssues: string[] } {
  const { rawPrimaryArtifact, claimSupports, evaluationsUpdatedAt, artifactsUpdatedAt } = params;
  if (rawPrimaryArtifact === null) return { primaryArtifact: null, unmatchedClaimIssues: [] };
  const liveClaims = claimSupports.filter((claim) => claim.artifactId === rawPrimaryArtifact.id);
  const shouldOverlay =
    liveClaims.length > 0 &&
    (rawPrimaryArtifact.claims.length === 0 || evaluationsUpdatedAt >= artifactsUpdatedAt);
  const { claims: mergedClaims, unmatchedClaimIssues } = resolvePrimaryArtifactClaims(
    rawPrimaryArtifact,
    liveClaims,
    shouldOverlay,
  );
  if (!shouldOverlay && unmatchedClaimIssues.length === 0) {
    return { primaryArtifact: rawPrimaryArtifact, unmatchedClaimIssues };
  }
  const evidenceIds = Array.from(
    new Set([
      ...rawPrimaryArtifact.evidenceIds,
      ...mergedClaims.flatMap((claim) => claim.evidenceIds),
    ]),
  );
  return {
    primaryArtifact: { ...rawPrimaryArtifact, claims: mergedClaims, evidenceIds },
    unmatchedClaimIssues,
  };
}

function collectReferencedEvidenceIds(primaryArtifact: RunArtifact | null): Set<string> {
  return new Set([
    ...(primaryArtifact?.evidenceIds ?? []),
    ...(primaryArtifact?.claims.flatMap((claim) => claim.evidenceIds) ?? []),
    ...(primaryArtifact?.reportView?.findings.flatMap((finding) =>
      finding.citations
        .map((citation) => citation.evidenceId)
        .filter((value): value is string => value !== null),
    ) ?? []),
  ]);
}

function isEvidenceInspectable(
  item: Evidence,
  context: {
    run: RunRecord;
    allowUncitedRunEvidence: boolean;
    primaryArtifact: RunArtifact | null;
    referencedEvidenceIds: Set<string>;
  },
): boolean {
  const { run, allowUncitedRunEvidence, primaryArtifact, referencedEvidenceIds } = context;
  if (item.runId !== run.id) return false;
  if (run.evidenceReferencesReported && !run.evidenceIds.includes(item.id)) return false;
  return allowUncitedRunEvidence || primaryArtifact === null || referencedEvidenceIds.has(item.id);
}

function partitionEvidence(params: {
  run: RunRecord | null;
  primaryArtifact: RunArtifact | null;
  items: readonly Evidence[];
  evidenceState: PresentationState;
  evidenceTruncated: boolean;
}) {
  const { run, primaryArtifact, items, evidenceState, evidenceTruncated } = params;
  const allowUncitedRunEvidence = primaryArtifact?.reportMode === 'v2';
  const referencedEvidenceIds = collectReferencedEvidenceIds(primaryArtifact);
  const inspectableEvidence: Evidence[] = [];
  const evidenceIntegrityIssues: string[] = [];
  if (run !== null) {
    const context = { run, allowUncitedRunEvidence, primaryArtifact, referencedEvidenceIds };
    for (const item of items) {
      if (isEvidenceInspectable(item, context)) inspectableEvidence.push(item);
      else evidenceIntegrityIssues.push(`Evidence ${item.id} is not owned by this run or referenced by the artifact.`);
    }
  }
  const inspectableEvidenceIds = new Set(inspectableEvidence.map((item) => item.id));
  const claimEvidenceIntegrityIssues = collectClaimEvidenceIntegrityIssues({
    run,
    primaryArtifact,
    evidenceState,
    evidenceTruncated,
    loadedEvidenceIds: new Set(items.map((item) => item.id)),
    inspectableEvidenceById: new Map(inspectableEvidence.map((item) => [item.id, item])),
  });
  const inspectorEvidenceIdentity = inspectableEvidence
    .map((ev) => `${ev.id}:${ev.availability}:${ev.excerpt === null ? 'absent' : 'present'}`)
    .join('|');
  return {
    allowUncitedRunEvidence,
    inspectableEvidence,
    inspectableEvidenceIds,
    evidenceIntegrityIssues,
    claimEvidenceIntegrityIssues,
    inspectorEvidenceIdentity,
  };
}

function collectEvaluationIssues(params: {
  evaluation: Evaluation;
  run: RunRecord;
  primaryArtifact: RunArtifact | null;
  inspectableEvidenceIds: Set<string>;
}): string[] {
  const { evaluation, run, primaryArtifact, inspectableEvidenceIds } = params;
  const issues: string[] = [];
  if (
    evaluation.runId !== run.id ||
    (run.evaluationReferencesReported && !run.evaluationIds.includes(evaluation.id))
  ) {
    issues.push(`Evaluation ${evaluation.id} is not owned and referenced by this run.`);
  }
  if (evaluation.artifactIds.some((artifactId) => artifactId !== primaryArtifact?.id)) {
    issues.push(`Evaluation ${evaluation.id} references an unavailable artifact.`);
  }
  if (evaluation.evidenceIds.some((evidenceId) => !inspectableEvidenceIds.has(evidenceId))) {
    issues.push(`Evaluation ${evaluation.id} references unavailable evidence.`);
  }
  return issues;
}

function partitionEvaluations(params: {
  run: RunRecord | null;
  primaryArtifact: RunArtifact | null;
  items: readonly Evaluation[];
  inspectableEvidenceIds: Set<string>;
}) {
  const { run, primaryArtifact, items, inspectableEvidenceIds } = params;
  const inspectableEvaluations: Evaluation[] = [];
  const evaluationIntegrityIssues: string[] = [];
  if (run === null) return { inspectableEvaluations, evaluationIntegrityIssues };
  for (const evaluation of items) {
    const itemIssues = collectEvaluationIssues({
      evaluation,
      run,
      primaryArtifact,
      inspectableEvidenceIds,
    });
    if (itemIssues.length === 0) inspectableEvaluations.push(evaluation);
    else evaluationIntegrityIssues.push(...itemIssues);
  }
  return { inspectableEvaluations, evaluationIntegrityIssues };
}

function partitionTasksAndEvents(
  run: RunRecord | null,
  taskItems: readonly Task[],
  eventItems: readonly Event[],
) {
  const taskIntegrityIssues: string[] = [];
  const inspectableTasks: Task[] = [];
  const eventIntegrityIssues: string[] = [];
  const inspectableEvents: Event[] = [];
  if (run === null) {
    return { taskIntegrityIssues, inspectableTasks, eventIntegrityIssues, inspectableEvents };
  }
  for (const task of taskItems) {
    const owned = task.runId === run.id && (!run.taskReferencesReported || run.taskIds.includes(task.id));
    if (owned) inspectableTasks.push(task);
    else taskIntegrityIssues.push(`Task ${task.id} is not owned by this run.`);
  }
  for (const event of eventItems) {
    if (event.runId === run.id) inspectableEvents.push(event);
    else eventIntegrityIssues.push(`Event ${event.id} is not owned by this run.`);
  }
  return { taskIntegrityIssues, inspectableTasks, eventIntegrityIssues, inspectableEvents };
}

export interface RunDetailViewModelParams {
  run: RunRecord | null;
  rawPrimaryArtifact: RunArtifact | null;
  claimSupports: readonly ClaimSupport[];
  evaluationsUpdatedAt: number;
  artifactsUpdatedAt: number;
  evidenceItems: readonly Evidence[];
  evidenceState: PresentationState;
  evidenceTruncated: boolean;
  taskItems: readonly Task[];
  eventItems: readonly Event[];
  evaluationItems: readonly Evaluation[];
}

export function buildRunDetailViewModel(params: RunDetailViewModelParams) {
  const { primaryArtifact, unmatchedClaimIssues } = resolvePrimaryArtifactOverlay(params);
  const evidence = partitionEvidence({
    run: params.run,
    primaryArtifact,
    items: params.evidenceItems,
    evidenceState: params.evidenceState,
    evidenceTruncated: params.evidenceTruncated,
  });
  const tasksAndEvents = partitionTasksAndEvents(params.run, params.taskItems, params.eventItems);
  const evaluations = partitionEvaluations({
    run: params.run,
    primaryArtifact,
    items: params.evaluationItems,
    inspectableEvidenceIds: evidence.inspectableEvidenceIds,
  });
  return {
    primaryArtifact,
    unmatchedClaimIssues,
    ...evidence,
    ...tasksAndEvents,
    ...evaluations,
  };
}
