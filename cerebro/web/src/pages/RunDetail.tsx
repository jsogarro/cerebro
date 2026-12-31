import { useState } from 'react';
import { ArrowLeft, FileClock } from 'lucide-react';
import { useNavigate, useParams } from 'react-router-dom';
import { useCancelRun, useRun } from '@/api/runs';
import { describeQueryError } from '@/components/runs/format';
import { Button } from '@/components/ui/button';
import { RunEvaluationSection, RunLogSection } from './RunDetailActivitySections';
import { RunArtifactSection } from './RunDetailArtifactSection';
import { RunOperationsSection, RunOverviewSection } from './RunDetailOverviewSection';
import { buildRunDetailViewModel, resolveState } from './runDetailViewModel';
import { useRunDetailSubresources } from './useRunDetailSubresources';

export {
  EvaluationDeliveryNotice,
  RunCostJournalSummary,
  RunOutcomeNotice,
} from './RunDetailNotices';

function RunDetailIntro({ objective, onBack }: { objective: string; onBack: () => void }) {
  return (
    <div className="workbench-page-intro">
      <Button aria-label="Back to run ledger" variant="ghost" size="sm" className="mb-3 -ml-2 gap-1.5" onClick={onBack}>
        <ArrowLeft aria-hidden="true" className="h-4 w-4" />
        Back to runs
      </Button>
      <p className="workbench-kicker">Inspectable run dossier</p>
      <h2 id="run-detail-heading" className="font-editorial text-3xl tracking-[-0.025em] md:text-4xl">
        {objective}
      </h2>
      <p className="workbench-lede">
        Read the artifact first, then independently inspect every material claim, exact evidence
        excerpt, evaluation, and operational origin.
      </p>
    </div>
  );
}

export function RunDetail() {
  const { id = '' } = useParams();
  const navigate = useNavigate();
  const runQuery = useRun(id);
  const cancelMutation = useCancelRun();
  const [cancelError, setCancelError] = useState<string | null>(null);
  const runState = resolveState(runQuery);
  const run = runQuery.data?.value ?? null;
  const {
    tasksQuery,
    eventsQuery,
    evaluationsQuery,
    artifactsQuery,
    evidenceQuery,
    artifactIntegrityIssues,
    rawPrimaryArtifact,
    lifecycleAnnouncer,
    retryArtifacts,
    evaluationDeliveryState,
    awaitingPostTerminalEval,
    postTerminalEvalPollExhausted,
    postTerminalEvalRounds,
    refreshEvaluations,
  } = useRunDetailSubresources({
    id,
    run,
    runPending: runQuery.isPending,
    runUpdatedAt: runQuery.dataUpdatedAt,
  });
  const evidenceState = resolveState(evidenceQuery);
  const viewModel = buildRunDetailViewModel({
    run,
    rawPrimaryArtifact,
    claimSupports: evaluationsQuery.data?.claimSupports ?? [],
    evaluationsUpdatedAt: evaluationsQuery.dataUpdatedAt,
    artifactsUpdatedAt: artifactsQuery.dataUpdatedAt,
    evidenceItems: evidenceQuery.data?.items ?? [],
    evidenceState,
    evidenceTruncated: evidenceQuery.data?.hasMore === true,
    taskItems: tasksQuery.data?.items ?? [],
    eventItems: eventsQuery.data?.items ?? [],
    evaluationItems: evaluationsQuery.data?.items ?? [],
  });
  const handleCancel = async () => {
    if (run === null) return;
    setCancelError(null);
    try {
      await cancelMutation.mutateAsync(run.id);
    } catch (error) {
      setCancelError(describeQueryError(error));
    }
  };
  const handleRecover = () => {
    if (run === null) return;
    void navigate('/app/workflows', { state: { preserveObjective: run.objective, workflowId: run.workflowId } });
  };
  const evidenceIssues = [
    ...viewModel.evidenceIntegrityIssues,
    ...viewModel.unmatchedClaimIssues,
    ...viewModel.claimEvidenceIntegrityIssues,
  ];
  return (
    <section aria-labelledby="run-detail-heading" className="workbench-page run-detail-page">
      <RunDetailIntro objective={run?.objective ?? 'Run detail'} onBack={() => { void navigate('/app/runs'); }} />
      <div className="workbench-rule" />
      <div className="space-y-10">
        <RunOverviewSection run={run} runState={runState} runQuery={runQuery} cancelMutation={cancelMutation} cancelError={cancelError} onCancel={handleCancel} onRecover={handleRecover} />
        <RunArtifactSection id={id} run={run} artifactsQuery={artifactsQuery} artifactsState={resolveState(artifactsQuery)} artifactIntegrityIssues={artifactIntegrityIssues} evidenceQuery={evidenceQuery} evidenceState={evidenceState} primaryArtifact={viewModel.primaryArtifact} allowUncitedRunEvidence={viewModel.allowUncitedRunEvidence} inspectableEvidence={viewModel.inspectableEvidence} inspectorEvidenceIdentity={viewModel.inspectorEvidenceIdentity} evidenceIssues={evidenceIssues} onRetryArtifacts={() => void retryArtifacts()} />
        <RunLogSection tasksQuery={tasksQuery} tasksState={resolveState(tasksQuery)} taskIntegrityIssues={viewModel.taskIntegrityIssues} inspectableTasks={viewModel.inspectableTasks} eventsQuery={eventsQuery} eventsState={resolveState(eventsQuery)} eventIntegrityIssues={viewModel.eventIntegrityIssues} inspectableEvents={viewModel.inspectableEvents} />
        <RunEvaluationSection evaluationsQuery={evaluationsQuery} evaluationsState={resolveState(evaluationsQuery)} evaluationDeliveryState={evaluationDeliveryState} awaitingPostTerminalEval={awaitingPostTerminalEval} postTerminalEvalPollExhausted={postTerminalEvalPollExhausted} postTerminalEvalRounds={postTerminalEvalRounds} evaluationIntegrityIssues={viewModel.evaluationIntegrityIssues} inspectableEvaluations={viewModel.inspectableEvaluations} onRefreshEvaluations={() => void refreshEvaluations()} />
        <RunOperationsSection run={run} />
      </div>
      <p ref={lifecycleAnnouncer} className="sr-only" role="status" aria-atomic="true" />
      {runState === 'unavailable' ? <FileClock aria-hidden="true" className="sr-only" /> : null}
    </section>
  );
}
