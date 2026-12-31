import { useEffect, useMemo, useRef, useState, type SyntheticEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { generateIdempotencyKey, useCreateRun } from '@/api/runs';
import type { CatalogWorkflow } from '@/api/workflows';
import { compareDecimalStrings, parseNonNegativeDecimal } from '@/api/workbench';
import { ControlledRunFormFields } from './ControlledRunFormFields';
import { ControlledRunPreflightPanel } from './ControlledRunPreflightPanel';
import {
  APPROVED_SOURCE_COUNT,
  APPROVED_SOURCE_PACK,
  buildPreflightChecks,
  CANONICAL_WORKFLOW_ID,
  CANONICAL_WORKFLOW_VERSION,
  createSubmissionController,
  describeBudgetPreflight,
  describeProviderSummary,
  describeSubmissionRecovery,
  FIXED_OBJECTIVE,
  isConfirmedRejection,
  resolveRecoveredObjective,
  type SubmissionOutcome,
  type WorkflowRecoveryNavigationState,
} from './runSetupPreflight';

function classifyErrorOutcome(error: unknown): SubmissionOutcome {
  const recovery = describeSubmissionRecovery(error);
  if (recovery.rotateKeyOnRetry) return 'conflict';
  return isConfirmedRejection(error) ? 'rejected' : 'ambiguous';
}

function evaluateSetupBudget(workflow: CatalogWorkflow, maxCost: string) {
  const normalizedMaxCost = parseNonNegativeDecimal(maxCost);
  const ceilingComparison =
    normalizedMaxCost === null || workflow.maxCostUsd === null
      ? null
      : compareDecimalStrings(normalizedMaxCost, workflow.maxCostUsd);
  const costExceedsCeiling = ceilingComparison !== null && ceilingComparison > 0;
  const costValid = normalizedMaxCost !== null && !costExceedsCeiling;
  const costErrorMessage =
    workflow.maxCostUsd !== null && costExceedsCeiling
      ? `Enter a non-negative cost limit up to ${workflow.maxCostUsd} USD.`
      : 'Enter a non-negative cost limit.';
  const budgetDetail = describeBudgetPreflight({
    maxCost,
    costValid,
    costExceedsCeiling,
    ceiling: workflow.maxCostUsd,
    dailyBudgetLimitUsd: workflow.budget?.dailyBudgetLimitUsd ?? null,
  });
  return { normalizedMaxCost, costValid, costErrorMessage, budgetDetail };
}

function isProviderBlocked(workflow: CatalogWorkflow): boolean {
  return (
    workflow.readiness !== null &&
    (!workflow.readiness.launchable ||
      !workflow.readiness.providerConfigured ||
      workflow.readiness.status !== 'configured')
  );
}

function useControlledRunSubmission(params: {
  workflow: CatalogWorkflow;
  isCanonicalCorpusWorkflow: boolean;
  effectiveObjective: string;
  normalizedMaxCost: string | null;
  preflightReady: boolean;
  onSubmissionStateChange: (isPending: boolean) => void;
}) {
  const navigate = useNavigate();
  const createRun = useCreateRun();
  const submissionGeneration = useRef(0);
  const submissionController = useRef(createSubmissionController(generateIdempotencyKey));
  const { onSubmissionStateChange } = params;

  useEffect(() => {
    const controller = submissionController.current;
    return () => {
      submissionGeneration.current += 1;
      controller.reset();
      onSubmissionStateChange(false);
    };
  }, [onSubmissionStateChange]);

  async function handleSubmit(event: SyntheticEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!params.preflightReady || createRun.isPending || params.normalizedMaxCost === null) return;
    const inputs = params.isCanonicalCorpusWorkflow
      ? { source_pack_id: APPROVED_SOURCE_PACK, source_count: APPROVED_SOURCE_COUNT }
      : {};
    const fingerprint = JSON.stringify({
      workflowId: params.workflow.id,
      workflowVersion: params.workflow.version,
      objective: params.effectiveObjective,
      inputs,
      maxCostUsd: params.normalizedMaxCost,
    });
    const acquired = submissionController.current.begin(fingerprint);
    if (acquired === null) return;

    const submission = ++submissionGeneration.current;
    onSubmissionStateChange(true);
    let outcome: SubmissionOutcome = 'ambiguous';
    try {
      const contract = await createRun.mutateAsync({
        workflowId: params.workflow.id,
        workflowVersion: params.workflow.version,
        objective: params.effectiveObjective,
        inputs,
        budget: { maxCostUsd: params.normalizedMaxCost },
        idempotencyKey: acquired.key,
      });
      if (contract.value !== null) {
        outcome = 'created';
        if (submission === submissionGeneration.current) {
          await Promise.resolve(
            navigate(`/app/runs/${encodeURIComponent(contract.value.id)}`),
          ).catch((error: unknown) => {
            console.error('Navigation failed:', error);
          });
        }
      }
    } catch (error) {
      outcome = classifyErrorOutcome(error);
    } finally {
      submissionController.current.complete(outcome);
      if (submission === submissionGeneration.current) onSubmissionStateChange(false);
    }
  }

  function handleFormSubmit(event: SyntheticEvent<HTMLFormElement>) {
    handleSubmit(event).catch((error: unknown) => {
      onSubmissionStateChange(false);
      console.error('Run submission failed:', error);
    });
  }

  return { createRun, handleSubmit: handleFormSubmit };
}

interface ControlledRunSetupProps {
  workflow: CatalogWorkflow;
  recoveryState?: WorkflowRecoveryNavigationState | null;
  onSubmissionStateChange: (isPending: boolean) => void;
  onRefreshCatalog?: () => void;
  isRefreshingCatalog?: boolean;
}

function ControlledRunHeader() {
  return (
    <div className="border-b border-accent/40 bg-accent/[0.06] px-4 py-4 sm:px-6">
      <p className="workbench-kicker text-accent">Live execution</p>
      <h3 id="controlled-run-heading" className="font-editorial mt-1 text-2xl">
        Start a live research run
      </h3>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Runs execute live against configured providers and may incur provider charges.
      </p>
    </div>
  );
}

export function ControlledRunSetup({
  workflow,
  recoveryState = null,
  onSubmissionStateChange,
  onRefreshCatalog,
  isRefreshingCatalog = false,
}: ControlledRunSetupProps) {
  const [maxCost, setMaxCost] = useState(() => workflow.maxCostUsd ?? '');
  const isCanonicalCorpusWorkflow = workflow.id === CANONICAL_WORKFLOW_ID;
  const [customObjective, setCustomObjective] = useState(() =>
    resolveRecoveredObjective({ workflowId: workflow.id, isCanonicalCorpusWorkflow, recoveryState }),
  );
  const { normalizedMaxCost, costValid, costErrorMessage, budgetDetail } = evaluateSetupBudget(
    workflow,
    maxCost,
  );
  const isCanonicalWorkflow =
    !isCanonicalCorpusWorkflow || workflow.version === CANONICAL_WORKFLOW_VERSION;
  const effectiveObjective = isCanonicalCorpusWorkflow ? FIXED_OBJECTIVE : customObjective.trim();
  const providerDisplay = useMemo(() => describeProviderSummary(workflow), [workflow]);
  const checks = useMemo(
    () =>
      buildPreflightChecks({
        workflow, isCanonicalCorpusWorkflow, isCanonicalWorkflow,
        hasObjective: effectiveObjective.length > 0, costValid, budgetDetail,
      }),
    [budgetDetail, costValid, effectiveObjective.length, isCanonicalCorpusWorkflow, isCanonicalWorkflow, workflow],
  );
  const preflightReady = checks.every((check) => check.passed);
  const { createRun, handleSubmit } = useControlledRunSubmission({
    workflow, isCanonicalCorpusWorkflow, effectiveObjective, normalizedMaxCost,
    preflightReady, onSubmissionStateChange,
  });
  const resetIfSettled = () => {
    if (createRun.isError || createRun.isSuccess) createRun.reset();
  };

  return (
    <section aria-labelledby="controlled-run-heading" className="overflow-hidden rounded-md border bg-card">
      <ControlledRunHeader />
      <form
        onSubmit={handleSubmit}
        className="grid gap-0 lg:grid-cols-[minmax(0,1.25fr)_minmax(18rem,0.75fr)]"
      >
        <ControlledRunFormFields
          workflow={workflow}
          isCanonicalCorpusWorkflow={isCanonicalCorpusWorkflow}
          customObjective={customObjective}
          objectiveMissing={!isCanonicalCorpusWorkflow && effectiveObjective.length === 0}
          providerDisplay={providerDisplay}
          maxCost={maxCost}
          costValid={costValid}
          costErrorMessage={costErrorMessage}
          isPending={createRun.isPending}
          onObjectiveChange={(value) => {
            if (!isCanonicalCorpusWorkflow) {
              setCustomObjective(value);
              resetIfSettled();
            }
          }}
          onMaxCostChange={(value) => {
            setMaxCost(value);
            resetIfSettled();
          }}
        />
        <ControlledRunPreflightPanel
          checks={checks}
          preflightReady={preflightReady}
          providerBlocked={isProviderBlocked(workflow)}
          onRefreshCatalog={onRefreshCatalog}
          isRefreshingCatalog={isRefreshingCatalog}
          submissionRecovery={createRun.isError ? describeSubmissionRecovery(createRun.error) : null}
          malformedSubmission={
            createRun.isSuccess && createRun.data.value === null ? createRun.data.presentation : null
          }
          isPending={createRun.isPending}
        />
      </form>
    </section>
  );
}
