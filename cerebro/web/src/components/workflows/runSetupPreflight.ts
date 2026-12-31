import type { CatalogWorkflow } from '@/api/workflows';
export {
  describeSubmissionError,
  describeSubmissionRecovery,
  isConfirmedRejection,
  type SubmissionRecovery,
} from './runSubmissionRecovery';

export const FIXED_OBJECTIVE =
  'Assess whether spatiotemporal graph neural networks (ST-GNNs) are viable for predicting corporate revenue, using only the approved source corpus.';
export const APPROVED_SOURCE_PACK = 'golden-run.corporate-revenue-stgnn-viability.v1';
export const APPROVED_SOURCE_COUNT = 5;
export const CANONICAL_WORKFLOW_ID = 'comparative-research.corporate-revenue-stgnn';
export const CANONICAL_WORKFLOW_VERSION = '1.0.0';

export interface PreflightCheck {
  id: string;
  label: string;
  detail: string;
  passed: boolean;
}

export type SubmissionOutcome = 'created' | 'ambiguous' | 'rejected' | 'conflict';

export interface SubmissionController {
  begin: (fingerprint: string) => { key: string } | null;
  complete: (outcome: SubmissionOutcome) => void;
  reset: () => void;
}

export interface ProviderDisplaySummary {
  label: string;
  detail: string;
  configured: boolean | null;
}

export interface WorkflowRecoveryNavigationState {
  preserveObjective: string;
  workflowId: string;
}

export function getInitialObjective(isCanonicalCorpusWorkflow: boolean): string {
  return isCanonicalCorpusWorkflow ? FIXED_OBJECTIVE : '';
}

export function parseWorkflowRecoveryState(
  state: unknown,
): WorkflowRecoveryNavigationState | null {
  if (typeof state !== 'object' || state === null) return null;
  const record = state as Record<string, unknown>;
  if (typeof record.preserveObjective !== 'string' || typeof record.workflowId !== 'string') {
    return null;
  }
  const preserveObjective = record.preserveObjective.trim();
  const workflowId = record.workflowId.trim();
  if (preserveObjective.length === 0 || workflowId.length === 0) return null;
  return { preserveObjective, workflowId };
}

export function resolveRecoveredObjective(params: {
  workflowId: string;
  isCanonicalCorpusWorkflow: boolean;
  recoveryState: WorkflowRecoveryNavigationState | null;
}): string {
  const { workflowId, isCanonicalCorpusWorkflow, recoveryState } = params;
  if (isCanonicalCorpusWorkflow) return FIXED_OBJECTIVE;
  if (recoveryState !== null && recoveryState.workflowId === workflowId) {
    return recoveryState.preserveObjective;
  }
  return '';
}

export function selectInitialWorkflow(
  items: readonly CatalogWorkflow[],
  selected: Pick<CatalogWorkflow, 'id' | 'version'> | null,
  recoveryState: WorkflowRecoveryNavigationState | null,
): CatalogWorkflow | null {
  if (selected !== null) {
    const explicit = items.find(
      (workflow) => workflow.id === selected.id && workflow.version === selected.version,
    );
    if (explicit !== undefined) return explicit;
  }
  if (recoveryState !== null) {
    const recovered = items.find((workflow) => workflow.id === recoveryState.workflowId);
    if (recovered !== undefined) return recovered;
  }
  return (
    items.find((workflow) => workflow.supportedModes.includes('fixture')) ??
    items.at(0) ??
    null
  );
}

export function createSubmissionController(
  generateKey: () => string,
): SubmissionController {
  let inFlight = false;
  let intent: { fingerprint: string; key: string } | null = null;

  return {
    begin(fingerprint: string): { key: string } | null {
      if (inFlight) return null;
      const key =
        intent !== null && intent.fingerprint === fingerprint
          ? intent.key
          : generateKey();
      intent = { fingerprint, key };
      inFlight = true;
      return { key };
    },
    complete(outcome: SubmissionOutcome): void {
      inFlight = false;
      if (outcome === 'created' || outcome === 'conflict') {
        intent = null;
      }
    },
    reset(): void {
      inFlight = false;
      intent = null;
    },
  };
}

export function describeProviderSummary(workflow: CatalogWorkflow): ProviderDisplaySummary {
  const provider = workflow.providerSummary;
  const readiness = workflow.readiness;

  if (readiness !== null && !readiness.providerConfigured) {
    const allowed = provider?.providerAllowlist ?? [];
    const allowedList = allowed.length > 0 ? allowed.join(', ') : 'a supported provider';
    return {
      label: 'Not configured',
      detail: `Configure ${allowedList} on the server before starting a live run. No credentials are displayed here.`,
      configured: false,
    };
  }

  const configuredName =
    provider?.configuredProvider ??
    provider?.configuredProviders[0] ??
    provider?.defaultProvider ??
    null;

  if (configuredName !== null) {
    const probedNote =
      readiness?.probed === false
        ? 'Configuration checked; live reachability is verified when the run starts.'
        : 'Selected from catalog provider policy.';
    return {
      label: configuredName,
      detail: probedNote,
      configured: readiness?.providerConfigured ?? true,
    };
  }

  return {
    label: 'Verified at submission',
    detail: 'Provider policy is enforced by the server when the run starts.',
    configured: readiness?.providerConfigured ?? null,
  };
}

export function describeBudgetPreflight(params: {
  maxCost: string;
  costValid: boolean;
  costExceedsCeiling: boolean;
  ceiling: string | null;
  dailyBudgetLimitUsd?: string | null;
}): string {
  const { maxCost, costValid, costExceedsCeiling, ceiling, dailyBudgetLimitUsd } = params;
  if (costValid) {
    const dailyClause =
      dailyBudgetLimitUsd === undefined || dailyBudgetLimitUsd === null
        ? ''
        : ` Daily spend cap is ${dailyBudgetLimitUsd} USD.`;
    return `Model-call budget is ${maxCost.trim()} USD.${dailyClause} Reported provider costs can exceed this limit if an unpriced call overshoots; deadlines come from catalog policy.`;
  }
  if (ceiling !== null && costExceedsCeiling) {
    return `Model-call budget cannot exceed the workflow ceiling of ${ceiling} USD.`;
  }
  return 'Model-call budget must be a non-negative USD amount.';
}

function providerReadinessCheck(detail: string, passed: boolean): PreflightCheck {
  return { id: 'provider', label: 'Provider readiness', detail, passed };
}

function describeBlockedProvider(workflow: CatalogWorkflow): string {
  const readiness = workflow.readiness;
  const reasons = readiness?.blockingReasons ?? [];
  const allowed = workflow.providerSummary?.providerAllowlist ?? [];
  const allowedText = allowed.length > 0 ? allowed.join(', ') : 'an allowed provider';

  if (reasons.includes('PROVIDER_NOT_CONFIGURED') || readiness?.providerConfigured === false) {
    return `No allowed model provider is configured on the server (${allowedText}). Configure a provider and refresh the catalog before launching.`;
  }
  if (reasons.includes('DAILY_SPEND_CAP_EXCEEDED')) {
    return 'The server daily spend cap is zero or exhausted. Increase or reset the daily cap before launching.';
  }
  if (reasons.includes('BUDGET_EXCEEDED')) {
    return 'The workflow token budget ceiling is below the minimum required for execution.';
  }
  return 'The workflow is not currently ready to launch. Refresh the catalog or check server configuration.';
}

function buildProviderReadinessCheck(workflow: CatalogWorkflow): PreflightCheck {
  const readiness = workflow.readiness;
  if (readiness === null) {
    return providerReadinessCheck(
      'Provider readiness is verified by the server when the run is submitted.',
      true,
    );
  }
  if (!readiness.launchable || !readiness.providerConfigured || readiness.status !== 'configured') {
    return providerReadinessCheck(describeBlockedProvider(workflow), false);
  }
  const configuredProvider =
    workflow.providerSummary?.configuredProvider ??
    workflow.providerSummary?.defaultProvider ??
    'configured provider';
  return providerReadinessCheck(
    `Configured provider: ${configuredProvider}. Configuration checked; live reachability is verified when the run starts.`,
    true,
  );
}

export function buildPreflightChecks(params: {
  workflow: CatalogWorkflow;
  isCanonicalCorpusWorkflow: boolean;
  isCanonicalWorkflow: boolean;
  hasObjective: boolean;
  costValid: boolean;
  budgetDetail: string;
}): PreflightCheck[] {
  const {
    workflow,
    isCanonicalCorpusWorkflow,
    isCanonicalWorkflow,
    hasObjective,
    costValid,
    budgetDetail,
  } = params;
  let workflowDetail = `Catalog workflow ${workflow.id}@${workflow.version} is selected for a live run.`;
  if (isCanonicalCorpusWorkflow) {
    workflowDetail = isCanonicalWorkflow
      ? 'The selected immutable workflow version matches this controlled corpus.'
      : `This source pack requires ${CANONICAL_WORKFLOW_ID}@${CANONICAL_WORKFLOW_VERSION}.`;
  }
  let objectiveDetail = hasObjective
    ? 'The research objective will be submitted as a live run.'
    : 'Enter a specific, non-empty research objective before starting a live run.';
  if (isCanonicalCorpusWorkflow) {
    objectiveDetail = 'The bounded objective is locked to this reproducible execution context.';
  }
  let sourcePackDetail = 'Evidence is recorded through the server tool boundary.';
  if (isCanonicalCorpusWorkflow) {
    sourcePackDetail = isCanonicalWorkflow
      ? `${APPROVED_SOURCE_COUNT} controlled sources are identified by the pinned corpus manifest.`
      : 'The pinned corpus is unavailable for the selected workflow version.';
  }
  return [
    { id: 'workflow', label: 'Canonical workflow version', detail: workflowDetail, passed: isCanonicalWorkflow },
    { id: 'objective', label: isCanonicalCorpusWorkflow ? 'Fixed objective' : 'Research objective', detail: objectiveDetail, passed: hasObjective },
    buildProviderReadinessCheck(workflow),
    { id: 'source-pack', label: isCanonicalCorpusWorkflow ? 'Approved source pack' : 'Evidence boundary', detail: sourcePackDetail, passed: isCanonicalWorkflow },
    { id: 'budget', label: 'Model-call budget', detail: budgetDetail, passed: costValid },
  ];
}
