import axios from 'axios';
import type { Workflow } from '@/api/workbench';
import { describeQueryError } from '@/components/runs/format';

export const FIXED_OBJECTIVE =
  'Assess whether spatiotemporal graph neural networks (ST-GNNs) are viable for predicting corporate revenue, using only the approved source corpus.';
export const DEFAULT_CATALOG_OBJECTIVE = 'Summarize recent literature on sleep and memory.';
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

export function isConfirmedRejection(error: unknown): boolean {
  if (!axios.isAxiosError(error) || error.response === undefined) return false;
  const { status } = error.response;
  return status >= 400 && status < 500 && status !== 408 && status !== 409 && status !== 429;
}

export function describeSubmissionError(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const data: unknown = error.response?.data;
    if (
      typeof data === 'object' &&
      data !== null &&
      'detail' in data &&
      typeof data.detail === 'string' &&
      data.detail.trim().length > 0
    ) {
      return data.detail;
    }
  }
  return describeQueryError(error);
}

export function describeBudgetPreflight(params: {
  maxCost: string;
  costValid: boolean;
  costExceedsCeiling: boolean;
  ceiling: string | null;
}): string {
  const { maxCost, costValid, costExceedsCeiling, ceiling } = params;
  if (costValid) {
    return `Model-call budget is ${maxCost.trim()} USD. Reported provider costs can exceed this limit if an unpriced call overshoots; deadlines come from catalog policy.`;
  }
  if (ceiling !== null && costExceedsCeiling) {
    return `Model-call budget cannot exceed the workflow ceiling of ${ceiling} USD.`;
  }
  return 'Model-call budget must be a non-negative USD amount.';
}

export function buildPreflightChecks(params: {
  workflow: Workflow;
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
    : 'Enter a non-empty research objective.';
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
    { id: 'source-pack', label: isCanonicalCorpusWorkflow ? 'Approved source pack' : 'Evidence boundary', detail: sourcePackDetail, passed: isCanonicalWorkflow },
    { id: 'budget', label: 'Model-call budget', detail: budgetDetail, passed: costValid },
  ];
}
