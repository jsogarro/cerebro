import { useQuery } from '@tanstack/react-query';
import { apiClient } from './client';
import {
  adaptOperationalMetrics,
  isRecord,
  listPayload,
  presentation,
  readRecord,
  readString,
  readStringArray,
  type CollectionContract,
  type ResourceContract,
  type Workflow,
} from './workbench';
import {
  namedReferences,
  parseBudgetSummary,
  parseCostCeiling,
  parseMaturity,
  parseProviderSummary,
  parseReadinessSummary,
  phaseNames,
  resolveWorkflowModes,
  type WorkflowBudgetSummary,
  type WorkflowProviderSummary,
  type WorkflowReadinessStatus,
  type WorkflowReadinessSummary,
} from './workflowParsers';

export type {
  WorkflowBudgetSummary,
  WorkflowProviderSummary,
  WorkflowReadinessStatus,
  WorkflowReadinessSummary,
};

export interface CatalogWorkflow extends Workflow {
  providerSummary: WorkflowProviderSummary | null;
  readiness: WorkflowReadinessSummary | null;
  budget: WorkflowBudgetSummary | null;
}

export interface WorkflowDto {
  workflow_id: unknown;
  version: unknown;
  name: unknown;
  description: unknown;
  input_schema?: unknown;
  phases?: unknown;
  required_tools?: unknown;
  provider_policy?: unknown;
  evidence_policy?: unknown;
  artifact_schemas?: unknown;
  evaluators?: unknown;
  maturity?: unknown;
  supported_modes?: unknown;
  max_cost_usd?: unknown;
  readiness?: unknown;
  budget?: unknown;
  limitations?: unknown;
  typical_metrics?: unknown;
}

export const workflowKeys = {
  all: ['workflows'] as const,
  catalog: () => [...workflowKeys.all, 'catalog'] as const,
  detail: (workflowId: string) => [...workflowKeys.all, 'detail', workflowId] as const,
};

interface RequiredWorkflowIdentity {
  id: string;
  version: string;
  name: string;
  description: string;
}

function readRequiredIdentity(
  value: Record<string, unknown>,
): { identity: RequiredWorkflowIdentity | null; issues: string[] } {
  const issues: string[] = [];
  const id = readString(value, 'workflow_id') ?? readString(value, 'id');
  const version = readString(value, 'version') ?? readString(value, 'workflow_version');
  const name = readString(value, 'name');
  const description = readString(value, 'description');
  if (id === null) issues.push('workflow_id is missing or invalid.');
  if (version === null) issues.push('version is missing or invalid.');
  if (name === null) issues.push('name is missing or invalid.');
  if (description === null) issues.push('description is missing or invalid.');
  if (id === null || version === null || name === null || description === null) {
    return { identity: null, issues };
  }
  return { identity: { id, version, name, description }, issues };
}

function collectWorkflowIssues(params: {
  inputSchema: Record<string, unknown> | null;
  hasRawMaturity: boolean;
  isMaturityUnknown: boolean;
  hasUnknownModes: boolean;
  invalidMaxCost: boolean;
  invalidReadiness: boolean;
  invalidBudget: boolean;
}): string[] {
  const issues: string[] = [];
  if (params.inputSchema === null) issues.push('input_schema is unavailable.');
  if (params.hasRawMaturity && params.isMaturityUnknown) issues.push('maturity is unknown.');
  if (params.hasUnknownModes) issues.push('One or more execution modes are unknown.');
  if (params.invalidMaxCost) issues.push('max_cost_usd is invalid.');
  if (params.invalidReadiness) issues.push('readiness is malformed.');
  if (params.invalidBudget) issues.push('budget is invalid.');
  return issues;
}

export function adaptWorkflow(value: unknown): ResourceContract<CatalogWorkflow> {
  if (!isRecord(value)) {
    return {
      value: null,
      presentation: presentation.malformed(['Workflow payload is not an object.']),
    };
  }

  const required = readRequiredIdentity(value);
  if (required.identity === null) {
    return { value: null, presentation: presentation.malformed(required.issues) };
  }

  const maturity = parseMaturity(value.maturity);
  const modes = resolveWorkflowModes(value);
  const inputSchema = readRecord(value, 'input_schema');
  const maxCost = parseCostCeiling(value.max_cost_usd);
  const providerPolicyRecord = readRecord(value, 'provider_policy');
  const readiness = parseReadinessSummary(value.readiness);
  const budget = parseBudgetSummary(value.budget);
  const issues = collectWorkflowIssues({
    inputSchema,
    hasRawMaturity: value.maturity !== undefined,
    isMaturityUnknown: maturity.maturity === 'unknown',
    hasUnknownModes: modes.hasUnknown,
    invalidMaxCost: maxCost.invalid,
    invalidReadiness: readiness.invalid,
    invalidBudget: budget.invalid,
  });

  return {
    value: {
      ...required.identity,
      inputSchema: inputSchema ?? {},
      phases: phaseNames(value.phases ?? value.task_types),
      requiredTools: namedReferences(value.required_tools),
      providerPolicy: providerPolicyRecord,
      providerSummary: parseProviderSummary(providerPolicyRecord),
      readiness: readiness.summary,
      budget: budget.summary,
      evidencePolicy: readRecord(value, 'evidence_policy'),
      artifactSchemas: namedReferences(value.artifact_schemas),
      evaluators: namedReferences(value.evaluators),
      maturity: maturity.maturity,
      rawMaturity: maturity.raw,
      supportedModes: modes.modes,
      maxCostUsd: maxCost.value ?? budget.summary?.maxCostUsd ?? null,
      limitations: readStringArray(value, 'limitations'),
      typicalMetrics: adaptOperationalMetrics(value.typical_metrics),
    },
    presentation: presentation.ready(issues),
  };
}

export function adaptWorkflowCollection(value: unknown): CollectionContract<CatalogWorkflow> {
  const payload = listPayload(value, ['items', 'workflows', 'results']);
  if (payload === null) {
    return {
      items: [],
      presentation: presentation.malformed(['Workflow collection is not an array.']),
    };
  }

  const items: CatalogWorkflow[] = [];
  const issues: string[] = [];
  payload.forEach((item, index) => {
    const adapted = adaptWorkflow(item);
    if (adapted.value !== null) items.push(adapted.value);
    for (const issue of adapted.presentation.issues) {
      issues.push(`Item ${String(index + 1)}: ${issue}`);
    }
  });

  if (payload.length === 0) {
    return { items, presentation: presentation.empty('No runnable workflows are available.') };
  }
  if (items.length === 0) {
    return { items, presentation: presentation.malformed(issues) };
  }
  return { items, presentation: presentation.ready(issues) };
}

export async function fetchWorkflows(): Promise<CollectionContract<CatalogWorkflow>> {
  const { data } = await apiClient.get<unknown>('/workflows', { handleErrorLocally: true });
  return adaptWorkflowCollection(data);
}

export async function fetchWorkflow(
  workflowId: string,
): Promise<ResourceContract<CatalogWorkflow>> {
  const { data } = await apiClient.get<unknown>(`/workflows/${encodeURIComponent(workflowId)}`);
  return adaptWorkflow(data);
}

export function useWorkflows() {
  return useQuery({
    queryKey: workflowKeys.catalog(),
    queryFn: fetchWorkflows,
    staleTime: 60_000,
    retry: false,
  });
}

export function useWorkflow(workflowId: string) {
  return useQuery({
    queryKey: workflowKeys.detail(workflowId),
    queryFn: () => fetchWorkflow(workflowId),
    enabled: workflowId.length > 0,
    staleTime: 60_000,
    retry: 2,
  });
}
