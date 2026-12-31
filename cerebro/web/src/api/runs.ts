import { useEffect } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import axios from 'axios';
import { apiClient } from './client';
import {
  adaptOperationalMetrics,
  adaptOriginValue,
  isRecord,
  lifecycleSemantics,
  listPayload,
  normalizeToken,
  parseAvailabilityState,
  parseExecutionMode,
  parseLifecycleState,
  parseSupportState,
  presentation,
  readNumber,
  readRecord,
  readString,
  readStringArray,
  type Artifact,
  type ArtifactValidationState,
  type ClaimSupport,
  type CollectionContract,
  type Evaluation,
  type EvaluationSeverity,
  type EvaluationState,
  type EvaluatorStateSummary,
  type Event,
  type Evidence,
  type LifecycleState,
  type OriginValue,
  type ResourceContract,
  type Run,
  type Task,
  type ToolInvocation,
} from './workbench';

export interface RunDto {
  run_id: unknown;
  workflow_id: unknown;
  workflow_version: unknown;
  objective: unknown;
  inputs?: unknown;
  mode?: unknown;
  status?: unknown;
  created_at?: unknown;
  started_at?: unknown;
  updated_at?: unknown;
  completed_at?: unknown;
  provider_policy_snapshot?: unknown;
  task_ids?: unknown;
  artifact_ids?: unknown;
  evidence_ids?: unknown;
  evaluation_ids?: unknown;
  operational_metrics?: unknown;
  warnings?: unknown;
  failure_summary?: unknown;
  terminal_outcome_code?: unknown;
  cost_summary?: unknown;
  evaluation_delivery_state?: unknown;
}

export interface TaskDto {
  task_id: unknown;
  run_id: unknown;
  phase: unknown;
  purpose?: unknown;
  dependency_ids?: unknown;
  capability?: unknown;
  status?: unknown;
  attempt?: unknown;
  started_at?: unknown;
  completed_at?: unknown;
  operational_metrics?: unknown;
  tool_invocations?: unknown;
  output_summary?: unknown;
  error_summary?: unknown;
  parent_task_id?: unknown;
  child_task_ids?: unknown;
}

export interface EventDto {
  event_id: unknown;
  version: unknown;
  run_id: unknown;
  task_id?: unknown;
  type: unknown;
  prior_state?: unknown;
  new_state?: unknown;
  occurred_at?: unknown;
  summary: unknown;
  trace_id?: unknown;
  measured_values?: unknown;
}

export interface EvidenceDto {
  evidence_id: unknown;
  run_id: unknown;
  source_type: unknown;
  locator: unknown;
  availability?: unknown;
}

export interface ClaimSupportDto {
  claim_id: unknown;
  claim_text: unknown;
  artifact_id: unknown;
  evidence_ids?: unknown;
  support_status?: unknown;
}

export interface ArtifactDto {
  artifact_id: unknown;
  run_id: unknown;
  type: unknown;
  schema_version: unknown;
  workflow_id: unknown;
  workflow_version: unknown;
  claims?: unknown;
}

export interface EvaluationDto {
  evaluation_id: unknown;
  run_id: unknown;
  evaluator_id: unknown;
  evaluator_version: unknown;
  method?: unknown;
  status?: unknown;
  severity?: unknown;
}

export interface CreateRunInput {
  workflowId: string;
  workflowVersion?: string;
  objective: string;
  inputs: Readonly<Record<string, unknown>>;
  budget?: {
    maxCostUsd?: string | number;
    maxTotalTokens?: number;
    maxCost?: string | number;
  };
  providerPolicyId?: string;
  parentRunId?: string;
  projectId?: string;
  idempotencyKey?: string;
}

export interface RunListFilters {
  workflowId?: string;
  status?: LifecycleState;
  limit?: number;
  cursor?: string;
}

export interface ReportCitationHandle {
  handle: string;
  evidenceId: string | null;
  sourceRef: string;
  resolvable: boolean;
}

export interface ReportUnresolvedRef {
  ref: string;
  reason: string;
}

export interface ReportFinding {
  findingId: string;
  ordinal: number;
  text: string;
  proseSpan: readonly [number, number];
  claimIds: readonly string[];
  citations: readonly ReportCitationHandle[];
  unresolvedRefs: readonly ReportUnresolvedRef[];
}

export interface ResearchReportView {
  reportVersion: 'v2';
  inventoryVersion: string;
  proseSha256: string;
  displayText: string;
  findings: readonly ReportFinding[];
}

export type ReportRenderMode = 'legacy' | 'v2' | 'unavailable';

export interface RunArtifact extends Artifact {
  reportMode: ReportRenderMode;
  reportStatus: string | null;
  reportUnavailableReason: string | null;
  reportView: ResearchReportView | null;
}

export interface ArtifactCollectionContract extends CollectionContract<RunArtifact> {
  confirmedTerminal?: boolean;
}

export interface CitedPassageExcerptResult {
  status: 'available' | 'unavailable';
  evidenceId: string;
  runId: string;
  locator: string | null;
  contentSha256: string | null;
  excerpt: string | null;
  citationHandle: string;
  excerptSha256: string | null;
}

export type TerminalOutcomeCode =
  | 'COMPLETED'
  | 'CANCELLED'
  | 'MISSING_CONFIGURATION'
  | 'INSUFFICIENT_EVIDENCE'
  | 'UNGROUNDED_ANSWER'
  | 'TIMEOUT'
  | 'BUDGET_EXCEEDED'
  | 'EXECUTION_FAILED';

export type EvaluationDeliveryState = 'disabled' | 'queued' | 'completed' | 'failed';

export type RunCostStatus = 'known' | 'pending' | 'unknown' | 'absent';

export interface RunCostSummary {
  status: RunCostStatus;
  totalCostUsd: string | null;
  settledKnownCostUsd: string;
  settledKnownTokens: number;
  settledUnknownReservedCostUsd: string;
  settledUnknownReservedTokens: number;
  openReservedCostUsd: string;
  openReservedTokens: number;
  knownCalls: number;
  unknownCalls: number;
  openCalls: number;
  releasedUnsentCalls: number;
  totalCalls: number;
}

export interface RunRecord extends Run {
  terminalOutcomeCode?: TerminalOutcomeCode | null;
  costSummary?: RunCostSummary | null;
  evaluationDeliveryState?: EvaluationDeliveryState | null;
}

export interface RunCostPresentation {
  label: string;
  amountText: string;
  detail: string;
  isTrueZero: boolean;
  isUnknown: boolean;
  isPending: boolean;
  isAbsent: boolean;
}

export interface TerminalOutcomePresentation {
  title: string;
  guidance: string;
  actionLabel: string | null;
  isFailure: boolean;
}

export interface RunSubresourceOptions {
  runStatus?: LifecycleState;
  keepPolling?: boolean;
  enabled?: boolean;
  skipExcerptHydration?: boolean;
}

export const runKeys = {
  all: ['runs'] as const,
  lists: () => [...runKeys.all, 'list'] as const,
  list: (filters: RunListFilters = {}) => [...runKeys.all, 'list', filters] as const,
  detail: (runId: string) => [...runKeys.all, 'detail', runId] as const,
  tasks: (runId: string) => [...runKeys.detail(runId), 'tasks'] as const,
  events: (runId: string) => [...runKeys.detail(runId), 'events'] as const,
  evidence: (runId: string) => [...runKeys.detail(runId), 'evidence'] as const,
  artifacts: (runId: string) => [...runKeys.detail(runId), 'artifacts'] as const,
  evaluations: (runId: string) => [...runKeys.detail(runId), 'evaluations'] as const,
};

const ACTIVE_POLL_INTERVAL_MS = 2_000;
export const POST_TERMINAL_EVAL_POLL_INTERVAL_MS = 10_000;
export const POST_TERMINAL_EVAL_MAX_ROUNDS = 6;
export const POST_TERMINAL_EVAL_WINDOW_MS = 60_000;
export const UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS = 30_000;
export const UPLOAD_EVIDENCE_FRESHNESS_TTL_MS = UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS * 2;
export const EXCERPT_REQUEST_TIMEOUT_MS = 15_000;
export const CITATION_EXCERPT_TTL_MS = 30_000;
export const EVIDENCE_PAGE_REQUEST_TIMEOUT_MS = 45_000;
const UPLOAD_CLOCK_DIVERGENCE_TOLERANCE_MS = 1_000;
const UPLOAD_EVIDENCE_WAKE_CHECK_INTERVAL_MS = 1_000;
const SEEDED_UPLOAD_METADATA_GRACE_MS = 1_000;
const MAX_POLL_FAILURES = 3;

function requiredStrings(
  record: Record<string, unknown>,
  fields: ReadonlyArray<{ canonical: string; aliases?: readonly string[] }>,
): { values: Record<string, string>; issues: string[] } {
  const values: Record<string, string> = {};
  const issues: string[] = [];
  for (const field of fields) {
    const keys = [field.canonical, ...(field.aliases ?? [])];
    const value = keys.reduce<string | null>(
      (found, key) => found ?? readString(record, key),
      null,
    );
    if (value === null) issues.push(`${field.canonical} is missing or invalid.`);
    else values[field.canonical] = value;
  }
  return { values, issues };
}

function referenceIds(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    if (typeof item === 'string') return item.trim().length > 0 ? [item] : [];
    if (!isRecord(item)) return [];
    const id =
      readString(item, 'id') ??
      readString(item, 'task_id') ??
      readString(item, 'artifact_id') ??
      readString(item, 'evidence_id') ??
      readString(item, 'evaluation_id');
    return id === null ? [] : [id];
  });
}

function optionalReferences(
  record: Record<string, unknown>,
  canonical: string,
  alias: string,
): { ids: string[]; reported: boolean; issue: string | null } {
  const key = Object.prototype.hasOwnProperty.call(record, canonical)
    ? canonical
    : Object.prototype.hasOwnProperty.call(record, alias)
      ? alias
      : null;
  if (key === null) return { ids: [], reported: false, issue: null };
  const value = record[key];
  if (!Array.isArray(value)) {
    return {
      ids: [],
      reported: true,
      issue: `${key} is present but is not an array.`,
    };
  }
  const ids = referenceIds(value);
  if (ids.length !== value.length) {
    return {
      ids,
      reported: true,
      issue: `${key} contains one or more malformed references.`,
    };
  }
  return { ids, reported: true, issue: null };
}

function optionalTimestamp(record: Record<string, unknown>, key: string): string | null {
  return readString(record, key);
}

function unknownStateIssue(kind: string, raw: string | null): string {
  return raw === null ? `${kind} is missing.` : `${kind} "${raw}" is unknown.`;
}

const TERMINAL_OUTCOME_CODES: ReadonlySet<TerminalOutcomeCode> = new Set([
  'COMPLETED',
  'CANCELLED',
  'MISSING_CONFIGURATION',
  'INSUFFICIENT_EVIDENCE',
  'UNGROUNDED_ANSWER',
  'TIMEOUT',
  'BUDGET_EXCEEDED',
  'EXECUTION_FAILED',
]);

const EVALUATION_DELIVERY_STATES: ReadonlySet<EvaluationDeliveryState> = new Set([
  'disabled',
  'queued',
  'completed',
  'failed',
]);

const RUN_COST_STATUSES: ReadonlySet<RunCostStatus> = new Set([
  'known',
  'pending',
  'unknown',
  'absent',
]);

const USD_DECIMAL_PATTERN = /^-?\d+(?:\.\d+)?$/;
const ZERO_DECIMAL_PATTERN = /^0+(?:\.0+)?$/;

export function parseTerminalOutcomeCode(value: unknown): TerminalOutcomeCode | null {
  if (typeof value !== 'string') return null;
  const normalized = value.trim().toUpperCase() as TerminalOutcomeCode;
  return TERMINAL_OUTCOME_CODES.has(normalized) ? normalized : null;
}

export function parseEvaluationDeliveryState(value: unknown): EvaluationDeliveryState | null {
  if (typeof value !== 'string') return null;
  const normalized = value.trim().toLowerCase() as EvaluationDeliveryState;
  return EVALUATION_DELIVERY_STATES.has(normalized) ? normalized : null;
}

function readDecimalString(record: Record<string, unknown>, key: string): string | null {
  const raw = record[key];
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  return USD_DECIMAL_PATTERN.test(trimmed) ? trimmed : null;
}

function readNonNegativeInt(record: Record<string, unknown>, key: string): number | null {
  const raw = record[key];
  return typeof raw === 'number' && Number.isInteger(raw) && raw >= 0 ? raw : null;
}

const COST_SUMMARY_DECIMAL_FIELDS = {
  settledKnownCostUsd: 'settled_known_cost_usd',
  settledUnknownReservedCostUsd: 'settled_unknown_reserved_cost_usd',
  openReservedCostUsd: 'open_reserved_cost_usd',
} as const;

const COST_SUMMARY_INT_FIELDS = {
  settledKnownTokens: 'settled_known_tokens',
  settledUnknownReservedTokens: 'settled_unknown_reserved_tokens',
  openReservedTokens: 'open_reserved_tokens',
  knownCalls: 'known_calls',
  unknownCalls: 'unknown_calls',
  openCalls: 'open_calls',
  releasedUnsentCalls: 'released_unsent_calls',
  totalCalls: 'total_calls',
} as const;

function readRequiredFields<K extends string, V>(
  record: Record<string, unknown>,
  spec: Record<K, string>,
  reader: (rec: Record<string, unknown>, key: string) => V | null,
): Record<K, V> | null {
  const result = {} as Record<K, V>;
  for (const [prop, key] of Object.entries(spec) as [K, string][]) {
    const parsed = reader(record, key);
    if (parsed === null) return null;
    result[prop] = parsed;
  }
  return result;
}

function parseTotalCostUsd(
  value: Record<string, unknown>,
  status: RunCostStatus,
): { totalCostUsd: string | null; issue: string | null } {
  if (value.total_cost_usd === undefined || value.total_cost_usd === null) {
    if (status === 'known') {
      return { totalCostUsd: null, issue: 'cost_summary total_cost_usd is required when status is known.' };
    }
    return { totalCostUsd: null, issue: null };
  }
  const parsedTotal = readDecimalString(value, 'total_cost_usd');
  if (parsedTotal === null) {
    return { totalCostUsd: null, issue: 'cost_summary total_cost_usd is invalid.' };
  }
  return { totalCostUsd: status === 'known' ? parsedTotal : null, issue: null };
}

export function adaptRunCostSummary(value: unknown): {
  summary: RunCostSummary | null;
  issue: string | null;
} {
  if (value === undefined || value === null) return { summary: null, issue: null };
  if (!isRecord(value)) {
    return { summary: null, issue: 'cost_summary is not an object.' };
  }
  const rawStatus = typeof value.status === 'string' ? value.status.trim().toLowerCase() : '';
  if (!RUN_COST_STATUSES.has(rawStatus as RunCostStatus)) {
    return { summary: null, issue: 'cost_summary status is missing or unknown.' };
  }
  const status = rawStatus as RunCostStatus;
  const totalResult = parseTotalCostUsd(value, status);
  if (totalResult.issue !== null) {
    return { summary: null, issue: totalResult.issue };
  }
  const decimals = readRequiredFields(value, COST_SUMMARY_DECIMAL_FIELDS, readDecimalString);
  const ints = readRequiredFields(value, COST_SUMMARY_INT_FIELDS, readNonNegativeInt);
  if (decimals === null || ints === null) {
    return { summary: null, issue: 'cost_summary contains missing or invalid fields.' };
  }
  return {
    summary: { status, totalCostUsd: totalResult.totalCostUsd, ...decimals, ...ints },
    issue: null,
  };
}

export function formatUsdDecimal(value: string): string {
  const trimmed = value.trim();
  if (!USD_DECIMAL_PATTERN.test(trimmed)) return value;
  const negative = trimmed.startsWith('-');
  const unsigned = negative ? trimmed.slice(1) : trimmed;
  const [whole, rawFraction = ''] = unsigned.split('.');
  const trimmedFraction = rawFraction.replace(/0+$/, '');
  const fraction =
    trimmedFraction.length <= 2 ? trimmedFraction.padEnd(2, '0') : trimmedFraction;
  return `${negative ? '-' : ''}$${whole}.${fraction}`;
}

function buildCostPresentation(
  params: Pick<RunCostPresentation, 'label' | 'amountText' | 'detail'> &
    Partial<Pick<RunCostPresentation, 'isTrueZero' | 'isUnknown' | 'isPending' | 'isAbsent'>>,
): RunCostPresentation {
  return {
    label: params.label,
    amountText: params.amountText,
    detail: params.detail,
    isTrueZero: params.isTrueZero ?? false,
    isUnknown: params.isUnknown ?? false,
    isPending: params.isPending ?? false,
    isAbsent: params.isAbsent ?? false,
  };
}

export function describeRunCostSummary(summary: RunCostSummary): RunCostPresentation {
  if (summary.status === 'absent') {
    const detail =
      summary.releasedUnsentCalls > 0
        ? `${String(summary.releasedUnsentCalls)} unsent reservation(s) released; no settled or open cost journal records exist for this run.`
        : 'No cost journal records exist for this run.';
    return buildCostPresentation({
      label: 'No journal records',
      amountText: 'No cost journal records',
      detail,
      isAbsent: true,
    });
  }
  if (summary.status === 'pending') {
    return buildCostPresentation({
      label: 'Pending settlement',
      amountText: 'Pending settlement (open)',
      detail: `${String(summary.openCalls)} open call(s) (${formatUsdDecimal(summary.openReservedCostUsd)} reserved, not settled); ${String(summary.knownCalls)} settled call(s) (${formatUsdDecimal(summary.settledKnownCostUsd)}).`,
      isPending: true,
    });
  }
  if (summary.status === 'unknown') {
    return buildCostPresentation({
      label: 'Unknown',
      amountText: 'Cost unknown',
      detail: `${String(summary.unknownCalls)} unpriced/unknown call(s); ${String(summary.knownCalls)} settled known call(s) (${formatUsdDecimal(summary.settledKnownCostUsd)}). Total cost remains unknown.`,
      isUnknown: true,
    });
  }
  const total = summary.totalCostUsd ?? summary.settledKnownCostUsd;
  const tokens = summary.settledKnownTokens.toLocaleString('en-US');
  if (ZERO_DECIMAL_PATTERN.test(total.trim())) {
    return buildCostPresentation({
      label: 'Recorded (true zero)',
      amountText: '$0.00 (recorded)',
      detail: `${String(summary.knownCalls)} settled call(s), ${tokens} settled tokens at zero recorded USD.`,
      isTrueZero: true,
    });
  }
  return buildCostPresentation({
    label: 'Settled',
    amountText: formatUsdDecimal(total),
    detail: `${String(summary.knownCalls)} settled call(s), ${tokens} settled tokens across the lifetime of this run.`,
  });
}

const TERMINAL_OUTCOME_PRESENTATIONS: Record<TerminalOutcomeCode, TerminalOutcomePresentation> = {
  MISSING_CONFIGURATION: {
    title: 'Provider or configuration missing',
    guidance:
      'No model calls were completed because the configured provider is unavailable or missing credentials. Verify provider setup before relaunching.',
    actionLabel: 'Review setup in Workflows',
    isFailure: true,
  },
  INSUFFICIENT_EVIDENCE: {
    title: 'Insufficient evidence retrieved',
    guidance:
      'Retrieved sources did not provide enough grounded evidence to answer this question. Refine your objective or source pack and try again.',
    actionLabel: 'Refine objective in Workflows',
    isFailure: true,
  },
  UNGROUNDED_ANSWER: {
    title: 'Answer could not be grounded',
    guidance:
      'Generated findings could not be grounded in retrieved passages and were withheld to prevent unsupported claims. Narrow the question and retry.',
    actionLabel: 'Adjust objective in Workflows',
    isFailure: true,
  },
  TIMEOUT: {
    title: 'Run timed out',
    guidance:
      'Execution exceeded the configured time limit before finishing. Narrow the scope or relaunch from Workflows.',
    actionLabel: 'Retry in Workflows',
    isFailure: true,
  },
  BUDGET_EXCEEDED: {
    title: 'Budget limit reached',
    guidance:
      'Execution stopped because the configured run or daily spend ceiling was reached. Review your budget limit or narrow the objective before relaunching.',
    actionLabel: 'Adjust budget in Workflows',
    isFailure: true,
  },
  EXECUTION_FAILED: {
    title: 'Execution failed',
    guidance:
      'The run stopped before completing. Inspect the execution log below or relaunch with the preserved objective from Workflows.',
    actionLabel: 'Return to Workflows',
    isFailure: true,
  },
  CANCELLED: {
    title: 'Run cancelled',
    guidance: 'This run was cancelled before completion.',
    actionLabel: 'Relaunch in Workflows',
    isFailure: false,
  },
  COMPLETED: {
    title: 'Run completed',
    guidance: 'Execution finished. Inspect the findings and cited passages below.',
    actionLabel: null,
    isFailure: false,
  },
};

export function describeTerminalOutcome(code: TerminalOutcomeCode): TerminalOutcomePresentation {
  return TERMINAL_OUTCOME_PRESENTATIONS[code];
}

function parseRunMode(value: Record<string, unknown>) {
  let dryRunMode: 'fixture' | 'live' | undefined;
  if (typeof value.dry_run === 'boolean') {
    dryRunMode = value.dry_run ? 'fixture' : 'live';
  }
  return parseExecutionMode(value.mode ?? value.execution_mode ?? dryRunMode);
}

function collectRunReferences(value: Record<string, unknown>, issues: string[]) {
  const taskReferences = optionalReferences(value, 'task_ids', 'tasks');
  const artifactReferences = optionalReferences(value, 'artifact_ids', 'artifacts');
  const evidenceReferences = optionalReferences(value, 'evidence_ids', 'evidence');
  const evaluationReferences = optionalReferences(value, 'evaluation_ids', 'evaluations');
  for (const reference of [
    taskReferences,
    artifactReferences,
    evidenceReferences,
    evaluationReferences,
  ]) {
    if (reference.issue !== null) issues.push(reference.issue);
  }
  return { taskReferences, artifactReferences, evidenceReferences, evaluationReferences };
}

function parseOptionalRunExtras(
  value: Record<string, unknown>,
  issues: string[],
): Partial<Pick<RunRecord, 'terminalOutcomeCode' | 'costSummary' | 'evaluationDeliveryState'>> {
  const extras: Partial<
    Pick<RunRecord, 'terminalOutcomeCode' | 'costSummary' | 'evaluationDeliveryState'>
  > = {};
  if (value.terminal_outcome_code !== undefined) {
    extras.terminalOutcomeCode = parseTerminalOutcomeCode(value.terminal_outcome_code);
  }
  if (value.evaluation_delivery_state !== undefined) {
    extras.evaluationDeliveryState = parseEvaluationDeliveryState(value.evaluation_delivery_state);
  }
  const adaptedCost = adaptRunCostSummary(value.cost_summary);
  if (adaptedCost.issue !== null) issues.push(adaptedCost.issue);
  if (value.cost_summary !== undefined) {
    extras.costSummary = adaptedCost.summary;
  }
  return extras;
}

function buildRunTimestampsAndRefs(
  value: Record<string, unknown>,
  refs: ReturnType<typeof collectRunReferences>,
) {
  return {
    createdAt: optionalTimestamp(value, 'created_at'),
    startedAt: optionalTimestamp(value, 'started_at'),
    updatedAt: optionalTimestamp(value, 'updated_at'),
    completedAt: optionalTimestamp(value, 'completed_at'),
    providerPolicySnapshot: readRecord(value, 'provider_policy_snapshot'),
    taskIds: refs.taskReferences.ids,
    taskReferencesReported: refs.taskReferences.reported,
    artifactIds: refs.artifactReferences.ids,
    artifactReferencesReported: refs.artifactReferences.reported,
    evidenceIds: refs.evidenceReferences.ids,
    evidenceReferencesReported: refs.evidenceReferences.reported,
    evaluationIds: refs.evaluationReferences.ids,
    evaluationReferencesReported: refs.evaluationReferences.reported,
  };
}

export function adaptRun(value: unknown): ResourceContract<RunRecord> {
  if (!isRecord(value)) {
    return { value: null, presentation: presentation.malformed(['Run payload is not an object.']) };
  }
  const required = requiredStrings(value, [
    { canonical: 'run_id', aliases: ['id'] },
    { canonical: 'workflow_id' },
    { canonical: 'workflow_version' },
  ]);
  if (required.issues.length > 0) {
    return { value: null, presentation: presentation.malformed(required.issues) };
  }
  const issues: string[] = [];
  const status = parseLifecycleState(value.status);
  const mode = parseRunMode(value);
  if (status.state === 'unknown') issues.push(unknownStateIssue('status', status.raw));
  if (mode.mode === 'unknown') issues.push(unknownStateIssue('execution mode', mode.raw));
  const inputs = readRecord(value, 'inputs') ?? readRecord(value, 'normalized_inputs');
  if (inputs === null) issues.push('inputs are unavailable.');
  const refs = collectRunReferences(value, issues);
  const extras = parseOptionalRunExtras(value, issues);
  return {
    value: {
      id: required.values.run_id,
      workflowId: required.values.workflow_id,
      workflowVersion: required.values.workflow_version,
      // The run row stores no request text; the API sends the first task's
      // objective and omits it before any task exists.
      objective: readString(value, 'objective') ?? 'Objective not recorded',
      inputs: inputs ?? {},
      mode: mode.mode,
      rawMode: mode.raw,
      status: status.state,
      rawStatus: status.raw,
      ...buildRunTimestampsAndRefs(value, refs),
      metrics: adaptOperationalMetrics(value.operational_metrics ?? value.metrics),
      warnings: readStringArray(value, 'warnings'),
      failureSummary: readString(value, 'failure_summary') ?? readString(value, 'error_summary'),
      ...extras,
    },
    presentation: presentation.ready(issues),
  };
}

function adaptCollection<T>(
  value: unknown,
  keys: readonly string[],
  label: string,
  adapter: (item: unknown) => ResourceContract<T>,
): CollectionContract<T> {
  const payload = listPayload(value, keys);
  if (payload === null) {
    return {
      items: [],
      presentation: presentation.malformed([`${label} collection is not an array.`]),
    };
  }
  const rawNextCursor =
    isRecord(value) && typeof value.next_cursor === 'string' && value.next_cursor.length > 0
      ? value.next_cursor
      : null;
  const hasMore =
    isRecord(value) &&
    (value.has_more === true || (value.has_more === undefined && rawNextCursor !== null));
  const nextCursor = hasMore ? rawNextCursor : null;
  const items: T[] = [];
  const issues: string[] = [];
  payload.forEach((item, index) => {
    const adapted = adapter(item);
    if (adapted.value !== null) items.push(adapted.value);
    adapted.presentation.issues.forEach((issue) => issues.push(`Item ${index + 1}: ${issue}`));
  });
  if (payload.length === 0) {
    return { items, presentation: presentation.empty(`No ${label.toLowerCase()} are available.`) };
  }
  if (items.length === 0) return { items, presentation: presentation.malformed(issues) };
  if (hasMore) {
    return {
      items,
      hasMore: true,
      nextCursor,
      presentation: {
        state: 'partial',
        message: `Showing first ${items.length.toLocaleString('en-US')} ${label.toLowerCase()} records; more exist on the server.`,
        retryable: false,
        issues,
      },
    };
  }
  return { items, presentation: presentation.ready(issues) };
}

export function adaptRunCollection(value: unknown): CollectionContract<RunRecord> {
  return adaptCollection(value, ['items', 'runs', 'results'], 'Runs', adaptRun);
}

function adaptToolInvocation(value: unknown): ToolInvocation | null {
  if (!isRecord(value)) return null;
  const id = readString(value, 'invocation_id') ?? readString(value, 'id');
  const tool = readString(value, 'tool') ?? readString(value, 'tool_name');
  if (id === null || tool === null) return null;
  const status = parseLifecycleState(value.status);
  return {
    id,
    tool,
    status: status.state,
    rawStatus: status.raw,
    latencyMs: adaptOriginValue<number>(value.latency_ms, 'number', 'ms'),
    inputSummary: readString(value, 'input_summary'),
    resultSummary: readString(value, 'result_summary'),
  };
}

export function adaptTask(value: unknown): ResourceContract<Task> {
  if (!isRecord(value)) {
    return { value: null, presentation: presentation.malformed(['Task payload is not an object.']) };
  }
  const required = requiredStrings(value, [
    { canonical: 'task_id', aliases: ['id'] },
    { canonical: 'run_id' },
    { canonical: 'phase' },
  ]);
  if (required.issues.length > 0) {
    return { value: null, presentation: presentation.malformed(required.issues) };
  }
  const issues: string[] = [];
  const status = parseLifecycleState(value.status);
  if (status.state === 'unknown') issues.push(unknownStateIssue('status', status.raw));
  const rawInvocations = Array.isArray(value.tool_invocations) ? value.tool_invocations : [];
  if (value.tool_invocations !== undefined && !Array.isArray(value.tool_invocations)) {
    issues.push('tool_invocations is not an array.');
  }
  const toolInvocations = rawInvocations.flatMap((item) => {
    const invocation = adaptToolInvocation(item);
    return invocation === null ? [] : [invocation];
  });
  if (toolInvocations.length !== rawInvocations.length) {
    issues.push('One or more tool invocations are malformed.');
  }
  if (toolInvocations.some((invocation) => invocation.status === 'unknown')) {
    issues.push('One or more tool invocation statuses are unknown.');
  }
  const attempt = readNumber(value, 'attempt');
  return {
    value: {
      id: required.values.task_id,
      runId: required.values.run_id,
      phase: required.values.phase,
      purpose: readString(value, 'purpose') ?? required.values.phase,
      dependencyIds: referenceIds(value.dependency_ids),
      capability: readString(value, 'capability') ?? readString(value, 'assigned_capability'),
      status: status.state,
      rawStatus: status.raw,
      attempt: attempt !== null && Number.isInteger(attempt) && attempt >= 0 ? attempt : null,
      startedAt: optionalTimestamp(value, 'started_at'),
      completedAt: optionalTimestamp(value, 'completed_at'),
      metrics: adaptOperationalMetrics(value.operational_metrics ?? value.metrics),
      toolInvocations,
      outputSummary: readString(value, 'output_summary'),
      degradationReason: readString(value, 'degradation_reason'),
      errorSummary: readString(value, 'error_summary'),
      parentTaskId: readString(value, 'parent_task_id'),
      childTaskIds: referenceIds(value.child_task_ids),
    },
    presentation: presentation.ready(issues),
  };
}

export function adaptTaskCollection(value: unknown): CollectionContract<Task> {
  return adaptCollection(value, ['items', 'tasks', 'results'], 'Tasks', adaptTask);
}

function optionalLifecycle(value: unknown): {
  state: LifecycleState | null;
  raw: string | null;
  issue: string | null;
} {
  if (value === null || value === undefined) return { state: null, raw: null, issue: null };
  const parsed = parseLifecycleState(value);
  return {
    state: parsed.state,
    raw: parsed.raw,
    issue: parsed.state === 'unknown' ? unknownStateIssue('event state', parsed.raw) : null,
  };
}

export function adaptEvent(value: unknown): ResourceContract<Event> {
  if (!isRecord(value)) {
    return { value: null, presentation: presentation.malformed(['Event payload is not an object.']) };
  }
  const required = requiredStrings(value, [
    { canonical: 'event_id', aliases: ['id'] },
    { canonical: 'version' },
    { canonical: 'run_id' },
    { canonical: 'type', aliases: ['event_type'] },
  ]);
  if (required.issues.length > 0) {
    return { value: null, presentation: presentation.malformed(required.issues) };
  }
  const priorState = optionalLifecycle(value.prior_state);
  const newState = optionalLifecycle(value.new_state);
  const issues = [priorState.issue, newState.issue].filter((issue): issue is string => issue !== null);
  return {
    value: {
      id: required.values.event_id,
      version: required.values.version,
      runId: required.values.run_id,
      taskId: readString(value, 'task_id'),
      type: required.values.type,
      priorState: priorState.state,
      rawPriorState: priorState.raw,
      newState: newState.state,
      rawNewState: newState.raw,
      occurredAt: optionalTimestamp(value, 'occurred_at') ?? optionalTimestamp(value, 'timestamp'),
      summary: readString(value, 'summary') ?? required.values.type,
      traceId: readString(value, 'trace_id'),
      metrics: adaptOperationalMetrics(value.measured_values ?? value.operational_metrics),
    },
    presentation: presentation.ready(issues),
  };
}

export function adaptEventCollection(value: unknown): CollectionContract<Event> {
  return adaptCollection(value, ['items', 'events', 'results'], 'Events', adaptEvent);
}

export function adaptEvidence(value: unknown): ResourceContract<Evidence> {
  if (!isRecord(value)) {
    return {
      value: null,
      presentation: presentation.malformed(['Evidence payload is not an object.']),
    };
  }
  const required = requiredStrings(value, [
    { canonical: 'evidence_id', aliases: ['id'] },
    { canonical: 'run_id' },
    { canonical: 'source_type' },
    { canonical: 'locator', aliases: ['canonical_locator'] },
  ]);
  if (required.issues.length > 0) {
    return { value: null, presentation: presentation.malformed(required.issues) };
  }
  const sourceStatus = readString(value, 'source_status');
  const isPurged = sourceStatus === 'source_purged';
  const availability = isPurged
    ? { state: 'unavailable' as const, raw: sourceStatus }
    : parseAvailabilityState(value.availability ?? value.availability_status);
  const issues =
    availability.state === 'unknown'
      ? [unknownStateIssue('availability', availability.raw)]
      : [];
  return {
    value: {
      id: required.values.evidence_id,
      runId: required.values.run_id,
      sourceType: required.values.source_type,
      locator: required.values.locator,
      title: readString(value, 'title'),
      publisher: readString(value, 'publisher') ?? readString(value, 'author'),
      retrievedAt:
        optionalTimestamp(value, 'retrieved_at') ?? optionalTimestamp(value, 'acquired_at'),
      contentHash: readString(value, 'content_hash') ?? readString(value, 'content_sha256'),
      fixtureReference: readString(value, 'fixture_reference'),
      excerpt: isPurged ? null : readString(value, 'excerpt'),
      structuredValue: value.structured_value ?? null,
      sourceTimestamp: optionalTimestamp(value, 'source_timestamp'),
      sourceVersion: readString(value, 'source_version'),
      retrievalTool: readString(value, 'retrieval_tool'),
      retrievalParameters: readRecord(value, 'retrieval_parameters'),
      usageClassification: readString(value, 'usage_classification'),
      availability: availability.state,
      rawAvailability: availability.raw,
    },
    presentation: presentation.ready(issues),
  };
}

export interface UploadEvidenceWatermark {
  dispatchedAt: number;
  sequence?: number;
}

export interface EvidenceCollectionContract extends CollectionContract<Evidence> {
  excerptHydrationSkipped?: boolean;
  hasRetryableExcerptErrors?: boolean;
  retryableUploadEvidenceIds?: readonly string[];
  uploadExcerptReceivedAt?: Readonly<Record<string, number>>;
  uploadExcerptWallReceivedAt?: Readonly<Record<string, number>>;
  uploadExcerptRetryAt?: Readonly<Record<string, number>>;
  uploadExcerptWallRetryAt?: Readonly<Record<string, number>>;
  uploadExcerptWatermarks?: Readonly<Record<string, UploadEvidenceWatermark>>;
}

export function adaptEvidenceCollection(value: unknown): EvidenceCollectionContract {
  if (isRecord(value) && typeof value.run_id === 'string' && Array.isArray(value.items)) {
    const runId = value.run_id;
    return adaptCollection(
      {
        ...value,
        items: value.items.map((item) =>
          isRecord(item) && item.run_id === undefined ? { run_id: runId, ...item } : item,
        ),
      },
      ['items', 'evidence', 'results'],
      'Evidence',
      adaptEvidence,
    );
  }
  return adaptCollection(value, ['items', 'evidence', 'results'], 'Evidence', adaptEvidence);
}

export function adaptClaimSupport(value: unknown): ResourceContract<ClaimSupport> {
  if (!isRecord(value)) {
    return {
      value: null,
      presentation: presentation.malformed(['Claim-support payload is not an object.']),
    };
  }
  const required = requiredStrings(value, [
    { canonical: 'claim_id', aliases: ['id'] },
    { canonical: 'claim_text', aliases: ['text'] },
    { canonical: 'artifact_id' },
    { canonical: 'explanation' },
  ]);
  if (required.issues.length > 0) {
    return { value: null, presentation: presentation.malformed(required.issues) };
  }
  const status = parseSupportState(value.support_status ?? value.status);
  const evidenceIds = referenceIds(value.evidence_ids);
  const issues: string[] = [];
  let normalizedStatus = status.state;
  let rawStatus = status.raw;
  if (status.state === 'unknown') {
    issues.push(unknownStateIssue('support status', status.raw));
  }
  if (
    (status.state === 'supported' || status.state === 'partially-supported') &&
    evidenceIds.length === 0
  ) {
    issues.push('A positive support status requires at least one evidence reference.');
    normalizedStatus = 'unknown';
    rawStatus = readString(value, 'support_status') ?? readString(value, 'status');
  }
  return {
    value: {
      claimId: required.values.claim_id,
      claimText: required.values.claim_text,
      artifactId: required.values.artifact_id,
      sectionReference: readString(value, 'section_reference'),
      evidenceIds,
      status: normalizedStatus,
      rawStatus,
      verificationMethod:
        readString(value, 'verification_method') ?? readString(value, 'evaluator_id'),
      score: adaptOriginValue<number>(value.score, 'number'),
      explanation: required.values.explanation,
      verifiedAt:
        optionalTimestamp(value, 'verified_at') ?? optionalTimestamp(value, 'evaluated_at'),
    },
    presentation: presentation.ready(issues),
  };
}

function parseArtifactValidation(value: unknown): {
  state: ArtifactValidationState;
  raw: string | null;
} {
  if (typeof value !== 'string') return { state: 'unknown', raw: null };
  const normalized = normalizeToken(value);
  const aliases: Record<string, ArtifactValidationState> = {
    valid: 'valid',
    passed: 'valid',
    partial: 'partial',
    invalid: 'invalid',
    failed: 'invalid',
    'not-validated': 'not-validated',
    pending: 'not-validated',
  };
  return { state: aliases[normalized] ?? 'unknown', raw: aliases[normalized] ? null : value };
}

function contentDeclaresReportVersion(content: unknown): boolean {
  if (!isRecord(content)) return false;
  if ('report_version' in content) return true;
  return Object.values(content).some((child) => isRecord(child) && 'report_version' in child);
}

function adaptReportCitationHandle(value: unknown): ReportCitationHandle | null {
  if (!isRecord(value)) return null;
  const handle = readString(value, 'handle');
  const sourceRef = readString(value, 'source_ref');
  const resolvable = value.resolvable;
  if (handle === null || sourceRef === null || typeof resolvable !== 'boolean') return null;
  let evidenceId: string | null = null;
  if (value.evidence_id !== undefined && value.evidence_id !== null) {
    evidenceId = readString(value, 'evidence_id');
    if (evidenceId === null) return null;
  }
  if (resolvable && evidenceId === null) return null;
  return { handle, evidenceId, sourceRef, resolvable };
}

function adaptReportUnresolvedRef(value: unknown): ReportUnresolvedRef | null {
  if (!isRecord(value)) return null;
  const ref = readString(value, 'ref');
  const reason = readString(value, 'reason');
  if (ref === null || reason === null) return null;
  return { ref, reason };
}

const FINDING_SEPARATOR = '\n\n';
const FINDING_SEPARATOR_CODE_POINTS = FINDING_SEPARATOR.length;

function parseProseSpan(raw: unknown, maxCodePoints: number): readonly [number, number] | null {
  if (!Array.isArray(raw) || raw.length !== 2) return null;
  const [start, end] = raw as unknown[];
  if (!Number.isInteger(start) || !Number.isInteger(end)) return null;
  const startOffset = start as number;
  const endOffset = end as number;
  if (startOffset < 0 || endOffset <= startOffset || endOffset > maxCodePoints) return null;
  return [startOffset, endOffset];
}

function hasExactFindingSpans(findings: readonly ReportFinding[], displayText: string): boolean {
  if (findings.length === 0) return displayText === '';
  if (findings.map((finding) => finding.text).join(FINDING_SEPARATOR) !== displayText) {
    return false;
  }
  let cursor = 0;
  for (const {
    proseSpan: [start, end],
    text,
  } of findings) {
    const expectedEnd = cursor + Array.from(text).length;
    if (start !== cursor || end !== expectedEnd) return false;
    cursor = expectedEnd + FINDING_SEPARATOR_CODE_POINTS;
  }
  return true;
}

function parseReportFindings(rawFindings: unknown, displayText: string): ReportFinding[] | null {
  const displayCodePointLength = Array.from(displayText).length;
  const findings = parseMappedArray(rawFindings, (entry) =>
    adaptReportFinding(entry, displayCodePointLength),
  );
  if (findings === null || !hasExactFindingSpans(findings, displayText)) {
    return null;
  }
  return findings;
}

function parseMappedArray<T>(
  raw: unknown,
  mapper: (entry: unknown) => T | null,
): T[] | null {
  if (!Array.isArray(raw)) return null;
  const out: T[] = [];
  for (const entry of raw) {
    const adapted = mapper(entry);
    if (adapted === null) return null;
    out.push(adapted);
  }
  return out;
}

function parseNonEmptyString(entry: unknown): string | null {
  return typeof entry === 'string' && entry.trim().length > 0 ? entry : null;
}

function adaptReportFinding(value: unknown, displayTextLength: number): ReportFinding | null {
  if (!isRecord(value)) return null;
  const findingId = readString(value, 'finding_id');
  const text = readString(value, 'text');
  const ordinal = value.ordinal;
  if (findingId === null || text === null) return null;
  if (typeof ordinal !== 'number' || !Number.isInteger(ordinal) || ordinal < 0) return null;
  const proseSpan = parseProseSpan(value.prose_span, displayTextLength);
  const claimIds = parseMappedArray(value.claim_ids, parseNonEmptyString);
  const citations = parseMappedArray(value.citations, adaptReportCitationHandle);
  const unresolvedRefs =
    value.unresolved_refs === undefined
      ? []
      : parseMappedArray(value.unresolved_refs, adaptReportUnresolvedRef);
  if (proseSpan === null || claimIds === null || citations === null || unresolvedRefs === null) {
    return null;
  }
  return { findingId, ordinal, text, proseSpan, claimIds, citations, unresolvedRefs };
}

const SUPPORTED_REPORT_INVENTORY_VERSION = 'material-claim:1.0';
const SHA256_HEX_RE = /^[0-9a-f]{64}$/;

function isValidSha256(value: string | null): value is string {
  return value !== null && SHA256_HEX_RE.test(value);
}

function adaptResearchReportView(
  value: unknown,
): { view: ResearchReportView | null; reason: string | null } {
  if (!isRecord(value)) {
    return { view: null, reason: 'Report view payload is missing or not an object.' };
  }
  const reportVersion = readString(value, 'report_version');
  if (reportVersion !== 'v2') {
    const reason =
      reportVersion === null
        ? 'Report view version is missing.'
        : `Unsupported report version "${reportVersion}".`;
    return { view: null, reason };
  }
  const inventoryVersion = readString(value, 'inventory_version');
  if (inventoryVersion !== SUPPORTED_REPORT_INVENTORY_VERSION) {
    const reason =
      inventoryVersion === null
        ? 'Report view inventory version is missing.'
        : `Unsupported report inventory version "${inventoryVersion}".`;
    return { view: null, reason };
  }
  const proseSha256 = readString(value, 'prose_sha256');
  const displayText = typeof value.display_text === 'string' ? value.display_text : null;
  if (!isValidSha256(proseSha256) || displayText === null) {
    return { view: null, reason: 'Report view metadata is incomplete or malformed.' };
  }
  const findings = parseReportFindings(value.findings, displayText);
  if (findings === null) {
    return { view: null, reason: 'One or more report findings are malformed.' };
  }
  return {
    view: { reportVersion: 'v2', inventoryVersion, proseSha256, displayText, findings },
    reason: null,
  };
}

interface ArtifactReportResolution {
  reportMode: ReportRenderMode;
  reportStatus: string | null;
  reportUnavailableReason: string | null;
  reportView: ResearchReportView | null;
  issue: string | null;
}

function readRawReportStatus(value: Record<string, unknown>): string | null {
  if (value.report_status === undefined || value.report_status === null) return null;
  return typeof value.report_status === 'string'
    ? value.report_status
    : String(value.report_status);
}

function unavailableReportResolution(
  reportStatus: string | null,
  reason: string,
  issue: string | null = reason,
): ArtifactReportResolution {
  return {
    reportMode: 'unavailable',
    reportStatus,
    reportUnavailableReason: reason,
    reportView: null,
    issue,
  };
}

interface ResolveV2ReportViewParams {
  rawView: unknown;
  reportStatus: string | null;
  fallbackReason: string;
  artifactContentSha256: string | null;
}

function resolveV2ReportView({
  rawView,
  reportStatus,
  fallbackReason,
  artifactContentSha256,
}: ResolveV2ReportViewParams): ArtifactReportResolution {
  if (!isValidSha256(artifactContentSha256)) {
    return unavailableReportResolution(
      reportStatus,
      'Artifact content digest is missing or malformed.',
    );
  }
  const adapted = adaptResearchReportView(rawView);
  if (adapted.view !== null) {
    return {
      reportMode: 'v2',
      reportStatus,
      reportUnavailableReason: null,
      reportView: adapted.view,
      issue: null,
    };
  }
  return unavailableReportResolution(reportStatus, adapted.reason ?? fallbackReason);
}

function resolveUnmarkedReportView(
  value: Record<string, unknown>,
  unavailableReason: string | null,
  hasReportView: boolean,
): ArtifactReportResolution {
  if (hasReportView) {
    return resolveV2ReportView({
      rawView: value.report_view,
      reportStatus: null,
      fallbackReason: 'Report view is invalid.',
      artifactContentSha256: readString(value, 'content_sha256'),
    });
  }
  if (contentDeclaresReportVersion(value.content) || unavailableReason !== null) {
    const reason = unavailableReason ?? 'Versioned report payload lacks a verified report view.';
    return unavailableReportResolution(null, reason);
  }
  return {
    reportMode: 'legacy',
    reportStatus: null,
    reportUnavailableReason: null,
    reportView: null,
    issue: null,
  };
}

function resolveArtifactReportView(value: Record<string, unknown>): ArtifactReportResolution {
  const rawStatus = readRawReportStatus(value);
  const unavailableReason = readString(value, 'report_unavailable_reason');
  const hasReportView = value.report_view !== undefined && value.report_view !== null;
  if (rawStatus === 'v2') {
    return resolveV2ReportView({
      rawView: value.report_view,
      reportStatus: 'v2',
      fallbackReason: 'Verified v2 report view is invalid.',
      artifactContentSha256: readString(value, 'content_sha256'),
    });
  }
  if (rawStatus === 'unavailable') {
    return unavailableReportResolution(
      'unavailable',
      unavailableReason ?? 'Report view is unavailable.',
      null,
    );
  }
  if (rawStatus === 'legacy') {
    if (hasReportView || contentDeclaresReportVersion(value.content) || unavailableReason !== null) {
      return unavailableReportResolution('legacy', 'Contradictory legacy report metadata.');
    }
    return {
      reportMode: 'legacy',
      reportStatus: 'legacy',
      reportUnavailableReason: null,
      reportView: null,
      issue: null,
    };
  }
  if (rawStatus !== null) {
    return unavailableReportResolution(rawStatus, `Unsupported report status "${rawStatus}".`);
  }
  return resolveUnmarkedReportView(value, unavailableReason, hasReportView);
}

function resolveArtifactValidation(value: Record<string, unknown>, issues: string[]): {
  state: ArtifactValidationState;
  raw: string | null;
} {
  const rawValidation = value.validation_status ?? value.validation;
  const validation =
    rawValidation === undefined && value.status === 'final'
      ? { state: 'valid' as ArtifactValidationState, raw: null }
      : parseArtifactValidation(rawValidation);
  if (validation.state === 'unknown') {
    issues.push(unknownStateIssue('artifact validation', validation.raw));
  }
  return validation;
}

function adaptArtifactClaims(value: Record<string, unknown>, issues: string[]): ClaimSupport[] {
  if (value.claims !== undefined && !Array.isArray(value.claims)) {
    issues.push('claims is not an array.');
    return [];
  }
  const rawClaims = Array.isArray(value.claims) ? value.claims : [];
  const claims: ClaimSupport[] = [];
  rawClaims.forEach((claim, index) => {
    const adapted = adaptClaimSupport(claim);
    if (adapted.value !== null) claims.push(adapted.value);
    adapted.presentation.issues.forEach((issue) => issues.push(`Claim ${index + 1}: ${issue}`));
  });
  return claims;
}

export function adaptArtifact(value: unknown): ResourceContract<RunArtifact> {
  if (!isRecord(value)) {
    return {
      value: null,
      presentation: presentation.malformed(['Artifact payload is not an object.']),
    };
  }
  const required = requiredStrings(value, [
    { canonical: 'artifact_id', aliases: ['id'] },
    { canonical: 'run_id' },
    { canonical: 'type', aliases: ['artifact_type'] },
    { canonical: 'schema_version' },
    { canonical: 'workflow_id' },
    { canonical: 'workflow_version' },
  ]);
  if (required.issues.length > 0) {
    return { value: null, presentation: presentation.malformed(required.issues) };
  }
  const issues: string[] = [];
  const validation = resolveArtifactValidation(value, issues);
  const claims = adaptArtifactClaims(value, issues);
  const report = resolveArtifactReportView(value);
  if (report.issue !== null) issues.push(report.issue);
  return {
    value: {
      id: required.values.artifact_id,
      runId: required.values.run_id,
      type: required.values.type,
      schemaVersion: required.values.schema_version,
      workflowId: required.values.workflow_id,
      workflowVersion: required.values.workflow_version,
      generatingTaskId: readString(value, 'generating_task_id') ?? readString(value, 'task_id'),
      generatingPhase: readString(value, 'generating_phase'),
      createdAt: optionalTimestamp(value, 'created_at'),
      contentHash: readString(value, 'content_hash') ?? readString(value, 'content_sha256'),
      evidenceIds: referenceIds(value.evidence_ids),
      validation: validation.state,
      rawValidation: validation.raw,
      content: value.content ?? null,
      claims,
      reportMode: report.reportMode,
      reportStatus: report.reportStatus,
      reportUnavailableReason: report.reportUnavailableReason,
      reportView: report.reportView,
    },
    presentation: presentation.ready(issues),
  };
}

export function adaptArtifactCollection(value: unknown): CollectionContract<RunArtifact> {
  return adaptCollection(value, ['items', 'artifacts', 'results'], 'Artifacts', adaptArtifact);
}

function parseEvaluationState(value: unknown): {
  state: EvaluationState;
  raw: string | null;
} {
  if (typeof value !== 'string') return { state: 'unknown', raw: null };
  const normalized = normalizeToken(value);
  const aliases: Record<string, EvaluationState> = {
    passed: 'passed',
    pass: 'passed',
    warning: 'warning',
    failed: 'failed',
    fail: 'failed',
    error: 'error',
    abstained: 'abstained',
    'not-attempted': 'not-attempted',
    'not-run': 'not-run',
    skipped: 'not-run',
  };
  const state = aliases[normalized] ?? 'unknown';
  return {
    state,
    raw: state === 'unknown' || normalized !== state ? value : null,
  };
}

function parseEvaluationSeverity(value: unknown): {
  severity: EvaluationSeverity;
  raw: string | null;
} {
  if (typeof value !== 'string') return { severity: 'unknown', raw: null };
  const normalized = normalizeToken(value);
  const aliases: Record<string, EvaluationSeverity> = {
    info: 'info',
    informational: 'info',
    warning: 'warning',
    error: 'error',
    critical: 'error',
  };
  return {
    severity: aliases[normalized] ?? 'unknown',
    raw: aliases[normalized] ? null : value,
  };
}

function adaptEvaluationMetrics(value: unknown): Record<string, OriginValue<number>> {
  if (!isRecord(value)) return {};
  const metrics: Record<string, OriginValue<number>> = {};
  for (const [key, metric] of Object.entries(value)) {
    metrics[key] = adaptOriginValue<number>(metric, 'number');
  }
  return metrics;
}

export function adaptEvaluation(value: unknown): ResourceContract<Evaluation> {
  if (!isRecord(value)) {
    return {
      value: null,
      presentation: presentation.malformed(['Evaluation payload is not an object.']),
    };
  }
  const required = requiredStrings(value, [
    { canonical: 'evaluation_id', aliases: ['id'] },
    { canonical: 'run_id' },
    { canonical: 'evaluator_id' },
    { canonical: 'evaluator_version' },
  ]);
  if (required.issues.length > 0) {
    return { value: null, presentation: presentation.malformed(required.issues) };
  }
  const status = parseEvaluationState(value.status);
  const derivedSeverity: EvaluationSeverity =
    status.state === 'failed' || status.state === 'error'
      ? 'error'
      : status.state === 'warning'
        ? 'warning'
        : 'info';
  const severity =
    value.severity !== undefined
      ? parseEvaluationSeverity(value.severity)
      : { severity: derivedSeverity, raw: null };
  const rawMethod = readString(value, 'method');
  const normalizedMethod = rawMethod === null ? null : normalizeToken(rawMethod);
  const method =
    normalizedMethod === 'deterministic' ||
    normalizedMethod === 'model-assisted' ||
    normalizedMethod === 'human'
      ? normalizedMethod
      : 'unknown';
  const issues: string[] = [];
  if (status.state === 'unknown') issues.push(unknownStateIssue('evaluation status', status.raw));
  if (severity.severity === 'unknown') {
    issues.push(unknownStateIssue('evaluation severity', severity.raw));
  }
  if (method === 'unknown') issues.push(unknownStateIssue('evaluation method', rawMethod));
  const explicitArtifactIds = referenceIds(value.artifact_ids);
  const singleArtifactId = readString(value, 'artifact_id');
  return {
    value: {
      id: required.values.evaluation_id,
      runId: required.values.run_id,
      evaluatorId: required.values.evaluator_id,
      evaluatorVersion: required.values.evaluator_version,
      method,
      rawMethod: method === 'unknown' ? rawMethod : null,
      status: status.state,
      rawStatus: status.raw,
      severity: severity.severity,
      rawSeverity: severity.raw,
      explanation:
        readString(value, 'explanation') ??
        readString(value, 'rationale') ??
        'No evaluation explanation provided.',
      artifactIds:
        explicitArtifactIds.length > 0
          ? explicitArtifactIds
          : singleArtifactId
            ? [singleArtifactId]
            : [],
      evidenceIds: referenceIds(value.evidence_ids),
      metrics: adaptEvaluationMetrics(value.metrics),
      evaluatedAt:
        optionalTimestamp(value, 'evaluated_at') ?? optionalTimestamp(value, 'completed_at'),
    },
    presentation: presentation.ready(issues),
  };
}

export interface EvaluationCollectionContract extends CollectionContract<Evaluation> {
  hasPendingEvaluations?: boolean;
  evaluationDeliveryState?: EvaluationDeliveryState | null;
  evaluatorStates?: readonly EvaluatorStateSummary[];
  claimSupports?: readonly ClaimSupport[];
  confirmedTerminal?: boolean;
}

export function adaptEvaluationCollection(value: unknown): EvaluationCollectionContract {
  const base = adaptCollection(
    value,
    ['items', 'evaluations', 'results'],
    'Evaluations',
    adaptEvaluation,
  );
  if (!isRecord(value)) return base;
  const states = Array.isArray(value.evaluator_states) ? value.evaluator_states : null;
  const evaluatorStates: EvaluatorStateSummary[] =
    states === null
      ? []
      : states.flatMap((entry) => {
          if (!isRecord(entry)) return [];
          const evaluatorId = readString(entry, 'evaluator_id');
          const evaluatorVersion = readString(entry, 'evaluator_version');
          const dimension = readString(entry, 'dimension');
          if (evaluatorId === null || evaluatorVersion === null || dimension === null) {
            return [];
          }
          const parsed = parseEvaluationState(entry.status);
          return [
            {
              evaluatorId,
              evaluatorVersion,
              dimension,
              status: parsed.state,
              rawStatus: parsed.raw,
            },
          ];
        });
  const evaluationDeliveryState =
    value.evaluation_delivery_state === undefined
      ? undefined
      : parseEvaluationDeliveryState(value.evaluation_delivery_state);
  const hasExplicitDelivery =
    evaluationDeliveryState !== undefined && evaluationDeliveryState !== null;
  const hasPendingEvaluations = hasExplicitDelivery
    ? evaluationDeliveryState === 'queued'
    : states !== null && evaluatorStates.some((entry) => entry.status === 'not-attempted');
  const rawClaimSupports = Array.isArray(value.claim_supports) ? value.claim_supports : [];
  const claimSupports = rawClaimSupports.flatMap((item) => {
    const adapted = adaptClaimSupport(item);
    return adapted.value === null ? [] : [adapted.value];
  });
  const hasDeliveryState = evaluationDeliveryState !== undefined;
  const hasStates = states !== null;
  return {
    ...base,
    ...(hasDeliveryState ? { evaluationDeliveryState } : {}),
    ...(hasStates || hasDeliveryState
      ? { hasPendingEvaluations, ...(hasStates ? { evaluatorStates } : {}) }
      : {}),
    ...(rawClaimSupports.length > 0 ? { claimSupports } : {}),
  };
}

function runParams(filters: RunListFilters): Record<string, string | number> {
  const params: Record<string, string | number> = {};
  if (filters.workflowId) params.workflow_id = filters.workflowId;
  if (filters.status && filters.status !== 'unknown') params.status = filters.status;
  if (filters.limit !== undefined) params.limit = filters.limit;
  if (filters.cursor) params.cursor = filters.cursor;
  return params;
}

export async function fetchRuns(
  filters: RunListFilters = {},
): Promise<CollectionContract<RunRecord>> {
  const { data } = await apiClient.get<unknown>('/runs', {
    params: runParams(filters),
    handleErrorLocally: true,
  });
  return adaptRunCollection(data);
}

export async function fetchRun(runId: string): Promise<ResourceContract<RunRecord>> {
  const { data } = await apiClient.get<unknown>(`/runs/${encodeURIComponent(runId)}`, {
    handleErrorLocally: true,
  });
  return adaptRun(data);
}

export function generateIdempotencyKey(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `run-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export async function createRun(input: CreateRunInput): Promise<ResourceContract<RunRecord>> {
  const idempotencyKey = input.idempotencyKey?.trim() || generateIdempotencyKey();
  const budget: { max_cost_usd?: string | number; max_total_tokens?: number } = {};
  const maxCostUsd = input.budget?.maxCostUsd ?? input.budget?.maxCost;
  if (maxCostUsd !== undefined) {
    budget.max_cost_usd = typeof maxCostUsd === 'string' ? maxCostUsd.trim() : maxCostUsd;
  }
  if (input.budget?.maxTotalTokens !== undefined) {
    budget.max_total_tokens = input.budget.maxTotalTokens;
  }

  const payload: Record<string, unknown> = {
    workflow_id: input.workflowId,
    objective: input.objective,
    inputs: input.inputs,
    dry_run: false,
  };
  if (input.workflowVersion !== undefined) {
    payload.workflow_version = input.workflowVersion;
  }
  if (Object.keys(budget).length > 0) {
    payload.budget = budget;
  }
  if (input.providerPolicyId !== undefined) {
    payload.provider_policy_id = input.providerPolicyId;
  }
  if (input.parentRunId !== undefined) {
    payload.parent_run_id = input.parentRunId;
  }
  if (input.projectId !== undefined) {
    payload.project_id = input.projectId;
  }

  const { data } = await apiClient.post<unknown>('/runs', payload, {
    headers: { 'Idempotency-Key': idempotencyKey },
    handleErrorLocally: true,
  });
  return adaptRun(data);
}

export async function cancelRun(runId: string): Promise<ResourceContract<RunRecord>> {
  const { data } = await apiClient.post<unknown>(
    `/runs/${encodeURIComponent(runId)}/cancel`,
    undefined,
    { handleErrorLocally: true },
  );
  const contract = adaptRun(data);
  if (contract.value === null) {
    throw new Error('The cancellation response did not include an interpretable run.');
  }
  if (contract.value.id !== runId) {
    throw new Error('The cancellation response identified a different run.');
  }
  return contract;
}

const COLLECTION_PAGE_LIMIT = 200;
const MAX_COLLECTION_PAGES = 50;

/**
 * Reads a run sub-resource to the end. Cursor-paged resources (`event-history`,
 * `evidence`) are followed while the server reports `has_more`; the others
 * return one bounded page.
 */
async function fetchRunCollection<T, C extends CollectionContract<T> = CollectionContract<T>>(
  runId: string,
  resource: string,
  adapter: (value: unknown) => C,
  signal?: AbortSignal,
): Promise<C> {
  const items: unknown[] = [];
  let cursor: string | undefined;
  let lastData: Record<string, unknown> = {};
  for (let page = 0; page < MAX_COLLECTION_PAGES; page += 1) {
    const { data } = await apiClient.get<unknown>(
      `/runs/${encodeURIComponent(runId)}/${resource}`,
      {
        params: { limit: COLLECTION_PAGE_LIMIT, ...(cursor ? { cursor } : {}) },
        handleErrorLocally: true,
        signal,
      },
    );
    if (!isRecord(data) || !Array.isArray(data.items)) return adapter(data);
    lastData = data;
    items.push(...data.items);
    if (data.has_more !== true || typeof data.next_cursor !== 'string') {
      return adapter({ ...data, items });
    }
    cursor = data.next_cursor;
  }
  return adapter({ ...lastData, items });
}

const EXCERPT_CACHE_LIMIT = 500;
const EXCERPT_FETCH_CONCURRENCY = 4;
const resolvedExcerptCache = new Map<
  string,
  { availability: string; excerpt: string | null }
>();

function rememberResolvedExcerpt(
  cacheKey: string,
  value: { availability: string; excerpt: string | null },
): void {
  if (resolvedExcerptCache.size >= EXCERPT_CACHE_LIMIT) {
    const oldestKey = resolvedExcerptCache.keys().next().value;
    if (oldestKey !== undefined) resolvedExcerptCache.delete(oldestKey);
  }
  resolvedExcerptCache.set(cacheKey, value);
}

function isAbortLikeError(error: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted || axios.isCancel(error)) return true;
  return error instanceof Error && (error.name === 'AbortError' || error.name === 'CanceledError');
}

function isRetryableExcerptError(error: unknown): boolean {
  if (!axios.isAxiosError(error)) return false;
  const status = error.response?.status;
  return status === undefined || status === 408 || status === 429 || status >= 500;
}

function monotonicNow(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

export interface UploadClockReading {
  monotonicMs: number;
  wallMs?: number;
}

export interface UploadReceiptFallback {
  monotonicMs?: number;
  wallMs?: number;
}

export interface UploadClockState {
  elapsedMs: number;
  lastMonotonicMs: number;
  lastWallMs: number;
}

interface UploadClock {
  monotonicMs: number;
  wallMs: number;
}

export function advanceUploadClock(
  previous: UploadClockState | null,
  sample: UploadClock,
): UploadClockState {
  if (previous === null) {
    return {
      elapsedMs: sample.monotonicMs,
      lastMonotonicMs: sample.monotonicMs,
      lastWallMs: sample.wallMs,
    };
  }
  const rawMonotonicDelta = sample.monotonicMs - previous.lastMonotonicMs;
  const rawWallDelta = sample.wallMs - previous.lastWallMs;
  const monotonicDelta = Math.max(0, rawMonotonicDelta);
  const clockDiverged =
    rawWallDelta < 0 ||
    rawMonotonicDelta < 0 ||
    Math.abs(rawWallDelta - rawMonotonicDelta) > UPLOAD_CLOCK_DIVERGENCE_TOLERANCE_MS;
  // A backward jump or wall/monotonic divergence (such as OS sleep pausing performance.now,
  // even when a concurrent rollback leaves a positive net wall delta) means true elapsed time
  // cannot be established; advance by a full TTL so pre-gap receipts fail closed.
  const elapsedDelta = clockDiverged
    ? Math.max(monotonicDelta, rawWallDelta, UPLOAD_EVIDENCE_FRESHNESS_TTL_MS)
    : Math.max(monotonicDelta, rawWallDelta);
  return {
    elapsedMs: previous.elapsedMs + elapsedDelta,
    lastMonotonicMs: sample.monotonicMs,
    lastWallMs: sample.wallMs,
  };
}

let uploadClockState: UploadClockState | null = null;
let uploadDispatchSequenceCounter = 0;

function nextUploadDispatchSequence(): number {
  uploadDispatchSequenceCounter += 1;
  return uploadDispatchSequenceCounter;
}

function captureUploadClock(): UploadClock {
  const raw: UploadClock = { monotonicMs: monotonicNow(), wallMs: Date.now() };
  uploadClockState = advanceUploadClock(uploadClockState, raw);
  return { monotonicMs: uploadClockState.elapsedMs, wallMs: raw.wallMs };
}

function normalizeClockReading(
  value: number | UploadClockReading | undefined,
): { monotonicMs?: number; wallMs?: number } {
  if (value === undefined) return {};
  return typeof value === 'number' ? { monotonicMs: value } : value;
}

function normalizeReceiptFallback(
  value: number | UploadReceiptFallback | undefined,
): UploadReceiptFallback {
  if (value === undefined) return {};
  return typeof value === 'number' ? { monotonicMs: value } : value;
}

interface ResolvedEvidenceExcerpt {
  availability: string;
  excerpt: string | null;
  retryable: boolean;
  receivedAt: number;
  wallReceivedAt: number;
  retryAt?: number;
  wallRetryAt?: number;
  dispatchSequence: number;
}

export interface UploadEvidenceUpdate {
  evidence: Evidence;
  receivedAt: number | null;
  wallReceivedAt?: number | null;
  retryAt?: number | null;
  wallRetryAt?: number | null;
  dispatchedAt?: number | null;
  dispatchSequence?: number;
  retryable: boolean;
}

interface RequestTimeoutHandle {
  signal: AbortSignal;
  didTimeout: () => boolean;
  dispose: () => void;
}

function createRequestTimeout(
  parentSignal: AbortSignal | undefined,
  timeoutMs: number,
): RequestTimeoutHandle {
  const controller = new AbortController();
  let timedOut = false;
  const forwardAbort = () => {
    controller.abort();
  };
  if (parentSignal?.aborted) {
    controller.abort();
  } else {
    parentSignal?.addEventListener('abort', forwardAbort, { once: true });
  }
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  return {
    signal: controller.signal,
    didTimeout: () => timedOut,
    dispose: () => {
      clearTimeout(timer);
      parentSignal?.removeEventListener('abort', forwardAbort);
    },
  };
}

interface FetchEvidenceExcerptParams {
  runId: string;
  evidenceId: string;
  contentSha256: string | null;
  signal?: AbortSignal;
  cacheable?: boolean;
}

function resolveExcerptPayload(
  data: unknown,
  context: {
    cacheKey: string;
    cacheable: boolean;
    dispatchClock: UploadClock;
    arrivalClock: UploadClock;
    dispatchSequence: number;
  },
): ResolvedEvidenceExcerpt | null {
  if (!isRecord(data)) return null;
  const availability = readString(data, 'availability') ?? 'unavailable';
  const excerpt = typeof data.excerpt === 'string' ? data.excerpt : null;
  const isLive = availability === 'available' || excerpt !== null;
  if (!context.cacheable && isLive && isExpiredAt(context.dispatchClock, context.arrivalClock)) {
    return {
      availability: 'unavailable',
      excerpt: null,
      retryable: true,
      receivedAt: context.dispatchClock.monotonicMs,
      wallReceivedAt: context.dispatchClock.wallMs,
      retryAt: context.arrivalClock.monotonicMs,
      wallRetryAt: context.arrivalClock.wallMs,
      dispatchSequence: context.dispatchSequence,
    };
  }
  const resolved = { availability, excerpt };
  if (context.cacheable && availability === 'available' && excerpt !== null) {
    rememberResolvedExcerpt(context.cacheKey, resolved);
  }
  return {
    ...resolved,
    retryable: false,
    receivedAt: context.dispatchClock.monotonicMs,
    wallReceivedAt: context.dispatchClock.wallMs,
    dispatchSequence: context.dispatchSequence,
  };
}

function handleExcerptFetchError(
  error: unknown,
  context: {
    signal?: AbortSignal;
    didTimeout: boolean;
    dispatchClock: UploadClock;
    dispatchSequence: number;
  },
): ResolvedEvidenceExcerpt {
  if (context.signal?.aborted) throw error;
  if (context.didTimeout) {
    const errorClock = captureUploadClock();
    return {
      availability: 'unavailable',
      excerpt: null,
      retryable: true,
      receivedAt: context.dispatchClock.monotonicMs,
      wallReceivedAt: context.dispatchClock.wallMs,
      retryAt: errorClock.monotonicMs,
      wallRetryAt: errorClock.wallMs,
      dispatchSequence: context.dispatchSequence,
    };
  }
  if (isAbortLikeError(error, context.signal) || !axios.isAxiosError(error)) throw error;
  const retryable = isRetryableExcerptError(error);
  const errorClock = retryable ? captureUploadClock() : context.dispatchClock;
  return {
    availability: 'unavailable',
    excerpt: null,
    retryable,
    receivedAt: context.dispatchClock.monotonicMs,
    wallReceivedAt: context.dispatchClock.wallMs,
    ...(retryable ? { retryAt: errorClock.monotonicMs, wallRetryAt: errorClock.wallMs } : {}),
    dispatchSequence: context.dispatchSequence,
  };
}

function unavailableCitedExcerpt(
  runId: string,
  evidenceId: string,
  citationHandle: string,
): CitedPassageExcerptResult {
  return {
    status: 'unavailable',
    evidenceId,
    runId,
    locator: null,
    contentSha256: null,
    excerpt: null,
    citationHandle,
    excerptSha256: null,
  };
}

function parseCitedPassageResponse(
  data: unknown,
  expected: { runId: string; evidenceId: string; citationHandle: string },
): CitedPassageExcerptResult {
  const unavailable = unavailableCitedExcerpt(
    expected.runId,
    expected.evidenceId,
    expected.citationHandle,
  );
  if (!isRecord(data)) return unavailable;
  const returnedRunId = readString(data, 'run_id');
  const returnedEvidenceId = readString(data, 'evidence_id');
  const returnedHandle = readString(data, 'citation_handle');
  const availability = readString(data, 'availability');
  const excerpt =
    typeof data.excerpt === 'string' && data.excerpt.length > 0 ? data.excerpt : null;
  const contentSha256 = readString(data, 'content_sha256');
  const excerptSha256 = readString(data, 'excerpt_sha256');
  if (
    returnedRunId !== expected.runId ||
    returnedEvidenceId !== expected.evidenceId ||
    returnedHandle !== expected.citationHandle ||
    availability !== 'available' ||
    excerpt === null ||
    !isValidSha256(contentSha256) ||
    !isValidSha256(excerptSha256)
  ) {
    return unavailable;
  }
  return {
    status: 'available',
    evidenceId: returnedEvidenceId,
    runId: returnedRunId,
    locator: readString(data, 'locator'),
    contentSha256,
    excerpt,
    citationHandle: returnedHandle,
    excerptSha256,
  };
}

export async function fetchCitedPassageExcerpt(params: {
  runId: string;
  evidenceId: string;
  citationHandle: string;
  signal?: AbortSignal;
  timeoutMs?: number;
}): Promise<CitedPassageExcerptResult> {
  const { runId, evidenceId, citationHandle, signal, timeoutMs = CITATION_EXCERPT_TTL_MS } = params;
  if (signal?.aborted) throw abortErrorForSignal(signal);
  const timeout = createRequestTimeout(signal, timeoutMs);
  try {
    const { data } = await apiClient.get<unknown>(
      `/runs/${encodeURIComponent(runId)}/evidence/${encodeURIComponent(evidenceId)}/excerpt`,
      {
        params: { citation_handle: citationHandle },
        handleErrorLocally: true,
        signal: timeout.signal,
      },
    );
    return parseCitedPassageResponse(data, { runId, evidenceId, citationHandle });
  } catch (error) {
    if (signal?.aborted && !timeout.didTimeout()) throw error;
    return unavailableCitedExcerpt(runId, evidenceId, citationHandle);
  } finally {
    timeout.dispose();
  }
}

async function fetchEvidenceExcerpt(
  params: FetchEvidenceExcerptParams,
): Promise<ResolvedEvidenceExcerpt | null> {
  const { runId, evidenceId, contentSha256, signal, cacheable = true } = params;
  if (signal?.aborted) throw abortErrorForSignal(signal);
  const cacheKey = `${runId}:${evidenceId}:${contentSha256 ?? ''}`;
  if (cacheable) {
    const cached = resolvedExcerptCache.get(cacheKey);
    if (cached !== undefined) {
      const clock = captureUploadClock();
      return {
        ...cached,
        retryable: false,
        receivedAt: clock.monotonicMs,
        wallReceivedAt: clock.wallMs,
        dispatchSequence: nextUploadDispatchSequence(),
      };
    }
  }

  const dispatchClock = captureUploadClock();
  const dispatchSequence = nextUploadDispatchSequence();
  const timeout = createRequestTimeout(signal, EXCERPT_REQUEST_TIMEOUT_MS);
  try {
    const { data } = await apiClient.get<unknown>(
      `/runs/${encodeURIComponent(runId)}/evidence/${encodeURIComponent(evidenceId)}/excerpt`,
      { handleErrorLocally: true, signal: timeout.signal },
    );
    return resolveExcerptPayload(data, {
      cacheKey,
      cacheable,
      dispatchClock,
      arrivalClock: captureUploadClock(),
      dispatchSequence,
    });
  } catch (error) {
    return handleExcerptFetchError(error, {
      signal,
      didTimeout: timeout.didTimeout(),
      dispatchClock,
      dispatchSequence,
    });
  } finally {
    timeout.dispose();
  }
}

interface PagedEvidenceEntry {
  item: unknown;
  pageClock: UploadClock;
  pageArrivalClock: UploadClock;
  pageDispatchSequence: number;
}

interface UploadReceipt {
  evidenceId: string;
  receivedAt: number;
  wallReceivedAt: number;
}

interface EnrichedEvidenceEntry {
  item: unknown;
  retryable: boolean;
  dispatchedAt?: number;
  dispatchSequence?: number;
  uploadReceipt?: UploadReceipt;
  retryReceipt?: UploadReceipt;
}

function inlineUploadReceipt(
  sourceType: string | null,
  evidenceId: string | null,
  clock: UploadClock,
): UploadReceipt | undefined {
  return sourceType === 'uploaded_document' && evidenceId !== null
    ? { evidenceId, receivedAt: clock.monotonicMs, wallReceivedAt: clock.wallMs }
    : undefined;
}

function stripStaleInlineUpload(item: Record<string, unknown>): Record<string, unknown> {
  const next: Record<string, unknown> = { ...item, availability: 'unavailable', excerpt: null };
  delete next.availability_status;
  return next;
}

function enrichInlineEvidenceEntry(
  item: Record<string, unknown>,
  entry: PagedEvidenceEntry,
): EnrichedEvidenceEntry {
  const { pageClock, pageArrivalClock, pageDispatchSequence } = entry;
  const evidenceId = readString(item, 'evidence_id') ?? readString(item, 'id');
  const sourceType = readString(item, 'source_type');
  const inlineIsLive =
    parseAvailabilityState(item.availability ?? item.availability_status).state === 'available' ||
    readString(item, 'excerpt') !== null;
  if (
    sourceType === 'uploaded_document' &&
    inlineIsLive &&
    isExpiredAt(pageClock, pageArrivalClock)
  ) {
    return {
      item: stripStaleInlineUpload(item),
      retryable: true,
      dispatchedAt: pageClock.monotonicMs,
      dispatchSequence: pageDispatchSequence,
      retryReceipt: inlineUploadReceipt(sourceType, evidenceId, pageArrivalClock),
    };
  }
  return {
    item,
    retryable: false,
    dispatchedAt: pageClock.monotonicMs,
    dispatchSequence: pageDispatchSequence,
    uploadReceipt: inlineIsLive
      ? inlineUploadReceipt(sourceType, evidenceId, pageClock)
      : undefined,
  };
}

function enrichSyncEvidenceEntry(
  runId: string,
  entry: PagedEvidenceEntry,
): EnrichedEvidenceEntry | null {
  const { item, pageClock, pageDispatchSequence } = entry;
  if (!isRecord(item)) return { item, retryable: false };
  const evidenceId = readString(item, 'evidence_id') ?? readString(item, 'id');
  const contentSha256 = readString(item, 'content_sha256') ?? readString(item, 'content_hash');
  if (readString(item, 'source_status') === 'source_purged') {
    if (evidenceId !== null) {
      resolvedExcerptCache.delete(`${runId}:${evidenceId}:${contentSha256 ?? ''}`);
    }
    return {
      item: { ...item, excerpt: null },
      retryable: false,
      dispatchedAt: pageClock.monotonicMs,
      dispatchSequence: pageDispatchSequence,
    };
  }
  const hasInline = 'availability' in item || 'availability_status' in item || 'excerpt' in item;
  if (hasInline || evidenceId === null) {
    return enrichInlineEvidenceEntry(item, entry);
  }
  return null;
}

function buildResolvedAsyncEntry(
  item: Record<string, unknown>,
  meta: { evidenceId: string; sourceType: string | null },
  resolved: ResolvedEvidenceExcerpt,
): EnrichedEvidenceEntry {
  const isLive = resolved.availability === 'available' || resolved.excerpt !== null;
  const updatedItem: Record<string, unknown> = {
    ...item,
    availability: resolved.availability,
    excerpt: resolved.excerpt,
  };
  delete updatedItem.availability_status;
  const retryableUpload = meta.sourceType === 'uploaded_document' && resolved.retryable;
  const receiptClock = { monotonicMs: resolved.receivedAt, wallMs: resolved.wallReceivedAt };
  const retryClock = {
    monotonicMs: resolved.retryAt ?? resolved.receivedAt,
    wallMs: resolved.wallRetryAt ?? resolved.wallReceivedAt,
  };
  return {
    item: updatedItem,
    retryable: retryableUpload,
    dispatchedAt: resolved.receivedAt,
    dispatchSequence: resolved.dispatchSequence,
    uploadReceipt: isLive
      ? inlineUploadReceipt(meta.sourceType, meta.evidenceId, receiptClock)
      : undefined,
    retryReceipt: retryableUpload
      ? inlineUploadReceipt(meta.sourceType, meta.evidenceId, retryClock)
      : undefined,
  };
}

async function enrichAsyncEvidenceEntry(
  runId: string,
  entry: PagedEvidenceEntry,
  signal?: AbortSignal,
): Promise<EnrichedEvidenceEntry> {
  const { item } = entry;
  if (!isRecord(item)) return { item, retryable: false };
  const evidenceId = readString(item, 'evidence_id') ?? readString(item, 'id');
  if (evidenceId === null) return { item, retryable: false };
  const contentSha256 = readString(item, 'content_sha256') ?? readString(item, 'content_hash');
  const sourceType = readString(item, 'source_type');
  const resolved = await fetchEvidenceExcerpt({
    runId,
    evidenceId,
    contentSha256,
    signal,
    cacheable: sourceType !== 'uploaded_document',
  });
  if (resolved === null) {
    if (sourceType === 'uploaded_document') {
      return {
        item: stripStaleInlineUpload(item),
        retryable: false,
        dispatchedAt: captureUploadClock().monotonicMs,
        dispatchSequence: nextUploadDispatchSequence(),
      };
    }
    return { item, retryable: false };
  }
  return buildResolvedAsyncEntry(item, { evidenceId, sourceType }, resolved);
}

function publishUploadEntry(
  runId: string,
  entry: EnrichedEvidenceEntry,
  onUploadUpdate: ((update: UploadEvidenceUpdate) => void) | undefined,
): void {
  if (onUploadUpdate === undefined || !isRecord(entry.item)) return;
  if (readString(entry.item, 'source_type') !== 'uploaded_document') return;
  const itemWithRunId =
    entry.item.run_id === undefined ? { run_id: runId, ...entry.item } : entry.item;
  const adapted = adaptEvidence(itemWithRunId);
  if (adapted.value === null) return;
  const isLive = isLiveUploadExcerpt(adapted.value);
  onUploadUpdate({
    evidence: adapted.value,
    receivedAt: isLive ? (entry.uploadReceipt?.receivedAt ?? null) : null,
    wallReceivedAt: isLive ? (entry.uploadReceipt?.wallReceivedAt ?? null) : null,
    retryAt: entry.retryable ? (entry.retryReceipt?.receivedAt ?? entry.dispatchedAt ?? null) : null,
    wallRetryAt: entry.retryable ? (entry.retryReceipt?.wallReceivedAt ?? null) : null,
    dispatchedAt: entry.dispatchedAt ?? null,
    dispatchSequence: entry.dispatchSequence,
    retryable: entry.retryable,
  });
}

function stampLiveUploadReceipts(
  adapted: EvidenceCollectionContract,
  clock: UploadClock,
  dispatchSequence: number,
): EvidenceCollectionContract {
  const uploadExcerptReceivedAt: Record<string, number> = {};
  const uploadExcerptWallReceivedAt: Record<string, number> = {};
  const uploadExcerptWatermarks: Record<string, UploadEvidenceWatermark> = {};
  for (const item of adapted.items) {
    if (item.sourceType !== 'uploaded_document') continue;
    uploadExcerptWatermarks[item.id] = {
      dispatchedAt: clock.monotonicMs,
      sequence: dispatchSequence,
    };
    if (isLiveUploadExcerpt(item)) {
      uploadExcerptReceivedAt[item.id] = clock.monotonicMs;
      uploadExcerptWallReceivedAt[item.id] = clock.wallMs;
    }
  }
  return {
    ...adapted,
    ...(Object.keys(uploadExcerptReceivedAt).length > 0
      ? { uploadExcerptReceivedAt, uploadExcerptWallReceivedAt }
      : {}),
    ...(Object.keys(uploadExcerptWatermarks).length > 0 ? { uploadExcerptWatermarks } : {}),
  };
}

function recordEarliestReceipt(
  monotonic: Map<string, number>,
  wall: Map<string, number>,
  receipt: UploadReceipt | undefined,
): void {
  if (receipt === undefined) return;
  const existingMono = monotonic.get(receipt.evidenceId);
  if (existingMono === undefined || receipt.receivedAt < existingMono) {
    monotonic.set(receipt.evidenceId, receipt.receivedAt);
  }
  const existingWall = wall.get(receipt.evidenceId);
  if (existingWall === undefined || receipt.wallReceivedAt < existingWall) {
    wall.set(receipt.evidenceId, receipt.wallReceivedAt);
  }
}

function buildExplicitPurgedRawItem(item: Record<string, unknown>): Record<string, unknown> {
  const next: Record<string, unknown> = {
    ...item,
    source_status: 'source_purged',
    excerpt: null,
  };
  delete next.availability;
  delete next.availability_status;
  return next;
}

function collectCachedTerminalPurges(
  runId: string,
  cachedEvidence: EvidenceCollectionContract | undefined,
): {
  ids: Set<string>;
  watermarks: Map<string, UploadEvidenceWatermark>;
} {
  const ids = new Set<string>();
  const watermarks = new Map<string, UploadEvidenceWatermark>();
  if (cachedEvidence === undefined) return { ids, watermarks };
  for (const item of cachedEvidence.items) {
    if (item.runId !== runId || !isExplicitSourcePurged(item)) continue;
    ids.add(item.id);
    mergeHigherWatermark(watermarks, item.id, readItemWatermark(cachedEvidence, item));
  }
  return { ids, watermarks };
}

function buildWatermark(dispatchedAt: number, sequence?: number): UploadEvidenceWatermark {
  return sequence === undefined ? { dispatchedAt } : { dispatchedAt, sequence };
}

function readUploadEvidenceId(item: unknown): string | null {
  if (!isRecord(item) || readString(item, 'source_type') !== 'uploaded_document') return null;
  return readString(item, 'evidence_id') ?? readString(item, 'id');
}

function collectUploadMetadata(
  results: EnrichedEvidenceEntry[],
  observedWatermarks?: ReadonlyMap<string, UploadEvidenceWatermark>,
): {
  monotonic: Record<string, number>;
  wall: Record<string, number>;
  retryMonotonic: Record<string, number>;
  retryWall: Record<string, number>;
  watermarks: Record<string, UploadEvidenceWatermark>;
  retryableIds: string[];
} {
  const monotonic = new Map<string, number>();
  const wall = new Map<string, number>();
  const retryMonotonic = new Map<string, number>();
  const retryWall = new Map<string, number>();
  const watermarks = new Map<string, UploadEvidenceWatermark>();
  const retryableIds = new Set<string>();
  for (const result of results) {
    recordEarliestReceipt(monotonic, wall, result.uploadReceipt);
    const evidenceId = readUploadEvidenceId(result.item);
    if (evidenceId === null) continue;
    if (result.retryable) {
      retryableIds.add(evidenceId);
      recordEarliestReceipt(retryMonotonic, retryWall, result.retryReceipt);
    }
    if (result.dispatchedAt !== undefined) {
      mergeHigherWatermark(
        watermarks,
        evidenceId,
        buildWatermark(result.dispatchedAt, result.dispatchSequence),
      );
    }
    mergeHigherWatermark(watermarks, evidenceId, observedWatermarks?.get(evidenceId));
  }
  return {
    monotonic: Object.fromEntries(monotonic),
    wall: Object.fromEntries(wall),
    retryMonotonic: Object.fromEntries(retryMonotonic),
    retryWall: Object.fromEntries(retryWall),
    watermarks: Object.fromEntries(watermarks),
    retryableIds: Array.from(retryableIds),
  };
}

export interface BoundedSchedulerRunOptions {
  priority?: 'high' | 'normal';
}

export interface BoundedScheduler {
  run<T>(
    task: () => Promise<T>,
    signal?: AbortSignal,
    options?: BoundedSchedulerRunOptions,
  ): Promise<T>;
}

interface QueuedTask {
  execute: () => void;
  cancel: () => void;
  signal?: AbortSignal;
  onAbort?: () => void;
}

function abortErrorForSignal(signal: AbortSignal): Error {
  if (signal.reason instanceof Error) return signal.reason;
  const error = new Error('The operation was aborted.');
  error.name = 'AbortError';
  return error;
}

function enqueueQueuedTask(
  queue: QueuedTask[],
  task: Omit<QueuedTask, 'onAbort'>,
  onAbortComplete?: () => void,
): void {
  const entry: QueuedTask = { ...task };
  const { signal } = entry;
  if (signal !== undefined) {
    const onAbort = () => {
      const idx = queue.indexOf(entry);
      if (idx !== -1) queue.splice(idx, 1);
      entry.cancel();
      onAbortComplete?.();
    };
    entry.onAbort = onAbort;
    signal.addEventListener('abort', onAbort, { once: true });
  }
  queue.push(entry);
}

function shiftLiveTask(queue: QueuedTask[]): QueuedTask | null {
  while (queue.length > 0) {
    const next = queue.shift();
    if (next === undefined) return null;
    if (next.signal && next.onAbort) {
      next.signal.removeEventListener('abort', next.onAbort);
    }
    if (next.signal?.aborted) {
      next.cancel();
      continue;
    }
    return next;
  }
  return null;
}

interface SchedulerQueues {
  high: QueuedTask[];
  normal: QueuedTask[];
}

interface FairnessConfig {
  consecutiveHigh: number;
  highBurstLimit: number;
}

function dequeueFairTask(
  queues: SchedulerQueues,
  config: FairnessConfig,
): { task: QueuedTask | null; nextConsecutiveHigh: number } {
  const { consecutiveHigh, highBurstLimit } = config;
  if (consecutiveHigh >= highBurstLimit) {
    const normal = shiftLiveTask(queues.normal);
    if (normal !== null) return { task: normal, nextConsecutiveHigh: 0 };
    return { task: shiftLiveTask(queues.high), nextConsecutiveHigh: consecutiveHigh };
  }
  const high = shiftLiveTask(queues.high);
  if (high !== null) {
    const nextCount = queues.normal.length > 0 ? consecutiveHigh + 1 : consecutiveHigh;
    return { task: high, nextConsecutiveHigh: nextCount };
  }
  const normal = shiftLiveTask(queues.normal);
  return { task: normal, nextConsecutiveHigh: normal === null ? consecutiveHigh : 0 };
}

interface ManagedBoundedScheduler {
  scheduler: BoundedScheduler;
  isIdle: () => boolean;
}

function cancelQueuedRejection(signal: AbortSignal | undefined, reject: (err: Error) => void) {
  return () => {
    reject(signal ? abortErrorForSignal(signal) : new Error('The operation was aborted.'));
  };
}

function createManagedBoundedScheduler(
  concurrency: number,
  onIdle?: () => void,
): ManagedBoundedScheduler {
  const limit = Math.max(1, concurrency);
  const highBurstLimit = Math.max(1, Math.floor(limit / 2));
  let active = 0;
  let consecutiveHigh = 0;
  const queues: SchedulerQueues = { high: [], normal: [] };
  const isIdle = () => active === 0 && queues.high.length === 0 && queues.normal.length === 0;
  const notifyIfIdle = () => { if (isIdle()) onIdle?.(); };
  const drain = () => {
    while (active < limit) {
      const result = dequeueFairTask(queues, { consecutiveHigh, highBurstLimit });
      consecutiveHigh = result.nextConsecutiveHigh;
      if (result.task === null) break;
      active += 1;
      result.task.execute();
    }
  };
  const settle =
    <R>(done: (value: R) => void) =>
    (value: R) => {
      active -= 1;
      drain();
      notifyIfIdle();
      done(value);
    };
  const run: BoundedScheduler['run'] = (task, signal, options) => {
    if (signal?.aborted) return Promise.reject(abortErrorForSignal(signal));
    return new Promise((resolve, reject) => {
      const execute = () => { Promise.resolve().then(task).then(settle(resolve), settle(reject)); };
      if (active < limit) {
        active += 1;
        execute();
        return;
      }
      const target = options?.priority === 'high' ? queues.high : queues.normal;
      const cancel = cancelQueuedRejection(signal, reject);
      enqueueQueuedTask(target, { execute, cancel, signal }, notifyIfIdle);
    });
  };
  return { scheduler: { run }, isIdle };
}

export function createBoundedScheduler(concurrency: number): BoundedScheduler {
  return createManagedBoundedScheduler(concurrency).scheduler;
}

interface RunExcerptSchedulerEntry {
  scheduler: BoundedScheduler;
  leases: number;
  isIdle: () => boolean;
}

const runExcerptSchedulers = new Map<string, RunExcerptSchedulerEntry>();

function pruneRunExcerptScheduler(runId: string, entry: RunExcerptSchedulerEntry): void {
  if (entry.leases === 0 && entry.isIdle() && runExcerptSchedulers.get(runId) === entry) {
    runExcerptSchedulers.delete(runId);
  }
}

function acquireRunExcerptScheduler(runId: string): {
  scheduler: BoundedScheduler;
  release: () => void;
} {
  let entry = runExcerptSchedulers.get(runId);
  if (entry === undefined) {
    const managed = createManagedBoundedScheduler(EXCERPT_FETCH_CONCURRENCY, () => {
      if (entry !== undefined) pruneRunExcerptScheduler(runId, entry);
    });
    entry = { scheduler: managed.scheduler, leases: 0, isIdle: managed.isIdle };
    runExcerptSchedulers.set(runId, entry);
  }
  const leased = entry;
  leased.leases += 1;
  let released = false;
  return {
    scheduler: leased.scheduler,
    release: () => {
      if (released) return;
      released = true;
      leased.leases = Math.max(0, leased.leases - 1);
      pruneRunExcerptScheduler(runId, leased);
    },
  };
}

interface RetryEntryContext {
  runId: string;
  signal: AbortSignal;
  queueSignal: AbortSignal;
  isStopped: () => boolean;
  scheduler: BoundedScheduler;
}

async function retryPendingUploadEntry(
  entry: PagedEvidenceEntry,
  context: RetryEntryContext,
): Promise<EnrichedEvidenceEntry | null> {
  const { runId, signal, queueSignal, isStopped, scheduler } = context;
  try {
    return await scheduler.run(
      () => {
        if (isStopped()) return Promise.resolve(null);
        return enrichAsyncEvidenceEntry(runId, entry, signal);
      },
      queueSignal,
      { priority: 'high' },
    );
  } catch (error) {
    if (isAbortLikeError(error, signal) || isAbortLikeError(error, queueSignal)) return null;
    throw error;
  }
}

function createTimerBag() {
  const timers = new Set<ReturnType<typeof setTimeout>>();
  return {
    add(delayMs: number, run: () => void): () => void {
      const timer = setTimeout(() => {
        timers.delete(timer);
        run();
      }, delayMs);
      timers.add(timer);
      return () => {
        clearTimeout(timer);
        timers.delete(timer);
      };
    },
    clear() {
      for (const timer of timers) clearTimeout(timer);
      timers.clear();
    },
  };
}

function settlePoolError(
  inFlight: ReadonlySet<Promise<void>>,
  hooks: { parentAborted: boolean; controller: AbortController; cleanup: () => void },
): void {
  if (hooks.parentAborted || inFlight.size === 0) {
    hooks.controller.abort();
    hooks.cleanup();
    return;
  }
  void Promise.allSettled(Array.from(inFlight)).finally(hooks.cleanup);
}

function createAbortLinkedRetryPool(parentSignal?: AbortSignal, onCleanup?: () => void) {
  const controller = new AbortController();
  const queueController = new AbortController();
  const pendingController = new AbortController();
  const timers = createTimerBag();
  let stopped = false;
  let cleanedUp = false;
  const stopScheduling = () => {
    stopped = true;
    timers.clear();
    queueController.abort();
  };
  const stopAndAbort = () => {
    stopScheduling();
    pendingController.abort();
    controller.abort();
  };
  const cleanup = () => {
    if (cleanedUp) return;
    cleanedUp = true;
    timers.clear();
    parentSignal?.removeEventListener('abort', stopAndAbort);
    onCleanup?.();
  };
  if (parentSignal?.aborted) stopAndAbort();
  else parentSignal?.addEventListener('abort', stopAndAbort, { once: true });
  return {
    signal: controller.signal,
    queueSignal: queueController.signal,
    pendingSignal: pendingController.signal,
    isStopped: () => stopped || controller.signal.aborted,
    schedule(delayMs: number, task: () => Promise<void> | void): (() => void) | null {
      if (stopped || controller.signal.aborted) return null;
      return timers.add(delayMs, () => {
        if (!stopped && !controller.signal.aborted) void task();
      });
    },
    stopScheduling,
    stopForError: (inFlight: ReadonlySet<Promise<void>>) => {
      stopScheduling();
      pendingController.abort();
      settlePoolError(inFlight, { parentAborted: Boolean(parentSignal?.aborted), controller, cleanup });
    },
    abort: stopAndAbort,
    cleanup,
  };
}

function nextUploadRevalidateDelayMs(result: EnrichedEvidenceEntry): number | null {
  const receipt = result.retryable ? result.retryReceipt : result.uploadReceipt;
  if (receipt !== undefined) {
    const elapsed = Math.max(0, captureUploadClock().monotonicMs - receipt.receivedAt);
    return Math.max(1, UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS - elapsed);
  }
  return result.retryable ? UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS : null;
}

function isRawExplicitSourcePurged(item: unknown): boolean {
  return (
    isRecord(item) &&
    readString(item, 'source_type') === 'uploaded_document' &&
    readString(item, 'source_status') === 'source_purged'
  );
}

function enrichedEntryVersion(entry: EnrichedEvidenceEntry): UploadVersion {
  const isExplicitPurged = isRawExplicitSourcePurged(entry.item);
  const isLive =
    !isExplicitPurged &&
    (entry.uploadReceipt !== undefined ||
      (isRecord(entry.item) &&
        readString(entry.item, 'source_type') === 'uploaded_document' &&
        (parseAvailabilityState(entry.item.availability ?? entry.item.availability_status).state ===
          'available' ||
          readString(entry.item, 'excerpt') !== null)));
  return {
    isLive,
    isExplicitSourcePurged: isExplicitPurged,
    dispatchedAt: entry.dispatchedAt ?? entry.uploadReceipt?.receivedAt ?? null,
    sequence: entry.dispatchSequence,
  };
}

interface UploadRefreshCoordinator {
  recordAndPublish: (index: number, result: EnrichedEvidenceEntry) => void;
  scheduleRefresh: (index: number, entry: PagedEvidenceEntry, result: EnrichedEvidenceEntry) => void;
  inFlightRefreshes: Set<Promise<void>>;
}

function shouldSkipUploadResult(
  existing: EnrichedEvidenceEntry | undefined,
  result: EnrichedEvidenceEntry,
): boolean {
  return (
    existing !== undefined &&
    isRecord(result.item) &&
    readString(result.item, 'source_type') === 'uploaded_document' &&
    shouldRejectUploadUpdate(enrichedEntryVersion(existing), enrichedEntryVersion(result))
  );
}

interface UploadRefreshCoordinatorContext {
  runId: string;
  scheduler: BoundedScheduler;
  retries: ReturnType<typeof createAbortLinkedRetryPool>;
  resolvedByIndex: Map<number, EnrichedEvidenceEntry>;
  hasRemainingPending: () => boolean;
  recordObservedWatermark: (evidenceId: string | null, entry: EnrichedEvidenceEntry) => void;
  publish?: (update: UploadEvidenceUpdate) => void;
}

function createUploadRefreshCoordinator(
  context: UploadRefreshCoordinatorContext,
): UploadRefreshCoordinator {
  const { runId, scheduler, retries, resolvedByIndex, hasRemainingPending, publish } = context;
  const inFlightRefreshes = new Set<Promise<void>>();
  const retryContext: RetryEntryContext = {
    runId,
    signal: retries.signal,
    queueSignal: retries.queueSignal,
    isStopped: retries.isStopped,
    scheduler,
  };

  const recordAndPublish = (index: number, result: EnrichedEvidenceEntry) => {
    context.recordObservedWatermark(readUploadEvidenceId(result.item), result);
    if (shouldSkipUploadResult(resolvedByIndex.get(index), result)) return;
    resolvedByIndex.set(index, result);
    publishUploadEntry(runId, result, publish);
  };

  const scheduleRefresh = (
    index: number,
    entry: PagedEvidenceEntry,
    result: EnrichedEvidenceEntry,
  ) => {
    if (!hasRemainingPending() || retries.isStopped()) return;
    const delayMs = nextUploadRevalidateDelayMs(result);
    if (delayMs === null) return;
    retries.schedule(delayMs, () => {
      const refreshPromise = retryPendingUploadEntry(entry, retryContext)
        .then((refreshResult) => {
          if (retries.signal.aborted || refreshResult === null) return;
          recordAndPublish(index, refreshResult);
          scheduleRefresh(index, entry, refreshResult);
        })
        .finally(() => {
          inFlightRefreshes.delete(refreshPromise);
        });
      inFlightRefreshes.add(refreshPromise);
    });
  };

  return { recordAndPublish, scheduleRefresh, inFlightRefreshes };
}

async function fetchEvidencePage(
  runId: string,
  cursor: string | undefined,
  signal: AbortSignal | undefined,
): Promise<unknown> {
  if (signal?.aborted) throw abortErrorForSignal(signal);
  const timeout = createRequestTimeout(signal, EVIDENCE_PAGE_REQUEST_TIMEOUT_MS);
  try {
    const { data } = await apiClient.get<unknown>(
      `/runs/${encodeURIComponent(runId)}/evidence`,
      {
        params: { limit: COLLECTION_PAGE_LIMIT, ...(cursor ? { cursor } : {}) },
        handleErrorLocally: true,
        signal: timeout.signal,
      },
    );
    return data;
  } catch (error) {
    if (signal?.aborted) throw error;
    if (timeout.didTimeout()) {
      const timeoutError = new Error('Evidence metadata request timed out.');
      timeoutError.name = 'TimeoutError';
      throw timeoutError;
    }
    throw error;
  } finally {
    timeout.dispose();
  }
}

export const fetchRunTasks = (runId: string, signal?: AbortSignal) =>
  fetchRunCollection(runId, 'tasks', adaptTaskCollection, signal);
export const fetchRunEvents = (runId: string, signal?: AbortSignal) =>
  fetchRunCollection(runId, 'event-history', adaptEventCollection, signal);

function isSchedulableInlineUpload(entry: EnrichedEvidenceEntry): boolean {
  if (!isRecord(entry.item)) return false;
  if (readString(entry.item, 'source_type') !== 'uploaded_document') return false;
  const evidenceId = readString(entry.item, 'evidence_id') ?? readString(entry.item, 'id');
  return evidenceId !== null && (entry.uploadReceipt !== undefined || entry.retryable);
}

interface SeededRetryEntryState {
  cachedItem: Evidence;
  cancelTimer: (() => void) | null;
  inFlight: Promise<EnrichedEvidenceEntry | null> | null;
  resolved: EnrichedEvidenceEntry | null;
  claimed: { index: number; entry: PagedEvidenceEntry } | null;
}

type SeededClaimResult =
  | { kind: 'none' }
  | { kind: 'resolved'; result: EnrichedEvidenceEntry }
  | {
      kind: 'in-flight';
      promise: Promise<EnrichedEvidenceEntry | null>;
      fallback?: EnrichedEvidenceEntry;
    };

interface SeededRetryTracker {
  seed: (cachedEvidence: EvidenceCollectionContract | undefined) => void;
  claim: (evidenceId: string, index: number, entry: PagedEvidenceEntry) => SeededClaimResult;
  cancel: (evidenceId: string) => void;
}

function buildSeededRawItem(item: Evidence): Record<string, unknown> {
  return {
    evidence_id: item.id,
    run_id: item.runId,
    source_type: item.sourceType,
    locator: item.locator,
    content_sha256: item.contentHash,
  };
}

function mergeSeededResultWithItem(
  item: unknown,
  seeded: EnrichedEvidenceEntry,
): EnrichedEvidenceEntry {
  if (!isRecord(item) || !isRecord(seeded.item)) return seeded;
  const merged: Record<string, unknown> = {
    ...item,
    availability: seeded.item.availability,
    excerpt: seeded.item.excerpt,
  };
  delete merged.availability_status;
  return { ...seeded, item: merged };
}

function publishSeededUploadResult(
  cachedItem: Evidence,
  result: EnrichedEvidenceEntry,
  publish: ((update: UploadEvidenceUpdate) => void) | undefined,
): void {
  if (publish === undefined || !isRecord(result.item)) return;
  const availability = parseAvailabilityState(result.item.availability);
  const excerpt = typeof result.item.excerpt === 'string' ? result.item.excerpt : null;
  const evidence: Evidence = {
    ...cachedItem,
    availability: availability.state,
    rawAvailability: availability.raw,
    excerpt,
  };
  const isLive = isLiveUploadExcerpt(evidence);
  publish({
    evidence,
    receivedAt: isLive ? (result.uploadReceipt?.receivedAt ?? null) : null,
    wallReceivedAt: isLive ? (result.uploadReceipt?.wallReceivedAt ?? null) : null,
    retryAt: result.retryable ? (result.retryReceipt?.receivedAt ?? result.dispatchedAt ?? null) : null,
    wallRetryAt: result.retryable ? (result.retryReceipt?.wallReceivedAt ?? null) : null,
    dispatchedAt: result.dispatchedAt ?? null,
    dispatchSequence: result.dispatchSequence,
    retryable: result.retryable,
  });
}

function seededUploadDelayMs(
  contract: EvidenceCollectionContract,
  item: Evidence,
  now: UploadClock,
): number {
  const remaining = itemRevalidationRemainingMs(item, contract, now);
  if (remaining === null) return UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS;
  return Math.max(
    SEEDED_UPLOAD_METADATA_GRACE_MS,
    Math.min(UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS, Math.ceil(remaining)),
  );
}

interface SeededRetryContext {
  runId: string;
  scheduler: BoundedScheduler;
  retries: ReturnType<typeof createAbortLinkedRetryPool>;
  coordinator: UploadRefreshCoordinator;
  recordObservedWatermark: (evidenceId: string | null, entry: EnrichedEvidenceEntry) => void;
  publish?: (update: UploadEvidenceUpdate) => void;
}

function handleSeededResolution(
  params: {
    evidenceId: string;
    refreshResult: EnrichedEvidenceEntry;
    states: Map<string, SeededRetryEntryState>;
    scheduleNext: (evidenceId: string, delayMs: number) => void;
  },
  context: SeededRetryContext,
): void {
  const { evidenceId, refreshResult, states, scheduleNext } = params;
  if (context.retries.signal.aborted) return;
  context.recordObservedWatermark(evidenceId, refreshResult);
  const latest = states.get(evidenceId);
  if (latest === undefined) return;
  if (latest.claimed !== null) {
    const merged = mergeSeededResultWithItem(latest.claimed.entry.item, refreshResult);
    context.coordinator.recordAndPublish(latest.claimed.index, merged);
    context.coordinator.scheduleRefresh(latest.claimed.index, latest.claimed.entry, merged);
    states.delete(evidenceId);
    return;
  }
  if (latest.resolved !== null && shouldSkipUploadResult(latest.resolved, refreshResult)) {
    states.set(evidenceId, { ...latest, inFlight: null });
    return;
  }
  states.set(evidenceId, { ...latest, inFlight: null, resolved: refreshResult });
  publishSeededUploadResult(latest.cachedItem, refreshResult, context.publish);
  const nextDelay = nextUploadRevalidateDelayMs(refreshResult);
  if (nextDelay !== null && !context.retries.isStopped()) scheduleNext(evidenceId, nextDelay);
}

function clearSettledSeededInFlight(
  states: Map<string, SeededRetryEntryState>,
  evidenceId: string,
  attempt: Promise<EnrichedEvidenceEntry | null>,
): void {
  const latest = states.get(evidenceId);
  if (latest !== undefined && latest.inFlight === attempt) {
    states.set(evidenceId, { ...latest, inFlight: null });
  }
}

function createSeededAttemptLauncher(
  states: Map<string, SeededRetryEntryState>,
  context: SeededRetryContext,
): (evidenceId: string, delayMs: number) => void {
  const { runId, scheduler, retries, coordinator } = context;
  const retryContext: RetryEntryContext = {
    runId,
    signal: retries.signal,
    queueSignal: retries.queueSignal,
    isStopped: retries.isStopped,
    scheduler,
  };
  const scheduleAttempt = (evidenceId: string, delayMs: number) => {
    const entryState = states.get(evidenceId);
    if (entryState === undefined) return;
    const rawItem = buildSeededRawItem(entryState.cachedItem);
    const cancel = retries.schedule(delayMs, () => {
      const current = states.get(evidenceId);
      if (current === undefined || current.claimed !== null || retries.isStopped()) return;
      const clock = captureUploadClock();
      const attempt = retryPendingUploadEntry(
        {
          item: rawItem,
          pageClock: clock,
          pageArrivalClock: clock,
          pageDispatchSequence: nextUploadDispatchSequence(),
        },
        retryContext,
      );
      states.set(evidenceId, { ...current, cancelTimer: null, inFlight: attempt });
      const tracked = attempt
        .then((refreshResult) => {
          if (refreshResult === null) {
            clearSettledSeededInFlight(states, evidenceId, attempt);
            return;
          }
          handleSeededResolution(
            { evidenceId, refreshResult, states, scheduleNext: scheduleAttempt },
            context,
          );
        })
        .finally(() => {
          coordinator.inFlightRefreshes.delete(tracked);
        });
      coordinator.inFlightRefreshes.add(tracked);
    });
    states.set(evidenceId, { ...entryState, cancelTimer: cancel });
  };
  return scheduleAttempt;
}

function claimSeededEntry(
  states: Map<string, SeededRetryEntryState>,
  target: { evidenceId: string; index: number; entry: PagedEvidenceEntry },
): SeededClaimResult {
  const { evidenceId, index, entry } = target;
  const state = states.get(evidenceId);
  if (state === undefined) return { kind: 'none' };
  state.cancelTimer?.();
  if (state.inFlight !== null) {
    states.set(evidenceId, { ...state, cancelTimer: null, claimed: { index, entry } });
    const fallback =
      state.resolved === null ? undefined : mergeSeededResultWithItem(entry.item, state.resolved);
    return {
      kind: 'in-flight',
      promise: state.inFlight.then((res) =>
        res === null ? null : mergeSeededResultWithItem(entry.item, res),
      ),
      ...(fallback === undefined ? {} : { fallback }),
    };
  }
  if (state.resolved !== null) {
    states.delete(evidenceId);
    return { kind: 'resolved', result: mergeSeededResultWithItem(entry.item, state.resolved) };
  }
  states.delete(evidenceId);
  return { kind: 'none' };
}

function createSeededRetryTracker(context: SeededRetryContext): SeededRetryTracker {
  const states = new Map<string, SeededRetryEntryState>();
  const scheduleAttempt = createSeededAttemptLauncher(states, context);

  return {
    seed(cachedEvidence) {
      if (cachedEvidence === undefined) return;
      const now = captureUploadClock();
      for (const item of cachedEvidence.items) {
        if (
          item.sourceType !== 'uploaded_document' ||
          item.runId !== context.runId ||
          isExplicitSourcePurged(item) ||
          (!isLiveUploadExcerpt(item) && !isEvidenceIdRetryable(cachedEvidence, item.id))
        ) {
          continue;
        }
        states.set(item.id, {
          cachedItem: item,
          cancelTimer: null,
          inFlight: null,
          resolved: null,
          claimed: null,
        });
        scheduleAttempt(item.id, seededUploadDelayMs(cachedEvidence, item, now));
      }
    },
    claim: (evidenceId, index, entry) => claimSeededEntry(states, { evidenceId, index, entry }),
    cancel(evidenceId) {
      states.get(evidenceId)?.cancelTimer?.();
      states.delete(evidenceId);
    },
  };
}

interface EvidencePageProcessingContext {
  runId: string;
  pageClock: UploadClock;
  pageArrivalClock: UploadClock;
  pageDispatchSequence: number;
  results: (EnrichedEvidenceEntry | undefined)[];
  resolvedByIndex: Map<number, EnrichedEvidenceEntry>;
  pendingPromises: Promise<EnrichedEvidenceEntry | null>[];
  scheduler: BoundedScheduler;
  retries: ReturnType<typeof createAbortLinkedRetryPool>;
  coordinator: UploadRefreshCoordinator;
  seeded: SeededRetryTracker;
  terminalPurgedIds: Set<string>;
  observedWatermarks: Map<string, UploadEvidenceWatermark>;
  recordObservedWatermark: (evidenceId: string | null, entry: EnrichedEvidenceEntry) => void;
  incrementPending: () => void;
  decrementPending: () => void;
  publish?: (update: UploadEvidenceUpdate) => void;
  skipExcerptHydration?: boolean;
}

function buildCachedTerminalPurgedEntry(
  runId: string,
  entry: PagedEvidenceEntry,
  terminalPurgedIds: ReadonlySet<string>,
): EnrichedEvidenceEntry | null {
  const { item, pageClock, pageDispatchSequence } = entry;
  if (!isRecord(item) || readString(item, 'source_type') !== 'uploaded_document') return null;
  const itemRunId = readString(item, 'run_id');
  if (itemRunId !== null && itemRunId !== runId) return null;
  const evidenceId = readString(item, 'evidence_id') ?? readString(item, 'id');
  if (evidenceId === null || !terminalPurgedIds.has(evidenceId)) return null;
  const contentSha256 = readString(item, 'content_sha256') ?? readString(item, 'content_hash');
  resolvedExcerptCache.delete(`${runId}:${evidenceId}:${contentSha256 ?? ''}`);
  return {
    item: buildExplicitPurgedRawItem(item),
    retryable: false,
    dispatchedAt: pageClock.monotonicMs,
    dispatchSequence: pageDispatchSequence,
  };
}

function tryClaimSeededItem(
  target: { item: unknown; index: number; entry: PagedEvidenceEntry },
  context: EvidencePageProcessingContext,
): boolean {
  const { item, index, entry } = target;
  if (!isRecord(item)) return false;
  const evidenceId = readString(item, 'evidence_id') ?? readString(item, 'id');
  if (evidenceId === null) return false;
  if (readString(item, 'source_status') === 'source_purged') {
    context.seeded.cancel(evidenceId);
    return false;
  }
  const claimed = context.seeded.claim(evidenceId, index, entry);
  if (claimed.kind === 'none') return false;
  if (claimed.kind === 'resolved') {
    context.results.push(claimed.result);
    context.resolvedByIndex.set(index, claimed.result);
    context.coordinator.scheduleRefresh(index, entry, claimed.result);
    return true;
  }
  context.results.push(claimed.fallback);
  if (claimed.fallback !== undefined) {
    context.resolvedByIndex.set(index, claimed.fallback);
  }
  context.incrementPending();
  context.pendingPromises.push(
    claimed.promise.then((result) => {
      context.decrementPending();
      return result;
    }),
  );
  return true;
}

function recordSyncPageEntry(
  target: { index: number; entry: PagedEvidenceEntry; syncResult: EnrichedEvidenceEntry },
  context: EvidencePageProcessingContext,
): void {
  const { index, entry, syncResult } = target;
  const evidenceId = readUploadEvidenceId(syncResult.item);
  context.recordObservedWatermark(evidenceId, syncResult);
  context.results.push(syncResult);
  context.resolvedByIndex.set(index, syncResult);
  publishUploadEntry(context.runId, syncResult, context.publish);
  if (evidenceId !== null && isRawExplicitSourcePurged(syncResult.item)) {
    context.terminalPurgedIds.add(evidenceId);
  }
  if (isSchedulableInlineUpload(syncResult)) {
    context.coordinator.scheduleRefresh(index, entry, syncResult);
  }
}

function resolveMetadataAvailability(item: Record<string, unknown>): string | undefined {
  const sourceStatus = readString(item, 'source_status');
  if (sourceStatus === 'source_purged') return 'unavailable';
  const hasExplicitAvailability =
    readString(item, 'availability') !== null ||
    readString(item, 'availability_status') !== null;
  if (hasExplicitAvailability) return undefined;
  return sourceStatus ?? undefined;
}

function enrichMetadataOnlyEvidenceEntry(entry: PagedEvidenceEntry): EnrichedEvidenceEntry {
  const { item, pageClock, pageDispatchSequence } = entry;
  if (!isRecord(item)) return { item, retryable: false };
  const mappedAvailability = resolveMetadataAvailability(item);
  const nextItem: Record<string, unknown> = {
    ...item,
    ...(mappedAvailability === undefined ? {} : { availability: mappedAvailability }),
    excerpt: null,
  };
  return {
    item: nextItem,
    retryable: false,
    dispatchedAt: pageClock.monotonicMs,
    dispatchSequence: pageDispatchSequence,
  };
}

function processEvidencePageItems(
  items: readonly unknown[],
  context: EvidencePageProcessingContext,
): void {
  const { runId, pageClock, pageArrivalClock, pageDispatchSequence, results, resolvedByIndex } =
    context;
  for (const item of items) {
    const entry: PagedEvidenceEntry = {
      item,
      pageClock,
      pageArrivalClock,
      pageDispatchSequence,
    };
    const index = results.length;
    if (context.skipExcerptHydration) {
      const metadataResult = enrichMetadataOnlyEvidenceEntry(entry);
      results.push(metadataResult);
      resolvedByIndex.set(index, metadataResult);
      continue;
    }
    const cachedPurgedResult = buildCachedTerminalPurgedEntry(
      runId,
      entry,
      context.terminalPurgedIds,
    );
    if (cachedPurgedResult !== null) {
      const evidenceId = readUploadEvidenceId(cachedPurgedResult.item);
      if (evidenceId !== null) context.seeded.cancel(evidenceId);
      context.recordObservedWatermark(evidenceId, cachedPurgedResult);
      results.push(cachedPurgedResult);
      resolvedByIndex.set(index, cachedPurgedResult);
      continue;
    }
    if (tryClaimSeededItem({ item, index, entry }, context)) continue;
    const syncResult = enrichSyncEvidenceEntry(runId, entry);
    if (syncResult === null) {
      results.push(undefined);
      context.incrementPending();
      context.pendingPromises.push(
        context.scheduler.run(async () => {
          const result = await enrichAsyncEvidenceEntry(runId, entry, context.retries.pendingSignal);
          context.decrementPending();
          context.coordinator.recordAndPublish(index, result);
          context.coordinator.scheduleRefresh(index, entry, result);
          return result;
        }, context.retries.pendingSignal),
      );
      continue;
    }
    recordSyncPageEntry({ index, entry, syncResult }, context);
  }
}

function buildEvidenceCollectionResult(
  lastData: Record<string, unknown>,
  results: readonly (EnrichedEvidenceEntry | undefined)[],
  observedWatermarks?: ReadonlyMap<string, UploadEvidenceWatermark>,
  skipExcerptHydration?: boolean,
): EvidenceCollectionContract {
  const resolvedResults = results.filter(
    (result): result is EnrichedEvidenceEntry => result !== undefined,
  );
  const adapted = adaptEvidenceCollection({
    ...lastData,
    items: resolvedResults.map((result) => result.item),
  });
  if (skipExcerptHydration) {
    return { ...adapted, excerptHydrationSkipped: true };
  }
  const uploadMeta = collectUploadMetadata(resolvedResults, observedWatermarks);
  const withMetadata: EvidenceCollectionContract = {
    ...adapted,
    ...(uploadMeta.retryableIds.length > 0
      ? {
          hasRetryableExcerptErrors: true,
          retryableUploadEvidenceIds: uploadMeta.retryableIds,
        }
      : {}),
    ...(Object.keys(uploadMeta.monotonic).length > 0
      ? { uploadExcerptReceivedAt: uploadMeta.monotonic }
      : {}),
    ...(Object.keys(uploadMeta.wall).length > 0
      ? { uploadExcerptWallReceivedAt: uploadMeta.wall }
      : {}),
    ...(Object.keys(uploadMeta.retryMonotonic).length > 0
      ? { uploadExcerptRetryAt: uploadMeta.retryMonotonic }
      : {}),
    ...(Object.keys(uploadMeta.retryWall).length > 0
      ? { uploadExcerptWallRetryAt: uploadMeta.retryWall }
      : {}),
    ...(Object.keys(uploadMeta.watermarks).length > 0
      ? { uploadExcerptWatermarks: uploadMeta.watermarks }
      : {}),
  };
  return expireStaleUploadEvidence(withMetadata, captureUploadClock());
}

type EvidencePaginationState = Omit<
  EvidencePageProcessingContext,
  'pageClock' | 'pageArrivalClock' | 'pageDispatchSequence'
> & { signal?: AbortSignal };

type PaginationOutcome =
  | { kind: 'paged'; lastData: Record<string, unknown> }
  | { kind: 'non-paged'; contract: EvidenceCollectionContract };

function applyTerminalPurgesToContract(
  contract: EvidenceCollectionContract,
  runId: string,
  terminalPurgedIds: ReadonlySet<string>,
): EvidenceCollectionContract {
  if (terminalPurgedIds.size === 0) return contract;
  let changed = false;
  const items = contract.items.map((item) => {
    if (
      item.runId !== runId ||
      item.sourceType !== 'uploaded_document' ||
      !terminalPurgedIds.has(item.id)
    ) {
      return item;
    }
    changed = true;
    return {
      ...item,
      availability: 'unavailable' as const,
      rawAvailability: 'source_purged',
      excerpt: null,
    };
  });
  return changed ? { ...contract, items } : contract;
}

function mergeContractWatermarks(
  contract: EvidenceCollectionContract,
  observedWatermarks: ReadonlyMap<string, UploadEvidenceWatermark>,
): EvidenceCollectionContract {
  if (observedWatermarks.size === 0) return contract;
  const merged = new Map(Object.entries(contract.uploadExcerptWatermarks ?? {}));
  let changed = false;
  for (const item of contract.items) {
    if (item.sourceType !== 'uploaded_document') continue;
    if (mergeHigherWatermark(merged, item.id, observedWatermarks.get(item.id))) {
      changed = true;
    }
  }
  return changed ? { ...contract, uploadExcerptWatermarks: Object.fromEntries(merged) } : contract;
}

async function collectEvidencePages(state: EvidencePaginationState): Promise<PaginationOutcome> {
  let cursor: string | undefined;
  let lastData: Record<string, unknown> = {};
  for (let page = 0; page < MAX_COLLECTION_PAGES; page += 1) {
    const pageClock = captureUploadClock();
    const pageDispatchSequence = nextUploadDispatchSequence();
    const data = await fetchEvidencePage(state.runId, cursor, state.signal);
    const pageArrivalClock = captureUploadClock();
    if (!isRecord(data) || !Array.isArray(data.items)) {
      const sanitized = applyTerminalPurgesToContract(
        adaptEvidenceCollection(data),
        state.runId,
        state.terminalPurgedIds,
      );
      const stamped = mergeContractWatermarks(
        stampLiveUploadReceipts(sanitized, pageClock, pageDispatchSequence),
        state.observedWatermarks,
      );
      return {
        kind: 'non-paged',
        contract: expireStaleUploadEvidence(stamped, pageArrivalClock),
      };
    }
    lastData = data;
    processEvidencePageItems(data.items, {
      ...state,
      pageClock,
      pageArrivalClock,
      pageDispatchSequence,
    });
    if (data.has_more !== true || typeof data.next_cursor !== 'string') break;
    cursor = data.next_cursor;
  }
  return { kind: 'paged', lastData };
}

export interface FetchRunEvidenceOptions {
  onUploadUpdate?: (update: UploadEvidenceUpdate) => void;
  cachedEvidence?: EvidenceCollectionContract;
  skipExcerptHydration?: boolean;
}

function normalizeEvidenceFetchOptions(
  value: ((update: UploadEvidenceUpdate) => void) | FetchRunEvidenceOptions | undefined,
): FetchRunEvidenceOptions {
  if (value === undefined) return {};
  return typeof value === 'function' ? { onUploadUpdate: value } : value;
}

async function settleCompletedEvidenceRun(
  state: EvidencePaginationState,
  outcome: PaginationOutcome,
): Promise<EvidenceCollectionContract> {
  if (outcome.kind === 'non-paged') {
    state.retries.abort();
    state.retries.cleanup();
    void Promise.allSettled(state.pendingPromises);
    return outcome.contract;
  }
  if (state.pendingPromises.length > 0) await Promise.all(state.pendingPromises);
  state.retries.stopScheduling();
  if (!state.signal?.aborted && state.coordinator.inFlightRefreshes.size > 0) {
    await Promise.allSettled(Array.from(state.coordinator.inFlightRefreshes));
  }
  state.retries.cleanup();
  if (state.signal?.aborted) throw abortErrorForSignal(state.signal);
  const merged = state.results.map((result, index) => state.resolvedByIndex.get(index) ?? result);
  return buildEvidenceCollectionResult(
    outcome.lastData,
    merged,
    state.observedWatermarks,
    state.skipExcerptHydration,
  );
}

function createWatermarkRecorder(
  watermarks: Map<string, UploadEvidenceWatermark>,
): (evidenceId: string | null, entry: EnrichedEvidenceEntry) => void {
  return (evidenceId, entry) => {
    if (evidenceId === null || entry.dispatchedAt === undefined) return;
    mergeHigherWatermark(
      watermarks,
      evidenceId,
      buildWatermark(entry.dispatchedAt, entry.dispatchSequence),
    );
  };
}

function createEvidenceFetchSession(
  runId: string,
  signal: AbortSignal | undefined,
  options: FetchRunEvidenceOptions,
): { pageState: EvidencePaginationState; markPaginationDone: () => void } {
  const publish = options.onUploadUpdate
    ? (update: UploadEvidenceUpdate) => { if (!signal?.aborted) options.onUploadUpdate?.(update); }
    : undefined;
  const resolvedByIndex = new Map<number, EnrichedEvidenceEntry>();
  const { ids: terminalPurgedIds, watermarks: observedWatermarks } = collectCachedTerminalPurges(
    runId,
    options.cachedEvidence,
  );
  const recordObservedWatermark = createWatermarkRecorder(observedWatermarks);
  const { scheduler, release: releaseScheduler } = acquireRunExcerptScheduler(runId);
  const retries = createAbortLinkedRetryPool(signal, releaseScheduler);
  let paginationActive = true;
  let remainingPending = 0;
  const shared = { runId, scheduler, retries, recordObservedWatermark, publish };
  const coordinator = createUploadRefreshCoordinator({
    ...shared,
    resolvedByIndex,
    hasRemainingPending: () => paginationActive || remainingPending > 0,
  });
  const seeded = createSeededRetryTracker({ ...shared, coordinator });
  if (!options.skipExcerptHydration) {
    seeded.seed(options.cachedEvidence);
  }
  const pageState: EvidencePaginationState = {
    ...shared,
    signal,
    results: [],
    resolvedByIndex,
    pendingPromises: [],
    coordinator,
    seeded,
    terminalPurgedIds,
    observedWatermarks,
    incrementPending: () => { remainingPending += 1; },
    decrementPending: () => { remainingPending -= 1; },
    skipExcerptHydration: options.skipExcerptHydration,
  };
  return { pageState, markPaginationDone: () => { paginationActive = false; } };
}

export async function fetchRunEvidence(
  runId: string,
  signal?: AbortSignal,
  onUploadUpdateOrOptions?: ((update: UploadEvidenceUpdate) => void) | FetchRunEvidenceOptions,
): Promise<EvidenceCollectionContract> {
  const session = createEvidenceFetchSession(
    runId,
    signal,
    normalizeEvidenceFetchOptions(onUploadUpdateOrOptions),
  );
  const { pageState, markPaginationDone } = session;
  try {
    const outcome = await collectEvidencePages(pageState);
    markPaginationDone();
    return await settleCompletedEvidenceRun(pageState, outcome);
  } catch (error) {
    pageState.retries.stopForError(pageState.coordinator.inFlightRefreshes);
    void Promise.allSettled(pageState.pendingPromises);
    throw error;
  }
}

export const fetchRunArtifacts = (runId: string, signal?: AbortSignal) =>
  fetchRunCollection(runId, 'artifacts', adaptArtifactCollection, signal);
export const fetchRunEvaluations = (runId: string, signal?: AbortSignal) =>
  fetchRunCollection(runId, 'evaluations', adaptEvaluationCollection, signal);

function lifecycleIsActive(status: LifecycleState): boolean {
  return status === 'pending' || status === 'running' || status === 'cancelling';
}

export function runRefetchInterval(
  contract: ResourceContract<Run> | undefined,
  failureCount: number,
): number | false {
  if (failureCount >= MAX_POLL_FAILURES || contract?.value === null || !contract?.value) {
    return false;
  }
  return lifecycleIsActive(contract.value.status) ? ACTIVE_POLL_INTERVAL_MS : false;
}

export function subresourceRefetchInterval(
  runStatus: LifecycleState | undefined,
  failureCount: number,
): number | false {
  if (failureCount >= MAX_POLL_FAILURES || runStatus === undefined) return false;
  return lifecycleIsActive(runStatus) ? ACTIVE_POLL_INTERVAL_MS : false;
}

export function isEvaluationDeliveryEligibleStatus(
  runStatus: LifecycleState | undefined,
): boolean {
  return runStatus === 'completed' || runStatus === 'completed-with-warnings';
}

function isPendingEvaluationDelivery(
  evalDeliveryState: EvaluationDeliveryState | null | undefined,
  hasPendingEvaluations: boolean | undefined,
): boolean {
  return (
    evalDeliveryState === 'queued' ||
    ((evalDeliveryState === undefined || evalDeliveryState === null) &&
      hasPendingEvaluations === true)
  );
}

export function needsTerminalEvaluationReconciliation(params: {
  runStatus?: LifecycleState;
  runDeliveryState?: EvaluationDeliveryState | null;
  evalDeliveryState?: EvaluationDeliveryState | null;
  hasPendingEvaluations?: boolean;
  evaluationsConfirmedTerminal?: boolean;
  runUpdatedAt?: number;
  evaluationsUpdatedAt?: number;
}): boolean {
  if (!isEvaluationDeliveryEligibleStatus(params.runStatus)) {
    return false;
  }
  if (params.evaluationsConfirmedTerminal === false) {
    return true;
  }
  if (
    params.evaluationsConfirmedTerminal !== true &&
    params.evalDeliveryState === 'disabled' &&
    (params.runDeliveryState === 'completed' || params.runDeliveryState === 'failed')
  ) {
    return true;
  }
  if (!isPendingEvaluationDelivery(params.evalDeliveryState, params.hasPendingEvaluations)) {
    return false;
  }
  const runReportsSettled =
    params.runDeliveryState !== undefined &&
    params.runDeliveryState !== null &&
    params.runDeliveryState !== 'queued';
  if (!runReportsSettled) {
    return false;
  }
  const evalRefetchedStrictlyAfterRun =
    params.runUpdatedAt !== undefined &&
    params.evaluationsUpdatedAt !== undefined &&
    params.evaluationsUpdatedAt > params.runUpdatedAt;
  return !evalRefetchedStrictlyAfterRun;
}

export function resolveEvaluationDeliveryState(
  runDeliveryState: EvaluationDeliveryState | null | undefined,
  evalDeliveryState: EvaluationDeliveryState | null | undefined,
  options?: {
    runStatus?: LifecycleState;
    runIsTerminal?: boolean;
    evaluationsConfirmedTerminal?: boolean;
    runUpdatedAt?: number;
    evaluationsUpdatedAt?: number;
  },
): EvaluationDeliveryState | null {
  if (options?.runStatus !== undefined && !isEvaluationDeliveryEligibleStatus(options.runStatus)) {
    return null;
  }
  const staleQueuedBehindSettledRun =
    options?.runIsTerminal === true &&
    evalDeliveryState === 'queued' &&
    runDeliveryState !== undefined &&
    runDeliveryState !== null &&
    runDeliveryState !== 'queued' &&
    (options.runUpdatedAt === undefined ||
      options.evaluationsUpdatedAt === undefined ||
      options.runUpdatedAt >= options.evaluationsUpdatedAt);
  if (staleQueuedBehindSettledRun) {
    return 'queued';
  }
  const evalFromPreTerminalPhase =
    options?.runIsTerminal === true && options.evaluationsConfirmedTerminal === false;
  const runIsNewer =
    options?.runUpdatedAt !== undefined &&
    options.evaluationsUpdatedAt !== undefined &&
    options.runUpdatedAt > options.evaluationsUpdatedAt;
  if (evalFromPreTerminalPhase || runIsNewer) {
    return runDeliveryState ?? evalDeliveryState ?? null;
  }
  return evalDeliveryState ?? runDeliveryState ?? null;
}

export function resolveEvaluationConfirmedTerminal(
  statusBefore: LifecycleState | undefined,
  statusAfter: LifecycleState | undefined,
): boolean | undefined {
  if (statusBefore !== undefined) {
    return lifecycleSemantics[statusBefore].isTerminal;
  }
  if (statusAfter !== undefined && !lifecycleSemantics[statusAfter].isTerminal) {
    return false;
  }
  return undefined;
}

export function shouldRefetchEvaluationsOnMount(
  data: EvaluationCollectionContract | undefined,
): boolean | 'always' {
  if (!data) return true;
  if (
    data.confirmedTerminal === false ||
    isPendingEvaluationDelivery(data.evaluationDeliveryState, data.hasPendingEvaluations)
  ) {
    return 'always';
  }
  return true;
}

export function shouldPollPostTerminalEvaluation(params: {
  runStatus?: LifecycleState;
  deliveryState?: EvaluationDeliveryState | null;
  hasPendingEvaluations?: boolean;
}): boolean {
  if (!isEvaluationDeliveryEligibleStatus(params.runStatus)) return false;
  if (params.deliveryState === 'disabled') return false;
  if (params.deliveryState !== undefined && params.deliveryState !== null) {
    return params.deliveryState === 'queued';
  }
  return params.hasPendingEvaluations === true;
}

export function postTerminalEvalNextDelayMs(params: {
  awaitingPostTerminalEval: boolean;
  roundsCompleted: number;
  elapsedMs: number;
  failureCount?: number;
}): number | false {
  if (
    !params.awaitingPostTerminalEval ||
    (params.failureCount ?? 0) >= MAX_POLL_FAILURES ||
    params.roundsCompleted >= POST_TERMINAL_EVAL_MAX_ROUNDS ||
    params.elapsedMs >= POST_TERMINAL_EVAL_WINDOW_MS
  ) {
    return false;
  }
  return Math.max(
    1,
    Math.min(
      POST_TERMINAL_EVAL_POLL_INTERVAL_MS,
      POST_TERMINAL_EVAL_WINDOW_MS - params.elapsedMs,
    ),
  );
}

function isLiveUploadExcerpt(item: Evidence): boolean {
  return (
    item.sourceType === 'uploaded_document' &&
    (item.availability === 'available' || item.excerpt !== null)
  );
}

function hasLiveUploadExcerpt(contract: EvidenceCollectionContract | undefined): boolean {
  return contract?.items.some(isLiveUploadExcerpt) ?? false;
}

function hasUploadEvidence(contract: EvidenceCollectionContract | undefined): boolean {
  return contract?.items.some((item) => item.sourceType === 'uploaded_document') ?? false;
}

function resolveReceiptTimestamp(
  receipts: Readonly<Record<string, number>> | undefined,
  evidenceId: string,
  fallbackReceivedAt?: number,
): number | undefined {
  const recorded = receipts?.[evidenceId];
  if (recorded !== undefined) return recorded;
  return fallbackReceivedAt !== undefined &&
    Number.isFinite(fallbackReceivedAt) &&
    fallbackReceivedAt >= 0
    ? fallbackReceivedAt
    : undefined;
}

function earliestReceiptDeadline(
  contract: EvidenceCollectionContract | undefined,
  receipts: Readonly<Record<string, number>> | undefined,
  fallbackReceivedAt?: number,
): number | null {
  if (contract === undefined) return null;
  let earliest: number | null = null;
  for (const item of contract.items) {
    if (!isLiveUploadExcerpt(item)) continue;
    const receivedAt = resolveReceiptTimestamp(receipts, item.id, fallbackReceivedAt);
    if (receivedAt === undefined) continue;
    const deadline = receivedAt + UPLOAD_EVIDENCE_FRESHNESS_TTL_MS;
    if (earliest === null || deadline < earliest) earliest = deadline;
  }
  return earliest;
}

export function nextUploadEvidenceDeadline(
  contract: EvidenceCollectionContract | undefined,
  fallbackReceivedAt?: number,
): number | null {
  return earliestReceiptDeadline(
    contract,
    contract?.uploadExcerptReceivedAt,
    fallbackReceivedAt,
  );
}

export function nextUploadEvidenceRemainingMs(
  contract: EvidenceCollectionContract | undefined,
  now: UploadClockReading,
  fallback?: UploadReceiptFallback,
): number | null {
  const monoDeadline = nextUploadEvidenceDeadline(contract, fallback?.monotonicMs);
  const wallDeadline =
    now.wallMs === undefined
      ? null
      : earliestReceiptDeadline(
          contract,
          contract?.uploadExcerptWallReceivedAt,
          fallback?.wallMs,
        );
  const monoRemaining = monoDeadline === null ? null : monoDeadline - now.monotonicMs;
  const wallRemaining =
    wallDeadline === null || now.wallMs === undefined ? null : wallDeadline - now.wallMs;
  if (monoRemaining === null) return wallRemaining;
  if (wallRemaining === null) return monoRemaining;
  return Math.min(monoRemaining, wallRemaining);
}

function isExpiredAt(
  receipt: { monotonicMs?: number; wallMs?: number },
  now: { monotonicMs?: number; wallMs?: number },
): boolean {
  if (now.monotonicMs === undefined) return true;
  if (
    receipt.monotonicMs === undefined ||
    now.monotonicMs - receipt.monotonicMs >= UPLOAD_EVIDENCE_FRESHNESS_TTL_MS
  ) {
    return true;
  }
  return (
    receipt.wallMs !== undefined &&
    now.wallMs !== undefined &&
    now.wallMs - receipt.wallMs >= UPLOAD_EVIDENCE_FRESHNESS_TTL_MS
  );
}

function withUploadReceipts(
  contract: EvidenceCollectionContract,
  nextReceipts: Record<string, number>,
  nextWallReceipts: Record<string, number>,
): EvidenceCollectionContract {
  const next: EvidenceCollectionContract = { ...contract };
  if (Object.keys(nextReceipts).length > 0) next.uploadExcerptReceivedAt = nextReceipts;
  else delete next.uploadExcerptReceivedAt;
  if (Object.keys(nextWallReceipts).length > 0) next.uploadExcerptWallReceivedAt = nextWallReceipts;
  else delete next.uploadExcerptWallReceivedAt;
  return next;
}

function evaluateUploadItemExpiry(
  item: Evidence,
  contract: EvidenceCollectionContract,
  timing: { clock: { monotonicMs?: number; wallMs?: number }; fallback: UploadReceiptFallback },
): { item: Evidence; expired: boolean; monotonicMs?: number; wallMs?: number } {
  if (!isLiveUploadExcerpt(item)) return { item, expired: false };
  const monotonicMs = resolveReceiptTimestamp(
    contract.uploadExcerptReceivedAt,
    item.id,
    timing.fallback.monotonicMs,
  );
  const wallMs = resolveReceiptTimestamp(
    contract.uploadExcerptWallReceivedAt,
    item.id,
    timing.fallback.wallMs,
  );
  if (isExpiredAt({ monotonicMs, wallMs }, timing.clock)) {
    return {
      item: { ...item, availability: 'unavailable' as const, excerpt: null },
      expired: true,
    };
  }
  return { item, expired: false, monotonicMs, wallMs };
}

function mergeExpiredRetryTimestamps(
  existing: Readonly<Record<string, number>> | undefined,
  expiredIds: readonly string[],
  stamp: number | undefined,
): Record<string, number> | undefined {
  const merged: Record<string, number> = { ...existing };
  if (stamp !== undefined) {
    for (const id of expiredIds) merged[id] = stamp;
  }
  return Object.keys(merged).length > 0 ? merged : undefined;
}

function evaluateExpiryBatch(
  contract: EvidenceCollectionContract,
  timing: { clock: { monotonicMs?: number; wallMs?: number }; fallback: UploadReceiptFallback },
): {
  expiredIds: string[];
  nextReceipts: Record<string, number>;
  nextWallReceipts: Record<string, number>;
  nextItems: Evidence[];
} {
  const expiredIds: string[] = [];
  const nextReceipts: Record<string, number> = {};
  const nextWallReceipts: Record<string, number> = {};
  const nextItems: Evidence[] = [];
  for (const item of contract.items) {
    const evaluated = evaluateUploadItemExpiry(item, contract, timing);
    nextItems.push(evaluated.item);
    if (evaluated.expired) {
      expiredIds.push(item.id);
      continue;
    }
    if (evaluated.monotonicMs !== undefined) nextReceipts[item.id] = evaluated.monotonicMs;
    if (evaluated.wallMs !== undefined) nextWallReceipts[item.id] = evaluated.wallMs;
  }
  return { expiredIds, nextReceipts, nextWallReceipts, nextItems };
}

export function expireStaleUploadEvidence(
  contract: EvidenceCollectionContract,
  now?: number | UploadClockReading,
  fallback?: number | UploadReceiptFallback,
): EvidenceCollectionContract {
  if (!hasLiveUploadExcerpt(contract)) return contract;
  const timing = {
    clock: normalizeClockReading(now),
    fallback: normalizeReceiptFallback(fallback),
  };
  const { expiredIds, nextReceipts, nextWallReceipts, nextItems } = evaluateExpiryBatch(
    contract,
    timing,
  );
  if (expiredIds.length === 0) return contract;
  const nextRetryAt = mergeExpiredRetryTimestamps(
    contract.uploadExcerptRetryAt,
    expiredIds,
    timing.clock.monotonicMs,
  );
  const nextWallRetryAt = mergeExpiredRetryTimestamps(
    contract.uploadExcerptWallRetryAt,
    expiredIds,
    timing.clock.wallMs,
  );
  return withUploadReceipts(
    {
      ...contract,
      hasRetryableExcerptErrors: true,
      retryableUploadEvidenceIds: Array.from(
        new Set([...(contract.retryableUploadEvidenceIds ?? []), ...expiredIds]),
      ),
      ...(nextRetryAt ? { uploadExcerptRetryAt: nextRetryAt } : {}),
      ...(nextWallRetryAt ? { uploadExcerptWallRetryAt: nextWallRetryAt } : {}),
      items: nextItems,
    },
    nextReceipts,
    nextWallReceipts,
  );
}

function isExplicitSourcePurged(item: Evidence): boolean {
  return (
    item.sourceType === 'uploaded_document' &&
    item.availability === 'unavailable' &&
    item.rawAvailability === 'source_purged' &&
    item.excerpt === null
  );
}

interface UploadVersion {
  isLive: boolean;
  isExplicitSourcePurged?: boolean;
  dispatchedAt: number | null;
  sequence?: number;
}

function isOlderDispatchedAt(existing: UploadVersion, incoming: UploadVersion): boolean {
  return (
    existing.dispatchedAt !== null &&
    incoming.dispatchedAt !== null &&
    incoming.dispatchedAt < existing.dispatchedAt
  );
}

function rejectBySequence(existing: UploadVersion, incoming: UploadVersion): boolean | null {
  if (existing.sequence === undefined || incoming.sequence === undefined) return null;
  if (incoming.sequence < existing.sequence) return true;
  if (incoming.sequence > existing.sequence) return isOlderDispatchedAt(existing, incoming);
  return !existing.isLive && incoming.isLive;
}

function rejectByExplicitPurge(existing: UploadVersion, incoming: UploadVersion): boolean | null {
  if (existing.isExplicitSourcePurged && !incoming.isExplicitSourcePurged) return true;
  if (!existing.isExplicitSourcePurged && incoming.isExplicitSourcePurged) return false;
  return null;
}

function rejectByDispatchedAt(existing: UploadVersion, incoming: UploadVersion): boolean {
  if (isOlderDispatchedAt(existing, incoming)) return true;
  if (existing.dispatchedAt !== null && incoming.dispatchedAt === existing.dispatchedAt) {
    return !existing.isLive && incoming.isLive;
  }
  return false;
}

function shouldRejectUploadUpdate(existing: UploadVersion, incoming: UploadVersion): boolean {
  const purgeDecision = rejectByExplicitPurge(existing, incoming);
  if (purgeDecision !== null) return purgeDecision;
  if (existing.dispatchedAt === null && existing.sequence === undefined) return false;
  if (incoming.dispatchedAt === null && incoming.sequence === undefined) {
    return !existing.isLive && incoming.isLive;
  }
  return rejectBySequence(existing, incoming) ?? rejectByDispatchedAt(existing, incoming);
}

function readExistingUploadVersion(
  contract: EvidenceCollectionContract,
  item: Evidence,
): UploadVersion {
  const watermark = contract.uploadExcerptWatermarks?.[item.id];
  return {
    isLive: isLiveUploadExcerpt(item),
    isExplicitSourcePurged: isExplicitSourcePurged(item),
    dispatchedAt: watermark?.dispatchedAt ?? contract.uploadExcerptReceivedAt?.[item.id] ?? null,
    sequence: watermark?.sequence,
  };
}

function isWatermarkStrictlyNewer(
  existing: UploadEvidenceWatermark | undefined,
  candidate: UploadEvidenceWatermark,
): boolean {
  if (existing === undefined) return true;
  if (candidate.sequence !== undefined && existing.sequence !== undefined) {
    return (
      candidate.sequence > existing.sequence ||
      (candidate.sequence === existing.sequence && candidate.dispatchedAt > existing.dispatchedAt)
    );
  }
  if (candidate.dispatchedAt > existing.dispatchedAt) return true;
  return (
    candidate.dispatchedAt === existing.dispatchedAt &&
    existing.sequence === undefined &&
    candidate.sequence !== undefined
  );
}

function updateUploadReceipts(
  existing: Readonly<Record<string, number>> | undefined,
  evidenceId: string,
  nextReceipt: number | null,
): Record<string, number> | undefined {
  const nextReceipts: Record<string, number> = {};
  if (existing !== undefined) {
    for (const [id, timestamp] of Object.entries(existing)) {
      if (id !== evidenceId) nextReceipts[id] = timestamp;
    }
  }
  if (nextReceipt !== null) {
    nextReceipts[evidenceId] = nextReceipt;
  }
  return Object.keys(nextReceipts).length > 0 ? nextReceipts : undefined;
}

function updateUploadWatermarks(
  existing: Readonly<Record<string, UploadEvidenceWatermark>> | undefined,
  entry: {
    evidenceId: string;
    dispatchedAt: number | null;
    sequence?: number;
    priorDispatchedAt?: number | null;
  },
): Record<string, UploadEvidenceWatermark> | undefined {
  const nextWatermarks: Record<string, UploadEvidenceWatermark> = existing ? { ...existing } : {};
  let current = nextWatermarks[entry.evidenceId];
  if (current === undefined && entry.priorDispatchedAt !== undefined && entry.priorDispatchedAt !== null) {
    current = buildWatermark(entry.priorDispatchedAt);
    nextWatermarks[entry.evidenceId] = current;
  }
  if (entry.dispatchedAt !== null) {
    const candidate = buildWatermark(entry.dispatchedAt, entry.sequence);
    if (isWatermarkStrictlyNewer(current, candidate)) {
      nextWatermarks[entry.evidenceId] = candidate;
    }
  }
  return Object.keys(nextWatermarks).length > 0 ? nextWatermarks : undefined;
}

interface RetryableStatePatch {
  hasRetryableExcerptErrors?: boolean;
  retryableUploadEvidenceIds?: readonly string[];
}

function resolveTrackedRetryableState(
  previousIds: readonly string[],
  evidenceId: string,
  retryable: boolean,
): RetryableStatePatch {
  const ids = new Set(previousIds);
  if (retryable) ids.add(evidenceId);
  else ids.delete(evidenceId);
  return ids.size > 0
    ? { hasRetryableExcerptErrors: true, retryableUploadEvidenceIds: Array.from(ids) }
    : {};
}

function resolveRetryableState(
  previous: EvidenceCollectionContract,
  update: { evidenceId: string; retryable: boolean; nextItems: readonly Evidence[] },
): RetryableStatePatch {
  const { evidenceId, retryable, nextItems } = update;
  if (previous.retryableUploadEvidenceIds !== undefined) {
    return resolveTrackedRetryableState(previous.retryableUploadEvidenceIds, evidenceId, retryable);
  }
  if (retryable) {
    return { hasRetryableExcerptErrors: true, retryableUploadEvidenceIds: [evidenceId] };
  }
  if (previous.hasRetryableExcerptErrors !== true) return {};
  const hasOtherNonLiveUpload = nextItems.some(
    (item) =>
      item.id !== evidenceId &&
      item.sourceType === 'uploaded_document' &&
      !isLiveUploadExcerpt(item),
  );
  return hasOtherNonLiveUpload ? { hasRetryableExcerptErrors: true } : {};
}

function buildUpdatedEvidenceContract(
  contract: EvidenceCollectionContract,
  parts: {
    items: Evidence[];
    receipts: Record<string, number> | undefined;
    wallReceipts: Record<string, number> | undefined;
    retryReceipts: Record<string, number> | undefined;
    wallRetryReceipts: Record<string, number> | undefined;
    watermarks: Record<string, UploadEvidenceWatermark> | undefined;
    retryableState: RetryableStatePatch;
  },
): EvidenceCollectionContract {
  const base: EvidenceCollectionContract = {
    items: parts.items,
    presentation: contract.presentation,
    ...(contract.hasMore ? { hasMore: true, nextCursor: contract.nextCursor ?? null } : {}),
  };
  return {
    ...base,
    ...(parts.retryableState.hasRetryableExcerptErrors ? { hasRetryableExcerptErrors: true } : {}),
    ...(parts.retryableState.retryableUploadEvidenceIds
      ? { retryableUploadEvidenceIds: parts.retryableState.retryableUploadEvidenceIds }
      : {}),
    ...(parts.receipts ? { uploadExcerptReceivedAt: parts.receipts } : {}),
    ...(parts.wallReceipts ? { uploadExcerptWallReceivedAt: parts.wallReceipts } : {}),
    ...(parts.retryReceipts ? { uploadExcerptRetryAt: parts.retryReceipts } : {}),
    ...(parts.wallRetryReceipts ? { uploadExcerptWallRetryAt: parts.wallRetryReceipts } : {}),
    ...(parts.watermarks ? { uploadExcerptWatermarks: parts.watermarks } : {}),
  };
}

export function applyUploadEvidenceUpdate(
  contract: EvidenceCollectionContract,
  update: UploadEvidenceUpdate,
  now: number | UploadClockReading = captureUploadClock(),
): EvidenceCollectionContract {
  const itemIndex = contract.items.findIndex((item) => item.id === update.evidence.id);
  const existingItem = itemIndex === -1 ? undefined : contract.items[itemIndex];
  if (existingItem === undefined) return contract;

  const isLive = isLiveUploadExcerpt(update.evidence);
  const nextReceipt = isLive ? update.receivedAt : null;
  const updateTimestamp = update.dispatchedAt ?? nextReceipt;
  const existingVersion = readExistingUploadVersion(contract, existingItem);
  if (
    shouldRejectUploadUpdate(existingVersion, {
      isLive,
      isExplicitSourcePurged: isExplicitSourcePurged(update.evidence),
      dispatchedAt: updateTimestamp,
      sequence: update.dispatchSequence,
    })
  ) {
    return contract;
  }

  const nextItems = contract.items.slice();
  nextItems[itemIndex] = update.evidence;
  const id = update.evidence.id;
  const nextWall = isLive ? (update.wallReceivedAt ?? null) : null;
  const nextRetry = update.retryable ? (update.retryAt ?? update.dispatchedAt ?? null) : null;
  const nextWallRetry = update.retryable
    ? (update.wallRetryAt ?? update.wallReceivedAt ?? null)
    : null;
  const next = buildUpdatedEvidenceContract(contract, {
    items: nextItems,
    receipts: updateUploadReceipts(contract.uploadExcerptReceivedAt, id, nextReceipt),
    wallReceipts: updateUploadReceipts(contract.uploadExcerptWallReceivedAt, id, nextWall),
    retryReceipts: updateUploadReceipts(contract.uploadExcerptRetryAt, id, nextRetry),
    wallRetryReceipts: updateUploadReceipts(contract.uploadExcerptWallRetryAt, id, nextWallRetry),
    watermarks: updateUploadWatermarks(contract.uploadExcerptWatermarks, {
      evidenceId: id,
      dispatchedAt: updateTimestamp,
      sequence: update.dispatchSequence,
      priorDispatchedAt: existingVersion.dispatchedAt,
    }),
    retryableState: resolveRetryableState(contract, {
      evidenceId: id,
      retryable: update.retryable,
      nextItems,
    }),
  });
  return expireStaleUploadEvidence(next, now);
}

function isEvidenceIdRetryable(contract: EvidenceCollectionContract, evidenceId: string): boolean {
  if (contract.retryableUploadEvidenceIds !== undefined) {
    return contract.retryableUploadEvidenceIds.includes(evidenceId);
  }
  return contract.hasRetryableExcerptErrors === true;
}

function shouldKeepPriorUploadItem(
  previous: EvidenceCollectionContract,
  next: EvidenceCollectionContract,
  pair: { prior: Evidence | undefined; item: Evidence },
): pair is { prior: Evidence; item: Evidence } {
  const { prior, item } = pair;
  if (
    item.sourceType !== 'uploaded_document' ||
    prior === undefined ||
    prior.runId !== item.runId ||
    prior.sourceType !== 'uploaded_document'
  ) {
    return false;
  }
  return shouldRejectUploadUpdate(
    readExistingUploadVersion(previous, prior),
    readExistingUploadVersion(next, item),
  );
}

interface ReconcileAccumulator {
  receipts: Map<string, number>;
  wallReceipts: Map<string, number>;
  retryReceipts: Map<string, number>;
  wallRetryReceipts: Map<string, number>;
  watermarks: Map<string, UploadEvidenceWatermark>;
  retryableIds: Set<string>;
}

function syncMapEntry<V>(map: Map<string, V>, key: string, value: V | undefined): void {
  if (value === undefined) map.delete(key);
  else map.set(key, value);
}

function readItemWatermark(
  contract: EvidenceCollectionContract,
  item: Evidence,
): UploadEvidenceWatermark | undefined {
  const watermark = contract.uploadExcerptWatermarks?.[item.id];
  if (watermark !== undefined) return watermark;
  const receivedAt = contract.uploadExcerptReceivedAt?.[item.id];
  return receivedAt === undefined ? undefined : buildWatermark(receivedAt);
}

function mergeHigherWatermark(
  watermarks: Map<string, UploadEvidenceWatermark>,
  evidenceId: string,
  candidate: UploadEvidenceWatermark | undefined,
): boolean {
  if (candidate === undefined) return false;
  if (!isWatermarkStrictlyNewer(watermarks.get(evidenceId), candidate)) return false;
  watermarks.set(evidenceId, candidate);
  return true;
}

function copyPriorUploadMetadata(
  previous: EvidenceCollectionContract,
  prior: Evidence,
  acc: ReconcileAccumulator,
): boolean {
  const isLive = isLiveUploadExcerpt(prior);
  syncMapEntry(acc.receipts, prior.id, isLive ? previous.uploadExcerptReceivedAt?.[prior.id] : undefined);
  syncMapEntry(
    acc.wallReceipts,
    prior.id,
    isLive ? previous.uploadExcerptWallReceivedAt?.[prior.id] : undefined,
  );
  mergeHigherWatermark(acc.watermarks, prior.id, readItemWatermark(previous, prior));
  if (isEvidenceIdRetryable(previous, prior.id)) {
    acc.retryableIds.add(prior.id);
    syncMapEntry(acc.retryReceipts, prior.id, previous.uploadExcerptRetryAt?.[prior.id]);
    syncMapEntry(acc.wallRetryReceipts, prior.id, previous.uploadExcerptWallRetryAt?.[prior.id]);
    return false;
  }
  acc.retryableIds.delete(prior.id);
  acc.retryReceipts.delete(prior.id);
  acc.wallRetryReceipts.delete(prior.id);
  return true;
}

function finalizeReconciledRetryableState(
  retryableIds: ReadonlySet<string>,
  hasRetryableTracking: boolean,
  next: EvidenceCollectionContract,
): RetryableStatePatch {
  if (retryableIds.size > 0) {
    return {
      hasRetryableExcerptErrors: true,
      retryableUploadEvidenceIds: Array.from(retryableIds),
    };
  }
  if (!hasRetryableTracking && next.hasRetryableExcerptErrors === true) {
    return { hasRetryableExcerptErrors: true };
  }
  return {};
}

function isSameRunUploadPair(prior: Evidence | undefined, item: Evidence): prior is Evidence {
  return (
    prior !== undefined &&
    prior.runId === item.runId &&
    item.sourceType === 'uploaded_document' &&
    prior.sourceType === 'uploaded_document'
  );
}

export function reconcileEvidenceCollection(
  previous: EvidenceCollectionContract | undefined,
  next: EvidenceCollectionContract,
): EvidenceCollectionContract {
  if (previous === undefined || previous === next) return next;
  const previousById = new Map(previous.items.map((item) => [item.id, item]));
  const acc: ReconcileAccumulator = {
    receipts: new Map(Object.entries(next.uploadExcerptReceivedAt ?? {})),
    wallReceipts: new Map(Object.entries(next.uploadExcerptWallReceivedAt ?? {})),
    retryReceipts: new Map(Object.entries(next.uploadExcerptRetryAt ?? {})),
    wallRetryReceipts: new Map(Object.entries(next.uploadExcerptWallRetryAt ?? {})),
    watermarks: new Map(Object.entries(next.uploadExcerptWatermarks ?? {})),
    retryableIds: new Set(next.retryableUploadEvidenceIds ?? []),
  };
  let hasRetryableTracking =
    next.retryableUploadEvidenceIds !== undefined ||
    previous.retryableUploadEvidenceIds !== undefined;
  let reconciledAny = false;
  const items = next.items.map((item) => {
    const pair = { prior: previousById.get(item.id), item };
    if (!shouldKeepPriorUploadItem(previous, next, pair)) {
      if (
        isSameRunUploadPair(pair.prior, item) &&
        mergeHigherWatermark(acc.watermarks, item.id, readItemWatermark(previous, pair.prior))
      ) {
        reconciledAny = true;
      }
      return item;
    }
    reconciledAny = true;
    if (copyPriorUploadMetadata(previous, pair.prior, acc)) hasRetryableTracking = true;
    return pair.prior;
  });
  if (!reconciledAny) return next;
  return buildUpdatedEvidenceContract(next, {
    items,
    receipts: acc.receipts.size > 0 ? Object.fromEntries(acc.receipts) : undefined,
    wallReceipts: acc.wallReceipts.size > 0 ? Object.fromEntries(acc.wallReceipts) : undefined,
    retryReceipts: acc.retryReceipts.size > 0 ? Object.fromEntries(acc.retryReceipts) : undefined,
    wallRetryReceipts:
      acc.wallRetryReceipts.size > 0 ? Object.fromEntries(acc.wallRetryReceipts) : undefined,
    watermarks: acc.watermarks.size > 0 ? Object.fromEntries(acc.watermarks) : undefined,
    retryableState: finalizeReconciledRetryableState(acc.retryableIds, hasRetryableTracking, next),
  });
}

function minNullable(a: number | null, b: number | null): number | null {
  if (a === null) return b;
  if (b === null) return a;
  return Math.min(a, b);
}

function remainingFromReceiptPair(
  monoReceipt: number | undefined,
  wallReceipt: number | undefined,
  clock: { monotonicMs?: number; wallMs?: number },
): number | null {
  const monoRemaining =
    monoReceipt === undefined || clock.monotonicMs === undefined
      ? null
      : monoReceipt + UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS - clock.monotonicMs;
  const wallRemaining =
    wallReceipt === undefined || clock.wallMs === undefined
      ? null
      : wallReceipt + UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS - clock.wallMs;
  return minNullable(monoRemaining, wallRemaining);
}

function itemRevalidationRemainingMs(
  item: Evidence,
  contract: EvidenceCollectionContract,
  clock: { monotonicMs?: number; wallMs?: number },
): number | null {
  if (item.sourceType !== 'uploaded_document') return null;
  const liveRemaining = isLiveUploadExcerpt(item)
    ? remainingFromReceiptPair(
        contract.uploadExcerptReceivedAt?.[item.id],
        contract.uploadExcerptWallReceivedAt?.[item.id],
        clock,
      )
    : null;
  const retryRemaining = isEvidenceIdRetryable(contract, item.id)
    ? remainingFromReceiptPair(
        contract.uploadExcerptRetryAt?.[item.id],
        contract.uploadExcerptWallRetryAt?.[item.id],
        clock,
      )
    : null;
  return minNullable(liveRemaining, retryRemaining);
}

function earliestRevalidationRemainingMs(
  contract: EvidenceCollectionContract,
  clock: { monotonicMs?: number; wallMs?: number },
): number | null {
  let earliest: number | null = null;
  for (const item of contract.items) {
    const remaining = itemRevalidationRemainingMs(item, contract, clock);
    if (remaining !== null && (earliest === null || remaining < earliest)) {
      earliest = remaining;
    }
  }
  return earliest;
}

export interface EvidenceRefetchOptions {
  failureCount: number;
  now?: number | UploadClockReading;
}

function uploadRefetchDelayMs(
  contract: EvidenceCollectionContract,
  now: number | UploadClockReading | undefined,
): number {
  const hasReceipts =
    contract.uploadExcerptReceivedAt !== undefined ||
    contract.uploadExcerptWallReceivedAt !== undefined ||
    contract.uploadExcerptRetryAt !== undefined ||
    contract.uploadExcerptWallRetryAt !== undefined;
  if (!hasReceipts) return UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS;
  const clock = now === undefined ? captureUploadClock() : normalizeClockReading(now);
  const remaining = earliestRevalidationRemainingMs(contract, clock);
  if (remaining === null) return UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS;
  return Math.max(1, Math.min(UPLOAD_EVIDENCE_REVALIDATE_INTERVAL_MS, Math.ceil(remaining)));
}

export function evidenceRefetchInterval(
  runStatus: LifecycleState | undefined,
  contract: EvidenceCollectionContract | undefined,
  failureCountOrOptions: number | EvidenceRefetchOptions,
): number | false {
  const failureCount =
    typeof failureCountOrOptions === 'number'
      ? failureCountOrOptions
      : failureCountOrOptions.failureCount;
  const now = typeof failureCountOrOptions === 'number' ? undefined : failureCountOrOptions.now;
  if (failureCount >= MAX_POLL_FAILURES) return false;
  const activeInterval = subresourceRefetchInterval(runStatus, failureCount);
  if (activeInterval !== false) return activeInterval;
  if (
    contract !== undefined &&
    (hasLiveUploadExcerpt(contract) ||
      (contract.hasRetryableExcerptErrors === true && hasUploadEvidence(contract)))
  ) {
    return uploadRefetchDelayMs(contract, now);
  }
  return false;
}

export function runsRefetchInterval(
  contract: CollectionContract<Run> | undefined,
  failureCount: number,
): number | false {
  if (
    failureCount >= MAX_POLL_FAILURES ||
    contract === undefined ||
    contract.items.every((run) => !lifecycleIsActive(run.status))
  ) {
    return false;
  }
  return ACTIVE_POLL_INTERVAL_MS;
}

export function reconcileRunCollection(
  previous: CollectionContract<RunRecord> | undefined,
  next: CollectionContract<RunRecord>,
): CollectionContract<RunRecord> {
  if (previous === undefined) return next;
  const previousById = new Map(previous.items.map((run) => [run.id, run]));
  return {
    ...next,
    items: next.items.map((run) => {
      const prior = previousById.get(run.id);
      return prior &&
        lifecycleSemantics[prior.status].isTerminal &&
        lifecycleIsActive(run.status)
        ? prior
        : run;
    }),
  };
}

export function useRuns(filters: RunListFilters = {}) {
  return useQuery<CollectionContract<RunRecord>>({
    queryKey: runKeys.list(filters),
    queryFn: () => fetchRuns(filters),
    staleTime: 10_000,
    retry: 2,
    refetchInterval: (query) =>
      runsRefetchInterval(query.state.data, query.state.fetchFailureCount),
    refetchIntervalInBackground: false,
    structuralSharing: (previous, next) =>
      reconcileRunCollection(
        previous as CollectionContract<RunRecord> | undefined,
        next as CollectionContract<RunRecord>,
      ),
  });
}

export function useRun(runId: string) {
  return useQuery({
    queryKey: runKeys.detail(runId),
    queryFn: () => fetchRun(runId),
    enabled: runId.length > 0,
    staleTime: 1_000,
    retry: MAX_POLL_FAILURES - 1,
    refetchInterval: (query) =>
      runRefetchInterval(query.state.data, query.state.fetchFailureCount),
    refetchIntervalInBackground: false,
  });
}

export function useCreateRun() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: createRun,
    onSuccess: (contract) => {
      void queryClient.invalidateQueries({ queryKey: runKeys.all });
      if (contract.value) queryClient.setQueryData(runKeys.detail(contract.value.id), contract);
    },
  });
}

export function useCancelRun() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: cancelRun,
    onSuccess: (contract, runId) => {
      const cancelledRun = contract.value;
      if (cancelledRun) {
        queryClient.setQueryData(runKeys.detail(runId), contract);
        queryClient.setQueriesData<CollectionContract<Run>>(
          { queryKey: runKeys.lists() },
          (current) =>
            current
              ? {
                  ...current,
                  items: current.items.map((run) => (run.id === runId ? cancelledRun : run)),
                }
              : current,
        );
      }
    },
  });
}

function useRunSubresource<T, C extends CollectionContract<T> = CollectionContract<T>>(
  runId: string,
  config: {
    queryKey: readonly unknown[];
    queryFn: (id: string, signal?: AbortSignal) => Promise<C>;
    options: RunSubresourceOptions;
  },
) {
  const { queryKey, queryFn, options } = config;
  return useQuery({
    queryKey,
    queryFn: ({ signal }) => queryFn(runId, signal),
    enabled: runId.length > 0 && options.enabled !== false,
    staleTime: 2_000,
    retry: 2,
    refetchInterval: (query) =>
      query.state.fetchFailureCount >= MAX_POLL_FAILURES
        ? false
        : options.keepPolling
          ? ACTIVE_POLL_INTERVAL_MS
          : subresourceRefetchInterval(options.runStatus, query.state.fetchFailureCount),
    refetchIntervalInBackground: false,
  });
}

export const useRunTasks = (runId: string, options: RunSubresourceOptions = {}) =>
  useRunSubresource(runId, { queryKey: runKeys.tasks(runId), queryFn: fetchRunTasks, options });
export const useRunEvents = (runId: string, options: RunSubresourceOptions = {}) =>
  useRunSubresource(runId, { queryKey: runKeys.events(runId), queryFn: fetchRunEvents, options });
function buildUploadReceiptFallback(
  effectData: EvidenceCollectionContract,
  initialClock: UploadClock,
): UploadReceiptFallback {
  const hasMissingMonoReceipt = effectData.items.some(
    (item) =>
      isLiveUploadExcerpt(item) &&
      effectData.uploadExcerptReceivedAt?.[item.id] === undefined,
  );
  const hasMissingWallReceipt = effectData.items.some(
    (item) =>
      isLiveUploadExcerpt(item) &&
      effectData.uploadExcerptWallReceivedAt?.[item.id] === undefined,
  );
  return {
    monotonicMs: hasMissingMonoReceipt ? initialClock.monotonicMs : undefined,
    wallMs: hasMissingWallReceipt ? initialClock.wallMs : undefined,
  };
}

function expireCachedEvidence(
  queryClient: ReturnType<typeof useQueryClient>,
  target: {
    runId: string;
    effectData: EvidenceCollectionContract;
    fallback: UploadReceiptFallback;
  },
  now: UploadClock,
): void {
  const { runId, effectData, fallback } = target;
  queryClient.setQueryData<EvidenceCollectionContract>(runKeys.evidence(runId), (current) => {
    if (!current) return current;
    if (
      current !== effectData &&
      current.uploadExcerptReceivedAt === undefined &&
      current.uploadExcerptWallReceivedAt === undefined
    ) {
      return current;
    }
    return expireStaleUploadEvidence(current, now, current === effectData ? fallback : undefined);
  });
}

function subscribeUploadExpiry(
  queryClient: ReturnType<typeof useQueryClient>,
  runId: string,
  effectData: EvidenceCollectionContract,
): (() => void) | undefined {
  const initialClock = captureUploadClock();
  const fallback = buildUploadReceiptFallback(effectData, initialClock);
  const remainingAt = (now: UploadClock) =>
    nextUploadEvidenceRemainingMs(effectData, now, fallback);
  if (remainingAt(initialClock) === null) return;

  let timer: number | undefined;
  const expireIfStale = (): boolean => {
    const now = captureUploadClock();
    const remaining = remainingAt(now);
    if (remaining === null || remaining > 0) return false;
    expireCachedEvidence(queryClient, { runId, effectData, fallback }, now);
    return true;
  };
  const scheduleNextCheck = () => {
    const remaining = remainingAt(captureUploadClock());
    if (remaining === null) return;
    if (remaining <= 0) {
      expireIfStale();
      return;
    }
    const delayMs = Math.max(
      1,
      Math.min(Math.ceil(remaining), UPLOAD_EVIDENCE_WAKE_CHECK_INTERVAL_MS),
    );
    timer = window.setTimeout(() => {
      timer = undefined;
      if (!expireIfStale()) scheduleNextCheck();
    }, delayMs);
  };
  scheduleNextCheck();
  const onVisibilityChange = () => {
    if (document.visibilityState === 'visible') expireIfStale();
    else captureUploadClock();
  };
  document.addEventListener('visibilitychange', onVisibilityChange);
  window.addEventListener('focus', expireIfStale);
  window.addEventListener('pageshow', expireIfStale);
  return () => {
    if (timer !== undefined) window.clearTimeout(timer);
    document.removeEventListener('visibilitychange', onVisibilityChange);
    window.removeEventListener('focus', expireIfStale);
    window.removeEventListener('pageshow', expireIfStale);
  };
}

function selectHydrationArtifact(
  artifacts: readonly RunArtifact[] | undefined,
): RunArtifact | null {
  if (artifacts === undefined || artifacts.length === 0) return null;
  let payloadCandidate: RunArtifact | null = null;
  for (const artifact of artifacts) {
    if (artifact.type === 'research_report') return artifact;
    if (payloadCandidate === null && (artifact.claims.length > 0 || artifact.content !== null)) {
      payloadCandidate = artifact;
    }
  }
  return payloadCandidate ?? artifacts[0] ?? null;
}

function filterOwnedArtifacts(
  artifacts: readonly RunArtifact[] | undefined,
  run: Run | null | undefined,
): readonly RunArtifact[] | undefined {
  if (artifacts === undefined || run === null || run === undefined) return artifacts;
  return artifacts.filter(
    (artifact) =>
      artifact.runId === run.id &&
      (!run.artifactReferencesReported || run.artifactIds.includes(artifact.id)),
  );
}

export function shouldSkipRunEvidenceExcerptHydration(params: {
  run?: Run | null;
  runStatus?: LifecycleState;
  artifacts?: readonly RunArtifact[];
  artifactsError?: boolean;
  artifactsConfirmedTerminal?: boolean;
}): boolean {
  if (params.artifactsError) return true;
  const status = params.run?.status ?? params.runStatus;
  if (status === undefined || !lifecycleSemantics[status].isTerminal) return true;
  const primaryArtifact = selectHydrationArtifact(
    filterOwnedArtifacts(params.artifacts, params.run),
  );
  if (primaryArtifact !== null) {
    if (primaryArtifact.reportMode !== 'legacy') return true;
    return (
      primaryArtifact.type !== 'research_report' &&
      params.artifactsConfirmedTerminal !== true
    );
  }
  return params.artifactsConfirmedTerminal !== true;
}

function computeEvidenceQueryRefetchInterval(
  options: RunSubresourceOptions,
  state: {
    fetchFailureCount: number;
    fetchStatus: string;
    data: EvidenceCollectionContract | undefined;
  },
): number | false {
  if (state.fetchFailureCount >= MAX_POLL_FAILURES) return false;
  if (options.keepPolling) return ACTIVE_POLL_INTERVAL_MS;
  const activeInterval = subresourceRefetchInterval(options.runStatus, state.fetchFailureCount);
  if (activeInterval !== false) return activeInterval;
  if (options.skipExcerptHydration) return false;
  if (state.fetchStatus !== 'idle') return false;
  return evidenceRefetchInterval(options.runStatus, state.data, {
    failureCount: state.fetchFailureCount,
    now: captureUploadClock(),
  });
}

export function useRunEvidence(runId: string, options: RunSubresourceOptions = {}) {
  const queryClient = useQueryClient();
  const query = useQuery<EvidenceCollectionContract>({
    queryKey: runKeys.evidence(runId),
    queryFn: ({ signal }) => {
      const cachedArtifacts = queryClient.getQueryData<ArtifactCollectionContract>(
        runKeys.artifacts(runId),
      );
      const artifactsState = queryClient.getQueryState(runKeys.artifacts(runId));
      const cachedRun = queryClient.getQueryData<ResourceContract<Run>>(
        runKeys.detail(runId),
      );
      const skipExcerptHydration = shouldSkipRunEvidenceExcerptHydration({
        run: cachedRun?.value,
        runStatus: options.runStatus ?? cachedRun?.value?.status,
        artifacts: cachedArtifacts?.items,
        artifactsError: artifactsState?.status === 'error',
        artifactsConfirmedTerminal: cachedArtifacts?.confirmedTerminal === true,
      });
      return fetchRunEvidence(runId, signal, {
        cachedEvidence: queryClient.getQueryData<EvidenceCollectionContract>(
          runKeys.evidence(runId),
        ),
        skipExcerptHydration,
        onUploadUpdate: (update) => {
          if (signal.aborted) return;
          queryClient.setQueryData<EvidenceCollectionContract>(
            runKeys.evidence(runId),
            (current) => (current ? applyUploadEvidenceUpdate(current, update) : current),
          );
        },
      });
    },
    enabled: runId.length > 0 && options.enabled !== false,
    staleTime: 0,
    gcTime: 0,
    refetchOnMount: 'always',
    refetchOnReconnect: 'always',
    retry: 2,
    refetchInterval: (currentQuery) =>
      computeEvidenceQueryRefetchInterval(options, currentQuery.state),
    refetchIntervalInBackground: false,
    structuralSharing: (previous, next) =>
      reconcileEvidenceCollection(
        previous as EvidenceCollectionContract | undefined,
        next as EvidenceCollectionContract,
      ),
  });

  const effectData = query.data;
  useEffect(() => {
    if (
      runId.length === 0 ||
      options.skipExcerptHydration ||
      effectData === undefined ||
      !hasLiveUploadExcerpt(effectData)
    ) {
      return;
    }
    return subscribeUploadExpiry(queryClient, runId, effectData);
  }, [effectData, options.skipExcerptHydration, queryClient, runId]);

  return query;
}
export const useRunArtifacts = (runId: string, options: RunSubresourceOptions = {}) => {
  const queryClient = useQueryClient();
  return useRunSubresource<RunArtifact, ArtifactCollectionContract>(runId, {
    queryKey: runKeys.artifacts(runId),
    queryFn: async (id, signal) => {
      const cachedRun = queryClient.getQueryData<ResourceContract<Run>>(runKeys.detail(id));
      const status = cachedRun?.value?.status ?? options.runStatus;
      const startedTerminal = status !== undefined && lifecycleSemantics[status].isTerminal;
      const result = await fetchRunArtifacts(id, signal);
      return { ...result, confirmedTerminal: startedTerminal };
    },
    options,
  });
};
export function useRunEvaluations(runId: string, options: RunSubresourceOptions = {}) {
  const queryClient = useQueryClient();
  return useQuery({
    queryKey: runKeys.evaluations(runId),
    queryFn: async ({ signal }) => {
      const cachedRunBefore = queryClient.getQueryData<ResourceContract<Run>>(
        runKeys.detail(runId),
      );
      const statusBefore = cachedRunBefore?.value?.status ?? options.runStatus;
      const result = await fetchRunEvaluations(runId, signal);
      const cachedRunAfter = queryClient.getQueryData<ResourceContract<Run>>(
        runKeys.detail(runId),
      );
      const confirmedTerminal = resolveEvaluationConfirmedTerminal(
        statusBefore,
        cachedRunAfter?.value?.status,
      );
      return { ...result, confirmedTerminal };
    },
    enabled: runId.length > 0 && options.enabled !== false,
    staleTime: 2_000,
    refetchOnMount: (query) => shouldRefetchEvaluationsOnMount(query.state.data),
    retry: 2,
    refetchInterval: (query) =>
      subresourceRefetchInterval(options.runStatus, query.state.fetchFailureCount),
    refetchIntervalInBackground: false,
  });
}
