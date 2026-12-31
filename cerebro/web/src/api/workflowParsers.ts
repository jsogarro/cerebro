import {
  isRecord,
  normalizeToken,
  parseExecutionMode,
  parseNonNegativeDecimal,
  readString,
  readStringArray,
  type ExecutionMode,
  type WorkflowMaturity,
} from './workbench';

export type WorkflowReadinessStatus =
  | 'configured'
  | 'unconfigured'
  | 'unavailable'
  | 'unknown';

export interface WorkflowProviderSummary {
  routingPolicyId: string | null;
  routingPolicyVersion: string | null;
  strategy: string | null;
  collaborationMode: string | null;
  fallbackMode: string | null;
  providerAllowlist: readonly string[];
  modelAllowlist: readonly string[];
  defaultProvider: string | null;
  configuredProvider: string | null;
  configuredProviders: readonly string[];
}

export interface WorkflowReadinessSummary {
  status: WorkflowReadinessStatus;
  launchable: boolean;
  providerConfigured: boolean;
  probed: boolean;
  blockingReasons: readonly string[];
}

export interface WorkflowBudgetSummary {
  maxCostUsd: string | null;
  maxTotalTokens: number | null;
  minTotalTokens: number | null;
  maxToolInvocations: number | null;
  maxParallelTasks: number | null;
  maxAttemptsPerTask: number | null;
  taskTimeoutSeconds: number | null;
  dailyBudgetLimitUsd: string | null;
  canNarrowOnly: boolean;
  overshootPossible: boolean;
}

export function parseMaturity(value: unknown): {
  maturity: WorkflowMaturity;
  raw: string | null;
} {
  if (typeof value !== 'string') return { maturity: 'unknown', raw: null };
  const normalized = normalizeToken(value);
  if (normalized === 'experimental' || normalized === 'preview' || normalized === 'stable') {
    return { maturity: normalized, raw: null };
  }
  return { maturity: 'unknown', raw: value };
}

export function parseCostCeiling(value: unknown): {
  value: string | null;
  invalid: boolean;
} {
  if (value === undefined || value === null) return { value: null, invalid: false };
  const parsed = parseNonNegativeDecimal(value);
  if (parsed !== null) return { value: parsed, invalid: false };
  return { value: null, invalid: true };
}

export function parseModes(value: unknown): {
  modes: ExecutionMode[];
  hasUnknown: boolean;
} {
  if (!Array.isArray(value)) return { modes: [], hasUnknown: value !== undefined };
  const modes: ExecutionMode[] = [];
  let hasUnknown = false;
  for (const item of value) {
    const parsed = parseExecutionMode(item);
    if (parsed.mode === 'unknown') {
      hasUnknown = true;
      continue;
    }
    if (!modes.includes(parsed.mode)) modes.push(parsed.mode);
  }
  return { modes, hasUnknown };
}

export function resolveWorkflowModes(value: Record<string, unknown>): {
  modes: ExecutionMode[];
  hasUnknown: boolean;
} {
  const rawModes = value.supported_modes ?? value.modes;
  if (rawModes !== undefined) return parseModes(rawModes);
  if (typeof value.supports_dry_run === 'boolean') {
    return {
      modes: value.supports_dry_run ? ['fixture', 'live'] : ['live'],
      hasUnknown: false,
    };
  }
  return parseModes(rawModes);
}

export function phaseNames(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((phase) => {
    if (typeof phase === 'string') return [phase];
    if (!isRecord(phase)) return [];
    const name = readString(phase, 'name') ?? readString(phase, 'phase');
    return name === null ? [] : [name];
  });
}

export function namedReferences(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    if (typeof item === 'string') return [item];
    if (!isRecord(item)) return [];
    const name =
      readString(item, 'id') ??
      readString(item, 'name') ??
      readString(item, 'type') ??
      readString(item, 'schema');
    return name === null ? [] : [name];
  });
}

function readNonNegativeInt(record: Record<string, unknown>, key: string): number | null {
  const raw = record[key];
  if (typeof raw !== 'number' || !Number.isInteger(raw) || raw < 0) return null;
  return raw;
}

export function parseProviderSummary(value: unknown): WorkflowProviderSummary | null {
  if (!isRecord(value)) return null;
  const providerAllowlist = readStringArray(value, 'provider_allowlist');
  const modelAllowlist = readStringArray(value, 'model_allowlist');
  const configuredProviders = readStringArray(value, 'configured_providers');
  const defaultProvider = readString(value, 'default_provider');
  const configuredProvider = readString(value, 'configured_provider');
  const routingPolicyId = readString(value, 'routing_policy_id');
  const fallbackMode = readString(value, 'fallback_mode');
  const hasAnyStructuredField =
    routingPolicyId !== null ||
    defaultProvider !== null ||
    configuredProvider !== null ||
    providerAllowlist.length > 0 ||
    modelAllowlist.length > 0 ||
    configuredProviders.length > 0 ||
    fallbackMode !== null;
  if (!hasAnyStructuredField) return null;
  return {
    routingPolicyId,
    routingPolicyVersion: readString(value, 'routing_policy_version'),
    strategy: readString(value, 'strategy'),
    collaborationMode: readString(value, 'collaboration_mode'),
    fallbackMode,
    providerAllowlist,
    modelAllowlist,
    defaultProvider,
    configuredProvider,
    configuredProviders,
  };
}

function unavailableReadiness(probed: boolean): {
  summary: WorkflowReadinessSummary;
  invalid: boolean;
} {
  return {
    summary: {
      status: 'unavailable',
      launchable: false,
      providerConfigured: false,
      probed,
      blockingReasons: ['READINESS_UNAVAILABLE'],
    },
    invalid: true,
  };
}

export function parseReadinessSummary(value: unknown): {
  summary: WorkflowReadinessSummary | null;
  invalid: boolean;
} {
  if (value === undefined || value === null) return { summary: null, invalid: false };
  if (!isRecord(value)) return unavailableReadiness(false);
  const rawStatus = readString(value, 'status');
  const normalized = rawStatus === null ? null : normalizeToken(rawStatus);
  const status: WorkflowReadinessStatus =
    normalized === 'configured' || normalized === 'unconfigured' || normalized === 'unavailable'
      ? normalized
      : 'unknown';
  const launchable = typeof value.launchable === 'boolean' ? value.launchable : null;
  const providerConfigured =
    typeof value.provider_configured === 'boolean' ? value.provider_configured : null;
  const probed = typeof value.probed === 'boolean' ? value.probed : false;
  if (launchable === null || providerConfigured === null || status === 'unknown') {
    return unavailableReadiness(probed);
  }
  return {
    summary: {
      status,
      launchable,
      providerConfigured,
      probed,
      blockingReasons: readStringArray(value, 'blocking_reasons'),
    },
    invalid: false,
  };
}

export function parseBudgetSummary(value: unknown): {
  summary: WorkflowBudgetSummary | null;
  invalid: boolean;
} {
  if (value === undefined || value === null) return { summary: null, invalid: false };
  if (!isRecord(value)) return { summary: null, invalid: true };
  const maxCost = parseCostCeiling(value.max_cost_usd);
  const dailyLimit = parseCostCeiling(value.daily_budget_limit_usd);
  return {
    summary: {
      maxCostUsd: maxCost.value,
      maxTotalTokens: readNonNegativeInt(value, 'max_total_tokens'),
      minTotalTokens: readNonNegativeInt(value, 'min_total_tokens'),
      maxToolInvocations: readNonNegativeInt(value, 'max_tool_invocations'),
      maxParallelTasks: readNonNegativeInt(value, 'max_parallel_tasks'),
      maxAttemptsPerTask: readNonNegativeInt(value, 'max_attempts_per_task'),
      taskTimeoutSeconds: readNonNegativeInt(value, 'task_timeout_seconds'),
      dailyBudgetLimitUsd: dailyLimit.value,
      canNarrowOnly: typeof value.can_narrow_only === 'boolean' ? value.can_narrow_only : true,
      overshootPossible:
        typeof value.overshoot_possible === 'boolean' ? value.overshoot_possible : true,
    },
    invalid: maxCost.invalid || dailyLimit.invalid,
  };
}
