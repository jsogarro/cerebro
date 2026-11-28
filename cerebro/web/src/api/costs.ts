import { useQuery } from '@tanstack/react-query';
import { apiClient } from './client';
import { isRecord, readNumber, readString } from './workbench';

export interface RunCostBreakdown {
  ownerKind: string;
  ownerId: string;
  settledCostUsd: string;
  unknownCostUsd: string;
  openReservedCostUsd: string;
  unsettledCostUsd: string;
  totalCountedCostUsd: string;
  settledTokens: number;
  unsettledTokens: number;
  totalCountedTokens: number;
  callCount: number;
  unknownCallCount: number;
  openCallCount: number;
  lastCallAt: string;
}

export interface CostsOverview {
  windowStart: string;
  windowEnd: string;
  dailyBudgetLimitUsd: string;
  settledCostUsd: string;
  unknownCostUsd: string;
  openReservedCostUsd: string;
  unsettledCostUsd: string;
  totalCountedCostUsd: string;
  remainingBudgetUsd: string;
  utilizationRatio: number;
  capExceeded: boolean;
  settledTokens: number;
  unknownTokens: number;
  openReservedTokens: number;
  totalCountedTokens: number;
  knownCalls: number;
  unknownCalls: number;
  openCalls: number;
  releasedUnsentCalls: number;
  alertEnabled: boolean;
  alertThresholdRatio: number;
  alertThresholdUsd: string;
  alertTriggered: boolean;
  alertEmittedToday: boolean;
  costOptimizationEnabled: boolean;
  runs: RunCostBreakdown[];
}

export interface CostsOverviewContract {
  value: CostsOverview | null;
  issues: string[];
}

export const costKeys = {
  all: ['costs'] as const,
  overview: (limit = 50) => [...costKeys.all, 'overview', limit] as const,
};

function readBoolean(record: Record<string, unknown>, key: string): boolean | null {
  return typeof record[key] === 'boolean' ? record[key] : null;
}

function adaptRunCost(value: unknown): RunCostBreakdown | null {
  if (!isRecord(value)) return null;
  const ownerKind = readString(value, 'owner_kind');
  const ownerId = readString(value, 'owner_id');
  const settledCostUsd = readString(value, 'settled_cost_usd');
  const unknownCostUsd = readString(value, 'unknown_cost_usd');
  const openReservedCostUsd = readString(value, 'open_reserved_cost_usd');
  const unsettledCostUsd = readString(value, 'unsettled_cost_usd');
  const totalCountedCostUsd = readString(value, 'total_counted_cost_usd');
  const settledTokens = readNumber(value, 'settled_tokens');
  const unsettledTokens = readNumber(value, 'unsettled_tokens');
  const totalCountedTokens = readNumber(value, 'total_counted_tokens');
  const callCount = readNumber(value, 'call_count');
  const unknownCallCount = readNumber(value, 'unknown_call_count');
  const openCallCount = readNumber(value, 'open_call_count');
  const lastCallAt = readString(value, 'last_call_at');

  if (
    ownerKind === null ||
    ownerId === null ||
    settledCostUsd === null ||
    unknownCostUsd === null ||
    openReservedCostUsd === null ||
    unsettledCostUsd === null ||
    totalCountedCostUsd === null ||
    settledTokens === null ||
    unsettledTokens === null ||
    totalCountedTokens === null ||
    callCount === null ||
    unknownCallCount === null ||
    openCallCount === null ||
    lastCallAt === null
  ) {
    return null;
  }

  return {
    ownerKind,
    ownerId,
    settledCostUsd,
    unknownCostUsd,
    openReservedCostUsd,
    unsettledCostUsd,
    totalCountedCostUsd,
    settledTokens,
    unsettledTokens,
    totalCountedTokens,
    callCount,
    unknownCallCount,
    openCallCount,
    lastCallAt,
  };
}

export function adaptCostsOverview(value: unknown): CostsOverviewContract {
  if (!isRecord(value)) {
    return { value: null, issues: ['Costs payload is not an object.'] };
  }

  const windowStart = readString(value, 'window_start');
  const windowEnd = readString(value, 'window_end');
  const dailyBudgetLimitUsd = readString(value, 'daily_budget_limit_usd');
  const settledCostUsd = readString(value, 'settled_cost_usd');
  const unknownCostUsd = readString(value, 'unknown_cost_usd');
  const openReservedCostUsd = readString(value, 'open_reserved_cost_usd');
  const unsettledCostUsd = readString(value, 'unsettled_cost_usd');
  const totalCountedCostUsd = readString(value, 'total_counted_cost_usd');
  const remainingBudgetUsd = readString(value, 'remaining_budget_usd');
  const utilizationRatio = readNumber(value, 'utilization_ratio');
  const capExceeded = readBoolean(value, 'cap_exceeded');
  const settledTokens = readNumber(value, 'settled_tokens');
  const unknownTokens = readNumber(value, 'unknown_tokens');
  const openReservedTokens = readNumber(value, 'open_reserved_tokens');
  const totalCountedTokens = readNumber(value, 'total_counted_tokens');
  const knownCalls = readNumber(value, 'known_calls');
  const unknownCalls = readNumber(value, 'unknown_calls');
  const openCalls = readNumber(value, 'open_calls');
  const releasedUnsentCalls = readNumber(value, 'released_unsent_calls');
  const alertEnabled = readBoolean(value, 'alert_enabled');
  const alertThresholdRatio = readNumber(value, 'alert_threshold_ratio');
  const alertThresholdUsd = readString(value, 'alert_threshold_usd');
  const alertTriggered = readBoolean(value, 'alert_triggered');
  const alertEmittedToday = readBoolean(value, 'alert_emitted_today');
  const costOptimizationEnabled = readBoolean(value, 'cost_optimization_enabled');

  const missing: string[] = [];
  if (windowStart === null || windowEnd === null) missing.push('window bounds');
  if (dailyBudgetLimitUsd === null || totalCountedCostUsd === null) missing.push('daily totals');
  if (settledCostUsd === null || unknownCostUsd === null || openReservedCostUsd === null) {
    missing.push('settled/unsettled breakdown');
  }
  if (unsettledCostUsd === null || remainingBudgetUsd === null || utilizationRatio === null) {
    missing.push('headroom figures');
  }
  if (
    capExceeded === null ||
    settledTokens === null ||
    unknownTokens === null ||
    openReservedTokens === null ||
    totalCountedTokens === null ||
    knownCalls === null ||
    unknownCalls === null ||
    openCalls === null ||
    releasedUnsentCalls === null
  ) {
    missing.push('token and call counts');
  }
  if (
    alertEnabled === null ||
    alertThresholdRatio === null ||
    alertThresholdUsd === null ||
    alertTriggered === null ||
    alertEmittedToday === null ||
    costOptimizationEnabled === null
  ) {
    missing.push('alert and optimizer flags');
  }
  if (!Array.isArray(value.runs)) {
    missing.push('runs list');
  }

  if (missing.length > 0) {
    return { value: null, issues: [`Missing or invalid fields: ${missing.join(', ')}.`] };
  }

  const rawRuns = value.runs as unknown[];
  const runs: RunCostBreakdown[] = [];
  const issues: string[] = [];
  rawRuns.forEach((item, index) => {
    const adapted = adaptRunCost(item);
    if (adapted !== null) runs.push(adapted);
    else issues.push(`Run cost row ${index + 1} could not be parsed.`);
  });

  return {
    value: {
      windowStart: windowStart!,
      windowEnd: windowEnd!,
      dailyBudgetLimitUsd: dailyBudgetLimitUsd!,
      settledCostUsd: settledCostUsd!,
      unknownCostUsd: unknownCostUsd!,
      openReservedCostUsd: openReservedCostUsd!,
      unsettledCostUsd: unsettledCostUsd!,
      totalCountedCostUsd: totalCountedCostUsd!,
      remainingBudgetUsd: remainingBudgetUsd!,
      utilizationRatio: utilizationRatio!,
      capExceeded: capExceeded!,
      settledTokens: settledTokens!,
      unknownTokens: unknownTokens!,
      openReservedTokens: openReservedTokens!,
      totalCountedTokens: totalCountedTokens!,
      knownCalls: knownCalls!,
      unknownCalls: unknownCalls!,
      openCalls: openCalls!,
      releasedUnsentCalls: releasedUnsentCalls!,
      alertEnabled: alertEnabled!,
      alertThresholdRatio: alertThresholdRatio!,
      alertThresholdUsd: alertThresholdUsd!,
      alertTriggered: alertTriggered!,
      alertEmittedToday: alertEmittedToday!,
      costOptimizationEnabled: costOptimizationEnabled!,
      runs,
    },
    issues,
  };
}

export async function fetchCostsOverview(limit = 50): Promise<CostsOverviewContract> {
  const { data } = await apiClient.get<unknown>('/costs', {
    params: { limit },
    handleErrorLocally: true,
  });
  return adaptCostsOverview(data);
}

export function useCostsOverview(limit = 50) {
  return useQuery({
    queryKey: costKeys.overview(limit),
    queryFn: () => fetchCostsOverview(limit),
  });
}
