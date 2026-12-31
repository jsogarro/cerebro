import axios from 'axios';
import { describeQueryError } from '@/components/runs/format';

export interface SubmissionRecovery {
  code: string | null;
  summary: string;
  actionGuidance: string;
  reusesIdempotencyKey: boolean;
  suggestRefreshCatalog: boolean;
  suggestRunHistory: boolean;
  rotateKeyOnRetry: boolean;
}

type RecoverySpec = Omit<SubmissionRecovery, 'code'>;

interface RecoveryFlags {
  reuseKey?: boolean;
  refreshCatalog?: boolean;
  runHistory?: boolean;
  rotateKey?: boolean;
}

function makeRecovery(
  summary: string,
  actionGuidance: string,
  flags: RecoveryFlags = {},
): RecoverySpec {
  return {
    summary,
    actionGuidance,
    reusesIdempotencyKey: flags.reuseKey ?? false,
    suggestRefreshCatalog: flags.refreshCatalog ?? false,
    suggestRunHistory: flags.runHistory ?? false,
    rotateKeyOnRetry: flags.rotateKey ?? false,
  };
}

const PRESERVED_RETRY_GUIDANCE =
  'Your objective and budget are preserved. Retry unchanged to reuse the same idempotency key without creating a duplicate run, or check run history.';

const CODE_RECOVERY_MAP: Record<string, RecoverySpec> = {
  PROVIDER_NOT_CONFIGURED: makeRecovery(
    'Model provider is not configured on the server.',
    'No model calls were made. Configure an allowed provider, refresh the catalog, and retry.',
    { reuseKey: true, refreshCatalog: true },
  ),
  PROVIDER_UNAVAILABLE: makeRecovery(
    'The configured model provider is currently unavailable.',
    'Your objective and budget are preserved. Wait a moment and retry unchanged to reuse the same idempotency key, or check run history.',
    { reuseKey: true, refreshCatalog: true, runHistory: true },
  ),
  DAILY_SPEND_CAP_EXCEEDED: makeRecovery(
    'The daily spend cap has been reached.',
    'No model calls were made. Wait for the daily budget to reset or raise the server daily limit before retrying.',
    { reuseKey: true, refreshCatalog: true },
  ),
  BUDGET_EXCEEDED: makeRecovery(
    'The requested budget does not satisfy workflow limits.',
    'No model calls were made. Adjust the cost limit within the workflow ceiling and try again.',
  ),
  VALIDATION_ERROR: makeRecovery(
    'The run setup does not satisfy workflow constraints.',
    'Review the objective and cost limit, adjust the setup, and try again.',
  ),
  CAPACITY_SATURATED: makeRecovery(
    'The execution concurrency limit is currently full.',
    'Wait for an active run to finish in run history, then retry unchanged to reuse the same idempotency key.',
    { reuseKey: true, runHistory: true },
  ),
  run_concurrency_cap_exceeded: makeRecovery(
    'The organization concurrent run cap has been reached.',
    'Wait for an active run to finish in run history, then retry unchanged to reuse the same idempotency key.',
    { reuseKey: true, runHistory: true },
  ),
  run_daily_cap_exceeded: makeRecovery(
    'The organization daily run cap has been reached.',
    'Wait for the 24-hour run window to reset, then retry unchanged to reuse the same idempotency key, or inspect run history.',
    { reuseKey: true, runHistory: true },
  ),
  RUN_CAP_EXCEEDED: makeRecovery(
    'The organization concurrent or daily run cap has been reached.',
    'Wait for an active run to finish in run history or wait for the daily window to reset, then retry unchanged.',
    { reuseKey: true, runHistory: true },
  ),
  IDEMPOTENCY_CONFLICT: makeRecovery(
    'This submission key is already bound to a different request.',
    'Your objective and budget are preserved. Retry to submit with a fresh submission key, or check run history for the existing run.',
    { runHistory: true, rotateKey: true },
  ),
  RUN_IDEMPOTENCY_CONFLICT: makeRecovery(
    'This submission key is already bound to a different request.',
    'Your objective and budget are preserved. Retry to submit with a fresh submission key, or check run history for the existing run.',
    { runHistory: true, rotateKey: true },
  ),
  RUN_PARAMS_CONFLICT: makeRecovery(
    'A conflicting run request already exists for this submission.',
    'Check run history for the existing run, or retry with a fresh submission key.',
    { runHistory: true, rotateKey: true },
  ),
  PERSISTENCE_UNAVAILABLE: makeRecovery(
    'Run persistence is temporarily unavailable.',
    'Your objective and budget are preserved. Retry unchanged to reuse the same idempotency key, or check run history.',
    { reuseKey: true, runHistory: true },
  ),
  DRY_RUN_UNAVAILABLE: makeRecovery(
    'Dry-run execution is unavailable; runs execute live.',
    'Submit a live run with a bounded cost limit.',
  ),
  WORKFLOW_NOT_FOUND: makeRecovery(
    'The selected workflow version is no longer available.',
    'Refresh the workflow catalog to load currently enabled workflows.',
    { refreshCatalog: true },
  ),
  EXECUTION_AUTHORITY_UNAVAILABLE: makeRecovery(
    'The selected workflow version is not currently authorized to run.',
    'Refresh the workflow catalog and select an available workflow.',
    { refreshCatalog: true },
  ),
  INTERNAL_SERVER_ERROR: makeRecovery(
    'The server encountered an unexpected error while starting the run.',
    PRESERVED_RETRY_GUIDANCE,
    { reuseKey: true, runHistory: true },
  ),
};

function readNonEmptyString(record: Record<string, unknown>, key: string): string | null {
  const value = record[key];
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : null;
}

function readNestedRecord(
  record: Record<string, unknown>,
  key: string,
): Record<string, unknown> | null {
  const value = record[key];
  return typeof value === 'object' && value !== null ? (value as Record<string, unknown>) : null;
}

function readErrorPayload(data: unknown): { code: string | null; message: string | null } {
  if (typeof data !== 'object' || data === null) return { code: null, message: null };
  const record = data as Record<string, unknown>;
  const nested = readNestedRecord(record, 'error') ?? readNestedRecord(record, 'detail');
  if (nested !== null) {
    return {
      code: readNonEmptyString(nested, 'code'),
      message: readNonEmptyString(nested, 'message'),
    };
  }
  return { code: null, message: readNonEmptyString(record, 'detail') };
}

function readStructuredError(error: unknown): {
  status: number | null;
  code: string | null;
  message: string | null;
  isNetworkOrTimeout: boolean;
} {
  if (!axios.isAxiosError(error)) {
    return { status: null, code: null, message: null, isNetworkOrTimeout: false };
  }
  const status = error.response?.status ?? null;
  const isNetworkOrTimeout =
    status === null ||
    status === 408 ||
    status === 504 ||
    error.code === 'ECONNABORTED' ||
    error.code === 'ERR_NETWORK';
  const payload = readErrorPayload(error.response?.data);
  return { status, ...payload, isNetworkOrTimeout };
}

export function isConfirmedRejection(error: unknown): boolean {
  if (!axios.isAxiosError(error) || error.response === undefined) return false;
  const { status } = error.response;
  return status >= 400 && status < 500 && status !== 408 && status !== 409 && status !== 429;
}

export function describeSubmissionRecovery(error: unknown): SubmissionRecovery {
  const { status, code, message, isNetworkOrTimeout } = readStructuredError(error);

  if (code !== null && code in CODE_RECOVERY_MAP) {
    return { code, ...CODE_RECOVERY_MAP[code] };
  }
  if (isNetworkOrTimeout) {
    return {
      code,
      ...makeRecovery(
        'The request timed out or the connection dropped before the server responded.',
        PRESERVED_RETRY_GUIDANCE,
        { reuseKey: true, runHistory: true },
      ),
    };
  }
  if (status !== null && status >= 500) {
    return {
      code,
      ...makeRecovery(
        message ?? 'The run service returned a server error.',
        PRESERVED_RETRY_GUIDANCE,
        { reuseKey: true, runHistory: true },
      ),
    };
  }
  if (isConfirmedRejection(error)) {
    return {
      code,
      ...makeRecovery(
        message ?? describeQueryError(error),
        'The server rejected the request. Your objective and budget are preserved; adjust the setup and try again.',
      ),
    };
  }
  return {
    code,
    ...makeRecovery(
      message ?? describeQueryError(error),
      'The outcome is unknown. Your objective and budget are preserved; retrying unchanged reuses the same idempotency key to avoid duplicate runs.',
      { reuseKey: true, runHistory: true },
    ),
  };
}

export function describeSubmissionError(error: unknown): string {
  return describeSubmissionRecovery(error).summary;
}
