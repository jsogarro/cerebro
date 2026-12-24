import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import axios from 'axios';
import {
  AlertTriangle,
  CheckCircle2,
  CircleDashed,
  Database,
  Loader2,
  XCircle,
} from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import { generateIdempotencyKey, useCreateRun } from '@/api/runs';
import {
  compareDecimalStrings,
  parseNonNegativeDecimal,
  type Workflow,
} from '@/api/workbench';
import { describeQueryError } from '@/components/runs/format';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';

const FIXED_OBJECTIVE =
  'Assess whether spatiotemporal graph neural networks (ST-GNNs) are viable for predicting corporate revenue, using only the approved source corpus.';
const DEFAULT_CATALOG_OBJECTIVE = 'Summarize recent literature on sleep and memory.';
const APPROVED_SOURCE_PACK = 'golden-run.corporate-revenue-stgnn-viability.v1';
const APPROVED_SOURCE_COUNT = 5;
const CANONICAL_WORKFLOW_ID = 'comparative-research.corporate-revenue-stgnn';
const CANONICAL_WORKFLOW_VERSION = '1.0.0';

interface PreflightCheck {
  id: string;
  label: string;
  detail: string;
  passed: boolean;
}

function isConfirmedRejection(error: unknown): boolean {
  if (!axios.isAxiosError(error) || error.response === undefined) return false;
  const { status } = error.response;
  return status >= 400 && status < 500 && status !== 408 && status !== 409 && status !== 429;
}

function describeSubmissionError(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const data: unknown = error.response?.data;
    if (typeof data === 'object' && data !== null && 'detail' in data && typeof data.detail === 'string' && data.detail.trim().length > 0) {
      return data.detail;
    }
  }
  return describeQueryError(error);
}

function describeBudgetPreflight(params: {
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

function buildPreflightChecks(params: {
  workflow: Workflow;
  isCanonicalCorpusWorkflow: boolean;
  isCanonicalWorkflow: boolean;
  hasObjective: boolean;
  costValid: boolean;
  budgetDetail: string;
}): PreflightCheck[] {
  const { workflow, isCanonicalCorpusWorkflow, isCanonicalWorkflow, hasObjective, costValid, budgetDetail } = params;
  let workflowDetail = `Catalog workflow ${workflow.id}@${workflow.version} is selected for a live run.`;
  if (isCanonicalCorpusWorkflow) {
    workflowDetail = isCanonicalWorkflow
      ? 'The selected immutable workflow version matches this controlled corpus.'
      : `This source pack requires ${CANONICAL_WORKFLOW_ID}@${CANONICAL_WORKFLOW_VERSION}.`;
  }
  let objectiveDetail = hasObjective ? 'The research objective will be submitted as a live run.' : 'Enter a non-empty research objective.';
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

function PreflightRow({ check }: { check: PreflightCheck }) {
  const Icon = check.passed ? CheckCircle2 : XCircle;
  return (
    <li className="flex gap-3 border-t py-3 first:border-t-0">
      <Icon aria-hidden="true" className={check.passed ? 'mt-0.5 h-5 w-5 flex-none text-[hsl(var(--status-success))]' : 'mt-0.5 h-5 w-5 flex-none text-destructive'} />
      <div>
        <p className="text-sm font-semibold">{check.passed ? 'Ready' : 'Blocked'} — {check.label}</p>
        <p className="mt-0.5 text-xs leading-5 text-muted-foreground">{check.detail}</p>
      </div>
    </li>
  );
}

export function ControlledRunSetup({
  workflow,
  onSubmissionStateChange,
}: {
  workflow: Workflow;
  onSubmissionStateChange: (isPending: boolean) => void;
}) {
  const navigate = useNavigate();
  const createRun = useCreateRun();
  const submissionGeneration = useRef(0);
  const submissionIntent = useRef<{ fingerprint: string; key: string } | null>(null);
  const [maxCost, setMaxCost] = useState(() => workflow.maxCostUsd ?? '');
  const isCanonicalCorpusWorkflow = workflow.id === CANONICAL_WORKFLOW_ID;
  const [customObjective, setCustomObjective] = useState(DEFAULT_CATALOG_OBJECTIVE);

  useEffect(() => () => {
    submissionGeneration.current += 1;
    onSubmissionStateChange(false);
  }, [onSubmissionStateChange]);

  const normalizedMaxCost = parseNonNegativeDecimal(maxCost);
  const ceilingComparison =
    normalizedMaxCost !== null && workflow.maxCostUsd !== null
      ? compareDecimalStrings(normalizedMaxCost, workflow.maxCostUsd)
      : null;
  const costExceedsCeiling = ceilingComparison !== null && ceilingComparison > 0;
  const costValid = normalizedMaxCost !== null && !costExceedsCeiling;
  const isCanonicalWorkflow = isCanonicalCorpusWorkflow ? workflow.version === CANONICAL_WORKFLOW_VERSION : true;
  const effectiveObjective = isCanonicalCorpusWorkflow ? FIXED_OBJECTIVE : customObjective.trim();

  const costErrorMessage =
    workflow.maxCostUsd !== null && costExceedsCeiling
      ? `Enter a non-negative cost limit up to ${workflow.maxCostUsd} USD.`
      : 'Enter a non-negative cost limit.';
  const budgetDetail = describeBudgetPreflight({
    maxCost,
    costValid,
    costExceedsCeiling,
    ceiling: workflow.maxCostUsd,
  });

  const checks = useMemo(
    () => buildPreflightChecks({
      workflow,
      isCanonicalCorpusWorkflow,
      isCanonicalWorkflow,
      hasObjective: effectiveObjective.length > 0,
      costValid,
      budgetDetail,
    }),
    [budgetDetail, costValid, effectiveObjective.length, isCanonicalCorpusWorkflow, isCanonicalWorkflow, workflow],
  );

  const preflightReady = checks.every((check) => check.passed);
  const idleSubmitLabel = preflightReady ? 'Start live run' : 'Resolve blocked checks';

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!preflightReady || createRun.isPending || normalizedMaxCost === null) return;
    const submission = ++submissionGeneration.current;
    const inputs = isCanonicalCorpusWorkflow
      ? { source_pack_id: APPROVED_SOURCE_PACK, source_count: APPROVED_SOURCE_COUNT }
      : {};
    const fingerprint = JSON.stringify({
      workflowId: workflow.id,
      workflowVersion: workflow.version,
      objective: effectiveObjective,
      inputs,
      maxCostUsd: normalizedMaxCost,
    });
    const idempotencyKey =
      submissionIntent.current?.fingerprint === fingerprint
        ? submissionIntent.current.key
        : generateIdempotencyKey();
    submissionIntent.current = { fingerprint, key: idempotencyKey };
    onSubmissionStateChange(true);
    try {
      const contract = await createRun.mutateAsync({
        workflowId: workflow.id,
        workflowVersion: workflow.version,
        objective: effectiveObjective,
        inputs,
        budget: { maxCostUsd: normalizedMaxCost },
        idempotencyKey,
      });
      if (contract.value !== null) {
        submissionIntent.current = null;
      }
      if (submission === submissionGeneration.current && contract.value !== null) {
        navigate(`/app/runs/${encodeURIComponent(contract.value.id)}`);
      }
    } catch {
      // The mutation error is rendered in this form's local status region.
    } finally {
      if (submission === submissionGeneration.current) onSubmissionStateChange(false);
    }
  }

  const malformedSubmission = createRun.isSuccess && createRun.data.value === null ? createRun.data.presentation : null;

  return (
    <section aria-labelledby="controlled-run-heading" className="overflow-hidden rounded-md border bg-card">
      <div className="border-b border-accent/40 bg-accent/[0.06] px-4 py-4 sm:px-6">
        <p className="workbench-kicker text-accent">Live execution</p>
        <h3 id="controlled-run-heading" className="font-editorial mt-1 text-2xl">Start a live research run</h3>
        <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
          Runs execute live against configured providers and may incur provider charges.
        </p>
      </div>
      <form onSubmit={handleSubmit} className="grid gap-0 lg:grid-cols-[minmax(0,1.25fr)_minmax(18rem,0.75fr)]">
        <div className="space-y-6 p-4 sm:p-6 lg:border-r">
          <div>
            <label htmlFor="controlled-objective" className="workbench-kicker">
              {isCanonicalCorpusWorkflow ? 'Fixed objective' : 'Research objective'}
            </label>
            <textarea
              id="controlled-objective"
              readOnly={isCanonicalCorpusWorkflow}
              disabled={createRun.isPending}
              value={isCanonicalCorpusWorkflow ? FIXED_OBJECTIVE : customObjective}
              onChange={(event) => {
                if (!isCanonicalCorpusWorkflow) {
                  setCustomObjective(event.target.value);
                  createRun.reset();
                }
              }}
              rows={4}
              className="mt-2 min-h-28 w-full resize-none rounded-md border bg-muted/25 px-3 py-3 text-sm leading-6 shadow-sm"
            />
          </div>
          {isCanonicalCorpusWorkflow ? (
            <div>
              <label htmlFor="source-pack" className="workbench-kicker">Approved source pack</label>
              <div className="relative mt-2">
                <Database aria-hidden="true" className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
                <Input id="source-pack" readOnly value={APPROVED_SOURCE_PACK} className="pl-9 font-mono text-xs" />
              </div>
              <p className="mt-1.5 text-xs text-muted-foreground">Pinned manifest · {APPROVED_SOURCE_COUNT} approved sources</p>
            </div>
          ) : null}
          <fieldset>
            <legend className="workbench-kicker">Model-call budget</legend>
            <p className="mt-1 text-xs leading-5 text-muted-foreground">
              Reported provider costs can exceed this model-call budget when an unpriced call overshoots and is detected after completion.
            </p>
            <div className="mt-2 max-w-xs">
              <label htmlFor="cost-budget" className="text-sm font-semibold">Cost limit</label>
              <div className="relative mt-1.5">
                <span aria-hidden="true" className="absolute left-3 top-2 text-sm text-muted-foreground">$</span>
                <Input
                  id="cost-budget"
                  type="number"
                  inputMode="decimal"
                  min="0"
                  step="any"
                  required
                  disabled={createRun.isPending}
                  value={maxCost}
                  onChange={(event) => { setMaxCost(event.target.value); createRun.reset(); }}
                  className="pl-7 pr-14"
                  aria-invalid={!costValid}
                  aria-describedby={costValid ? 'cost-budget-unit' : 'cost-budget-unit cost-budget-error'}
                />
                <span id="cost-budget-unit" className="pointer-events-none absolute right-3 top-2 text-sm text-muted-foreground">USD</span>
              </div>
              {costValid ? null : <p id="cost-budget-error" className="mt-1.5 text-xs leading-5 text-destructive">{costErrorMessage}</p>}
            </div>
          </fieldset>
        </div>
        <aside aria-labelledby="preflight-heading" className="bg-muted/20 p-4 sm:p-6">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="workbench-kicker">Preflight</p>
              <h4 id="preflight-heading" className="font-editorial mt-1 text-xl">{preflightReady ? 'Ready to submit' : 'Start is blocked'}</h4>
            </div>
            {preflightReady
              ? <CheckCircle2 aria-label="Preflight ready" className="h-6 w-6 text-[hsl(var(--status-success))]" />
              : <AlertTriangle aria-label="Preflight blocked" className="h-6 w-6 text-[hsl(var(--status-warning))]" />}
          </div>
          <ul className="mt-3">{checks.map((check) => <PreflightRow key={check.id} check={check} />)}</ul>
          {createRun.isError ? (
            <div role="alert" className="mt-4 border-l-2 border-destructive bg-destructive/5 p-3">
              <p className="text-sm font-semibold">Run submission failed</p>
              <p className="mt-1 text-xs leading-5 text-muted-foreground">
                {describeSubmissionError(createRun.error)}{' '}
                {isConfirmedRejection(createRun.error)
                  ? 'The server rejected the request; adjust the setup and try again.'
                  : 'The outcome is unknown; retrying unchanged reuses the same idempotency key to avoid duplicate runs.'}
              </p>
            </div>
          ) : null}
          {malformedSubmission ? (
            <div role="alert" className="mt-4 border-l-2 border-destructive bg-destructive/5 p-3">
              <p className="text-sm font-semibold">Run was not created</p>
              <p className="mt-1 text-xs leading-5 text-muted-foreground">
                {malformedSubmission.message ?? 'The service did not return a valid run identifier.'}{' '}
                Retrying unchanged reuses the same idempotency key so a run is not submitted twice.
              </p>
            </div>
          ) : null}
          <div className="mt-5">
            <Button type="submit" disabled={!preflightReady || createRun.isPending} className="min-h-11 w-full whitespace-normal">
              {createRun.isPending ? (<><Loader2 aria-hidden="true" className="h-4 w-4 animate-spin" />Submitting live run…</>) : idleSubmitLabel}
            </Button>
            <p className="mt-2 flex items-start gap-1.5 text-xs leading-5 text-muted-foreground">
              <CircleDashed aria-hidden="true" className="mt-0.5 h-3.5 w-3.5 flex-none" />
              Cost, latency, provider, model, and evaluation remain unavailable until the run service reports them.
            </p>
            <p className="sr-only" role="status" aria-atomic="true">{createRun.isPending ? 'Submitting live run.' : ''}</p>
          </div>
        </aside>
      </form>
    </section>
  );
}
