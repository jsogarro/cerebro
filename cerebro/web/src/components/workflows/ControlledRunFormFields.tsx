import { Database } from 'lucide-react';
import type { CatalogWorkflow } from '@/api/workflows';
import { Input } from '@/components/ui/input';
import {
  APPROVED_SOURCE_COUNT,
  APPROVED_SOURCE_PACK,
  FIXED_OBJECTIVE,
  type ProviderDisplaySummary,
} from './runSetupPreflight';

function SourcePackField() {
  return (
    <div>
      <label htmlFor="source-pack" className="workbench-kicker">
        Approved source pack
      </label>
      <div className="relative mt-2">
        <Database
          aria-hidden="true"
          className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground"
        />
        <Input
          id="source-pack"
          readOnly
          value={APPROVED_SOURCE_PACK}
          className="pl-9 font-mono text-xs"
        />
      </div>
      <p className="mt-1.5 text-xs text-muted-foreground">
        Pinned manifest · {APPROVED_SOURCE_COUNT} approved sources
      </p>
    </div>
  );
}

function BudgetFieldset({
  maxCost,
  costValid,
  costErrorMessage,
  isPending,
  onMaxCostChange,
}: {
  maxCost: string;
  costValid: boolean;
  costErrorMessage: string;
  isPending: boolean;
  onMaxCostChange: (value: string) => void;
}) {
  return (
    <fieldset>
      <legend className="workbench-kicker">Model-call budget</legend>
      <p className="mt-1 text-xs leading-5 text-muted-foreground">
        Reported provider costs can exceed this model-call budget when an unpriced call
        overshoots and is detected after completion.
      </p>
      <div className="mt-2 max-w-xs">
        <label htmlFor="cost-budget" className="text-sm font-semibold">
          Cost limit
        </label>
        <div className="relative mt-1.5">
          <span
            aria-hidden="true"
            className="absolute left-3 top-2 text-sm text-muted-foreground"
          >
            $
          </span>
          <Input
            id="cost-budget"
            type="number"
            inputMode="decimal"
            min="0"
            step="any"
            required
            disabled={isPending}
            value={maxCost}
            onChange={(event) => {
              onMaxCostChange(event.target.value);
            }}
            className="pl-7 pr-14"
            aria-invalid={!costValid}
            aria-describedby={
              costValid ? 'cost-budget-unit' : 'cost-budget-unit cost-budget-error'
            }
          />
          <span
            id="cost-budget-unit"
            className="pointer-events-none absolute right-3 top-2 text-sm text-muted-foreground"
          >
            USD
          </span>
        </div>
        {costValid ? null : (
          <p id="cost-budget-error" className="mt-1.5 text-xs leading-5 text-destructive">
            {costErrorMessage}
          </p>
        )}
      </div>
    </fieldset>
  );
}

function ProviderSummaryBox({
  workflow,
  providerDisplay,
}: {
  workflow: CatalogWorkflow;
  providerDisplay: ProviderDisplaySummary;
}) {
  const timeoutSuffix =
    workflow.budget?.taskTimeoutSeconds === null || workflow.budget?.taskTimeoutSeconds === undefined
      ? ''
      : ` · Task timeout: ${String(workflow.budget.taskTimeoutSeconds)}s`;
  return (
    <div className="rounded-md border bg-muted/20 p-3">
      <p className="workbench-kicker">Configured provider</p>
      <p className="mt-1 text-sm font-semibold">{providerDisplay.label}</p>
      <p className="mt-0.5 text-xs leading-5 text-muted-foreground">{providerDisplay.detail}</p>
      {workflow.budget?.dailyBudgetLimitUsd ? (
        <p className="mt-1.5 text-xs text-muted-foreground">
          Daily spend cap: ${workflow.budget.dailyBudgetLimitUsd} USD{timeoutSuffix}
        </p>
      ) : null}
    </div>
  );
}

export function ControlledRunFormFields({
  workflow,
  isCanonicalCorpusWorkflow,
  customObjective,
  objectiveMissing,
  providerDisplay,
  maxCost,
  costValid,
  costErrorMessage,
  isPending,
  onObjectiveChange,
  onMaxCostChange,
}: {
  workflow: CatalogWorkflow;
  isCanonicalCorpusWorkflow: boolean;
  customObjective: string;
  objectiveMissing: boolean;
  providerDisplay: ProviderDisplaySummary;
  maxCost: string;
  costValid: boolean;
  costErrorMessage: string;
  isPending: boolean;
  onObjectiveChange: (value: string) => void;
  onMaxCostChange: (value: string) => void;
}) {
  return (
    <div className="space-y-6 p-4 sm:p-6 lg:border-r">
      <div>
        <label htmlFor="controlled-objective" className="workbench-kicker">
          {isCanonicalCorpusWorkflow ? 'Fixed objective' : 'Research objective'}
        </label>
        <textarea
          id="controlled-objective"
          readOnly={isCanonicalCorpusWorkflow}
          disabled={isPending}
          placeholder={
            isCanonicalCorpusWorkflow
              ? undefined
              : 'Enter a specific research question or literature objective…'
          }
          value={isCanonicalCorpusWorkflow ? FIXED_OBJECTIVE : customObjective}
          onChange={(event) => {
            onObjectiveChange(event.target.value);
          }}
          rows={4}
          aria-invalid={objectiveMissing}
          aria-describedby={objectiveMissing ? 'controlled-objective-hint' : undefined}
          className="mt-2 min-h-28 w-full resize-none rounded-md border bg-muted/25 px-3 py-3 text-sm leading-6 shadow-sm"
        />
        {objectiveMissing ? (
          <p
            id="controlled-objective-hint"
            className="mt-1.5 text-xs leading-5 text-muted-foreground"
          >
            Enter a deliberate research question before starting a live run.
          </p>
        ) : null}
      </div>

      {isCanonicalCorpusWorkflow ? <SourcePackField /> : null}
      <ProviderSummaryBox workflow={workflow} providerDisplay={providerDisplay} />

      <BudgetFieldset
        maxCost={maxCost}
        costValid={costValid}
        costErrorMessage={costErrorMessage}
        isPending={isPending}
        onMaxCostChange={onMaxCostChange}
      />
    </div>
  );
}
