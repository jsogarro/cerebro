import { OriginValueDisplay } from './OriginValueDisplay';
import type { Evaluation, EvaluationState, EvaluatorStateSummary } from '@/api/workbench';
import { formatTimestamp } from './format';

const statusToneClass: Record<EvaluationState, string> = {
  passed: 'wb-badge--positive',
  warning: 'wb-badge--caution',
  failed: 'wb-badge--critical',
  error: 'wb-badge--critical',
  abstained: 'wb-badge--caution',
  'not-attempted': 'wb-badge--muted',
  'not-run': 'wb-badge--muted',
  unknown: 'wb-badge--caution',
};

const statusLabel: Record<EvaluationState, string> = {
  passed: 'passed',
  warning: 'warning',
  failed: 'failed',
  error: 'error',
  abstained: 'abstained',
  'not-attempted': 'not attempted',
  'not-run': 'not run',
  unknown: 'unknown',
};

export function RunEvaluationPanel({
  evaluations,
  evaluatorStates = [],
}: {
  evaluations: readonly Evaluation[];
  evaluatorStates?: readonly EvaluatorStateSummary[];
}) {
  const unattemptedEvaluators = evaluatorStates.filter(
    (entry) => entry.status === 'not-attempted',
  );
  return (
    <div className="space-y-5">
      {evaluations.map((evaluation) => (
        <article
          key={evaluation.id}
          className="run-audit-record"
          aria-labelledby={`evaluation-${evaluation.id}`}
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="workbench-kicker">Evaluator · {evaluation.method}</p>
              <h4 id={`evaluation-${evaluation.id}`} className="mt-1 font-editorial text-lg">
                {evaluation.evaluatorId}
                <span className="ml-2 font-mono text-xs text-muted-foreground">
                  v{evaluation.evaluatorVersion}
                </span>
              </h4>
            </div>
            <span className={`wb-badge ${statusToneClass[evaluation.status]}`}>
              {statusLabel[evaluation.status]} · severity {evaluation.severity}
            </span>
          </div>
          <p className="mt-3 text-sm leading-6">{evaluation.explanation}</p>
          <dl className="run-audit-meta">
            <div><dt>Evaluated</dt><dd>{formatTimestamp(evaluation.evaluatedAt)}</dd></div>
            <div><dt>Artifact references</dt><dd>{evaluation.artifactIds.join(', ') || 'None recorded'}</dd></div>
            <div><dt>Evidence references</dt><dd>{evaluation.evidenceIds.join(', ') || 'None recorded'}</dd></div>
          </dl>
          {Object.keys(evaluation.metrics).length > 0 ? (
            <div className="mt-4 flex flex-wrap gap-x-6 gap-y-3">
              {Object.entries(evaluation.metrics).map(([name, value]) => (
                <OriginValueDisplay key={name} label={name.replaceAll('_', ' ')} value={value} />
              ))}
            </div>
          ) : null}
          <details className="run-developer-detail">
            <summary>Evaluation developer detail</summary>
            <dl>
              <div><dt>Evaluation ID</dt><dd className="font-mono">{evaluation.id}</dd></div>
              <div><dt>Raw method</dt><dd>{evaluation.rawMethod ?? 'Not applicable'}</dd></div>
              <div><dt>Raw status</dt><dd>{evaluation.rawStatus ?? 'Not applicable'}</dd></div>
              <div><dt>Raw severity</dt><dd>{evaluation.rawSeverity ?? 'Not applicable'}</dd></div>
            </dl>
          </details>
        </article>
      ))}
      {unattemptedEvaluators.map((entry) => (
        <article
          key={`${entry.evaluatorId}@${entry.evaluatorVersion}:${entry.dimension}`}
          className="run-audit-record"
          aria-labelledby={`evaluator-state-${entry.evaluatorId}-${entry.dimension}`}
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="workbench-kicker">Registered evaluator · {entry.dimension}</p>
              <h4
                id={`evaluator-state-${entry.evaluatorId}-${entry.dimension}`}
                className="mt-1 font-editorial text-lg"
              >
                {entry.evaluatorId}
                <span className="ml-2 font-mono text-xs text-muted-foreground">
                  v{entry.evaluatorVersion}
                </span>
              </h4>
            </div>
            <span className={`wb-badge ${statusToneClass[entry.status]}`}>
              {statusLabel[entry.status]}
            </span>
          </div>
          <p className="mt-3 text-sm leading-6 text-muted-foreground">
            No evaluation verdict has been recorded for this dimension yet.
          </p>
        </article>
      ))}
    </div>
  );
}
