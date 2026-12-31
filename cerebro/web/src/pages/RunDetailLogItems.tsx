import { lifecycleSemantics, type Event, type Task } from '@/api/workbench';
import { OriginValueDisplay } from '@/components/runs/OriginValueDisplay';
import { StatusBadge } from '@/components/runs/StatusBadge';
import { formatDurationMs, formatTimestamp } from '@/components/runs/format';

export function TaskItem({ task }: { task: Task }) {
  return (
    <li className="run-log-record">
      <div className="run-log-marker" aria-hidden="true" />
      <div className="min-w-0">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="workbench-kicker">{task.phase}</p>
            <h4 className="mt-1 font-editorial text-lg">{task.purpose}</h4>
          </div>
          <StatusBadge semantics={lifecycleSemantics[task.status]} rawValue={task.rawStatus} />
        </div>
        <dl className="mt-3 flex flex-wrap gap-x-6 gap-y-2 text-sm">
          <div>
            <dt className="inline font-semibold">Attempt </dt>
            <dd className="inline">{task.attempt ?? 'Not reported'}</dd>
          </div>
          <div>
            <dt className="inline font-semibold">Started </dt>
            <dd className="inline">{formatTimestamp(task.startedAt)}</dd>
          </div>
          <div>
            <dt className="inline font-semibold">Duration </dt>
            <dd className="inline">
              <OriginValueDisplay value={task.metrics.durationMs} format={formatDurationMs} />
            </dd>
          </div>
        </dl>
        {task.outputSummary ? (
          <div className="mt-3">
            <p className="workbench-kicker">Output summary</p>
            <p className="mt-1 text-sm leading-6">{task.outputSummary}</p>
          </div>
        ) : null}
        {task.degradationReason ? (
          <div className="mt-3 workbench-status-warning">
            <p className="workbench-kicker">Degradation detail</p>
            <p className="mt-1 text-sm leading-6">{task.degradationReason}</p>
          </div>
        ) : null}
        {task.errorSummary ? (
          <div className="mt-3 workbench-status-failed">
            <p className="workbench-kicker">Failure detail</p>
            <p className="mt-1 text-sm leading-6">{task.errorSummary}</p>
          </div>
        ) : null}
        <details className="run-developer-detail">
          <summary>Task output and tool detail</summary>
          <dl>
            <div>
              <dt>Task ID</dt>
              <dd className="font-mono">{task.id}</dd>
            </div>
            <div>
              <dt>Capability</dt>
              <dd>{task.capability ?? 'Not recorded'}</dd>
            </div>
            <div>
              <dt>Tool invocations</dt>
              <dd>{task.toolInvocations.length || 'None recorded'}</dd>
            </div>
            <div>
              <dt>Dependencies</dt>
              <dd>{task.dependencyIds.join(', ') || 'None recorded'}</dd>
            </div>
          </dl>
        </details>
      </div>
    </li>
  );
}

export function EventItem({ event }: { event: Event }) {
  const hasTransition = event.priorState !== null || event.newState !== null;
  return (
    <li className="run-event-record">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="workbench-kicker">
            {event.type} · event {event.version}
          </p>
          <p className="mt-1 text-sm leading-6">{event.summary}</p>
        </div>
        <time className="text-xs text-muted-foreground">{formatTimestamp(event.occurredAt)}</time>
      </div>
      {hasTransition ? (
        <div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
          {event.priorState ? (
            <StatusBadge
              semantics={lifecycleSemantics[event.priorState]}
              rawValue={event.rawPriorState}
            />
          ) : null}
          {event.priorState && event.newState ? <span aria-hidden="true">→</span> : null}
          {event.newState ? (
            <StatusBadge
              semantics={lifecycleSemantics[event.newState]}
              rawValue={event.rawNewState}
            />
          ) : null}
        </div>
      ) : null}
      <details className="run-developer-detail">
        <summary>Trace and event metadata</summary>
        <dl>
          <div>
            <dt>Event ID</dt>
            <dd className="font-mono">{event.id}</dd>
          </div>
          <div>
            <dt>Trace ID</dt>
            <dd className="font-mono">{event.traceId ?? 'Not recorded'}</dd>
          </div>
          <div>
            <dt>Task ID</dt>
            <dd className="font-mono">{event.taskId ?? 'Not recorded'}</dd>
          </div>
        </dl>
      </details>
    </li>
  );
}
