import { History } from 'lucide-react';
import type {
  EvaluationDeliveryState,
  useRunEvaluations,
  useRunEvents,
  useRunTasks,
} from '@/api/runs';
import type { Evaluation, Event, PresentationState, Task } from '@/api/workbench';
import { IssuesBanner } from '@/components/runs/IssuesBanner';
import { RunEvaluationPanel } from '@/components/runs/RunEvaluationPanel';
import { EventItem, TaskItem } from './RunDetailLogItems';
import { EvaluationDeliveryNotice } from './RunDetailNotices';
import { CollectionStateNotice } from './RunDetailStateNotices';
import { orderEvents, orderTasks } from './runDetailOrder';

export function RunLogSection({
  tasksQuery,
  tasksState,
  taskIntegrityIssues,
  inspectableTasks,
  eventsQuery,
  eventsState,
  eventIntegrityIssues,
  inspectableEvents,
}: {
  tasksQuery: ReturnType<typeof useRunTasks>;
  tasksState: PresentationState;
  taskIntegrityIssues: readonly string[];
  inspectableTasks: readonly Task[];
  eventsQuery: ReturnType<typeof useRunEvents>;
  eventsState: PresentationState;
  eventIntegrityIssues: readonly string[];
  inspectableEvents: readonly Event[];
}) {
  return (
    <section aria-labelledby="run-log-heading">
      <p className="workbench-kicker">Execution history</p>
      <h3 id="run-log-heading" className="mt-1 font-editorial text-2xl">Ordered research log</h3>
      <div className="mt-4">
        <CollectionStateNotice label="Tasks" state={tasksState} query={tasksQuery} retry={() => void tasksQuery.refetch()} />
        {tasksState === 'partial' ? (
          <IssuesBanner heading="Some task fields could not be interpreted." issues={tasksQuery.data?.presentation.issues ?? []} className="mb-4" />
        ) : null}
        <IssuesBanner heading="Some task records failed run-integrity checks." issues={taskIntegrityIssues} className="mb-4" />
        {tasksState === 'ready' || tasksState === 'partial' ? (
          <ol className="run-task-log">
            {orderTasks(inspectableTasks).map((task) => <TaskItem key={task.id} task={task} />)}
          </ol>
        ) : null}
      </div>
      <div className="mt-8 border-t border-border pt-6">
        <div className="flex items-center gap-2">
          <History aria-hidden="true" className="h-4 w-4 text-muted-foreground" />
          <h4 className="font-editorial text-lg">Lifecycle events</h4>
        </div>
        <div className="mt-3">
          <CollectionStateNotice label="Events" state={eventsState} query={eventsQuery} retry={() => void eventsQuery.refetch()} />
          {eventsQuery.data?.hasMore ? (
            <IssuesBanner
              heading={`Showing first ${eventsQuery.data.items.length.toLocaleString('en-US')} event records.`}
              issues={[
                eventsQuery.data.nextCursor
                  ? `Additional events exist beyond the page limit (next cursor: ${eventsQuery.data.nextCursor}).`
                  : 'Additional events exist beyond the page limit.',
              ]}
              className="mb-4"
            />
          ) : null}
          {eventsState === 'partial' ? (
            <IssuesBanner heading="Some event fields could not be interpreted." issues={eventsQuery.data?.presentation.issues ?? []} className="mb-4" />
          ) : null}
          <IssuesBanner heading="Some event records failed run-integrity checks." issues={eventIntegrityIssues} className="mb-4" />
          {eventsState === 'ready' || eventsState === 'partial' ? (
            <ol>{orderEvents(inspectableEvents).map((event) => <EventItem key={event.id} event={event} />)}</ol>
          ) : null}
        </div>
      </div>
    </section>
  );
}

export function RunEvaluationSection({
  evaluationsQuery,
  evaluationsState,
  evaluationDeliveryState,
  awaitingPostTerminalEval,
  postTerminalEvalPollExhausted,
  postTerminalEvalRounds,
  evaluationIntegrityIssues,
  inspectableEvaluations,
  onRefreshEvaluations,
}: {
  evaluationsQuery: ReturnType<typeof useRunEvaluations>;
  evaluationsState: PresentationState;
  evaluationDeliveryState: EvaluationDeliveryState | null;
  awaitingPostTerminalEval: boolean;
  postTerminalEvalPollExhausted: boolean;
  postTerminalEvalRounds: number;
  evaluationIntegrityIssues: readonly string[];
  inspectableEvaluations: readonly Evaluation[];
  onRefreshEvaluations: () => void;
}) {
  const hasUnattempted = (evaluationsQuery.data?.evaluatorStates ?? []).some(
    (entry) => entry.status === 'not-attempted',
  );
  const suppressEmptyNotice =
    evaluationsState === 'empty' &&
    (hasUnattempted ||
      evaluationDeliveryState === 'disabled' ||
      evaluationDeliveryState === 'queued' ||
      evaluationDeliveryState === 'failed');
  const showPanel =
    evaluationsQuery.data !== undefined &&
    (evaluationsState === 'ready' ||
      evaluationsState === 'partial' ||
      (evaluationsState === 'empty' && hasUnattempted));
  return (
    <section aria-labelledby="run-evaluation-heading">
      <p className="workbench-kicker">Independent assessment</p>
      <h3 id="run-evaluation-heading" className="mt-1 font-editorial text-2xl">Evaluation ledger</h3>
      <div className="mt-4">
        <EvaluationDeliveryNotice
          deliveryState={evaluationDeliveryState}
          awaitingPostTerminalEval={awaitingPostTerminalEval}
          pollExhausted={postTerminalEvalPollExhausted}
          pollRounds={postTerminalEvalRounds}
          isRefreshing={evaluationsQuery.isFetching}
          onRefresh={onRefreshEvaluations}
        />
        {suppressEmptyNotice ? null : (
          <CollectionStateNotice
            label="Evaluations"
            state={evaluationsState}
            query={evaluationsQuery}
            retry={() => void evaluationsQuery.refetch()}
          />
        )}
        {evaluationsState === 'partial' ? (
          <IssuesBanner heading="Some evaluation fields could not be interpreted." issues={evaluationsQuery.data?.presentation.issues ?? []} className="mb-4" />
        ) : null}
        <IssuesBanner heading="Some evaluation records failed run-integrity checks." issues={evaluationIntegrityIssues} className="mb-4" />
        {showPanel ? (
          <RunEvaluationPanel
            evaluations={[...inspectableEvaluations]}
            evaluatorStates={evaluationsQuery.data.evaluatorStates}
          />
        ) : null}
      </div>
    </section>
  );
}
