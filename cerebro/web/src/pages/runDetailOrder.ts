import type { Event, Task } from '@/api/workbench';

function timestampOrder(value: string | null): number {
  if (value === null) return Number.POSITIVE_INFINITY;
  const timestamp = Date.parse(value);
  return Number.isFinite(timestamp) ? timestamp : Number.POSITIVE_INFINITY;
}

function mergeSorted<T>(
  left: readonly T[],
  right: readonly T[],
  compare: (a: T, b: T) => number,
): T[] {
  const result: T[] = [];
  let leftIndex = 0;
  let rightIndex = 0;
  while (leftIndex < left.length && rightIndex < right.length) {
    if (compare(left[leftIndex], right[rightIndex]) <= 0) {
      result.push(left[leftIndex]);
      leftIndex += 1;
    } else {
      result.push(right[rightIndex]);
      rightIndex += 1;
    }
  }
  return [...result, ...left.slice(leftIndex), ...right.slice(rightIndex)];
}

function stableSort<T>(items: readonly T[], compare: (a: T, b: T) => number): T[] {
  if (items.length <= 1) return [...items];
  const mid = Math.floor(items.length / 2);
  return mergeSorted(
    stableSort(items.slice(0, mid), compare),
    stableSort(items.slice(mid), compare),
    compare,
  );
}

export function orderTasks(tasks: readonly Task[]): Task[] {
  return stableSort(
    tasks,
    (a, b) => timestampOrder(a.startedAt) - timestampOrder(b.startedAt) || a.id.localeCompare(b.id),
  );
}

export function orderEvents(events: readonly Event[]): Event[] {
  return stableSort(
    events,
    (a, b) =>
      timestampOrder(a.occurredAt) - timestampOrder(b.occurredAt) || a.id.localeCompare(b.id),
  );
}
