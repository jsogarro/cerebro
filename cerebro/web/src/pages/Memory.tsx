import { useState, type ReactNode } from 'react';
import { Database, Eye, RefreshCw, Trash2, X } from 'lucide-react';
import {
  useDeleteMemoryEntry,
  useMemoryEntries,
  useMemoryEntry,
  type MemoryEntry,
  type MemoryTier,
} from '@/api/memory';
import { WorkbenchStateNotice } from '@/components/runs/WorkbenchStateNotice';
import { describeQueryError } from '@/components/runs/format';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Input } from '@/components/ui/input';

const TIER_OPTIONS: Array<{ value: '' | MemoryTier; label: string }> = [
  { value: '', label: 'All tiers' },
  { value: 'working', label: 'Working' },
  { value: 'episodic', label: 'Episodic' },
  { value: 'semantic', label: 'Semantic' },
  { value: 'procedural', label: 'Procedural' },
];

export function Memory() {
  const [tier, setTier] = useState<'' | MemoryTier>('');
  const [searchText, setSearchText] = useState('');
  const [selectedEntry, setSelectedEntry] = useState<{
    id: string;
    tier: MemoryTier;
  } | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const queryParams = {
    tier: tier || undefined,
    q: searchText.trim() || undefined,
    limit: 50,
  };

  const listQuery = useMemoryEntries(queryParams);
  const detailQuery = useMemoryEntry(
    selectedEntry?.id ?? null,
    selectedEntry?.tier,
  );
  const deleteMutation = useDeleteMemoryEntry();

  const handleDelete = (entry: MemoryEntry) => {
    setDeleteError(null);
    deleteMutation.mutate(
      { memoryId: entry.id, tier: entry.tier },
      {
        onSuccess: () => {
          if (
            selectedEntry?.id === entry.id &&
            selectedEntry?.tier === entry.tier
          ) {
            setSelectedEntry(null);
          }
        },
        onError: (err) => {
          setDeleteError(describeQueryError(err));
        },
      },
    );
  };

  let body: ReactNode;

  if (listQuery.isPending) {
    body = (
      <WorkbenchStateNotice
        tone="loading"
        kicker="Memory status"
        heading="Loading tenant memory"
        message="Fetching memory entries scoped to your organization."
      />
    );
  } else if (listQuery.isError) {
    body = (
      <div className="space-y-4">
        <WorkbenchStateNotice
          announcementRole="alert"
          tone="unavailable"
          icon={Database}
          kicker="Memory status"
          heading="Memory service is unavailable"
          message={`${describeQueryError(listQuery.error)} No placeholder memory data has been substituted.`}
        />
        <Button
          type="button"
          variant="outline"
          disabled={listQuery.isFetching}
          onClick={() => void listQuery.refetch()}
          className="min-h-11"
        >
          <RefreshCw
            aria-hidden="true"
            className={listQuery.isFetching ? 'h-4 w-4 animate-spin' : 'h-4 w-4'}
          />
          {listQuery.isFetching ? 'Retrying memory service…' : 'Retry memory service'}
        </Button>
      </div>
    );
  } else if (!listQuery.data || listQuery.data.items.length === 0) {
    body = (
      <WorkbenchStateNotice
        tone="empty"
        icon={Database}
        kicker="Memory status"
        heading="No memory entries found"
        message="No organization-scoped memory records match the current filter."
      />
    );
  } else {
    body = (
      <div className="space-y-3" role="list" aria-label="Organization memory entries">
        {listQuery.data.items.map((entry) => (
          <Card key={`${entry.tier}-${entry.id}`} role="listitem">
            <CardHeader className="flex flex-row items-start justify-between gap-4 space-y-0 pb-3">
              <div className="min-w-0 space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge variant="secondary">{entry.tier}</Badge>
                  {entry.domain ? (
                    <Badge variant="outline">{entry.domain}</Badge>
                  ) : null}
                  <Badge variant="outline">{entry.trust_classification}</Badge>
                </div>
                <CardTitle className="text-sm font-medium leading-snug">
                  <span className="line-clamp-2 break-words">{entry.content}</span>
                </CardTitle>
              </div>
              <div className="flex flex-shrink-0 items-center gap-2">
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() =>
                    setSelectedEntry({ id: entry.id, tier: entry.tier })
                  }
                  aria-label={`View memory entry ${entry.id}`}
                >
                  <Eye aria-hidden="true" className="mr-1.5 h-3.5 w-3.5" />
                  View
                </Button>
                <Button
                  type="button"
                  variant="destructive"
                  size="sm"
                  disabled={deleteMutation.isPending}
                  onClick={() => handleDelete(entry)}
                  aria-label={`Delete memory entry ${entry.id}`}
                >
                  <Trash2 aria-hidden="true" className="mr-1.5 h-3.5 w-3.5" />
                  Delete
                </Button>
              </div>
            </CardHeader>
            <CardContent className="pt-0 text-xs text-muted-foreground">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                <span className="font-mono">ID: {entry.id}</span>
                <span>Recorded: {new Date(entry.created_at).toLocaleString()}</span>
                {entry.tags.length > 0 ? (
                  <span>Tags: {entry.tags.join(', ')}</span>
                ) : null}
              </div>
            </CardContent>
          </Card>
        ))}
      </div>
    );
  }

  return (
    <section aria-labelledby="memory-heading" className="workbench-page space-y-6">
      <div className="workbench-page-intro space-y-2">
        <p className="workbench-kicker">Organization memory</p>
        <h2
          id="memory-heading"
          className="font-editorial text-3xl tracking-[-0.025em] md:text-4xl"
        >
          Memory
        </h2>
        <p className="max-w-2xl text-sm text-muted-foreground">
          Inspect and delete memory entries stored for your organization across working,
          episodic, semantic, and procedural tiers. Recalled memory is labelled{' '}
          <code className="rounded bg-muted px-1 py-0.5 text-xs">derived_untrusted</code>{' '}
          and is never cited as evidence.
        </p>
      </div>

      <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
        <div className="flex-1 space-y-1.5">
          <label
            htmlFor="memory-search"
            className="text-xs font-medium text-muted-foreground"
          >
            Search memory content
          </label>
          <Input
            id="memory-search"
            type="search"
            value={searchText}
            onChange={(event) => setSearchText(event.target.value)}
            placeholder="Filter by keyword or concept…"
          />
        </div>

        <div className="w-full space-y-1.5 sm:w-48">
          <label
            htmlFor="memory-tier"
            className="text-xs font-medium text-muted-foreground"
          >
            Memory tier
          </label>
          <select
            id="memory-tier"
            value={tier}
            onChange={(event) => setTier(event.target.value as '' | MemoryTier)}
            className="flex h-9 w-full rounded-md border border-input bg-background px-3 py-1 text-sm shadow-sm focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
          >
            {TIER_OPTIONS.map((option) => (
              <option key={option.label} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </div>

        <Button
          type="button"
          variant="outline"
          disabled={listQuery.isFetching}
          onClick={() => void listQuery.refetch()}
        >
          <RefreshCw
            aria-hidden="true"
            className={listQuery.isFetching ? 'mr-2 h-4 w-4 animate-spin' : 'mr-2 h-4 w-4'}
          />
          Refresh
        </Button>
      </div>

      {deleteError ? (
        <div
          role="alert"
          className="rounded-md border border-destructive/40 bg-destructive/10 px-4 py-3 text-sm text-destructive"
        >
          Failed to delete memory entry: {deleteError}
        </div>
      ) : null}

      {selectedEntry ? (
        <Card aria-label="Selected memory entry detail">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-3">
            <CardTitle className="text-base">Memory Entry Detail</CardTitle>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              onClick={() => setSelectedEntry(null)}
              aria-label="Close memory detail"
            >
              <X aria-hidden="true" className="h-4 w-4" />
            </Button>
          </CardHeader>
          <CardContent className="space-y-3 text-sm">
            {detailQuery.isPending ? (
              <p className="text-muted-foreground">Loading entry details…</p>
            ) : detailQuery.isError || !detailQuery.data ? (
              <p role="alert" className="text-destructive">
                {detailQuery.isError
                  ? describeQueryError(detailQuery.error)
                  : 'Memory entry not found.'}
              </p>
            ) : (
              <>
                <div className="flex flex-wrap items-center gap-2">
                  <Badge variant="secondary">{detailQuery.data.tier}</Badge>
                  {detailQuery.data.domain ? (
                    <Badge variant="outline">{detailQuery.data.domain}</Badge>
                  ) : null}
                  <Badge variant="outline">
                    {detailQuery.data.trust_classification}
                  </Badge>
                </div>
                <p className="whitespace-pre-wrap break-words rounded-md border bg-muted/30 p-3">
                  {detailQuery.data.content}
                </p>
                <pre className="overflow-x-auto rounded-md border bg-muted/20 p-3 font-mono text-xs">
                  {JSON.stringify(detailQuery.data.metadata, null, 2)}
                </pre>
              </>
            )}
          </CardContent>
        </Card>
      ) : null}

      {body}
    </section>
  );
}
