import type { RunArtifact, RunRecord, useRunArtifacts, useRunEvidence } from '@/api/runs';
import type { Evidence, PresentationState } from '@/api/workbench';
import { IssuesBanner } from '@/components/runs/IssuesBanner';
import { RunArtifactInspector } from '@/components/runs/RunArtifactInspector';
import { CollectionStateNotice } from './RunDetailStateNotices';

function ArtifactSectionHeader({ itemCount }: { itemCount: number }) {
  return (
    <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
      <div>
        <p className="workbench-kicker">Reading surface</p>
        <h3 id="run-artifact-heading" className="mt-1 font-editorial text-2xl">Research artifact</h3>
      </div>
      {itemCount > 1 ? (
        <p className="text-sm text-muted-foreground">
          {itemCount} artifact records · first referenced record shown
        </p>
      ) : null}
    </div>
  );
}

interface RunArtifactSectionProps {
  id: string;
  run: RunRecord | null;
  artifactsQuery: ReturnType<typeof useRunArtifacts>;
  artifactsState: PresentationState;
  artifactIntegrityIssues: readonly string[];
  evidenceQuery: ReturnType<typeof useRunEvidence>;
  evidenceState: PresentationState;
  primaryArtifact: RunArtifact | null;
  allowUncitedRunEvidence: boolean;
  inspectableEvidence: readonly Evidence[];
  inspectorEvidenceIdentity: string;
  evidenceIssues: readonly string[];
  onRetryArtifacts: () => void;
}

export function RunArtifactSection(props: RunArtifactSectionProps) {
  const {
    id, run, artifactsQuery, artifactsState, artifactIntegrityIssues, evidenceQuery,
    evidenceState, primaryArtifact, allowUncitedRunEvidence, inspectableEvidence,
    inspectorEvidenceIdentity, evidenceIssues, onRetryArtifacts,
  } = props;
  const evidenceData = evidenceQuery.data;
  const evidenceTruncated = evidenceData?.hasMore === true;
  const inspectorKey = allowUncitedRunEvidence
    ? `${id}:${primaryArtifact?.id ?? 'v2'}`
    : `${id}:${primaryArtifact?.id ?? 'evidence-only'}:${inspectorEvidenceIdentity}`;
  return (
    <section aria-labelledby="run-artifact-heading">
      <ArtifactSectionHeader itemCount={artifactsQuery.data?.items.length ?? 0} />
      <CollectionStateNotice label="Artifacts" state={artifactsState} query={artifactsQuery} retry={onRetryArtifacts} />
      {artifactsState === 'partial' ? (
        <IssuesBanner heading="Some artifact fields could not be interpreted." issues={artifactsQuery.data?.presentation.issues ?? []} className="mb-4" />
      ) : null}
      <IssuesBanner heading="Some artifact records failed run-integrity checks." issues={artifactIntegrityIssues} className="mb-4" />
      <CollectionStateNotice label="Evidence" state={evidenceState} query={evidenceQuery} retry={() => void evidenceQuery.refetch()} className="mb-4" />
      {evidenceData?.hasMore ? (
        <IssuesBanner
          heading={`Showing first ${evidenceData.items.length.toLocaleString('en-US')} evidence records.`}
          issues={[
            evidenceData.nextCursor
              ? `Additional evidence exists beyond the page limit (next cursor: ${evidenceData.nextCursor}).`
              : 'Additional evidence exists beyond the page limit.',
          ]}
          className="mb-4"
        />
      ) : null}
      {evidenceState === 'partial' ? (
        <IssuesBanner heading="Some evidence fields could not be interpreted." issues={evidenceData?.presentation.issues ?? []} className="mb-4" />
      ) : null}
      <IssuesBanner heading="Some evidence records failed run-integrity checks." issues={evidenceIssues} className="mb-4" />
      {primaryArtifact || inspectableEvidence.length > 0 ? (
        <RunArtifactInspector
          key={inspectorKey}
          runId={run?.id ?? id}
          artifact={primaryArtifact}
          evidence={[...inspectableEvidence]}
          evidenceState={evidenceState}
          evidenceTruncated={evidenceTruncated}
          fixtureMode={run?.mode === 'fixture'}
          runEvidenceReferencesReported={run?.evidenceReferencesReported ?? false}
          runOwnedEvidenceIds={run?.evidenceIds ?? []}
        />
      ) : null}
    </section>
  );
}
