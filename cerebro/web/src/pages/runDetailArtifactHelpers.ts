import type { RunArtifact, RunSubresourceOptions } from '@/api/runs';
import type { Run } from '@/api/workbench';

export interface RunArtifactSelection {
  artifactIntegrityIssues: string[];
  rawPrimaryArtifact: RunArtifact | null;
  hydrationPrimaryArtifact: RunArtifact | null;
}

export interface EvidenceSubresourceParams {
  runStatus: RunSubresourceOptions['runStatus'];
  artifactsPending: boolean;
  primaryArtifact: RunArtifact | null;
}

function hasArtifactPayload(artifact: RunArtifact): boolean {
  return artifact.claims.length > 0 || artifact.content !== null;
}

function isArtifactOwnedByRun(artifact: RunArtifact, run: Run): boolean {
  if (artifact.runId !== run.id) {
    return false;
  }
  return !run.artifactReferencesReported || run.artifactIds.includes(artifact.id);
}

export function selectPrimaryArtifact(
  artifacts: readonly RunArtifact[],
): RunArtifact | null {
  let payloadCandidate: RunArtifact | null = null;
  for (const artifact of artifacts) {
    if (artifact.type === 'research_report') {
      return artifact;
    }
    if (payloadCandidate === null && hasArtifactPayload(artifact)) {
      payloadCandidate = artifact;
    }
  }
  return payloadCandidate ?? artifacts[0] ?? null;
}

export function resolveRunArtifactSelection(
  artifacts: readonly RunArtifact[],
  run: Run | null,
): RunArtifactSelection {
  if (run === null) {
    return {
      artifactIntegrityIssues: [],
      rawPrimaryArtifact: null,
      hydrationPrimaryArtifact: selectPrimaryArtifact(artifacts),
    };
  }

  const ownedArtifacts: RunArtifact[] = [];
  const artifactIntegrityIssues: string[] = [];
  for (const artifact of artifacts) {
    if (isArtifactOwnedByRun(artifact, run)) {
      ownedArtifacts.push(artifact);
    } else {
      artifactIntegrityIssues.push(
        `Artifact ${artifact.id} is not owned and referenced by this run.`,
      );
    }
  }

  const rawPrimaryArtifact = selectPrimaryArtifact(ownedArtifacts);
  return {
    artifactIntegrityIssues,
    rawPrimaryArtifact,
    hydrationPrimaryArtifact: rawPrimaryArtifact,
  };
}

export function shouldSkipEvidenceExcerptHydration(
  artifact: RunArtifact | null,
): boolean {
  if (artifact === null) {
    return false;
  }
  if (artifact.reportMode === 'unavailable') {
    return true;
  }
  return artifact.reportMode === 'v2' && artifact.reportView !== null;
}

export function buildEvidenceSubresourceOptions(
  params: EvidenceSubresourceParams,
): RunSubresourceOptions {
  return {
    runStatus: params.runStatus,
    enabled: !params.artifactsPending,
    skipExcerptHydration: shouldSkipEvidenceExcerptHydration(params.primaryArtifact),
  };
}
