import type { RunArtifact } from '@/api/runs';
import type { ClaimSupport, Evidence, Run } from '@/api/workbench';
import { buildResolvableCitedEvidenceByClaim } from '@/components/runs/citedPassageHelpers';

export { buildResolvableCitedEvidenceByClaim };

const EMPTY_EVIDENCE_IDS: ReadonlySet<string> = new Set();

export interface ClaimEvidenceIntegrityParams {
  run: Run | null;
  primaryArtifact: RunArtifact | null;
  evidenceState: string;
  evidenceTruncated: boolean;
  loadedEvidenceIds: ReadonlySet<string>;
  inspectableEvidenceById: ReadonlyMap<string, Evidence>;
}

export interface ResolvedPrimaryArtifactClaims {
  claims: readonly ClaimSupport[];
  unmatchedClaimIssues: string[];
}

interface SingleEvidenceContext {
  run: Run | null;
  isV2Report: boolean;
  evidenceTruncated: boolean;
  loadedEvidenceIds: ReadonlySet<string>;
  inspectableEvidenceById: ReadonlyMap<string, Evidence>;
  resolvableEvidenceByClaim: ReadonlyMap<string, ReadonlySet<string>>;
}

function mergeArtifactAndLiveClaims(
  artifactClaims: readonly ClaimSupport[],
  liveClaims: readonly ClaimSupport[],
): ClaimSupport[] {
  const liveById = new Map(liveClaims.map((claim) => [claim.claimId, claim]));
  const updated = artifactClaims.map((claim) => liveById.get(claim.claimId) ?? claim);
  const existingIds = new Set(artifactClaims.map((claim) => claim.claimId));
  const appended = liveClaims.filter((claim) => !existingIds.has(claim.claimId));
  return [...updated, ...appended];
}

export function resolvePrimaryArtifactClaims(
  rawPrimaryArtifact: RunArtifact | null,
  liveClaims: readonly ClaimSupport[],
  shouldOverlayLiveClaims: boolean,
): ResolvedPrimaryArtifactClaims {
  if (rawPrimaryArtifact === null) {
    return { claims: [], unmatchedClaimIssues: [] };
  }
  const merged = shouldOverlayLiveClaims
    ? mergeArtifactAndLiveClaims(rawPrimaryArtifact.claims, liveClaims)
    : rawPrimaryArtifact.claims;
  if (rawPrimaryArtifact.reportMode !== 'v2' || rawPrimaryArtifact.reportView === null) {
    return { claims: merged, unmatchedClaimIssues: [] };
  }
  const allowedClaimIds = new Set(
    rawPrimaryArtifact.reportView.findings.flatMap((finding) => finding.claimIds),
  );
  const claims: ClaimSupport[] = [];
  const unmatchedClaimIssues: string[] = [];
  for (const claim of merged) {
    if (allowedClaimIds.has(claim.claimId)) {
      claims.push(claim);
    } else {
      unmatchedClaimIssues.push(
        `Claim ${claim.claimId} is not listed in the v2 report findings; its reported support cannot be independently verified.`,
      );
    }
  }
  return { claims, unmatchedClaimIssues };
}

function isUsableClaimEvidence(
  evidence: Evidence | undefined,
  isV2Report: boolean,
  hasResolvableCitation: boolean,
): boolean {
  if (evidence === undefined) {
    return false;
  }
  const available = evidence.availability === 'available' || evidence.availability === 'partial';
  if (!available) {
    return false;
  }
  return evidence.excerpt !== null || (isV2Report && hasResolvableCitation);
}

function isOutOfRunInventory(run: Run | null, evidenceId: string): boolean {
  return run?.evidenceReferencesReported === true && !run.evidenceIds.includes(evidenceId);
}

function collectMissingEvidenceIssue(
  claimId: string,
  evidenceId: string,
  ctx: SingleEvidenceContext,
): string[] {
  const unobserved =
    ctx.evidenceTruncated &&
    !ctx.loadedEvidenceIds.has(evidenceId) &&
    !isOutOfRunInventory(ctx.run, evidenceId);
  if (unobserved) {
    return [];
  }
  return [
    `Claim ${claimId} references missing evidence ${evidenceId}; its reported support cannot be independently verified.`,
  ];
}

function collectSingleEvidenceIssue(
  claimId: string,
  evidenceId: string,
  ctx: SingleEvidenceContext,
): string[] {
  const evidence = ctx.inspectableEvidenceById.get(evidenceId);
  if (evidence === undefined) {
    return collectMissingEvidenceIssue(claimId, evidenceId, ctx);
  }
  if (evidence.availability !== 'available' && evidence.availability !== 'partial') {
    return [
      `Claim ${claimId} references evidence ${evidenceId}, but its availability is ${evidence.availability}; reported support cannot be independently verified.`,
    ];
  }
  if (evidence.excerpt !== null) {
    return [];
  }
  if (!ctx.isV2Report) {
    return [
      `Claim ${claimId} references evidence ${evidenceId}, but no exact excerpt is available; reported support cannot be independently verified.`,
    ];
  }
  const resolvableIds = ctx.resolvableEvidenceByClaim.get(claimId) ?? EMPTY_EVIDENCE_IDS;
  if (!resolvableIds.has(evidenceId)) {
    return [
      `Claim ${claimId} references evidence ${evidenceId}, which has no resolvable citation in the corresponding report finding; reported support cannot be independently verified.`,
    ];
  }
  return [];
}

export function collectClaimEvidenceIntegrityIssues(
  params: ClaimEvidenceIntegrityParams,
): string[] {
  if (!['ready', 'partial', 'empty'].includes(params.evidenceState) || params.primaryArtifact === null) {
    return [];
  }
  const reportView =
    params.primaryArtifact.reportMode === 'v2' ? params.primaryArtifact.reportView : null;
  const isV2Report = reportView !== null;
  const resolvableEvidenceByClaim = buildResolvableCitedEvidenceByClaim(reportView);
  const ctx: SingleEvidenceContext = {
    run: params.run,
    isV2Report,
    evidenceTruncated: params.evidenceTruncated,
    loadedEvidenceIds: params.loadedEvidenceIds,
    inspectableEvidenceById: params.inspectableEvidenceById,
    resolvableEvidenceByClaim,
  };
  return params.primaryArtifact.claims.flatMap((claim) => {
    if (claim.status !== 'supported' && claim.status !== 'partially-supported') {
      return [];
    }
    if (claim.evidenceIds.length === 0) {
      return [
        `Claim ${claim.claimId} reports ${claim.status} without any linked evidence; its reported support cannot be independently verified.`,
      ];
    }
    const resolvableIds = resolvableEvidenceByClaim.get(claim.claimId) ?? EMPTY_EVIDENCE_IDS;
    const hasUsable = claim.evidenceIds.some((id) =>
      isUsableClaimEvidence(
        params.inspectableEvidenceById.get(id),
        isV2Report,
        resolvableIds.has(id),
      ),
    );
    if (claim.status === 'partially-supported' && hasUsable) {
      return [];
    }
    return claim.evidenceIds.flatMap((evidenceId) =>
      collectSingleEvidenceIssue(claim.claimId, evidenceId, ctx),
    );
  });
}
