import { getAccessToken } from '@/api/auth';
import {
  CITATION_EXCERPT_TTL_MS,
  fetchCitedPassageExcerpt,
  type CitedPassageExcerptResult,
  type ReportCitationHandle,
  type ReportFinding,
  type ResearchReportView,
} from '@/api/runs';

export interface ActiveCitationState {
  key: string;
  findingId: string;
  citation: ReportCitationHandle;
  status: 'loading' | 'available' | 'unavailable' | 'expired';
  excerpt: string | null;
  locator: string | null;
  contentSha256: string | null;
  excerptSha256: string | null;
  reason: string | null;
}

export interface CitationActivationInput {
  key: string;
  finding: ReportFinding;
  citation: ReportCitationHandle;
  buttonEl: HTMLButtonElement;
}

export const EXPIRED_MESSAGE =
  'Excerpt expired after 30 seconds. Activate the citation again to load a fresh excerpt.';
export const PURGED_MESSAGE = 'Source was purged or is no longer available.';
export const CITATION_PURGE_POLL_INTERVAL_MS = 5_000;

export function subscribeWindowClearListeners(
  clearCitation: (announcement?: string) => void,
): () => void {
  const handleBlurOrHide = () => {
    clearCitation();
  };
  const handleVisibility = () => {
    if (document.visibilityState === 'hidden') clearCitation();
  };
  const handleStorage = (event: StorageEvent) => {
    if (event.key === null || event.key === 'cerebro.access_token') {
      clearCitation('Citation excerpt cleared after account change.');
    }
  };
  window.addEventListener('blur', handleBlurOrHide);
  window.addEventListener('pagehide', handleBlurOrHide);
  document.addEventListener('visibilitychange', handleVisibility);
  window.addEventListener('storage', handleStorage);
  return () => {
    window.removeEventListener('blur', handleBlurOrHide);
    window.removeEventListener('pagehide', handleBlurOrHide);
    document.removeEventListener('visibilitychange', handleVisibility);
    window.removeEventListener('storage', handleStorage);
  };
}

export function emptyCitation(
  input: { key: string; findingId: string; citation: ReportCitationHandle },
  status: ActiveCitationState['status'],
  reason: string | null = null,
): ActiveCitationState {
  return {
    key: input.key,
    findingId: input.findingId,
    citation: input.citation,
    status,
    excerpt: null,
    locator: null,
    contentSha256: null,
    excerptSha256: null,
    reason,
  };
}

export function resolveCitationState(
  input: CitationActivationInput,
  result: CitedPassageExcerptResult,
): ActiveCitationState {
  if (result.status === 'available' && result.excerpt !== null) {
    return {
      key: input.key,
      findingId: input.finding.findingId,
      citation: input.citation,
      status: 'available',
      excerpt: result.excerpt,
      locator: result.locator,
      contentSha256: result.contentSha256,
      excerptSha256: result.excerptSha256,
      reason: null,
    };
  }
  return emptyCitation(
    { key: input.key, findingId: input.finding.findingId, citation: input.citation },
    'unavailable',
    'The cited passage could not be verified or is no longer available.',
  );
}

export function scrollAndFocusElement(node: HTMLElement | null, block: ScrollLogicalPosition) {
  if (!node) return;
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  node.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block });
  node.focus({ preventScroll: block === 'nearest' });
}

export interface FetchContext {
  runId: string;
  input: CitationActivationInput;
  evidenceId: string;
  gen: number;
  signal: AbortSignal;
  isCurrentGen: (gen: number) => boolean;
  clearExpiryTimer: () => void;
  setActive: (next: ActiveCitationState | null) => void;
  clearCitation: (announcement?: string) => void;
  expireActiveKey: (key: string, gen: number) => void;
  focusExcerpt: () => void;
  onAnnounce: (message: string) => void;
}

export function buildResolvableCitedEvidenceByClaim(
  reportView: ResearchReportView | null,
): ReadonlyMap<string, ReadonlySet<string>> {
  const byClaim = new Map<string, Set<string>>();
  if (reportView === null) {
    return byClaim;
  }
  for (const finding of reportView.findings) {
    const resolvableIds = finding.citations.flatMap((citation) =>
      citation.resolvable && citation.evidenceId !== null ? [citation.evidenceId] : [],
    );
    if (resolvableIds.length === 0) {
      continue;
    }
    for (const claimId of finding.claimIds) {
      const existing = byClaim.get(claimId) ?? new Set<string>();
      for (const evidenceId of resolvableIds) {
        existing.add(evidenceId);
      }
      byClaim.set(claimId, existing);
    }
  }
  return byClaim;
}

export function runCitedPassageFetch(ctx: FetchContext) {
  const activationToken = getAccessToken();
  const activatedAt = Date.now();
  void fetchCitedPassageExcerpt({
    runId: ctx.runId,
    evidenceId: ctx.evidenceId,
    citationHandle: ctx.input.citation.handle,
    signal: ctx.signal,
    timeoutMs: CITATION_EXCERPT_TTL_MS,
  })
    .then((result) => {
      if (!ctx.isCurrentGen(ctx.gen)) return;
      if (getAccessToken() !== activationToken) {
        ctx.clearCitation('Citation excerpt cleared after account change.');
        return;
      }
      if (Date.now() - activatedAt >= CITATION_EXCERPT_TTL_MS) {
        ctx.expireActiveKey(ctx.input.key, ctx.gen);
        return;
      }
      const next = resolveCitationState(ctx.input, result);
      if (next.status !== 'available') {
        ctx.clearExpiryTimer();
      }
      ctx.setActive(next);
      const msg =
        next.status === 'available'
          ? `Loaded cited passage from ${ctx.input.citation.sourceRef}.`
          : `Cited passage from ${ctx.input.citation.sourceRef} is unavailable.`;
      ctx.onAnnounce(msg);
      ctx.focusExcerpt();
    })
    .catch(() => {
      if (!ctx.isCurrentGen(ctx.gen)) return;
      ctx.clearExpiryTimer();
      ctx.setActive(
        emptyCitation(
          { key: ctx.input.key, findingId: ctx.input.finding.findingId, citation: ctx.input.citation },
          'unavailable',
          'The cited passage could not be loaded.',
        ),
      );
      ctx.onAnnounce(`Cited passage from ${ctx.input.citation.sourceRef} is unavailable.`);
      ctx.focusExcerpt();
    });
}
