import { useLocation } from 'react-router-dom';
import type { ResearchReportView } from '@/api/runs';
import type { Evidence } from '@/api/workbench';
import { CitedExcerptDrawer, ReportFindingItem } from './ReportCitationViews';
import { useCitedPassageController } from './useCitedPassageController';

interface ReportCitationPanelProps {
  runId: string;
  artifactId: string;
  reportView: ResearchReportView;
  evidence: readonly Evidence[];
  runEvidenceReferencesReported: boolean;
  runOwnedEvidenceIds: readonly string[];
  onAnnounce: (message: string) => void;
}

function ReportCitationPanelBody({
  runId,
  reportView,
  evidence,
  runEvidenceReferencesReported,
  runOwnedEvidenceIds,
  onAnnounce,
}: Omit<ReportCitationPanelProps, 'artifactId'>) {
  const {
    displayedActive,
    excerptRegionRef,
    canResolveCitation,
    registerButton,
    activateCitation,
    clearCitation,
  } = useCitedPassageController({
    runId,
    evidence,
    runEvidenceReferencesReported,
    runOwnedEvidenceIds,
    onAnnounce,
  });

  return (
    <div className="run-artifact-prose">
      <div className="mb-4">
        <p className="workbench-kicker">Verified report findings</p>
        <p className="mt-1 text-xs text-muted-foreground">
          Citations resolve directly on activation. Presence of a citation does not assert claim support.
        </p>
      </div>
      {reportView.findings.length === 0 ? (
        <p className="text-sm text-muted-foreground">No findings were recorded in this report.</p>
      ) : (
        <ol className="space-y-6">
          {reportView.findings.map((finding, findingIndex) => (
            <ReportFindingItem
              key={finding.findingId}
              finding={finding}
              findingIndex={findingIndex}
              activeKey={displayedActive?.key ?? null}
              activeExpired={displayedActive?.status === 'expired'}
              canResolveCitation={canResolveCitation}
              registerButton={registerButton}
              onActivate={activateCitation}
            />
          ))}
        </ol>
      )}
      {displayedActive ? (
        <CitedExcerptDrawer
          active={displayedActive}
          regionRef={excerptRegionRef}
          onReturn={() => clearCitation('Returned to citation.', displayedActive.key)}
          onClose={() => clearCitation('Closed citation excerpt.', displayedActive.key)}
        />
      ) : null}
    </div>
  );
}

export function ReportCitationPanel(props: ReportCitationPanelProps) {
  const location = useLocation();
  const routeKey = `${props.runId}:${props.artifactId}:${location.pathname}${location.search}${location.hash}`;
  return (
    <ReportCitationPanelBody
      key={routeKey}
      runId={props.runId}
      reportView={props.reportView}
      evidence={props.evidence}
      runEvidenceReferencesReported={props.runEvidenceReferencesReported}
      runOwnedEvidenceIds={props.runOwnedEvidenceIds}
      onAnnounce={props.onAnnounce}
    />
  );
}
