"""Build structured report objects from normalized workflow data."""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from html import escape as html_escape
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from structlog import get_logger

from src.core.acquisition.search_result import canonical_url
from src.models.report import (
    Citation,
    Report,
    ReportMetadata,
    ReportSection,
    Visualization,
    VisualizationType,
    format_score,
    strip_control_chars,
)
from src.services.chart_specs import (
    create_confidence_radar_viz,
    create_source_distribution_viz,
)
from src.services.report_config import ReportQualityConfig, ReportTemplateConfig
from src.services.report_source_projection import SourceKind, report_source_label

logger = get_logger()

_MINTED_STATUSES = frozenset({"minted", "minted_partial"})
_RUN_BOUND_COUNTS_KEY = "_run_bound_counts"
_STATUS_LABELS: Mapping[str, str] = {
    "supported": "Supported",
    "partially_supported": "Partially supported",
    "disputed": "Disputed",
    "abstained": "Judge abstained",
    "unsupported": "Unsupported",
}
_SAFE_DOI_RE = re.compile(r"^10\.\d{4,9}/[^\s\"'<>]+$")
_GAP_REASON_LABELS: Mapping[str, str] = {
    "no_evidence_slot": "No verified evidence source is linked to this finding.",
    "claim_unsupported": "Not supported by the linked evidence.",
    "no_claim_support": "Claim support has not been evaluated yet.",
    "evidence_not_in_run": "Referenced evidence is not part of this run.",
    "evidence_not_in_support": "Referenced evidence was not confirmed during evaluation.",
    "missing_metadata": "Required citation metadata could not be confirmed.",
    "metadata_missing": "Required citation metadata could not be confirmed.",
    "metadata_not_verified": "Citation metadata could not be verified.",
}
_TRAILING_ANNOTATION_RE = re.compile(
    r"\s*(?:\(([^()]*)\)|\[([^\[\]]*)\])\s*([.!?]?)\s*$"
)
_ANNOTATION_PREFIX_RE = re.compile(
    r"^(?:evidence(?:_ids?)?|refs?|sources?)\s*:\s*", re.IGNORECASE
)


def _plural(count: int, singular: str) -> str:
    return f"{count} {singular if count == 1 else singular + 's'}"


def _strip_trailing_evidence_ids(text: str, evidence_ids: Sequence[str]) -> str:
    """Remove only trailing bracket/paren groups whose tokens all match known evidence IDs."""
    allowed = {
        eid.strip() for eid in evidence_ids if isinstance(eid, str) and eid.strip()
    }
    if not allowed:
        return text
    cleaned = text.strip()
    while True:
        match = _TRAILING_ANNOTATION_RE.search(cleaned)
        if match is None:
            break
        inner = (match.group(1) if match.group(1) is not None else match.group(2)) or ""
        inner = _ANNOTATION_PREFIX_RE.sub("", inner.strip())
        tokens = [
            tok.strip().strip("\"'")
            for tok in re.split(r"[,;\s]+", inner)
            if tok.strip()
        ]
        if not tokens or not all(tok in allowed for tok in tokens):
            break
        prefix = cleaned[: match.start()].rstrip()
        punct = match.group(3)
        cleaned = (
            f"{prefix}{punct}"
            if punct and not prefix.endswith((".", "!", "?"))
            else prefix
        )
    return cleaned


def _escape_untrusted_md(text: str) -> str:
    """Keep untrusted finding/metadata prose inert in Markdown and HTML."""
    flat = strip_control_chars(text)
    for sep in ("\r", "\n", "\u2028", "\u2029"):
        flat = flat.replace(sep, " ")
    cleaned = html_escape(flat, quote=False)
    for ch in ("[", "]", "`"):
        cleaned = cleaned.replace(ch, f"\\{ch}")
    return cleaned


def _is_run_only(input_data: Mapping[str, Any]) -> bool:
    return (
        input_data.get("citation_binding") == "run_bound"
        and input_data.get("project_id") is None
    )


def _run_bound_counts(input_data: Mapping[str, Any]) -> tuple[int, int] | None:
    """Return ``(minted_citations, distinct_cited_evidence)`` for run-bound reports."""
    if input_data.get("citation_binding") != "run_bound":
        return None
    bound = input_data.get("bound_citations") or []
    minted = [
        item
        for item in bound
        if isinstance(item, Mapping)
        and (item.get("status") is None or item.get("status") in _MINTED_STATUSES)
    ]
    canonical = input_data.get("evidence_paper_ids")
    paper_map = canonical if isinstance(canonical, Mapping) else {}
    distinct_evidence = len(
        {
            str(paper_map.get(item["evidence_id"], item["evidence_id"]))
            for item in minted
            if isinstance(item.get("evidence_id"), str) and item["evidence_id"].strip()
        }
    )
    return len(minted), distinct_evidence


def _safe_http_url(url: object, *, allow_doi: bool = False) -> str | None:
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if strip_control_chars(cleaned) != cleaned or not canonical_url(cleaned):
        return None
    parts = urlsplit(cleaned)
    hostname = (parts.hostname or "").rstrip(".")
    # Only the binder can supply a DOI for a citation, including through a resolver URL.
    if not allow_doi and hostname in {"doi.org", "dx.doi.org"}:
        return None
    if any(ch in cleaned for ch in ('"', "'", "<", ">", " ")):
        return None
    return parts.scheme + cleaned[len(parts.scheme) :]


def _safe_doi_url(doi: object) -> str | None:
    if not isinstance(doi, str):
        return None
    cleaned = strip_control_chars(doi).strip()
    return f"https://doi.org/{cleaned}" if _SAFE_DOI_RE.match(cleaned) else None


def _run_only_stats(input_data: Mapping[str, Any]) -> dict[str, int]:
    minted_count, cited_count = _run_bound_counts(input_data) or (0, 0)
    raw_retrieved = input_data.get("retrieved_evidence_count")
    retrieved_count = (
        max(int(raw_retrieved), cited_count)
        if isinstance(raw_retrieved, int) and not isinstance(raw_retrieved, bool)
        else cited_count
    )
    claims = [c for c in (input_data.get("run_claims") or []) if isinstance(c, Mapping)]
    counts: Counter[str] = Counter()
    for claim in claims:
        if claim.get("ungrounded"):
            counts["ungrounded"] += 1
        elif isinstance(status := claim.get("support_status"), str):
            counts[status] += 1
        else:
            counts["not_evaluated"] += 1
    return {
        "retrieved_evidence_count": retrieved_count,
        "cited_evidence_count": cited_count,
        "minted_citations_count": minted_count,
        "total_claims": len(claims),
        "supported_claims": counts["supported"],
        "partially_supported_claims": counts["partially_supported"],
        "disputed_claims": counts["disputed"],
        "abstained_claims": counts["abstained"],
        "unsupported_claims": counts["unsupported"],
        "ungrounded_claims": counts["ungrounded"],
        "not_evaluated_claims": counts["not_evaluated"],
    }


def _status_breakdown(stats: Mapping[str, int]) -> str:
    ordered = (
        ("supported_claims", "supported"),
        ("partially_supported_claims", "partially supported"),
        ("disputed_claims", "disputed"),
        ("abstained_claims", "judge abstained"),
        ("unsupported_claims", "unsupported"),
        ("ungrounded_claims", "ungrounded"),
        ("not_evaluated_claims", "not evaluated"),
    )
    parts = [f"{stats[key]} {label}" for key, label in ordered if stats.get(key, 0) > 0]
    return ", ".join(parts)


def _source_link_item(
    *,
    title: str | None,
    doi: object,
    source_uri: object,
    in_text: str | None = None,
) -> dict[str, str | None]:
    doi_url = _safe_doi_url(doi)
    source_url = _safe_http_url(source_uri, allow_doi=in_text is None)
    href = doi_url or source_url
    clean_title = strip_control_chars(title).strip() if isinstance(title, str) else ""
    clean_in_text = (
        strip_control_chars(in_text).strip() if isinstance(in_text, str) else ""
    )
    display_title = clean_title or clean_in_text or (source_url or "Verified source")
    return {
        "title": display_title,
        "in_text": clean_in_text or None,
        "href": href,
        "source_href": source_url,
    }


def _format_citation_ref(cit: Mapping[str, Any]) -> str:
    return _escape_untrusted_md(str(cit.get("in_text") or ""))


def _humanize_gap_reason(raw_reason: str) -> str:
    if raw_reason in _GAP_REASON_LABELS:
        return _GAP_REASON_LABELS[raw_reason]
    readable = strip_control_chars(raw_reason).replace("_", " ").strip()
    return (
        f"{readable.capitalize()}." if readable else "Citation could not be verified."
    )


def _format_gap_summary(gaps: Sequence[Mapping[str, Any]]) -> str:
    messages: list[str] = []
    for gap in gaps:
        raw_reason = str(gap.get("reason") or "unresolved")
        base = _escape_untrusted_md(_humanize_gap_reason(raw_reason))
        detail = str(gap.get("detail") or "").strip()
        label = f"{base} ({_escape_untrusted_md(detail)})" if detail else base
        if label not in messages:
            messages.append(label)
    return " ".join(messages) if messages else "No verified citation was minted."


def _claim_status_label(claim: Mapping[str, Any]) -> str:
    if claim.get("ungrounded"):
        return "Ungrounded"
    raw = claim.get("support_status")
    if isinstance(raw, str) and raw in _STATUS_LABELS:
        return _STATUS_LABELS[raw]
    return "Not evaluated"


def _claim_gap_note(
    claim: Mapping[str, Any], matched_gaps: Sequence[Mapping[str, Any]]
) -> str | None:
    if claim.get("ungrounded"):
        return (
            _format_gap_summary(matched_gaps)
            or "No verified evidence source is linked to this finding."
        )
    status = claim.get("support_status")
    if status == "unsupported":
        return "Not supported by the linked evidence."
    if status == "abstained":
        return "Judge abstained — no verified citation was minted."
    if status is None:
        return "Claim support has not been evaluated yet."
    return _format_gap_summary(matched_gaps)


def _citation_source(
    citation: Mapping[str, Any], run_evidence: Mapping[str, Any]
) -> dict[str, str | None]:
    raw = run_evidence.get(str(citation.get("evidence_id") or ""))
    evidence = raw if isinstance(raw, Mapping) else {}
    return _source_link_item(
        title=evidence.get("title"),
        doi=citation.get("doi"),
        source_uri=citation.get("source_uri") or evidence.get("source_uri"),
        in_text=str(citation.get("in_text") or ""),
    )


def _build_claim_view(
    claim: Mapping[str, Any],
    matched_cits: list[Mapping[str, Any]],
    matched_gaps: list[Mapping[str, Any]],
    run_evidence: Mapping[str, Any],
) -> dict[str, Any]:
    known_eids = [
        *(str(eid) for eid in (claim.get("evidence_ids") or [])),
        *(str(eid) for eid in (claim.get("source_evidence_ids") or [])),
        *(str(c.get("evidence_id") or "") for c in matched_cits),
        *(str(g.get("evidence_id") or "") for g in matched_gaps),
    ]
    prose = strip_control_chars(
        _strip_trailing_evidence_ids(str(claim.get("text") or ""), known_eids)
    )
    status_label = _claim_status_label(claim)
    cited_eids: set[str] = set()
    cited_sources: list[dict[str, str | None]] = []
    for cit in matched_cits:
        eid = str(cit.get("evidence_id") or "")
        if eid:
            cited_eids.add(eid)
        cited_sources.append(_citation_source(cit, run_evidence))
    related_sources: list[dict[str, str | None]] = []
    seen_related: set[str] = set()
    for raw_eid in claim.get("source_evidence_ids") or []:
        eid = str(raw_eid)
        if not eid or eid in cited_eids or eid in seen_related:
            continue
        related_meta = run_evidence.get(eid)
        if not isinstance(related_meta, Mapping):
            continue
        seen_related.add(eid)
        related_sources.append(
            _source_link_item(
                title=related_meta.get("title"),
                doi=related_meta.get("doi"),
                source_uri=related_meta.get("source_uri"),
            )
        )
    raw_note = claim.get("explanation")
    judge_note = (
        strip_control_chars(raw_note).strip()
        if isinstance(raw_note, str) and raw_note.strip()
        else None
    )
    gap_note = None if cited_sources else _claim_gap_note(claim, matched_gaps)
    return {
        "text": prose,
        "status_label": status_label,
        "judge_note": judge_note,
        "gap_note": gap_note,
        "cited_sources": cited_sources,
        "related_sources": related_sources,
    }


def _render_claim_markdown(idx: int, item: Mapping[str, Any]) -> list[str]:
    lines = [
        f"{idx}. {_escape_untrusted_md(str(item['text']))}",
        f"   - **Support status:** {item['status_label']}",
    ]
    if item["cited_sources"]:
        refs = "; ".join(
            _escape_untrusted_md(
                f"{s['title']} {s['in_text']}".strip()
                if s.get("in_text") and s["in_text"] != s["title"]
                else str(s["title"])
            )
            for s in item["cited_sources"]
        )
        lines.append(f"   - **Citation support:** {refs}")
    elif item["gap_note"]:
        lines.append(
            f"   - **Citation gap:** {_escape_untrusted_md(str(item['gap_note']))}"
        )
    if item["related_sources"]:
        rel = "; ".join(
            _escape_untrusted_md(str(s["title"])) for s in item["related_sources"]
        )
        lines.append(f"   - **Related source (not cited):** {rel}")
    if item["judge_note"]:
        lines.append(
            f"   - **Evaluation note:** {_escape_untrusted_md(str(item['judge_note']))}"
        )
    return lines


def _render_fallback_run_lines(
    stats: Mapping[str, int],
    bound_citations: list[Mapping[str, Any]],
    gaps: list[Mapping[str, Any]],
) -> list[str]:
    lines = [
        f"This run-bound report cites {_plural(stats['cited_evidence_count'], 'distinct evidence source')} "
        f"across {_plural(stats['minted_citations_count'], 'minted citation')} "
        f"(out of {_plural(stats['retrieved_evidence_count'], 'retrieved evidence source')})."
    ]
    lines.extend(
        f"- **Minted citation:** {_format_citation_ref(cit)}" for cit in bound_citations
    )
    if gaps:
        lines.append(f"- **Unresolved citation gaps:** {_format_gap_summary(gaps)}")
    return lines


def _build_run_only_sections(input_data: Mapping[str, Any]) -> list[ReportSection]:
    stats = _run_only_stats(input_data)
    bound_citations = [
        c for c in (input_data.get("bound_citations") or []) if isinstance(c, Mapping)
    ]
    gaps = [
        g for g in (input_data.get("citation_gaps") or []) if isinstance(g, Mapping)
    ]
    claims = [c for c in (input_data.get("run_claims") or []) if isinstance(c, Mapping)]
    run_evidence = input_data.get("run_evidence")
    evidence_map: Mapping[str, Any] = (
        run_evidence if isinstance(run_evidence, Mapping) else {}
    )

    cits_by_claim: dict[str, list[Mapping[str, Any]]] = {}
    for cit in bound_citations:
        if cid := str(cit.get("claim_id") or ""):
            cits_by_claim.setdefault(cid, []).append(cit)
    gaps_by_claim: dict[str, list[Mapping[str, Any]]] = {}
    for gap in gaps:
        if cid := str(gap.get("claim_id") or ""):
            gaps_by_claim.setdefault(cid, []).append(gap)

    counts_line = (
        f"{_plural(stats['retrieved_evidence_count'], 'retrieved source')} · "
        f"{_plural(stats['cited_evidence_count'], 'cited source')} · "
        f"{_plural(stats['minted_citations_count'], 'minted citation')}"
    )
    items: list[dict[str, Any]] = []
    lines: list[str] = []
    rendered_ids: set[str] = set()
    if claims:
        for idx, claim in enumerate(claims, 1):
            cid = str(claim.get("claim_id") or "")
            rendered_ids.add(cid)
            view = _build_claim_view(
                claim,
                cits_by_claim.get(cid, []),
                gaps_by_claim.get(cid, []),
                evidence_map,
            )
            items.append(view)
            lines.extend(_render_claim_markdown(idx, view))
        # A prose evaluator can cite a sentence within a structured finding.
        # Keep its citation at run level without attributing it to the whole finding.
        unmatched = [
            c
            for c in bound_citations
            if str(c.get("claim_id") or "") not in rendered_ids
        ]
        fallback_summary = "Run citations" if unmatched else ""
        if unmatched:
            lines.extend(["", f"## {fallback_summary}", ""])
        lines.extend(
            f"- **Minted citation:** {_format_citation_ref(c)}" for c in unmatched
        )
        fallback_gap_note: str | None = None
    else:
        fallback_summary = (
            f"This run-bound report cites {_plural(stats['cited_evidence_count'], 'distinct evidence source')} "
            f"across {_plural(stats['minted_citations_count'], 'minted citation')} "
            f"(out of {_plural(stats['retrieved_evidence_count'], 'retrieved evidence source')})."
        )
        unmatched = bound_citations
        fallback_gap_note = _format_gap_summary(gaps) if gaps else None
        lines = _render_fallback_run_lines(stats, bound_citations, gaps)

    run_report_view = {
        "counts_line": counts_line,
        "findings": items,
        "fallback_summary": fallback_summary,
        "fallback_citations": [_citation_source(c, evidence_map) for c in unmatched],
        "fallback_gap_note": fallback_gap_note,
    }
    sections = [
        ReportSection(
            title="Findings",
            content="\n".join(lines),
            level=1,
            metadata={"run_summary": stats, "run_report_view": run_report_view},
        )
    ]
    orphan_gaps = (
        [g for g in gaps if str(g.get("claim_id") or "") not in rendered_ids]
        if claims
        else []
    )
    if orphan_gaps:
        sections.append(
            ReportSection(
                title="Citation Gaps",
                content=f"- {_format_gap_summary(orphan_gaps)}",
                level=1,
            )
        )
    return sections


class ReportStructureBuilder:
    """Build report sections, citations, metadata, summaries, and visualization specs."""

    def __init__(
        self,
        template_config: ReportTemplateConfig,
        quality_config: ReportQualityConfig,
    ) -> None:
        self.template_config = template_config
        self.quality_config = quality_config

    async def build_sections(self, report: Report, input_data: dict[str, Any]) -> None:
        """Build report sections based on configuration and input data."""
        if _is_run_only(input_data):
            report.sections.extend(_build_run_only_sections(input_data))
            return

        report_type = report.configuration.type
        required_sections = self.template_config.get_required_sections(report_type)
        aggregated_results = input_data.get("aggregated_results", {})
        counts = _run_bound_counts(input_data)
        section_results = (
            {**aggregated_results, _RUN_BOUND_COUNTS_KEY: counts}
            if counts is not None
            else aggregated_results
        )

        section_builders = {
            "introduction": self.build_introduction_section,
            "methodology": self.build_methodology_section,
            "literature_review": self.build_literature_section,
            "findings": self.build_findings_section,
            "analysis": self.build_analysis_section,
            "discussion": self.build_discussion_section,
            "conclusions": self.build_conclusions_section,
            "recommendations": self.build_recommendations_section,
            "limitations": self.build_limitations_section,
            "abstract": self.build_abstract_section,
            "results": self.build_results_section,
            "key_findings": self.build_key_findings_section,
            "strategic_insights": self.build_insights_section,
        }

        for section_name in required_sections:
            if (
                section_name == "methodology"
                and not report.configuration.include_methodology
            ):
                continue
            if section_name in section_builders:
                section = await section_builders[section_name](report, section_results)
                if section:
                    report.sections.append(section)

    async def build_introduction_section(
        self, report: Report, results: dict[str, Any]
    ) -> ReportSection | None:
        content = f"""
        This research investigates the following question: "{report.query}"

        The research spans across the following domains: {", ".join(report.domains)}.

        This report presents a comprehensive analysis of the available literature and
        synthesizes key findings to provide insights and recommendations.
        """.strip()

        return ReportSection(title="Introduction", content=content, level=1)

    async def build_methodology_section(
        self, report: Report, results: dict[str, Any]
    ) -> ReportSection | None:
        methodologies = results.get("methodologies", {})

        content = "## Research Methodology\n\n"
        content += "This research employed a systematic approach to data collection and analysis.\n\n"

        if methodologies.get("recommended_approaches"):
            content += "### Recommended Approaches\n"
            for approach in methodologies["recommended_approaches"]:
                content += f"- {approach}\n"

        if methodologies.get("statistical_methods"):
            content += "\n### Statistical Methods\n"
            for method in methodologies["statistical_methods"]:
                content += f"- {method}\n"

        return ReportSection(title="Methodology", content=content, level=1)

    async def build_literature_section(
        self, report: Report, results: dict[str, Any]
    ) -> ReportSection | None:
        """Build literature review section."""
        sources = results.get("sources", [])
        run_bound = results.get(_RUN_BOUND_COUNTS_KEY)
        if run_bound is not None and not sources:
            minted_count, evidence_count = run_bound
            content = (
                "## Literature Review\n\n"
                f"This run-bound report cites {_plural(evidence_count, 'distinct evidence source')} "
                f"across {_plural(minted_count, 'minted citation')}.\n\n"
            )
            return ReportSection(title="Literature Review", content=content, level=1)

        content = (
            f"## Literature Review\n\nThis review examines {len(sources)} sources.\n\n"
        )

        for source in sources[:10]:
            title = source.get("title", "Untitled")
            year = source.get("year", "n.d.")
            content += f"- {title} ({year})\n"
            if source.get("summary"):
                content += f"  {source['summary'][:200]}...\n"

        return ReportSection(title="Literature Review", content=content, level=1)

    async def build_findings_section(
        self, report: Report, results: dict[str, Any]
    ) -> ReportSection | None:
        findings = results.get("findings", {})

        if not findings:
            return None

        section = ReportSection(
            title="Key Findings",
            content=(
                f"The research identified {sum(len(f) for f in findings.values())} "
                f"key findings across {len(findings)} categories."
            ),
            level=1,
        )

        for category, finding_list in findings.items():
            if finding_list:
                subsection_content = ""
                for finding in finding_list:
                    text = (
                        finding.get("text", "")
                        if isinstance(finding, dict)
                        else str(finding)
                    )
                    subsection_content += f"- {text}\n"
                    if isinstance(finding, dict) and finding.get("confidence"):
                        subsection_content += (
                            f"  (Confidence: {finding['confidence']:.2f})\n"
                        )

                subsection = ReportSection(
                    title=category.replace("_", " ").title(),
                    content=subsection_content,
                    level=2,
                )
                section.subsections.append(subsection)

        return section

    async def build_analysis_section(
        self, report: Report, results: dict[str, Any]
    ) -> ReportSection | None:
        comparisons = results.get("comparisons", {})

        content = "## Analysis\n\n"
        content += (
            "This section presents the analytical framework and key comparisons.\n\n"
        )

        if comparisons.get("frameworks"):
            content += "### Comparison Frameworks\n"
            for framework in comparisons["frameworks"]:
                content += f"- {framework}\n"

        if comparisons.get("metrics"):
            content += "\n### Key Metrics\n"
            for metric, value in comparisons["metrics"].items():
                content += f"- {metric}: {value}\n"

        correlation = comparisons.get("correlation_analysis")
        if not correlation and isinstance(
            comparisons.get("statistical_analysis"), dict
        ):
            correlation = comparisons["statistical_analysis"].get(
                "correlation_analysis"
            )
        if isinstance(correlation, dict) and correlation.get("pairs"):
            method_label = (
                "Spearman"
                if correlation.get("method", "spearman") == "spearman"
                else "Pearson"
            )
            ci_pct = round(float(correlation.get("confidence_level", 0.95)) * 100)
            disclaimer = str(
                correlation.get("disclaimer", "association, not causation")
            )
            content += (
                f"\n### Correlation Analysis ({method_label}, Holm-Bonferroni)\n"
                f"Disclaimer: {disclaimer}.\n\n"
            )
            for pair in correlation["pairs"]:
                content += (
                    f"- {pair['x_column']} vs {pair['y_column']} (n={pair['n']}): "
                    f"r={pair['r']:.4f}, {ci_pct}% CI "
                    f"[{pair['ci_low']:.4f}, {pair['ci_high']:.4f}], "
                    f"p={pair['p_value']:.4g}, "
                    f"Holm-adjusted p={pair['p_adjusted']:.4g} "
                    f"({disclaimer})\n"
                )

        return ReportSection(title="Analysis", content=content, level=1)

    async def build_discussion_section(
        self, report: Report, results: dict[str, Any]
    ) -> ReportSection | None:
        insights = results.get("insights", [])
        conflicts = results.get("conflict_resolutions", [])

        content = "## Discussion\n\n"
        content += "This section discusses the implications of the findings.\n\n"

        if insights:
            content += "### Key Insights\n"
            for insight in insights:
                if isinstance(insight, dict):
                    content += f"- {insight.get('text', '')}\n"
                    if insight.get("importance") == "high":
                        content += "  **High importance**\n"
                else:
                    content += f"- {insight}\n"

        if conflicts:
            content += "\n### Resolved Conflicts\n"
            content += f"{len(conflicts)} conflicts were identified and resolved.\n"

        return ReportSection(title="Discussion", content=content, level=1)

    async def build_conclusions_section(
        self, report: Report, results: dict[str, Any]
    ) -> ReportSection | None:
        confidence_score = results.get("confidence_score")
        metrics = results.get("metrics", {})

        if confidence_score is None:
            confidence_text = (
                "Overall confidence in findings: Not evaluated.\n\n"
                "No confidence was recorded for this content, so no confidence "
                "level is claimed."
            )
        else:
            confidence_text = (
                f"Overall confidence in findings: {confidence_score:.2%}\n\n"
                "The evidence suggests that the research question has been "
                f"addressed with {self.get_confidence_level(confidence_score)} "
                "confidence."
            )
        run_bound = results.get(_RUN_BOUND_COUNTS_KEY)
        if run_bound is not None:
            minted_count, evidence_count = run_bound
            synthesis_line = (
                f"This run-bound report includes {_plural(minted_count, 'minted citation')} "
                f"grounded in {_plural(evidence_count, 'distinct cited evidence source')}."
            )
        else:
            synthesis_line = (
                f"This research synthesized findings from {metrics.get('total_sources', 0)} sources\n"
                f"        and {metrics.get('total_citations', 0)} citations."
            )
        content = f"""## Conclusions

        {synthesis_line}

        {confidence_text}
        """.strip()

        return ReportSection(title="Conclusions", content=content, level=1)

    async def build_recommendations_section(
        self, report: Report, results: dict[str, Any]
    ) -> ReportSection | None:
        recommendations = results.get("recommendations", [])

        if not recommendations:
            return None

        content = "## Recommendations\n\nBased on the research findings:\n\n"

        for i, rec in enumerate(recommendations, 1):
            content += f"{i}. {rec}\n"

        return ReportSection(title="Recommendations", content=content, level=1)

    async def build_limitations_section(
        self, report: Report, results: dict[str, Any]
    ) -> ReportSection | None:
        limitations = results.get("limitations", [])
        quality_report = results.get("quality_report", {})
        issues = quality_report.get("issues_found", [])

        content = "## Limitations\n\n"

        if limitations:
            content += "### Research Limitations\n"
            for limitation in limitations:
                content += f"- {limitation}\n"

        if issues:
            content += "\n### Quality Considerations\n"
            for issue in issues:
                if isinstance(issue, dict) and issue.get("severity") == "warning":
                    content += f"- {issue.get('message', '')}\n"

        return ReportSection(title="Limitations", content=content, level=1)

    async def build_abstract_section(
        self, report: Report, results: dict[str, Any]
    ) -> ReportSection | None:
        """Build abstract section for academic papers."""
        run_bound = results.get(_RUN_BOUND_COUNTS_KEY)
        if run_bound is not None and not results.get("sources"):
            minted_count, evidence_count = run_bound
            results_line = (
                f"Results: Run-bound verification bound {_plural(minted_count, 'minted citation')} "
                f"from {_plural(evidence_count, 'distinct cited evidence source')}."
            )
        else:
            results_line = (
                f"Results: Analysis of {len(results.get('sources', []))} sources yielded\n"
                f"        {sum(len(f) for f in results.get('findings', {}).values())} findings."
            )
        content = f"""
        This study investigates: {report.query}

        Methods: Comprehensive research approach across {len(report.domains)} domains.

        {results_line}

        Conclusions: {", ".join(results.get("recommendations", ["Further research recommended"])[:2])}
        """.strip()

        return ReportSection(title="Abstract", content=content, level=1)

    async def build_results_section(
        self, report: Report, results: dict[str, Any]
    ) -> ReportSection | None:
        """Build results section for academic papers."""
        metrics = results.get("metrics", {})
        run_bound = results.get(_RUN_BOUND_COUNTS_KEY)
        if run_bound is not None:
            minted_count, evidence_count = run_bound
            counts_block = (
                f"- Distinct cited evidence sources: {evidence_count}\n"
                f"        - Minted citations: {minted_count}"
            )
        else:
            counts_block = (
                f"- Total sources analyzed: {metrics.get('total_sources', 0)}\n"
                f"        - Citations reviewed: {metrics.get('total_citations', 0)}"
            )

        content = f"""## Results

        ### Quantitative Findings
        {counts_block}
        - Average confidence: {metrics.get("average_confidence", 0):.2%}
        - Coverage score: {metrics.get("coverage_score", 0):.2%}
        """.strip()

        return ReportSection(title="Results", content=content, level=1)

    async def build_key_findings_section(
        self, report: Report, results: dict[str, Any]
    ) -> ReportSection | None:
        """Build key findings section for executive summary."""
        findings = results.get("findings", {})

        top_findings = []
        for _category, finding_list in findings.items():
            for finding in finding_list[:2]:
                if isinstance(finding, dict):
                    top_findings.append(finding.get("text", ""))
                else:
                    top_findings.append(str(finding))

        content = "## Key Findings\n\n"
        for finding in top_findings:
            content += f"• {finding}\n"

        return ReportSection(title="Key Findings", content=content, level=1)

    async def build_insights_section(
        self, report: Report, results: dict[str, Any]
    ) -> ReportSection | None:
        insights = results.get("insights", [])

        high_importance = []
        for insight in insights:
            if isinstance(insight, dict) and insight.get("importance") == "high":
                high_importance.append(insight.get("text", ""))
            elif isinstance(insight, str):
                high_importance.append(insight)

        content = "## Strategic Insights\n\n"
        for insight in high_importance:
            content += f"• {insight}\n"

        return ReportSection(title="Strategic Insights", content=content, level=1)

    async def process_citations(
        self, report: Report, input_data: dict[str, Any]
    ) -> None:
        """Process and format citations from input data."""
        if input_data.get("citation_binding") == "run_bound":
            # Only what the binder minted from the run's evidence is printed;
            # loose citations in the source are not part of a run-bound report.
            seen_refs: set[tuple[str, str, str]] = set()
            for bound in input_data.get("bound_citations", []):
                ref_key = (
                    str(bound.get("evidence_id") or ""),
                    str(bound.get("in_text") or ""),
                    str(bound.get("source_uri") or ""),
                )
                if ref_key in seen_refs:
                    continue
                seen_refs.add(ref_key)
                year = bound.get("year")
                doi = bound.get("doi")
                source_url = _safe_http_url(bound["source_uri"])
                rendered_ref = bound["in_text"]
                if source_url:
                    rendered_ref += f" {source_url}"
                report.add_citation(
                    Citation(
                        id=bound["citation_id"],
                        authors=bound["authors"],
                        title=bound["in_text"],
                        year=int(year) if year and year.isdigit() else None,
                        journal=None,
                        volume=None,
                        issue=None,
                        pages=None,
                        doi=doi,
                        url=source_url,
                        publisher=None,
                        location=None,
                        isbn=None,
                        rendered=rendered_ref,
                    )
                )
            return

        aggregated_results = input_data.get("aggregated_results", {})
        citations_data = aggregated_results.get("citations", [])

        for citation_data in citations_data:
            if isinstance(citation_data, dict):
                citation = Citation(
                    id=citation_data.get("id", str(uuid4())),
                    authors=citation_data.get("authors", ["Unknown"]),
                    title=citation_data.get("title", "Untitled"),
                    year=citation_data.get("year"),
                    journal=citation_data.get("journal"),
                    volume=citation_data.get("volume"),
                    issue=citation_data.get("issue"),
                    pages=citation_data.get("pages"),
                    doi=citation_data.get("doi"),
                    url=citation_data.get("url"),
                    publisher=citation_data.get("publisher"),
                    location=citation_data.get("location"),
                    isbn=citation_data.get("isbn"),
                    rendered=None,
                )
                report.add_citation(citation)

    async def generate_visualizations(
        self, report: Report, input_data: dict[str, Any]
    ) -> None:
        """Generate visualization specifications."""
        aggregated_results = input_data.get("aggregated_results", {})

        sources = aggregated_results.get("sources", [])
        if len({str(source.get("year", "Unknown")) for source in sources}) > 1:
            report.add_visualization(create_source_distribution_viz(sources))

        category_confidence = {
            category: sum(c) / len(c)
            for category, findings in aggregated_results.get("findings", {}).items()
            if (
                c := [
                    f["confidence"]
                    for f in findings
                    if isinstance(f, dict) and f.get("confidence") is not None
                ]
            )
        }
        if len(category_confidence) >= 3:
            report.add_visualization(
                create_confidence_radar_viz(
                    [name.replace("_", " ").title() for name in category_confidence],
                    list(category_confidence.values()),
                )
            )

        # Only domains that sources actually carry are plotted: a pie of
        # domain names with no measured weight would be decoration.
        domain_counts = Counter(
            source["domain"] for source in sources if source.get("domain")
        )
        if len(domain_counts) > 1:
            viz = Visualization(
                id="domain_distribution",
                type=VisualizationType.PIE_CHART,
                title="Sources by Research Domain",
                data={
                    "labels": list(domain_counts),
                    "values": list(domain_counts.values()),
                },
                config={},
                caption=None,
                width=None,
                height=None,
            )
            report.add_visualization(viz)

    async def build_metadata(self, report: Report, input_data: dict[str, Any]) -> None:
        """Build report metadata from input data."""
        metadata_input = input_data.get("metadata", {})
        aggregated_results = input_data.get("aggregated_results", {})
        counts = _run_bound_counts(input_data)

        report.metadata = ReportMetadata(
            workflow_id=metadata_input.get("workflow_id"),
            project_id=input_data.get("project_id"),
            user_id=None,
            total_sources=(
                counts[1]
                if counts is not None
                else len(aggregated_results.get("sources", []))
            ),
            total_citations=(
                counts[0]
                if counts is not None
                else len(aggregated_results.get("citations", []))
            ),
            citation_binding=input_data.get("citation_binding"),
            citation_run_id=input_data.get("citation_run_id"),
            bound_citations=input_data.get("bound_citations", []),
            citation_gaps=input_data.get("citation_gaps", []),
            agents_used=metadata_input.get("agents_used", []),
            quality_score=input_data.get("quality_report", {}).get("quality_score"),
            confidence_score=aggregated_results.get("confidence_score"),
            source_kind=input_data.get("source_kind"),
            evaluation_availability=input_data.get("evaluation_availability"),
            generation_time_seconds=0.0,
            word_count=0,
            page_count=None,
        )

    async def generate_executive_summary(
        self, report: Report, input_data: dict[str, Any]
    ) -> None:
        """Generate executive summary for the report."""
        if _is_run_only(input_data):
            stats = _run_only_stats(input_data)
            run_id = _escape_untrusted_md(str(input_data.get("citation_run_id") or ""))
            provenance = (
                report_source_label(
                    SourceKind.RUN_BOUND.value,
                    input_data.get("evaluation_availability"),
                )
                or "Verified run artifact"
            )
            outcome_lines = [
                f"- Retrieved {_plural(stats['retrieved_evidence_count'], 'evidence source')}",
                f"- Cited {_plural(stats['cited_evidence_count'], 'distinct evidence source')}",
                f"- Bound {_plural(stats['minted_citations_count'], 'minted citation')}",
            ]
            if stats["total_claims"] > 0:
                breakdown = _status_breakdown(stats)
                outcome_lines.append(
                    f"- Structured findings: {stats['total_claims']}"
                    + (f" ({breakdown})" if breakdown else "")
                )
            outcomes_block = "\n".join(outcome_lines)
            report.executive_summary = (
                "## Executive Summary\n\n"
                f"**Source Provenance:** {provenance} (run `{run_id}`)\n\n"
                f"**Verification Summary:**\n{outcomes_block}\n"
            )
            return

        aggregated_results = input_data.get("aggregated_results", {})
        insights = aggregated_results.get("insights", [])
        recommendations = aggregated_results.get("recommendations", [])

        counts = _run_bound_counts(input_data)
        if counts is not None:
            minted_count, evidence_count = counts
            outcomes_block = (
                f"- Cited {_plural(evidence_count, 'distinct evidence source')}\n"
                f"- Bound {_plural(minted_count, 'minted citation')}\n"
                f"- Quality Score: {format_score(report.metadata.quality_score)}"
            )
        else:
            outcomes_block = (
                f"- Analyzed {len(aggregated_results.get('sources', []))} sources\n"
                f"- Identified {sum(len(f) for f in aggregated_results.get('findings', {}).values())} key findings\n"
                f"- Quality Score: {format_score(report.metadata.quality_score)}"
            )

        summary = f"""# Executive Summary

**Research Question:** {report.query}

**Approach:** {report.configuration.type.value.replace("_", " ").title()}

**Key Outcomes:**
{outcomes_block}

**Main Insights:**
"""

        for insight in insights[:3]:
            if isinstance(insight, dict):
                summary += f"- {insight.get('text', '')}\n"
            else:
                summary += f"- {insight}\n"

        if recommendations:
            summary += "\n**Key Recommendations:**\n"
            for rec in recommendations[:3]:
                summary += f"- {rec}\n"

        report.executive_summary = summary

    async def validate_report_quality(self, report: Report) -> None:
        """Validate report quality against configured thresholds."""
        report_type = report.configuration.type

        word_count = report.get_word_count()
        min_words = self.quality_config.get_min_word_count(report_type)
        if word_count < min_words:
            logger.warning(
                f"Report word count ({word_count}) below minimum ({min_words})"
            )

        source_count = report.metadata.total_sources
        min_sources = self.quality_config.get_min_sources(report_type)
        if source_count < min_sources:
            logger.warning(
                f"Report source count ({source_count}) below minimum ({min_sources})"
            )

        if self.quality_config.requires_citations(report_type) and not report.citations:
            logger.warning("Report missing required citations")

    def get_confidence_level(self, score: float) -> str:
        """Convert confidence score to text."""
        if score >= 0.9:
            return "high"
        if score >= 0.7:
            return "moderate"
        if score >= 0.5:
            return "low"
        return "very low"


__all__ = ["ReportStructureBuilder"]
