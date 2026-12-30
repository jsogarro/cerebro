"""Report output generation service.

This module owns conversion of a structured report into concrete output formats.
"""

import asyncio
import json
import re
from html import escape as esc

from structlog import get_logger

from src.models.report import (
    Report,
    ReportFormat,
    ReportOutput,
    format_score,
    strip_control_chars,
)
from src.services.exporters import (
    DOCXExporter,
    LaTeXExporter,
    LaTeXExportError,
    PDFExporter,
    PDFExportError,
)
from src.services.report_config import (
    ReportFormatConfig,
    ReportSettings,
    ReportTemplateConfig,
)
from src.services.report_source_projection import report_source_label
from src.services.template_renderer import TemplateRenderer, TemplateRenderingError

logger = get_logger()

_MARKDOWN_CITATION_ESCAPES: dict[str, str] = {
    "\\": r"\\",
    "[": r"\[",
    "]": r"\]",
    "<": "&lt;",
    ">": "&gt;",
    "`": r"\`",
    "*": r"\*",
    "_": r"\_",
    "~": r"\~",
    "|": r"\|",
    "#": r"\#",
}
_MARKDOWN_CITATION_SPECIAL = re.compile(
    "[" + re.escape("".join(_MARKDOWN_CITATION_ESCAPES)) + "]"
)


def _escape_markdown_citation(text: str) -> str:
    """Render untrusted citation text inert in Markdown without altering plain citations."""
    cleaned = strip_control_chars(text)
    return _MARKDOWN_CITATION_SPECIAL.sub(
        lambda m: _MARKDOWN_CITATION_ESCAPES[m.group()], cleaned
    )


class ReportOutputGenerator:
    """Generate report outputs in the requested formats."""

    def __init__(
        self,
        settings: ReportSettings,
        format_config: ReportFormatConfig,
        template_config: ReportTemplateConfig,
    ) -> None:
        self.settings = settings
        self.format_config = format_config
        self.template_renderer = TemplateRenderer(settings, template_config)
        self._pdf_exporter: PDFExporter | None = None
        self._latex_exporter: LaTeXExporter | None = None
        self._docx_exporter: DOCXExporter | None = None

    async def generate_formats(
        self, report: Report, formats: list[ReportFormat]
    ) -> dict[ReportFormat, ReportOutput]:
        """Generate report outputs in the requested formats."""
        # A failed format fails the request: a report must not read "completed"
        # with fewer formats than were asked for.
        if self.settings.parallel_generation and len(formats) > 1:
            results = await asyncio.gather(
                *(self.generate_single_format(report, fmt) for fmt in formats)
            )
            return dict(zip(formats, results, strict=True))
        return {fmt: await self.generate_single_format(report, fmt) for fmt in formats}

    async def generate_single_format(
        self, report: Report, format: ReportFormat
    ) -> ReportOutput:
        """Generate report output in a single format."""
        if format == ReportFormat.HTML:
            return await self.generate_html(report)
        if format == ReportFormat.MARKDOWN:
            return await self.generate_markdown(report)
        if format == ReportFormat.JSON:
            return await self.generate_json(report)
        if format == ReportFormat.PDF:
            return await self.generate_pdf(report)
        if format == ReportFormat.LATEX:
            return await self.generate_latex(report)
        if format == ReportFormat.DOCX:
            return await self.generate_docx(report)
        raise ValueError(f"Unsupported format: {format}")

    async def generate_html(self, report: Report) -> ReportOutput:
        """Generate HTML report output."""
        try:
            html_content = self.template_renderer.render_report(report)
        except TemplateRenderingError as e:
            logger.warning(f"Template rendering unavailable, using basic HTML: {e}")
            html_content = self.generate_basic_html(report)

        return ReportOutput(
            format=ReportFormat.HTML,
            content=html_content,
            file_path=None,
            file_size=len(html_content.encode("utf-8")),
            mime_type=self.format_config.get_mime_type(ReportFormat.HTML),
            encoding="utf-8",
        )

    async def generate_markdown(self, report: Report) -> ReportOutput:
        """Generate Markdown report output."""
        markdown = f"# {report.title}\n\n"
        markdown += f"**Generated:** {report.metadata.generated_at}\n"
        markdown += (
            f"**Quality Score:** {format_score(report.metadata.quality_score)}\n\n"
        )
        if label := report_source_label(
            report.metadata.source_kind, report.metadata.evaluation_availability
        ):
            markdown += f"*{label}*\n\n"

        if report.executive_summary:
            markdown += report.executive_summary + "\n\n"

        for section in report.sections:
            markdown += f"{'#' * section.level} {section.title}\n\n"
            markdown += section.content + "\n\n"

            for subsection in section.subsections:
                markdown += f"{'#' * (section.level + 1)} {subsection.title}\n\n"
                markdown += subsection.content + "\n\n"

        unshown = report.metadata.unconfirmed_reference_count
        if report.citations or unshown > 0:
            markdown += "## References\n\n"
            for citation in report.citations:
                formatted = citation.format_citation(
                    report.configuration.citation_style
                )
                markdown += f"- {_escape_markdown_citation(formatted)}\n"
            if unshown > 0:
                noun = "reference" if unshown == 1 else "references"
                markdown += f"\n{unshown} {noun} not shown (unconfirmed).\n"

        return ReportOutput(
            format=ReportFormat.MARKDOWN,
            content=markdown,
            file_path=None,
            file_size=len(markdown.encode("utf-8")),
            mime_type=self.format_config.get_mime_type(ReportFormat.MARKDOWN),
            encoding="utf-8",
        )

    async def generate_json(self, report: Report) -> ReportOutput:
        """Generate JSON report output."""
        json_content = json.dumps(report.model_dump(), indent=2, default=str)

        return ReportOutput(
            format=ReportFormat.JSON,
            content=json_content,
            file_path=None,
            file_size=len(json_content.encode("utf-8")),
            mime_type=self.format_config.get_mime_type(ReportFormat.JSON),
            encoding="utf-8",
        )

    async def generate_pdf(self, report: Report) -> ReportOutput:
        """Generate PDF report output; raises PDFExportError when unavailable."""
        if not self.settings.enable_pdf_generation:
            raise PDFExportError("PDF generation is disabled")
        html_output = await self.generate_html(report)
        if not isinstance(html_output.content, str):
            raise PDFExportError("HTML output was not text; cannot render PDF")
        return self._get_pdf_exporter().export_to_pdf(html_output.content, report)

    async def generate_latex(self, report: Report) -> ReportOutput:
        """Generate LaTeX report output; raises LaTeXExportError when unavailable."""
        if not self.settings.enable_latex_generation:
            raise LaTeXExportError("LaTeX generation is disabled")
        return self._get_latex_exporter().export_to_latex(report)

    async def generate_docx(self, report: Report) -> ReportOutput:
        """Generate DOCX report output; raises DOCXExportError when unavailable."""
        return self._get_docx_exporter().export_to_docx(report)

    def generate_basic_html(self, report: Report) -> str:
        """Generate basic HTML without templates; every value is escaped."""
        html = f"""<!DOCTYPE html>
<html>
<head>
    <title>{esc(report.title)}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        h1 {{ color: #333; }}
        h2 {{ color: #666; }}
        .metadata {{ background: #f0f0f0; padding: 10px; margin: 20px 0; }}
        .section {{ margin: 20px 0; }}
    </style>
</head>
<body>
    <h1>{esc(report.title)}</h1>

    <div class="metadata">
        <strong>Generated:</strong> {esc(str(report.metadata.generated_at))}<br>
        <strong>Quality Score:</strong> {format_score(report.metadata.quality_score)}
    </div>
"""
        if label := report_source_label(
            report.metadata.source_kind, report.metadata.evaluation_availability
        ):
            html += f"<p><em>{esc(label)}</em></p>"

        if report.executive_summary:
            html += f"<div class='section'>{esc(report.executive_summary)}</div>"

        for section in report.sections:
            html += (
                f"<div class='section'><h{section.level + 1}>{esc(section.title)}"
                f"</h{section.level + 1}>"
            )
            html += f"<p>{esc(section.content)}</p>"

            for subsection in section.subsections:
                html += f"<h{section.level + 2}>{esc(subsection.title)}</h{section.level + 2}>"
                html += f"<p>{esc(subsection.content)}</p>"

            html += "</div>"

        unshown = report.metadata.unconfirmed_reference_count
        if report.citations or unshown > 0:
            html += "<div class='section'><h2>References</h2>"
            if report.citations:
                html += "<ul>"
                for citation in report.citations:
                    formatted = citation.format_citation(
                        report.configuration.citation_style
                    )
                    html += f"<li>{esc(formatted)}</li>"
                html += "</ul>"
            if unshown > 0:
                noun = "reference" if unshown == 1 else "references"
                html += f"<p>{unshown} {noun} not shown (unconfirmed).</p>"
            html += "</div>"

        html += "</body></html>"
        return html

    def _get_pdf_exporter(self) -> PDFExporter:
        """Lazily initialize the PDF exporter."""
        if self._pdf_exporter is None:
            self._pdf_exporter = PDFExporter(self.settings)
        return self._pdf_exporter

    def _get_latex_exporter(self) -> LaTeXExporter:
        """Lazily initialize the LaTeX exporter."""
        if self._latex_exporter is None:
            self._latex_exporter = LaTeXExporter(self.settings)
        return self._latex_exporter

    def _get_docx_exporter(self) -> DOCXExporter:
        """Lazily initialize the DOCX exporter."""
        if self._docx_exporter is None:
            self._docx_exporter = DOCXExporter(self.settings)
        return self._docx_exporter


__all__ = ["ReportOutputGenerator"]
