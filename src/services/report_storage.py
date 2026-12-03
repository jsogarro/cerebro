"""
Report storage service for managing generated report files.

This service handles the storage and retrieval of generated reports,
following functional programming principles with pure data operations.
"""

import hashlib
import os
import shutil
import stat
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from structlog import get_logger

from src.models.db.generated_report import GeneratedReport, ReportFormat
from src.models.report import Report, ReportOutput
from src.models.report import ReportFormat as ReportFormatEnum
from src.repositories.report_repository import ReportFormatRepository, ReportRepository
from src.services.report_config import ReportSettings

logger = get_logger()


class ReportStorageError(Exception):
    """Exception raised during report storage operations."""

    pass


class ReportStorageService:
    """Service for managing report storage and retrieval."""

    def __init__(
        self,
        report_repo: ReportRepository,
        format_repo: ReportFormatRepository,
        settings: ReportSettings | None = None,
    ):
        """Initialize report storage service."""
        self.report_repo = report_repo
        self.format_repo = format_repo
        self.settings = settings or ReportSettings()

        # Ensure storage directory exists
        self._ensure_storage_directory()

    def _ensure_storage_directory(self) -> None:
        """Ensure the storage directory exists."""
        try:
            os.makedirs(self.settings.report_storage_path, exist_ok=True)
        except OSError as e:
            logger.error(f"Failed to create storage directory: {e}")
            raise ReportStorageError(f"Storage setup failed: {e}") from e

    async def store_report(
        self,
        report: Report,
        outputs: dict[ReportFormatEnum, ReportOutput],
        user_id: UUID | None = None,
        project_id: UUID | None = None,
        *,
        organization_id: UUID | str,
        existing_report_id: UUID | None = None,
    ) -> GeneratedReport:
        """
        Store a generated report with all its format outputs.

        Args:
            report: Generated report object
            outputs: Dictionary of format outputs
            user_id: Optional user ID
            project_id: Optional project ID

        Returns:
            Stored GeneratedReport database record
        """
        try:
            logger.info(f"Storing report: {report.id}")

            report_id = existing_report_id or UUID(report.id)
            report_dir = self._create_report_directory(str(report_id))

            if existing_report_id is None:
                db_report = await self._create_report_record(
                    report,
                    user_id,
                    project_id,
                    organization_id,
                    report_dir,
                )
            else:
                existing_report = await self.report_repo.get_report_with_formats(
                    report_id,
                    organization_id=organization_id,
                    user_id=user_id,
                )
                if existing_report is None:
                    raise ReportStorageError(
                        f"Report {report_id} not found in the requested tenant"
                    )
                db_report = existing_report
                if db_report.generation_status not in {"pending", "generating"}:
                    raise ReportStorageError(
                        f"Report {report_id} is not pending generation"
                    )

                await self.report_repo.update_report(
                    report_id,
                    self._report_metadata(report, report_dir),
                    organization_id=organization_id,
                    user_id=user_id,
                )

            # Store format files
            file_sizes = {}
            formats_generated = []

            for format_enum, output in outputs.items():
                await self._store_format_file(
                    db_report.id,
                    format_enum,
                    output,
                    report_dir,
                    organization_id=organization_id,
                    user_id=user_id,
                )
                file_sizes[format_enum.value] = (
                    len(output.content)
                    if isinstance(output.content, (str, bytes))
                    else 0
                )
                formats_generated.append(format_enum.value)

            await self.report_repo.mark_report_completed(
                db_report.id,
                formats_generated,
                file_sizes,
                storage_path=report_dir,
                organization_id=organization_id,
                user_id=user_id,
            )

            logger.info(
                f"Report {report.id} stored successfully with {len(formats_generated)} formats"
            )
            return db_report

        except Exception as e:
            logger.error(f"Failed to store report {report.id}: {e}")
            raise ReportStorageError(f"Storage failed: {e}") from e

    def _create_report_directory(self, report_id: str) -> str:
        """Create directory for storing report files."""
        report_dir = os.path.join(self.settings.report_storage_path, report_id)
        os.makedirs(report_dir, exist_ok=True)
        return report_dir

    async def _create_report_record(
        self,
        report: Report,
        user_id: UUID | None,
        project_id: UUID | None,
        organization_id: UUID | str,
        storage_path: str,
    ) -> GeneratedReport:
        """Create database record for the report."""
        return await self.report_repo.create_report(
            title=report.title,
            report_type=report.configuration.type.value,
            query=report.query,
            user_id=user_id,
            project_id=project_id,
            organization_id=organization_id,
            workflow_id=report.metadata.workflow_id,
            domains=report.domains,
            configuration=self._configuration(report),
            quality_score=report.metadata.quality_score,
            confidence_score=report.metadata.confidence_score,
            total_sources=report.metadata.total_sources,
            total_citations=report.metadata.total_citations,
            word_count=report.metadata.word_count,
            page_count=report.metadata.page_count,
            agents_used=report.metadata.agents_used,
            storage_path=storage_path,
            executive_summary=report.executive_summary,
            content_preview=self._extract_content_preview(report),
            key_findings=self._extract_key_findings(report),
            generation_status="completed",
            generation_time_seconds=report.metadata.generation_time_seconds,
        )

    @staticmethod
    def _configuration(report: Report) -> dict[str, Any]:
        """Generation settings plus where the content came from, for the response."""
        return {
            **report.configuration.model_dump(mode="json"),
            "source_kind": report.metadata.source_kind,
            "evaluation_availability": report.metadata.evaluation_availability,
            "citation_binding": report.metadata.citation_binding or "unbound",
            "citation_run_id": report.metadata.citation_run_id,
            "citations": [c.model_dump() for c in report.metadata.bound_citations],
            "citation_gaps": [g.model_dump() for g in report.metadata.citation_gaps],
        }

    def _report_metadata(self, report: Report, storage_path: str) -> dict[str, Any]:
        """Build fields copied from a generated report into its pending row."""
        return {
            "title": report.title,
            "report_type": report.configuration.type.value,
            "query": report.query,
            "domains": report.domains,
            "configuration": self._configuration(report),
            "quality_score": report.metadata.quality_score,
            "confidence_score": report.metadata.confidence_score,
            "total_sources": report.metadata.total_sources,
            "total_citations": report.metadata.total_citations,
            "word_count": report.metadata.word_count,
            "page_count": report.metadata.page_count,
            "agents_used": report.metadata.agents_used,
            "storage_path": storage_path,
            "executive_summary": report.executive_summary,
            "content_preview": self._extract_content_preview(report),
            "key_findings": self._extract_key_findings(report),
            "generation_time_seconds": report.metadata.generation_time_seconds,
        }

    async def _store_format_file(
        self,
        report_id: UUID,
        format_enum: ReportFormatEnum,
        output: ReportOutput,
        report_dir: str,
        *,
        organization_id: UUID | str,
        user_id: UUID | str | None = None,
    ) -> ReportFormat:
        """Store a single format file."""
        format_type = format_enum.value

        # Determine file extension
        extensions = {
            "html": ".html",
            "pdf": ".pdf",
            "latex": ".tex",
            "docx": ".docx",
            "markdown": ".md",
            "json": ".json",
        }
        extension = extensions.get(format_type, f".{format_type}")

        file_path = os.path.join(report_dir, f"report{extension}")

        # Write file
        content_bytes = self._prepare_content_for_storage(
            output.content, output.encoding
        )

        with open(file_path, "wb") as f:
            f.write(content_bytes)

        file_hash = hashlib.sha256(content_bytes).hexdigest()

        format_started = time.perf_counter()
        return await self.format_repo.create_format(
            report_id=report_id,
            format_type=format_type,
            mime_type=output.mime_type,
            content=content_bytes,
            file_path=file_path,
            file_extension=extension,
            encoding=output.encoding,
            file_size=len(content_bytes),
            file_hash=file_hash,
            generation_time_ms=max(
                1, round((time.perf_counter() - format_started) * 1000)
            ),
            organization_id=organization_id,
            user_id=user_id,
        )

    def _prepare_content_for_storage(self, content: Any, encoding: str) -> bytes:
        """Prepare content for file storage."""
        if isinstance(content, bytes):
            return content
        elif isinstance(content, str):
            return content.encode(encoding if encoding != "binary" else "utf-8")
        else:
            return str(content).encode(encoding if encoding != "binary" else "utf-8")

    def _extract_content_preview(self, report: Report, max_length: int = 500) -> str:
        """Extract content preview from report sections."""
        preview_parts = []
        current_length = 0

        # Start with executive summary if available
        if report.executive_summary:
            summary_preview = report.executive_summary[:max_length]
            if len(summary_preview) >= max_length:
                return summary_preview + "..."
            preview_parts.append(summary_preview)
            current_length += len(summary_preview)

        for section in report.sections:
            if current_length >= max_length:
                break

            remaining = max_length - current_length
            section_preview = section.content[:remaining]
            preview_parts.append(section_preview)
            current_length += len(section_preview)

        preview = " ".join(preview_parts)
        return preview[:max_length] + ("..." if len(preview) > max_length else "")

    def _extract_key_findings(self, report: Report) -> list[str]:
        """Extract key findings from report."""
        findings = []

        # Look for findings in sections
        for section in report.sections:
            if "finding" in section.title.lower() or "key" in section.title.lower():
                # Extract bullet points or numbered items
                lines = section.content.split("\n")
                for line in lines:
                    stripped = line.strip()
                    if stripped.startswith(
                        ("•", "-", "*", "1.", "2.", "3.", "4.", "5.")
                    ):
                        # Clean up the finding text
                        finding = stripped.lstrip("•-*123456789. ")
                        if finding and len(finding) > 10:  # Ignore very short items
                            findings.append(finding[:200])  # Limit finding length

                        if len(findings) >= 10:  # Limit number of findings
                            break

            if len(findings) >= 10:
                break

        return findings

    async def retrieve_report(
        self,
        report_id: UUID,
        *,
        organization_id: UUID | str,
        user_id: UUID | str | None = None,
    ) -> GeneratedReport | None:
        """Retrieve a report with all format information."""
        return await self.report_repo.get_report_with_formats(
            report_id,
            organization_id=organization_id,
            user_id=user_id,
        )

    async def retrieve_report_content(
        self,
        report_id: UUID,
        format_type: str,
        *,
        organization_id: UUID | str,
        user_id: UUID | str | None = None,
    ) -> tuple[bytes, str] | None:
        """
        Retrieve content for a specific report format.

        Args:
            report_id: Report ID
            format_type: Format type (html, pdf, etc.)

        Returns:
            Tuple of (content_bytes, mime_type) or None if not found
        """
        report_format = await self.format_repo.get_by_report_and_format(
            report_id,
            format_type,
            organization_id=organization_id,
            user_id=user_id,
        )

        if not report_format:
            return None

        try:
            content = report_format.get_content()
            return content, report_format.mime_type
        except FileNotFoundError as e:
            logger.error(
                f"Failed to retrieve content for {report_id}/{format_type}: {e}"
            )
            return None

    async def list_user_reports(
        self,
        user_id: UUID,
        limit: int = 50,
        status_filter: str | None = None,
        *,
        organization_id: UUID | str,
        offset: int = 0,
        report_type: str | None = None,
    ) -> list[GeneratedReport]:
        return await self.report_repo.get_by_user_id(
            user_id,
            limit,
            status_filter,
            organization_id=organization_id,
            offset=offset,
            report_type=report_type,
        )

    async def count_user_reports(
        self,
        user_id: UUID,
        status_filter: str | None = None,
        *,
        organization_id: UUID | str,
        report_type: str | None = None,
    ) -> int:
        """Count the reports list_user_reports pages through."""
        return await self.report_repo.count_by_user_id(
            user_id,
            status_filter,
            organization_id=organization_id,
            report_type=report_type,
        )

    async def list_project_reports(
        self,
        project_id: UUID,
        limit: int | None = None,
        *,
        organization_id: UUID | str,
        user_id: UUID | str | None = None,
    ) -> list[GeneratedReport]:
        return await self.report_repo.get_by_project_id(
            project_id,
            limit,
            organization_id=organization_id,
            user_id=user_id,
        )

    async def search_reports(
        self,
        search_term: str,
        user_id: UUID | None = None,
        filters: dict[str, Any] | None = None,
        limit: int = 50,
        offset: int = 0,
        *,
        organization_id: UUID | str,
    ) -> tuple[list[GeneratedReport], int]:
        """Search reports with various filters."""
        filters = filters or {}

        return await self.report_repo.search_reports(
            search_term=search_term,
            user_id=user_id,
            report_type=filters.get("report_type"),
            min_quality_score=filters.get("min_quality_score"),
            limit=limit,
            offset=offset,
            organization_id=organization_id,
        )

    async def delete_report(
        self,
        report_id: UUID,
        delete_files: bool = True,
        *,
        organization_id: UUID | str,
        user_id: UUID | str | None = None,
        deleted_by: str | None = None,
    ) -> bool:
        """
        Delete a report and optionally its files.

        Args:
            report_id: Report ID to delete
            delete_files: Whether to delete associated files

        Returns:
            True if deletion successful
        """
        try:
            report = await self.report_repo.get_report_with_formats(
                report_id,
                organization_id=organization_id,
                user_id=user_id,
            )
            if not report:
                return False

            # Delete files if requested
            if (
                delete_files
                and report.storage_path
                and os.path.exists(report.storage_path)
            ):
                shutil.rmtree(report.storage_path)
                logger.info(f"Deleted files for report {report_id}")

            # Delete database records (formats will be cascade deleted)
            deleted = await self.report_repo.delete_report(
                report_id,
                organization_id=organization_id,
                user_id=user_id,
                deleted_by=deleted_by,
            )

            logger.info(f"Deleted report {report_id}")
            return deleted

        except Exception as e:
            logger.error(f"Failed to delete report {report_id}: {e}")
            raise ReportStorageError(f"Deletion failed: {e}") from e

    async def update_report_access(
        self,
        report_id: UUID,
        *,
        organization_id: UUID | str,
        user_id: UUID | str | None = None,
    ) -> None:
        """Update access statistics for a report."""
        await self.report_repo.increment_access_count(
            report_id,
            organization_id=organization_id,
            user_id=user_id,
        )

    async def get_storage_statistics(
        self,
        *,
        organization_id: UUID | str,
        user_id: UUID | str | None = None,
        days: int = 30,
    ) -> dict[str, Any]:
        """Get storage usage statistics."""
        stats = await self.report_repo.get_report_statistics(
            user_id=UUID(str(user_id)) if user_id is not None else None,
            days=days,
            organization_id=organization_id,
        )

        try:
            storage_paths = await self.report_repo.get_storage_paths(
                organization_id=organization_id,
                user_id=user_id,
            )
            storage_usage = self._calculate_storage_usage(storage_paths)
            stats.update(storage_usage)
        except OSError as e:
            logger.error(f"Failed to calculate storage usage: {e}")
            stats.update(
                {
                    "total_storage_bytes": 0,
                    "total_storage_mb": 0,
                    "storage_error": str(e),
                }
            )

        return stats

    def _calculate_storage_usage(
        self, storage_paths: list[tuple[UUID, str | None]]
    ) -> dict[str, Any]:
        """Calculate storage usage from report paths owned by the tenant."""
        total_size = 0
        total_files = 0

        storage_root = Path(self.settings.report_storage_path).resolve(strict=False)
        for report_id, stored_path in storage_paths:
            report_path = self._safe_report_path(storage_root, report_id, stored_path)
            if report_path is None:
                continue

            for root, dirs, files in os.walk(report_path, followlinks=False):
                dirs[:] = [
                    directory
                    for directory in dirs
                    if not os.path.islink(os.path.join(root, directory))
                ]
                for file in files:
                    file_path = os.path.join(root, file)
                    try:
                        file_stat = os.lstat(file_path)
                        if not stat.S_ISREG(file_stat.st_mode):
                            continue
                        total_size += file_stat.st_size
                        total_files += 1
                    except OSError:
                        continue

        return {
            "total_storage_bytes": total_size,
            "total_storage_mb": round(total_size / (1024 * 1024), 2),
            "total_storage_gb": round(total_size / (1024 * 1024 * 1024), 3),
            "total_files": total_files,
            "storage_path": self.settings.report_storage_path,
        }

    @staticmethod
    def _safe_report_path(
        storage_root: Path,
        report_id: UUID,
        stored_path: str | None,
    ) -> Path | None:
        """Resolve one persisted report path without leaving its report directory."""
        if not stored_path:
            return None

        try:
            candidate = Path(stored_path)
            if candidate.is_symlink():
                return None

            resolved_root = storage_root.resolve(strict=False)
            resolved_candidate = candidate.resolve(strict=False)
            expected_path = (resolved_root / str(report_id)).resolve(strict=False)
            if resolved_candidate != expected_path:
                return None
            if not resolved_candidate.is_relative_to(resolved_root):
                return None
            if not resolved_candidate.is_dir() or resolved_candidate.is_symlink():
                return None
            return resolved_candidate
        except (OSError, RuntimeError, TypeError, ValueError):
            return None

    async def cleanup_old_reports(
        self,
        days_old: int = 90,
        keep_public: bool = True,
        dry_run: bool = True,
        *,
        organization_id: UUID | str,
    ) -> dict[str, Any]:
        """
        Clean up old reports and return statistics.

        Args:
            days_old: Delete reports older than this many days
            keep_public: Whether to keep public reports
            dry_run: If True, don't actually delete anything

        Returns:
            Cleanup statistics
        """
        deleted_count, deleted_ids = await self.report_repo.cleanup_old_reports(
            days_old,
            keep_public,
            dry_run,
            organization_id=organization_id,
        )

        # Also cleanup orphaned format files
        (
            format_deleted_count,
            format_deleted_ids,
        ) = await self.format_repo.cleanup_orphaned_formats(dry_run)

        return {
            "reports_deleted": deleted_count,
            "report_ids_deleted": deleted_ids,
            "format_files_deleted": format_deleted_count,
            "format_ids_deleted": format_deleted_ids,
            "dry_run": dry_run,
            "cleanup_date": datetime.now(UTC).isoformat(),
        }

    async def verify_report_integrity(
        self,
        report_id: UUID,
        *,
        organization_id: UUID | str,
        user_id: UUID | str | None = None,
    ) -> dict[str, Any] | None:
        """Verify a report's files; None when the caller cannot see the report."""
        report = await self.retrieve_report(
            report_id,
            organization_id=organization_id,
            user_id=user_id,
        )
        if not report:
            return None

        integrity_results: dict[str, Any] = {
            "report_id": str(report_id),
            "status": "ok",
            "formats_checked": 0,
            "formats_valid": 0,
            "formats_invalid": [],
            "missing_files": [],
            "errors": [],
        }

        for format_obj in report.formats:
            integrity_results["formats_checked"] += 1

            try:
                if format_obj.file_path and not os.path.exists(format_obj.file_path):
                    integrity_results["missing_files"].append(format_obj.format_type)
                    continue

                # Verify hash if available
                if format_obj.file_hash:
                    is_valid = await self.format_repo.verify_format_integrity(
                        format_obj.id,
                        organization_id=organization_id,
                        user_id=user_id,
                    )
                    if is_valid:
                        integrity_results["formats_valid"] += 1
                    else:
                        integrity_results["formats_invalid"].append(
                            format_obj.format_type
                        )
                else:
                    # No hash to verify, assume valid if file exists
                    integrity_results["formats_valid"] += 1

            except (SQLAlchemyError, OSError, ValueError) as e:
                integrity_results["errors"].append(f"{format_obj.format_type}: {e!s}")

        # Determine overall status
        if (
            integrity_results["missing_files"]
            or integrity_results["formats_invalid"]
            or integrity_results["errors"]
        ):
            integrity_results["status"] = "degraded"

        if integrity_results["formats_valid"] == 0:
            integrity_results["status"] = "failed"

        return integrity_results


def create_report_storage_service(
    report_repo: ReportRepository,
    format_repo: ReportFormatRepository,
    settings: ReportSettings | None = None,
) -> ReportStorageService:
    """Factory function to create a report storage service."""
    return ReportStorageService(report_repo, format_repo, settings)


__all__ = [
    "ReportStorageError",
    "ReportStorageService",
    "create_report_storage_service",
]
