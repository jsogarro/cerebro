"""Repository for ``agent_artifacts``.

Follows the Wave 3 pattern: writes take the canonical ``Artifact`` contract
that already validated the producer/prompt-binding invariant — this
repository records its result, it never re-implements
``_validate_producer_binding``. Rows are mutable (``BaseModel``): unlike
``EvidenceRepository``/``ClaimSupportRepository``, a status transition
updates the existing row rather than appending a new one, mirroring
``RunLifecycleRepository``.
"""

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, bindparam, cast, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.acquisition.snapshots import UPLOADED_DOCUMENT_URI_PREFIX
from src.core.contracts import Artifact, ArtifactStatus
from src.models.db.artifact import AgentArtifact
from src.repositories.tenant_scope import (
    TenantMismatchError,
    normalize_organization_id,
    scope_to_organization,
)

OrganizationId = uuid.UUID | str | None


class ArtifactRepository:
    """Durable persistence for ``agent_artifacts``."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_artifact(
        self, artifact: Artifact, *, organization_id: OrganizationId
    ) -> AgentArtifact:
        """Insert a new artifact row from an admitted ``Artifact`` contract.

        Args:
            artifact: The validated artifact contract.
            organization_id: The authenticated tenant boundary.

        Returns:
            The persisted row.

        Raises:
            MissingOrganizationContextError: No org context was supplied.
        """
        normalized_organization_id = normalize_organization_id(organization_id)
        binding = artifact.prompt_binding
        # `JsonObject`'s `AfterValidator` freezes recursively into
        # `MappingProxyType` at every nesting level, not just the top one, so
        # `dict(artifact.metadata)` only thaws the top level -- any nested
        # mapping stays a `mappingproxy`, which asyncpg cannot serialize into
        # the JSON column. `model_dump()` runs the field's `PlainSerializer`,
        # which recursively produces plain dicts/lists at every level.
        metadata = artifact.model_dump()["metadata"]
        row = AgentArtifact(
            artifact_id=artifact.artifact_id,
            run_id=artifact.run_id,
            task_id=artifact.task_id,
            attempt_id=artifact.attempt_id,
            organization_id=normalized_organization_id,
            kind=artifact.kind,
            media_type=artifact.media_type,
            storage_uri=artifact.storage_uri,
            content_sha256=artifact.content_sha256,
            status=artifact.status.value,
            trust=artifact.trust.value,
            producer=artifact.producer,
            metadata_=metadata,
            producer_kind=artifact.producer_kind.value,
            prompt_id=binding.prompt_id if binding else None,
            prompt_version=binding.prompt_version if binding else None,
            template_sha256=binding.template_sha256 if binding else None,
            rendered_sha256=binding.rendered_sha256 if binding else None,
            created_at=artifact.created_at,
        )
        self.session.add(row)
        await self.session.flush()
        await self.session.refresh(row)
        return row

    async def get_artifact(
        self, artifact_id: str, *, organization_id: OrganizationId = None
    ) -> AgentArtifact | None:
        """Fetch one artifact row, optionally scoped to an organization."""
        return await self._get_artifact_row(
            artifact_id, organization_id=organization_id
        )

    async def list_artifacts_for_run(
        self,
        run_id: str,
        *,
        organization_id: OrganizationId = None,
        limit: int | None = None,
    ) -> list[AgentArtifact]:
        """Return a run's artifacts in creation order, up to ``limit`` when given."""
        query = (
            select(AgentArtifact)
            .where(AgentArtifact.run_id == run_id)
            .order_by(AgentArtifact.created_at)
        )
        query = scope_to_organization(
            query, AgentArtifact.organization_id, organization_id
        )
        if limit is not None:
            query = query.limit(limit)
        result = await self.session.execute(query)
        return list(result.scalars().all())

    async def record_status_transition(
        self,
        artifact_id: str,
        *,
        organization_id: OrganizationId,
        status: ArtifactStatus,
        metadata: dict[str, Any] | None = None,
    ) -> AgentArtifact:
        """Move an artifact to a new ``ArtifactStatus`` on its existing row.

        Args:
            artifact_id: The artifact to transition.
            organization_id: The authenticated tenant boundary; must match
                the row's stored organization.
            status: The new status.
            metadata: Replacement metadata, if the transition carries new
                information (e.g. an invalidation reason). Left unchanged
                when omitted.

        Returns:
            The updated row.

        Raises:
            MissingOrganizationContextError: No org context was supplied.
            TenantMismatchError: The org context disagrees with the row's
                stored organization.
            ValueError: No row exists for ``artifact_id``.
        """
        normalized_organization_id = normalize_organization_id(organization_id)
        row = await self._get_artifact_row(artifact_id)
        if row is None:
            raise ValueError(f"artifact {artifact_id!r} does not exist")
        if row.organization_id != normalized_organization_id:
            raise TenantMismatchError(
                f"artifact {artifact_id!r} does not belong to organization "
                f"{normalized_organization_id}"
            )
        row.status = status.value
        if metadata is not None:
            row.metadata_ = dict(metadata)
        await self.session.flush()
        await self.session.refresh(row)
        return row

    async def get_artifacts_by_ids(
        self, artifact_ids: Sequence[str], organization_id: OrganizationId
    ) -> dict[str, AgentArtifact]:
        """Fetch multiple artifact rows for one organization in a single query."""
        normalized_organization_id = normalize_organization_id(organization_id)
        unique_ids = list(dict.fromkeys(artifact_ids))
        if not unique_ids:
            return {}
        query = select(AgentArtifact).where(
            AgentArtifact.organization_id == normalized_organization_id,
            AgentArtifact.artifact_id.in_(unique_ids),
        )
        result = await self.session.execute(query)
        return {row.artifact_id: row for row in result.scalars().all()}

    async def find_public_snapshot_by_digest(
        self, content_sha256: str, *, organization_id: OrganizationId
    ) -> AgentArtifact | None:
        """Return the earliest final public ``source_snapshot`` artifact for a digest."""
        normalized_organization_id = normalize_organization_id(organization_id)
        query = (
            select(AgentArtifact)
            .where(
                AgentArtifact.organization_id == normalized_organization_id,
                AgentArtifact.content_sha256 == content_sha256,
                AgentArtifact.kind == "source_snapshot",
                AgentArtifact.status == ArtifactStatus.FINAL.value,
                ~AgentArtifact.storage_uri.startswith(UPLOADED_DOCUMENT_URI_PREFIX),
            )
            .order_by(AgentArtifact.created_at.asc(), AgentArtifact.artifact_id.asc())
            .limit(1)
        )
        result = await self.session.execute(query)
        return result.scalar_one_or_none()

    async def invalidate_upload_artifacts(
        self,
        organization_id: OrganizationId,
        document_ids: Sequence[uuid.UUID],
        *,
        trigger: str,
        purged_at: datetime | None = None,
    ) -> int:
        """Mark upload-backed snapshot artifacts as invalidated after source erasure."""
        normalized_organization_id = normalize_organization_id(organization_id)
        unique_doc_ids = list(dict.fromkeys(document_ids))
        if not unique_doc_ids:
            return 0

        uris = [f"{UPLOADED_DOCUMENT_URI_PREFIX}{doc_id}" for doc_id in unique_doc_ids]
        now = purged_at or datetime.now(UTC)
        patch: dict[str, Any] = {
            "source_purged": True,
            "invalidation_reason": "source_purged",
            "purge_trigger": trigger,
            "purged_at": now.isoformat(),
        }

        if self.session.get_bind().dialect.name == "postgresql":
            stmt = (
                update(AgentArtifact)
                .where(
                    AgentArtifact.organization_id == normalized_organization_id,
                    AgentArtifact.storage_uri.in_(uris),
                    AgentArtifact.status != ArtifactStatus.INVALIDATED.value,
                )
                .values(
                    status=ArtifactStatus.INVALIDATED.value,
                    metadata_=cast(
                        cast(AgentArtifact.metadata_, JSONB).op("||")(
                            cast(bindparam("patch", value=patch, type_=JSON), JSONB)
                        ),
                        JSON,
                    ),
                    updated_at=now,
                )
                .execution_options(synchronize_session=False)
            )
            result = await self.session.execute(stmt)
            uri_set = set(uris)
            for obj in list(self.session.identity_map.values()):
                if (
                    isinstance(obj, AgentArtifact)
                    and obj.organization_id == normalized_organization_id
                    and obj.storage_uri in uri_set
                ):
                    self.session.expire(obj)
            return int(result.rowcount or 0)  # type: ignore[attr-defined]

        query = select(AgentArtifact).where(
            AgentArtifact.organization_id == normalized_organization_id,
            AgentArtifact.storage_uri.in_(uris),
            AgentArtifact.status != ArtifactStatus.INVALIDATED.value,
        )
        rows = list((await self.session.execute(query)).scalars().all())
        for row in rows:
            row.status = ArtifactStatus.INVALIDATED.value
            row.metadata_ = {**(row.metadata_ or {}), **patch}
            row.updated_at = now
        if rows:
            await self.session.flush()
        return len(rows)

    async def _get_artifact_row(
        self, artifact_id: str, *, organization_id: OrganizationId = None
    ) -> AgentArtifact | None:
        query = select(AgentArtifact).where(AgentArtifact.artifact_id == artifact_id)
        query = scope_to_organization(
            query, AgentArtifact.organization_id, organization_id
        )
        result = await self.session.execute(query)
        return result.scalar_one_or_none()


__all__ = ["ArtifactRepository"]
