"""Repository for task-scoped capability grants.

Follows the Wave 3 pattern: writes take the canonical Pydantic contract
(``CapabilityGrant``) that already validated the invariants a grant must hold —
this repository records its result, it never re-implements
``decide_capability`` or the contract's construction-time checks. Rows are
mutable (``BaseModel``), matching how grants can be revised, unlike the
append-only evidence and claim-support tables they ultimately authorize.
"""

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.contracts import CapabilityGrant
from src.models.db.capability import AgentCapabilityGrant
from src.repositories.tenant_scope import (
    normalize_organization_id,
    scope_to_organization,
)

OrganizationId = uuid.UUID | str | None


class CapabilityRepository:
    """Durable persistence for ``agent_capability_grants``."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    # --- grants ------------------------------------------------------------

    async def create_grant(
        self, grant: CapabilityGrant, *, organization_id: OrganizationId
    ) -> AgentCapabilityGrant:
        """Insert a new capability grant.

        Unlike a task or attempt, a grant has no persisted parent contract to
        copy its tenant boundary from — ``CapabilityGrant`` carries
        ``run_id``/``task_id`` as plain identifiers, not a foreign object — so
        the caller's authenticated ``organization_id`` is written directly,
        exactly as ``RunLifecycleRepository.create_run`` does for a run.

        Args:
            grant: The validated grant contract.
            organization_id: The authenticated tenant boundary.

        Returns:
            The persisted row.

        Raises:
            MissingOrganizationContextError: No org context was supplied.
        """
        normalized_organization_id = normalize_organization_id(organization_id)
        row = AgentCapabilityGrant(
            grant_id=grant.grant_id,
            run_id=grant.run_id,
            task_id=grant.task_id,
            organization_id=normalized_organization_id,
            capability_scope=grant.capability_scope,
            tool_name=grant.tool_name,
            tool_versions=list(grant.tool_versions),
            sensitivity=grant.sensitivity.value,
            max_input_trust=grant.max_input_trust.value,
            requires_approval=grant.requires_approval,
            allowed_hosts=list(grant.allowed_hosts),
            issued_at=grant.issued_at,
            expires_at=grant.expires_at,
        )
        self.session.add(row)
        await self.session.flush()
        await self.session.refresh(row)
        return row

    async def get_grant(
        self, grant_id: str, *, organization_id: OrganizationId = None
    ) -> AgentCapabilityGrant | None:
        """Fetch one grant row, optionally scoped to an organization."""
        return await self._get_grant_row(grant_id, organization_id=organization_id)

    async def list_grants_for_task(
        self, run_id: str, task_id: str, *, organization_id: OrganizationId = None
    ) -> list[AgentCapabilityGrant]:
        """Return every grant issued to one task — the candidate set
        ``decide_capability`` evaluates a request against."""
        query = select(AgentCapabilityGrant).where(
            AgentCapabilityGrant.run_id == run_id,
            AgentCapabilityGrant.task_id == task_id,
        )
        query = scope_to_organization(
            query, AgentCapabilityGrant.organization_id, organization_id
        )
        result = await self.session.execute(query)
        return list(result.scalars().all())

    async def _get_grant_row(
        self, grant_id: str, *, organization_id: OrganizationId = None
    ) -> AgentCapabilityGrant | None:
        query = select(AgentCapabilityGrant).where(
            AgentCapabilityGrant.grant_id == grant_id
        )
        query = scope_to_organization(
            query, AgentCapabilityGrant.organization_id, organization_id
        )
        result = await self.session.execute(query)
        return result.scalar_one_or_none()


__all__ = ["CapabilityRepository"]
