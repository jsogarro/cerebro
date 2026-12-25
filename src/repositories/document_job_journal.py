"""Journal owner adapter for document critique and revision jobs.

Each job table (``document_critiques`` and ``document_revisions``) has its own
primary key, so ``owner_id`` carries the job-kind prefix
``<critique|revision>:<uuid>``. ``lock`` selects the job row ``FOR UPDATE``
scoped to ``organization_id`` and treats the job as live only while its status
is ``running`` and it has not passed its deadline plus stale grace.
"""

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal

from sqlalchemy import Table, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.db.document_critique import DOCUMENT_CRITIQUES
from src.models.db.document_revision import DOCUMENT_REVISIONS
from src.repositories.critique_repository import (
    CRITIQUE_DEADLINE_S,
    REVISION_DEADLINE_S,
)
from src.repositories.model_call_reservation_repository import (
    OwnerBudget,
    OwnerLostError,
)
from src.services.document_jobs import is_stale

DocumentJobKind = Literal["critique", "revision"]

_JOB_TABLES: dict[DocumentJobKind, tuple[Table, float]] = {
    "critique": (DOCUMENT_CRITIQUES, CRITIQUE_DEADLINE_S),
    "revision": (DOCUMENT_REVISIONS, REVISION_DEADLINE_S),
}


class DocumentJobJournalOwner:
    """The ``document_critiques`` or ``document_revisions`` row as a journal owner."""

    kind = "document_job"

    def __init__(
        self,
        job_kind: DocumentJobKind,
        job_id: uuid.UUID,
        *,
        max_tokens: int,
        max_cost_usd: Decimal,
    ) -> None:
        if job_kind not in _JOB_TABLES:
            raise ValueError(f"unsupported document job kind {job_kind!r}")
        self._job_kind = job_kind
        self._job_id = job_id
        self.owner_id = f"{job_kind}:{job_id}"
        self._max_tokens = max_tokens
        self._max_cost_usd = max_cost_usd

    async def lock(
        self, session: AsyncSession, organization_id: uuid.UUID
    ) -> OwnerBudget:
        table, deadline_s = _JOB_TABLES[self._job_kind]
        row = (
            await session.execute(
                select(table.c.status, table.c.created_at)
                .where(
                    table.c.id == self._job_id,
                    table.c.organization_id == organization_id,
                )
                .with_for_update()
            )
        ).first()
        if row is None:
            raise OwnerLostError(f"document job {self.owner_id!r} does not exist")
        live = row.status == "running" and not is_stale(
            row.status, row.created_at, deadline_s, datetime.now(UTC)
        )
        return OwnerBudget(
            max_tokens=self._max_tokens,
            max_cost_usd=self._max_cost_usd,
            fencing_token=None,
            live=live,
        )


__all__ = ["DocumentJobJournalOwner", "DocumentJobKind"]
