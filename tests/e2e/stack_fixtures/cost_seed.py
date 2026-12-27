"""E2E control route that seeds one settled cost reservation row for Playwright."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from src.models.db.model_call_reservation import ModelCallReservation
from src.models.db.session import get_session_factory, tenant_session
from tests.e2e.stack_fixtures.control import control_router

_COST_SCALE = Decimal("0.00000001")
_PRICE_DIGEST = "a" * 64


class SeedCostRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    organization_id: str
    run_id: str = Field(min_length=1, max_length=255)
    cost_usd: str | Decimal


def _parse_organization_id(raw: str) -> uuid.UUID:
    try:
        return uuid.UUID(raw)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="organization_id must be a valid UUID",
        ) from exc


def _parse_cost_usd(raw: str | Decimal) -> Decimal:
    try:
        value = Decimal(str(raw))
    except (InvalidOperation, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="cost_usd must be a valid decimal",
        ) from exc
    if not value.is_finite() or value < Decimal("0"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="cost_usd must be finite and non-negative",
        )
    return value.quantize(_COST_SCALE)


def install(product: FastAPI, control: FastAPI | None) -> None:
    """Register POST /__e2e__/seed-cost on the control app when enabled."""
    del product
    if control is None:
        return

    router = control_router()

    @router.post("/seed-cost", status_code=status.HTTP_201_CREATED)
    async def seed_cost(payload: SeedCostRequest) -> dict[str, str]:
        org_uuid = _parse_organization_id(payload.organization_id)
        cost = _parse_cost_usd(payload.cost_usd)
        call_id = f"pw-seed-{uuid.uuid4().hex[:12]}"
        now = datetime.now(UTC)

        # tenant_session sets app.current_org_id so forced RLS allows the insert as cerebro_app.
        async with (
            tenant_session(get_session_factory(), org_uuid) as session,
            session.begin(),
        ):
            session.add(
                ModelCallReservation(
                    id=uuid.uuid4(),
                    organization_id=org_uuid,
                    call_id=call_id,
                    owner_kind="research_run",
                    owner_id=payload.run_id,
                    price_digest=_PRICE_DIGEST,
                    reserved_tokens=1200,
                    reserved_cost_usd=cost,
                    dispatch_state="may_have_sent",
                    settlement_state="settled_known",
                    actual_tokens=1200,
                    actual_cost_usd=cost,
                    created_at=now,
                    settled_at=now,
                )
            )

        return {
            "call_id": call_id,
            "organization_id": str(org_uuid),
            "run_id": payload.run_id,
            "cost_usd": format(cost, "f"),
        }

    control.include_router(router)
