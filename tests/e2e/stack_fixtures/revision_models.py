"""E2E stack fixture for deterministic revision models and a controllable barrier."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from fastapi import FastAPI
from pydantic import BaseModel

from src.agents.critique.model import ModelReply
from src.api.routes.revisions import get_revision_models
from tests.e2e.stack_fixtures.control import control_router

BarrierRole = Literal["generator", "verifier"]

_GENERATOR_REPLY_TEXT = json.dumps(
    {
        "action": "edit",
        "replacement": "We were testing the claim.",
        "note": "fixture",
        "complete": True,
    }
)
_VERIFIER_REPLY_TEXT = "VERDICT: PASS\nISSUES: None"


class _ArmRequest(BaseModel):
    hold: BarrierRole


class _RevisionBarrierState:
    def __init__(self, product: FastAPI) -> None:
        self._product = product
        self.hold: BarrierRole | None = None
        self.generator_entered = 0
        self.verifier_entered = 0
        self.generator_calls = 0
        self.verifier_calls = 0
        self.released = False
        self._waiting: dict[BarrierRole, int] = {"generator": 0, "verifier": 0}
        self._release_event = asyncio.Event()
        self._release_event.set()

    def arm(self, hold: BarrierRole) -> None:
        self._release_event.set()
        self.hold = hold
        self.released = False
        self._release_event = asyncio.Event()

    def release(self) -> None:
        self.released = True
        self._release_event.set()

    def reset(self) -> None:
        self._release_event.set()
        self.hold = None
        self.generator_entered = 0
        self.verifier_entered = 0
        self.generator_calls = 0
        self.verifier_calls = 0
        self.released = False
        self._waiting = {"generator": 0, "verifier": 0}
        self._release_event = asyncio.Event()
        self._release_event.set()

    def record_call(self, role: BarrierRole) -> None:
        if role == "generator":
            self.generator_calls += 1
        else:
            self.verifier_calls += 1

    def record_entered(self, role: BarrierRole) -> None:
        if role == "generator":
            self.generator_entered += 1
        else:
            self.verifier_entered += 1

    async def wait_if_armed(self, role: BarrierRole) -> None:
        if self.hold == role:
            self.record_entered(role)
            waiting = self._waiting
            release_event = self._release_event
            waiting[role] += 1
            try:
                await release_event.wait()
            finally:
                waiting[role] -= 1

    def active_revision_tasks(self) -> list[str]:
        jobs = getattr(self._product.state, "document_jobs", None)
        if not isinstance(jobs, set):
            return []
        return sorted(
            name
            for task in tuple(jobs)
            if (name := task.get_name()).startswith("revision:")
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "hold": self.hold,
            "generator_entered": self.generator_entered,
            "verifier_entered": self.verifier_entered,
            "generator_blocked": self._waiting["generator"] > 0,
            "verifier_blocked": self._waiting["verifier"] > 0,
            "generator_calls": self.generator_calls,
            "verifier_calls": self.verifier_calls,
            "released": self.released,
            "active_revision_tasks": self.active_revision_tasks(),
        }


class _FixtureRevisionModel:
    model_id = "gemini-2.5-flash"
    temperature = 0.0

    def __init__(
        self,
        state: _RevisionBarrierState,
        role: BarrierRole,
        reply: ModelReply,
    ) -> None:
        self._state = state
        self._role = role
        self._reply = reply

    async def complete(self, prompt: str) -> ModelReply:
        del prompt
        self._state.record_call(self._role)
        await self._state.wait_if_armed(self._role)
        return self._reply


def install(product: FastAPI, control: FastAPI | None) -> None:
    state = _RevisionBarrierState(product)

    def _build_models() -> tuple[_FixtureRevisionModel, _FixtureRevisionModel]:
        generator = _FixtureRevisionModel(
            state,
            "generator",
            ModelReply(_GENERATOR_REPLY_TEXT, "STOP", 3, 3),
        )
        verifier = _FixtureRevisionModel(
            state,
            "verifier",
            ModelReply(_VERIFIER_REPLY_TEXT, "STOP", 1, 1),
        )
        return generator, verifier

    product.dependency_overrides[get_revision_models] = lambda: _build_models

    if control is None:
        return

    router = control_router()

    @router.post("/revision-barrier/arm")
    async def arm_barrier(body: _ArmRequest) -> dict[str, Any]:
        state.arm(body.hold)
        return state.snapshot()

    @router.get("/revision-barrier")
    async def get_barrier() -> dict[str, Any]:
        return state.snapshot()

    @router.post("/revision-barrier/release")
    async def release_barrier() -> dict[str, Any]:
        state.release()
        return state.snapshot()

    @router.post("/revision-barrier/reset")
    async def reset_barrier() -> dict[str, Any]:
        state.reset()
        return state.snapshot()

    control.include_router(router)
