import pytest
from sqlalchemy import select

from src.core.config import settings
from src.evals.trial_setup import build_harvest_service
from src.evals.trials import (
    derive_trial_seed,
    independent_trial_policy,
    trial_record_from_payload,
)
from src.models.db.run_event import AgentRunEvent
from tests.unit.evals.test_trial_kernel import ROUTE, run_trial

pytestmark = pytest.mark.integration


async def test_trial_seed_persists_through_the_kernel(test_engine, monkeypatch):
    config = settings.model_copy(
        update={
            "EVAL_RUN_DATABASE_URL": test_engine.url.render_as_string(
                hide_password=False
            )
        }
    )

    async with build_harvest_service(config, model_route=ROUTE) as (service, resolver):
        seeds = []
        for index in range(2):
            authority = await run_trial(
                service,
                resolver,
                independent_trial_policy("run", index),
                index,
                monkeypatch,
            )
            async with service.session_factory() as session:
                payload = (
                    await session.scalars(
                        select(AgentRunEvent.payload).where(
                            AgentRunEvent.run_id == authority.run.run_id,
                            AgentRunEvent.event_type == "run.succeeded",
                        )
                    )
                ).one()
            record = trial_record_from_payload(
                payload, run_key="run", trial_index=index
            )
            assert record.cache_bypassed
            assert record.seed_sent == derive_trial_seed("run", index)
            assert record.call_count == len(authority.workers)
            seeds.append(record.seed_sent)
        assert seeds[0] != seeds[1]
