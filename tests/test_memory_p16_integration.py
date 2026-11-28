"""Tests for P16: Multi-tier memory, Qdrant integration, tenant isolation, G18, G33, GDPR, and /api/v1/memory."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.agents.llm_worker_base import LLMWorkerAgentBase
from src.agents.models import AgentTask
from src.ai_brain.memory.episodic_memory import (
    Episode,
    EpisodeQuery,
    EpisodicMemoryManager,
    EventType,
)
from src.ai_brain.memory.factory import build_memory_config, create_memory_system
from src.ai_brain.memory.multi_tier_memory import (
    MemoryContext,
    MemoryPurgeIncompleteError,
    MultiTierMemorySystem,
)
from src.ai_brain.memory.procedural_memory import (
    ProceduralMemoryManager,
    Procedure,
    ProcedureQuery,
    ProcedureType,
)
from src.ai_brain.memory.qdrant_http import QdrantHTTPClient
from src.ai_brain.memory.semantic_memory import (
    DETERMINISTIC_EMBEDDING_PROVENANCE,
    SemanticMemoryManager,
    SemanticQuery,
)
from src.ai_brain.memory.working_memory import WorkingMemoryManager
from src.ai_brain.router.factory import create_masr_router
from src.ai_brain.router.query_analyzer import (
    ComplexityAnalysis,
    ComplexityFactors,
    ComplexityLevel,
)
from src.api.routes import memory as memory_routes
from src.api.routes import users as users_routes
from src.core.config import Settings
from src.core.contracts.trust import TrustClassification
from src.core.memory_encryption import (
    MemoryEncryptionUnavailable,
    memory_cipher,
    require_memory_key,
)
from src.middleware.auth_middleware import get_current_active_user, get_jwt_service
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.generated_report import GeneratedReport
from src.models.db.research_project import ResearchProject
from src.models.db.research_result import ResearchResult
from src.models.db.session import get_session
from src.models.db.similarity_check import EgressEvent
from src.models.db.uploaded_document import UploadedDocument, UsageLedger
from src.models.db.user import User
from src.models.db.workflow_checkpoint import WorkflowCheckpoint


class _FakeQdrantBackend:
    """In-process Qdrant REST emulator honoring real ``filter.must`` clauses."""

    def __init__(self, *, fail_all: bool = False) -> None:
        self.fail_all = fail_all
        self.collections: dict[str, dict[str, dict[str, Any]]] = {}
        self.last_search_filter: dict[str, Any] | None = None

    @staticmethod
    def _matches_filter(
        payload: dict[str, Any], query_filter: dict[str, Any] | None
    ) -> bool:
        if not query_filter:
            return True
        for cond in query_filter.get("must", []):
            key = cond["key"]
            value = payload.get(key)
            if "match" in cond:
                match = cond["match"]
                if "value" in match and value != match["value"]:
                    return False
                if "any" in match and value not in match["any"]:
                    return False
            if "range" in cond:
                gte = cond["range"].get("gte")
                if gte is not None and (value is None or float(value) < float(gte)):
                    return False
        return True

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=False))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na > 0 and nb > 0 else 0.0

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.fail_all:
            raise httpx.ConnectError("qdrant unavailable")

        path = request.url.path
        if path == "/readyz":
            return httpx.Response(200, text="ok")
        if path == "/collections" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "collections": [{"name": name} for name in self.collections]
                    }
                },
            )
        if path.startswith("/collections/"):
            parts = path.strip("/").split("/")
            collection = parts[1]
            if len(parts) == 2 and request.method == "PUT":
                self.collections.setdefault(collection, {})
                return httpx.Response(200, json={"result": True})
            if len(parts) == 2 and request.method == "GET":
                store = self.collections.get(collection, {})
                return httpx.Response(
                    200,
                    json={
                        "result": {
                            "points_count": len(store),
                            "config": {"params": {"vectors": {"size": 384}}},
                        }
                    },
                )
            if len(parts) == 3 and parts[2] == "points" and request.method == "PUT":
                body = json.loads(request.content.decode())
                store = self.collections.setdefault(collection, {})
                for pt in body["points"]:
                    store[str(pt["id"])] = {
                        "id": str(pt["id"]),
                        "vector": list(pt["vector"]),
                        "payload": dict(pt["payload"]),
                    }
                return httpx.Response(200, json={"result": {"status": "completed"}})
            if (
                len(parts) == 4
                and parts[2] == "points"
                and parts[3] == "search"
                and request.method == "POST"
            ):
                body = json.loads(request.content.decode())
                self.last_search_filter = body.get("filter")
                store = self.collections.get(collection, {})
                qvec = body["vector"]
                threshold = body.get("score_threshold", -1.0)
                hits = []
                for pt in store.values():
                    if not self._matches_filter(pt["payload"], self.last_search_filter):
                        continue
                    score = self._cosine(qvec, pt["vector"])
                    if score >= threshold:
                        hits.append(
                            {
                                "id": pt["id"],
                                "score": score,
                                "payload": pt["payload"],
                            }
                        )
                hits.sort(key=lambda entry: entry["score"], reverse=True)
                return httpx.Response(
                    200, json={"result": hits[: body.get("limit", 10)]}
                )
            if (
                len(parts) == 4
                and parts[2] == "points"
                and parts[3] == "scroll"
                and request.method == "POST"
            ):
                body = json.loads(request.content.decode())
                qfilter = body.get("filter")
                store = self.collections.get(collection, {})
                matched = [
                    {"id": pt["id"], "payload": pt["payload"]}
                    for pt in store.values()
                    if self._matches_filter(pt["payload"], qfilter)
                ][: body.get("limit", 100)]
                return httpx.Response(
                    200,
                    json={"result": {"points": matched, "next_page_offset": None}},
                )
            if (
                len(parts) == 4
                and parts[2] == "points"
                and parts[3] == "delete"
                and request.method == "POST"
            ):
                body = json.loads(request.content.decode())
                store = self.collections.get(collection, {})
                for pid in body.get("points", []):
                    store.pop(str(pid), None)
                return httpx.Response(200, json={"result": {"status": "completed"}})
            if len(parts) == 4 and parts[2] == "points" and request.method == "GET":
                pid = parts[3]
                store = self.collections.get(collection, {})
                pt = store.get(pid)
                if pt is None:
                    return httpx.Response(404, json={"status": {"error": "not found"}})
                return httpx.Response(200, json={"result": pt})
        return httpx.Response(404)

    def make_client(
        self, base_url: str = "http://qdrant.test:6333"
    ) -> QdrantHTTPClient:
        client = QdrantHTTPClient(base_url, timeout=2.0)
        client._client = httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(self.handler),
        )
        return client


def _test_settings(**overrides: Any) -> Settings:
    base = Settings(_env_file=None)
    return base.model_copy(update=overrides)


# ---------------------------------------------------------------------------
# 1. Fail-closed memory_cipher (G33) & all 21 settings wiring
# ---------------------------------------------------------------------------


def test_memory_cipher_fails_closed_without_key_or_with_invalid_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MEMORY_ENCRYPTION_KEY", raising=False)
    blank = _test_settings(
        ENVIRONMENT="production",
        MEMORY_ENCRYPTION_KEY="",
        DOCUMENT_ENCRYPTION_KEY="",
    )
    with pytest.raises(MemoryEncryptionUnavailable):
        memory_cipher(blank)
    with pytest.raises(MemoryEncryptionUnavailable):
        require_memory_key(blank)
    with pytest.raises(MemoryEncryptionUnavailable):
        create_memory_system(blank)

    malformed = _test_settings(
        ENVIRONMENT="development",
        MEMORY_ENCRYPTION_KEY="not-a-valid-fernet-key",
    )
    with pytest.raises(MemoryEncryptionUnavailable):
        memory_cipher(malformed)
    with pytest.raises(MemoryEncryptionUnavailable):
        create_memory_system(malformed)


def test_working_and_episodic_managers_fail_closed_when_encryption_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MEMORY_ENCRYPTION_KEY", raising=False)
    with pytest.raises(MemoryEncryptionUnavailable):
        WorkingMemoryManager({"enabled": True, "require_encryption": True})
    with pytest.raises(MemoryEncryptionUnavailable):
        EpisodicMemoryManager({"enabled": True, "require_encryption": True})


def test_create_memory_system_wires_all_21_settings_and_valid_fernet_key(
    tmp_path: Path,
) -> None:
    key = Fernet.generate_key().decode()
    cfg = _test_settings(
        ENVIRONMENT="production",
        MEMORY_ENCRYPTION_KEY=key,
        MEMORY_ENABLE_CROSS_TIER=False,
        MEMORY_MAX_RECALL_ITEMS=7,
        MEMORY_CONSOLIDATION_INTERVAL=120,
        WORKING_MEMORY_ENABLED=True,
        WORKING_MEMORY_DEFAULT_TTL=900,
        WORKING_MEMORY_CONVERSATION_TTL=1800,
        WORKING_MEMORY_MAX_MESSAGES_IN_CONTEXT=25,
        WORKING_MEMORY_MAX_MEMORY_MB=256,
        WORKING_MEMORY_CLEANUP_INTERVAL=60,
        EPISODIC_MEMORY_ENABLED=True,
        EPISODIC_MEMORY_RETENTION_DAYS=45,
        EPISODIC_MEMORY_MAX_SESSION_DURATION_HOURS=12,
        SEMANTIC_MEMORY_ENABLED=True,
        SEMANTIC_MEMORY_VECTOR_DB_URL="http://qdrant.internal:6333",
        SEMANTIC_MEMORY_COLLECTION_NAME="custom_semantic",
        SEMANTIC_MEMORY_EMBEDDING_MODEL="local-mini",
        SEMANTIC_MEMORY_EMBEDDING_DIMENSION=64,
        PROCEDURAL_MEMORY_ENABLED=True,
        PROCEDURAL_MEMORY_MIN_CONFIDENCE=0.82,
        PROCEDURAL_MEMORY_MIN_USAGE_PROMOTION=9,
        PROCEDURAL_MEMORY_STORAGE_PATH=str(tmp_path / "proc.json"),
    )
    built = build_memory_config(cfg, require_encryption=True)
    assert built["working_memory"]["max_messages_in_context"] == 25

    system = create_memory_system(cfg)
    assert system is not None
    assert system.enable_cross_tier_retrieval is False
    assert system.max_recall_items == 7
    assert system.memory_consolidation_interval == 120
    assert system.working_memory.default_ttl == 900
    assert system.working_memory.conversation_ttl == 1800
    assert system.working_memory.max_messages_in_context == 25
    assert system.working_memory.max_memory_mb == 256
    assert system.working_memory.cleanup_interval == 60
    assert system.working_memory._encryption.enabled is True
    assert system.episodic_memory.retention_days == 45
    assert system.episodic_memory.max_session_duration_hours == 12
    assert system.episodic_memory._encryption.enabled is True
    assert system.semantic_memory.vector_db_url == "http://qdrant.internal:6333"
    assert system.semantic_memory.collection_name == "custom_semantic"
    assert system.semantic_memory.embedding_model_name == "local-mini"
    assert system.semantic_memory.embedding_dimension == 64
    assert system.procedural_memory.min_confidence_threshold == 0.82
    assert system.procedural_memory.min_usage_for_promotion == 9
    assert system.procedural_memory.storage_path == str(tmp_path / "proc.json")


# ---------------------------------------------------------------------------
# 2. Two-tenant isolation across all 4 tiers + Qdrant + mutation check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_two_tenant_isolation_across_all_four_tiers_and_qdrant(
    tmp_path: Path,
) -> None:
    qdrant = _FakeQdrantBackend()
    key = Fernet.generate_key().decode()
    system = MultiTierMemorySystem(
        {
            "working_memory": {"encryption_key": key},
            "episodic_memory": {"encryption_key": key},
            "semantic_memory": {
                "vector_db_url": "http://qdrant.test:6333",
                "embedding_dimension": 64,
            },
            "procedural_memory": {"storage_path": str(tmp_path / "procs.json")},
        }
    )
    system.working_memory.redis_client = None
    qdrant_client = qdrant.make_client()
    await qdrant_client.ensure_collection("cerebro_semantic", 64)
    system.semantic_memory.vector_client = qdrant_client

    # Store Tenant A data across every tier
    assert await system.working_memory.store(
        "k-a",
        {"content": "quantum secret alpha"},
        organization_id="org-a",
        user_id="user-a",
    )
    ep_a = Episode(
        id="ep-a",
        session_id="sess-a",
        organization_id="org-a",
        user_id="user-a",
        domain="research",
        event_data={"content": "quantum secret alpha"},
    )
    assert await system.episodic_memory.store_episode(ep_a)
    sem_id = await system.store_knowledge(
        "quantum secret alpha discovery",
        domain="research",
        organization_id="org-a",
        user_id="user-a",
    )
    assert sem_id
    proc_a = Procedure(
        id="proc-a",
        name="Alpha strategy",
        procedure_type=ProcedureType.WORKFLOW,
        organization_id="org-a",
        user_id="user-a",
        domain="research",
        task_types=["analysis"],
        confidence=0.9,
        usage_count=5,
        success_count=5,
    )
    assert await system.procedural_memory.store_procedure(proc_a)

    # Tenant A reads + updates succeed
    assert (
        await system.working_memory.retrieve("k-a", organization_id="org-a") is not None
    )
    assert await system.working_memory.update_item(
        "k-a", {"content": "quantum secret alpha updated"}, organization_id="org-a"
    )
    assert (
        await system.episodic_memory.get_episode("ep-a", organization_id="org-a")
        is not None
    )
    assert await system.episodic_memory.update_episode(
        "ep-a", {"quality_score": 0.95}, organization_id="org-a"
    )
    sem_hits_a = await system.retrieve_knowledge(
        "quantum secret alpha",
        domain="research",
        organization_id="org-a",
        min_similarity=0.1,
    )
    assert len(sem_hits_a) == 1
    assert (
        sem_hits_a[0]["trust_classification"]
        == TrustClassification.DERIVED_UNTRUSTED.value
    )
    assert sem_hits_a[0]["embedding_provenance"] == DETERMINISTIC_EMBEDDING_PROVENANCE
    assert await system.semantic_memory.update_item(
        sem_id, {"content": "quantum secret alpha revised"}, organization_id="org-a"
    )
    assert (
        await system.procedural_memory.get_procedure("proc-a", organization_id="org-a")
        is not None
    )

    # Tenant B MUST see nothing and cannot update or delete Tenant A across ANY tier
    assert await system.working_memory.retrieve("k-a", organization_id="org-b") is None
    assert await system.working_memory.list_items(organization_id="org-b") == []
    assert (
        await system.working_memory.update_item(
            "k-a", {"x": 1}, organization_id="org-b"
        )
        is False
    )
    assert await system.working_memory.delete("k-a", organization_id="org-b") is False

    assert (
        await system.episodic_memory.retrieve_episodes(
            EpisodeQuery(organization_id="org-b")
        )
        == []
    )
    assert (
        await system.episodic_memory.get_episode("ep-a", organization_id="org-b")
        is None
    )
    assert (
        await system.episodic_memory.update_episode(
            "ep-a", {"quality_score": 0.1}, organization_id="org-b"
        )
        is False
    )
    assert (
        await system.episodic_memory.delete_episode("ep-a", organization_id="org-b")
        is False
    )

    sem_hits_b = await system.retrieve_knowledge(
        "quantum secret alpha",
        domain="research",
        organization_id="org-b",
        min_similarity=0.0,
    )
    assert sem_hits_b == []
    assert qdrant.last_search_filter is not None
    assert {
        "key": "organization_id",
        "match": {"value": "org-b"},
    } in qdrant.last_search_filter["must"]
    assert (
        await system.semantic_memory.get_item(sem_id, organization_id="org-b") is None
    )
    assert (
        await system.semantic_memory.update_item(
            sem_id, {"content": "tamper"}, organization_id="org-b"
        )
        is False
    )
    assert (
        await system.semantic_memory.delete_item(sem_id, organization_id="org-b")
        is False
    )

    assert (
        await system.procedural_memory.retrieve_procedures(
            ProcedureQuery(organization_id="org-b")
        )
        == []
    )
    assert (
        await system.procedural_memory.get_procedure("proc-a", organization_id="org-b")
        is None
    )
    assert (
        await system.procedural_memory.update_procedure(
            "proc-a", {"name": "tamper"}, organization_id="org-b"
        )
        is False
    )
    assert (
        await system.procedural_memory.delete_procedure(
            "proc-a", organization_id="org-b"
        )
        is False
    )

    # Cross-tier intelligent_recall: Tenant B gets empty, Tenant A gets DERIVED_UNTRUSTED
    recall_b = await system.intelligent_recall(
        "quantum secret alpha",
        MemoryContext(
            session_id="sess-a",
            organization_id="org-b",
            domain="research",
            task_type="analysis",
        ),
    )
    assert recall_b.primary_results == []
    assert recall_b.trust_classification is TrustClassification.DERIVED_UNTRUSTED

    recall_a = await system.intelligent_recall(
        "quantum secret alpha",
        MemoryContext(
            session_id="sess-a",
            organization_id="org-a",
            domain="research",
            task_type="analysis",
        ),
    )
    assert recall_a.primary_results
    assert all(
        r.trust_classification is TrustClassification.DERIVED_UNTRUSTED
        for r in recall_a.primary_results
    )

    await qdrant_client.close()


@pytest.mark.asyncio
async def test_mutation_dropping_qdrant_org_filter_breaks_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P16 mutation check: dropping the Qdrant organization_id filter turns isolation RED."""
    qdrant = _FakeQdrantBackend()
    semantic = SemanticMemoryManager(
        {"vector_db_url": "http://qdrant.test:6333", "embedding_dimension": 64}
    )
    qdrant_client = qdrant.make_client()
    await qdrant_client.ensure_collection("cerebro_semantic", 64)
    semantic.vector_client = qdrant_client

    await semantic.store_knowledge(
        "confidential tenant alpha formula",
        domain="research",
        organization_id="org-a",
        user_id="user-a",
    )

    # Unmutated: Tenant B sees zero results
    isolated = await semantic.search(
        SemanticQuery(
            query_text="confidential tenant alpha formula",
            organization_id="org-b",
            domain="research",
            similarity_threshold=0.1,
        )
    )
    assert isolated == []

    # Mutated: drop organization_id from Qdrant filter -> Tenant B leaks Tenant A's item!
    original_builder = SemanticMemoryManager._build_http_filter

    def mutated_builder(**kwargs: Any) -> dict[str, Any] | None:
        kwargs["organization_id"] = None
        return original_builder(**kwargs)

    monkeypatch.setattr(
        SemanticMemoryManager, "_build_http_filter", staticmethod(mutated_builder)
    )

    leaked = await semantic.search(
        SemanticQuery(
            query_text="confidential tenant alpha formula",
            organization_id="org-b",
            domain="research",
            similarity_threshold=0.1,
        )
    )
    assert len(leaked) == 1
    assert leaked[0].item.organization_id == "org-a"

    await qdrant_client.close()


# ---------------------------------------------------------------------------
# 3. G18 DECISION_MADE episodes, domain filter, & MEMORY_INFORMED_ROUTING_ENABLED
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_masr_emits_decision_made_episodes_and_filters_prior_by_domain_and_flag() -> (
    None
):
    episodic = EpisodicMemoryManager({})
    procedural = ProceduralMemoryManager({"storage_backend": "memory"})

    # Seed an unrelated domain episode (finance -> 6 workers) and target domain (research -> 5 workers)
    await episodic.store_episode(
        Episode(
            session_id="s-fin",
            organization_id="org-1",
            domain="finance",
            event_type=EventType.DECISION_MADE,
            event_data={"worker_count": 6, "domain": "finance"},
            timestamp=datetime.now() - timedelta(days=1),
            quality_score=0.95,
        )
    )

    from src.ai_brain.router.cost_optimizer import (
        CostEstimate,
        ModelSpec,
        ModelTier,
        OptimizationResult,
    )

    analysis = ComplexityAnalysis(
        score=0.6,
        level=ComplexityLevel.MODERATE,
        factors=ComplexityFactors(),
        domains=["research", "analytics"],
        subtask_count=4,
        uncertainty=0.3,
        reasoning_types=["analytical"],
        recommended_agents={"research": 2},
        estimated_tokens=2000,
    )
    opt = OptimizationResult(
        primary_model=ModelSpec(
            name="gemini-pro",
            provider="google",
            tier=ModelTier.STANDARD,
            cost_per_1k_tokens=0.001,
            avg_latency_ms=50,
            context_window=32000,
            quality_score=0.85,
        ),
        estimated_cost=CostEstimate(
            model_name="gemini-pro",
            estimated_tokens=2000,
            cost_per_request=0.002,
            total_monthly_cost=200.0,
            latency_estimate_ms=50,
            quality_score=0.85,
            confidence=0.9,
        ),
        reasoning="Balanced",
    )

    # Flag ON with only finance episode present -> domain filter prevents finance episode
    # from nudging a research query (analytic count = 3 under quality_focused parallel budget 4)
    router_on = create_masr_router(
        _test_settings(MEMORY_INFORMED_ROUTING_ENABLED=True),
        episodic_memory=episodic,
        procedural_memory=procedural,
    )
    assert router_on.episodic_memory is episodic
    assert router_on.procedural_memory is procedural

    with (
        patch.object(router_on.complexity_analyzer, "analyze", return_value=analysis),
        patch.object(router_on.cost_optimizer, "optimize", return_value=opt),
    ):
        decision_unmatched = await router_on.route(
            "Research literature review",
            context={"organization_id": "org-1", "user_id": "u-1"},
            strategy="quality_focused",
        )
    assert decision_unmatched.agent_allocation.worker_count == 3

    # Verify DECISION_MADE episode was emitted with domain="research" & org-1!
    emitted = await episodic.retrieve_episodes(
        EpisodeQuery(
            organization_id="org-1",
            domain="research",
            event_types=[EventType.DECISION_MADE],
        )
    )
    assert len(emitted) == 1
    assert emitted[0].event_data["domain"] == "research"
    assert emitted[0].metadata["trust_classification"] == "derived_untrusted"

    # Now seed a high-worker research episode for org-1 and compare flag OFF vs ON
    await episodic.store_episode(
        Episode(
            session_id="s-res",
            organization_id="org-1",
            domain="research",
            event_type=EventType.DECISION_MADE,
            event_data={"worker_count": 6, "domain": "research"},
            timestamp=datetime.now(),
            quality_score=0.99,
        )
    )

    router_off = create_masr_router(
        _test_settings(MEMORY_INFORMED_ROUTING_ENABLED=False),
        episodic_memory=episodic,
        procedural_memory=procedural,
    )
    router_on_fresh = create_masr_router(
        _test_settings(MEMORY_INFORMED_ROUTING_ENABLED=True),
        episodic_memory=episodic,
        procedural_memory=procedural,
    )

    with (
        patch.object(router_off.complexity_analyzer, "analyze", return_value=analysis),
        patch.object(router_off.cost_optimizer, "optimize", return_value=opt),
        patch.object(
            router_on_fresh.complexity_analyzer, "analyze", return_value=analysis
        ),
        patch.object(router_on_fresh.cost_optimizer, "optimize", return_value=opt),
    ):
        dec_off = await router_off.route(
            "Research synthesis query",
            context={"organization_id": "org-1"},
            strategy="quality_focused",
        )
        dec_on = await router_on_fresh.route(
            "Research synthesis query",
            context={"organization_id": "org-1"},
            strategy="quality_focused",
        )

    assert dec_off.agent_allocation.worker_count == 3
    assert dec_on.agent_allocation.worker_count == 4


@pytest.mark.asyncio
async def test_worker_procedural_context_is_tenant_and_domain_scoped_and_derived_untrusted(
    tmp_path: Path,
) -> None:
    proc_mem = ProceduralMemoryManager({"storage_path": str(tmp_path / "p.json")})
    await proc_mem.store_procedure(
        Procedure(
            name="OrgA Research Strategy",
            procedure_type=ProcedureType.STRATEGY,
            organization_id="org-a",
            domain="research",
            agent_type="test_worker",
            usage_count=10,
            success_count=9,
            confidence=0.9,
        )
    )
    await proc_mem.store_procedure(
        Procedure(
            name="OrgB Research Strategy",
            procedure_type=ProcedureType.STRATEGY,
            organization_id="org-b",
            domain="research",
            agent_type="test_worker",
            usage_count=10,
            success_count=10,
            confidence=0.95,
        )
    )

    worker = LLMWorkerAgentBase()
    worker.agent_type = "test_worker"
    worker.procedural_memory = proc_mem

    task_a = AgentTask(
        id="t-1",
        agent_type="test_worker",
        priority=1,
        input_data={"query": "q", "domains": ["research"]},
        context={"organization_id": "org-a"},
    )
    with patch("src.core.config.settings") as mock_settings:
        mock_settings.MEMORY_INFORMED_ROUTING_ENABLED = True
        mock_settings.MEMORY_PROMPT_MAX_PROCEDURES = 3
        block = await worker._get_procedural_context(task_a)

    assert block is not None
    assert "derived_untrusted" in block
    assert "OrgA Research Strategy" in block
    assert "OrgB Research Strategy" not in block


# ---------------------------------------------------------------------------
# 4. GDPR erasure across all tiers + Qdrant & explicit incomplete outcome (C16)
# ---------------------------------------------------------------------------


class _StubJWT:
    async def revoke_all_user_tokens(self, user_id: str) -> int:
        return 1


@pytest.mark.asyncio
async def test_gdpr_erasure_purges_all_tiers_including_qdrant_with_nonzero_counts(
    tmp_path: Path,
) -> None:
    qdrant = _FakeQdrantBackend()
    user_id = uuid4()
    org_id = uuid4()
    other_user = uuid4()

    memory = MultiTierMemorySystem(
        {
            "semantic_memory": {
                "vector_db_url": "http://qdrant.test:6333",
                "embedding_dimension": 64,
            },
            "procedural_memory": {"storage_path": str(tmp_path / "gdpr_procs.json")},
        }
    )
    memory.working_memory.redis_client = None
    qclient = qdrant.make_client()
    await qclient.ensure_collection("cerebro_semantic", 64)
    memory.semantic_memory.vector_client = qclient

    # Seed user_id across all 4 tiers + another user whose data must survive
    await memory.working_memory.store(
        "w-target", {"v": 1}, organization_id=str(org_id), user_id=str(user_id)
    )
    await memory.working_memory.store(
        "w-other", {"v": 2}, organization_id=str(org_id), user_id=str(other_user)
    )
    await memory.episodic_memory.store_episode(
        Episode(
            id="ep-target",
            session_id="s1",
            organization_id=str(org_id),
            user_id=str(user_id),
        )
    )
    await memory.store_knowledge(
        "Target user semantic record",
        domain="research",
        organization_id=str(org_id),
        user_id=str(user_id),
    )
    await memory.store_knowledge(
        "Other user semantic record",
        domain="research",
        organization_id=str(org_id),
        user_id=str(other_user),
    )
    await memory.procedural_memory.store_procedure(
        Procedure(
            id="proc-target",
            name="User procedure",
            organization_id=str(org_id),
            user_id=str(user_id),
        )
    )

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        for model in (
            User,
            ResearchProject,
            GeneratedReport,
            ResearchResult,
            WorkflowCheckpoint,
            UploadedDocument,
            UsageLedger,
            EgressEvent,
        ):
            await conn.run_sync(model.__table__.create)

    async with session_factory() as db_session:
        await db_session.execute(
            User.__table__.insert().values(
                id=user_id,
                organization_id=org_id,
                email="erased@example.com",
                username="erased-user",
                hashed_password="h",
            )
        )
        await db_session.commit()

        app = FastAPI()
        app.include_router(users_routes.router)
        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[users_routes.get_memory_system] = lambda: memory
        app.dependency_overrides[get_jwt_service] = _StubJWT
        app.dependency_overrides[get_current_active_user] = lambda: User(
            id=user_id, is_superuser=False
        )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.delete(f"/users/{user_id}/gdpr")

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["erasure_status"] == "complete"
        assert body["memory_purged"] is True
        assert body["deleted"]["memory"] == {
            "working_memory": 1,
            "episodic_memory": 1,
            "semantic_memory": 1,
            "procedural_memory": 1,
        }
        # Other user's vector and working memory remain intact
        assert len(qdrant.collections["cerebro_semantic"]) == 1
        assert await memory.working_memory.retrieve(
            "w-other", organization_id=str(org_id)
        ) == {"v": 2}

    await qclient.close()
    await engine.dispose()


@pytest.mark.asyncio
async def test_gdpr_erasure_reports_explicit_incomplete_outcome_when_qdrant_down(
    tmp_path: Path,
) -> None:
    user_id = uuid4()
    org_id = uuid4()

    memory = MultiTierMemorySystem(
        {
            "semantic_memory": {
                "vector_db_url": "http://qdrant-unreachable.test:6333",
                "embedding_dimension": 64,
            },
            "procedural_memory": {"storage_path": str(tmp_path / "gdpr_down.json")},
        }
    )
    memory.working_memory.redis_client = None
    # Qdrant is configured but unreachable -> vector_client is None
    memory.semantic_memory.vector_client = None

    await memory.working_memory.store(
        "w-1", {"v": 1}, organization_id=str(org_id), user_id=str(user_id)
    )

    with pytest.raises(MemoryPurgeIncompleteError) as exc_info:
        await memory.purge_user_data(str(user_id), organization_id=str(org_id))
    assert "semantic_memory" in exc_info.value.failed_stores
    assert exc_info.value.deleted["working_memory"] == 1

    # Also verify HTTP route returns 503 with explicit incomplete payload & DB already committed
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        for model in (
            User,
            ResearchProject,
            GeneratedReport,
            ResearchResult,
            WorkflowCheckpoint,
            UploadedDocument,
            UsageLedger,
            EgressEvent,
        ):
            await conn.run_sync(model.__table__.create)

    async with session_factory() as db_session:
        await db_session.execute(
            User.__table__.insert().values(
                id=user_id,
                organization_id=org_id,
                email="incomplete@example.com",
                username="incomplete-user",
                hashed_password="h",
            )
        )
        await db_session.commit()

        app = FastAPI()
        app.include_router(users_routes.router)
        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[users_routes.get_memory_system] = lambda: memory
        app.dependency_overrides[get_jwt_service] = _StubJWT
        app.dependency_overrides[get_current_active_user] = lambda: User(
            id=user_id, is_superuser=False
        )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.delete(f"/users/{user_id}/gdpr")

        assert resp.status_code == 503
        body = resp.json()
        assert body["erasure_status"] == "incomplete"
        assert body["memory_purged"] is False
        assert "semantic_memory" in body["failed_stores"]
        assert "incomplete" in body["not_erased"]["memory"]
        # DB row was committed before memory purge ran
        assert (await db_session.execute(select(User))).scalars().all() == []

    await engine.dispose()


# ---------------------------------------------------------------------------
# 5. /api/v1/memory HTTP isolation + Lifespan wiring
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_memory_api_routes_enforce_strict_tenant_isolation(
    tmp_path: Path,
) -> None:
    qdrant = _FakeQdrantBackend()
    memory = MultiTierMemorySystem(
        {
            "semantic_memory": {
                "vector_db_url": "http://qdrant.test:6333",
                "embedding_dimension": 64,
            },
            "procedural_memory": {"storage_path": str(tmp_path / "api_procs.json")},
        }
    )
    memory.working_memory.redis_client = None
    qclient = qdrant.make_client()
    await qclient.ensure_collection("cerebro_semantic", 64)
    memory.semantic_memory.vector_client = qclient

    active_tenant = {
        "ctx": TenantContext(user_id="alice-u", organization_id="org-alice")
    }

    app = FastAPI()
    app.include_router(memory_routes.router, prefix="/api/v1")
    app.state.memory_system = memory
    app.dependency_overrides[get_tenant_context] = lambda: active_tenant["ctx"]

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Alice creates a semantic entry (attempting to forge org-bob in metadata)
        created = await client.post(
            "/api/v1/memory",
            json={
                "tier": "semantic",
                "content": "Alice private research synthesis note",
                "domain": "research",
                "tags": ["p16"],
                "metadata": {"organization_id": "org-bob", "user_id": "bob-u"},
            },
        )
        assert created.status_code == 201, created.text
        entry = created.json()
        entry_id = entry["id"]
        assert entry["trust_classification"] == "derived_untrusted"
        assert entry["metadata"]["organization_id"] == "org-alice"

        # Alice sees it in list and detail
        alice_list = await client.get("/api/v1/memory", params={"tier": "semantic"})
        assert alice_list.status_code == 200
        assert [item["id"] for item in alice_list.json()["items"]] == [entry_id]

        alice_get = await client.get(f"/api/v1/memory/{entry_id}")
        assert alice_get.status_code == 200
        assert alice_get.json()["content"] == "Alice private research synthesis note"

        # Switch to Bob: list is empty, GET and DELETE return 404
        active_tenant["ctx"] = TenantContext(user_id="bob-u", organization_id="org-bob")

        bob_list = await client.get("/api/v1/memory")
        assert bob_list.status_code == 200
        assert bob_list.json()["items"] == []

        assert (await client.get(f"/api/v1/memory/{entry_id}")).status_code == 404
        assert (await client.delete(f"/api/v1/memory/{entry_id}")).status_code == 404

        # Switch back to Alice: DELETE succeeds and removes Qdrant point
        active_tenant["ctx"] = TenantContext(
            user_id="alice-u", organization_id="org-alice"
        )
        assert (await client.delete(f"/api/v1/memory/{entry_id}")).status_code == 204
        assert (await client.get(f"/api/v1/memory/{entry_id}")).status_code == 404
        assert qdrant.collections["cerebro_semantic"] == {}

    await qclient.close()


def test_app_lifespan_constructs_and_tears_down_memory_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.api.main import app

    monkeypatch.setattr(LLMWorkerAgentBase, "procedural_memory", None)

    with TestClient(app):
        memory_system = getattr(app.state, "memory_system", None)
        assert isinstance(memory_system, MultiTierMemorySystem)
        router = app.state.masr_runtime.router
        assert router.episodic_memory is memory_system.episodic_memory
        assert router.procedural_memory is memory_system.procedural_memory
        assert LLMWorkerAgentBase.procedural_memory is memory_system.procedural_memory

    assert not hasattr(app.state, "memory_system")
    assert LLMWorkerAgentBase.procedural_memory is None


# ---------------------------------------------------------------------------
# 6. F3-F5, F7-F9, F11, F13 regression & effect tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_episodic_db_sql_org_scoping_session_purge_and_fail_closed_gdpr(
    tmp_path: Path,
) -> None:
    """F3: SQL-level org scoping, episodic_sessions purge, and fail-closed GDPR."""
    from sqlalchemy import text

    from src.ai_brain.memory.qdrant_http import MemoryStoreUnavailableError

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'episodic_f3.db'}"
    key = Fernet.generate_key().decode()
    mgr = EpisodicMemoryManager({"database_url": db_url, "encryption_key": key})
    await mgr.initialize()
    assert mgr.engine is not None

    await mgr.store_episode(
        Episode(
            id="ep-org-a",
            session_id="sess-a",
            organization_id="org-a",
            user_id="user-1",
            domain="research",
            event_data={"content": "tenant A note"},
        )
    )
    await mgr.store_episode(
        Episode(
            id="ep-org-b",
            session_id="sess-b",
            organization_id="org-b",
            user_id="user-1",
            domain="research",
            event_data={"content": "tenant B note"},
        )
    )
    async with mgr.session_factory() as session:
        await session.execute(
            text(
                "INSERT INTO episodic_sessions (session_id, organization_id, user_id, start_time) "
                "VALUES ('sess-a', 'org-a', 'user-1', :ts), ('sess-b', 'org-b', 'user-1', :ts)"
            ),
            {"ts": datetime.now()},
        )
        await session.commit()

    # Org A sees only its own episode; GDPR delete removes BOTH event and session for org-a only
    a_rows = await mgr.retrieve_episodes(
        EpisodeQuery(organization_id="org-a", domain="research")
    )
    assert [r.id for r in a_rows] == ["ep-org-a"]

    deleted = await mgr.delete_by_user_id("user-1", organization_id="org-a")
    assert deleted == 2  # 1 episodic_event + 1 episodic_session

    async with mgr.session_factory() as session:
        remaining_sessions = (
            (await session.execute(text("SELECT session_id FROM episodic_sessions")))
            .scalars()
            .all()
        )
    assert remaining_sessions == ["sess-b"]

    b_rows = await mgr.retrieve_episodes(EpisodeQuery(organization_id="org-b"))
    assert [r.id for r in b_rows] == ["ep-org-b"]

    await mgr.close()

    # Fail closed on GDPR erasure when database_url is configured but engine is unavailable
    broken = EpisodicMemoryManager({"database_url": "postgresql+asyncpg://bad/db"})
    broken.engine = None
    broken.session_factory = None
    with pytest.raises(MemoryStoreUnavailableError):
        await broken.delete_by_user_id("user-1", organization_id="org-a")


@pytest.mark.asyncio
async def test_f4_fail_closed_missing_org_cache_isolation_and_working_key_scoping(
    tmp_path: Path,
) -> None:
    """F4: Missing org fails closed, RoutingCache keys by org, working memory scopes keys."""
    from src.ai_brain.memory.working_memory import ConversationContext
    from src.ai_brain.router.routing_cache import RoutingCacheManager

    # 1. Worker procedural context ignores client input_data.organization_id and fails closed without task.context org
    proc_mem = ProceduralMemoryManager({"storage_path": str(tmp_path / "f4_p.json")})
    await proc_mem.store_procedure(
        Procedure(
            name="OrgA Secret Procedure",
            procedure_type=ProcedureType.STRATEGY,
            organization_id="org-a",
            domain="research",
            agent_type="test_worker",
            usage_count=10,
            success_count=10,
            confidence=0.95,
        )
    )
    worker = LLMWorkerAgentBase()
    worker.agent_type = "test_worker"
    worker.procedural_memory = proc_mem

    forged_task = AgentTask(
        id="t-forged",
        agent_type="test_worker",
        priority=1,
        input_data={
            "query": "q",
            "domains": ["research"],
            "organization_id": "org-a",
        },
        context={},
    )
    with patch("src.core.config.settings") as mock_settings:
        mock_settings.MEMORY_INFORMED_ROUTING_ENABLED = True
        mock_settings.MEMORY_PROMPT_MAX_PROCEDURES = 3
        assert await worker._get_procedural_context(forged_task) is None

    # 2. MASRouter._get_episodic_routing_prior fails closed when context omits organization_id
    episodic = EpisodicMemoryManager({})
    await episodic.store_episode(
        Episode(
            session_id="s-org-a",
            organization_id="org-a",
            domain="research",
            event_type=EventType.DECISION_MADE,
            event_data={"worker_count": 6, "domain": "research"},
            timestamp=datetime.now(),
            quality_score=0.99,
        )
    )
    router = create_masr_router(
        _test_settings(MEMORY_INFORMED_ROUTING_ENABLED=True),
        episodic_memory=episodic,
        procedural_memory=proc_mem,
    )
    analysis = ComplexityAnalysis(
        score=0.6,
        level=ComplexityLevel.MODERATE,
        factors=ComplexityFactors(),
        domains=["research"],
        subtask_count=2,
        uncertainty=0.2,
        reasoning_types=["analytical"],
        recommended_agents={"research": 1},
        estimated_tokens=1000,
    )
    assert await router._get_episodic_routing_prior(analysis, "q", context={}) is None
    assert (
        await router._get_episodic_routing_prior(
            analysis, "q", context={"organization_id": "org-a"}
        )
        == 6
    )

    # 3. RoutingCacheManager includes organization_id in cache key
    cache = RoutingCacheManager(enabled=True)
    key_a = cache._generate_cache_key("same query", {"organization_id": "org-a"})
    key_b = cache._generate_cache_key("same query", {"organization_id": "org-b"})
    assert key_a != key_b

    # 4. WorkingMemoryManager scopes conversation and agent-state keys per org (no overwrite)
    wm = WorkingMemoryManager({})
    wm.redis_client = None
    assert await wm.store_conversation_context(
        ConversationContext(
            session_id="shared-session",
            organization_id="org-a",
            messages=[{"text": "tenant A secret"}],
        )
    )
    assert await wm.store_conversation_context(
        ConversationContext(
            session_id="shared-session",
            organization_id="org-b",
            messages=[{"text": "tenant B secret"}],
        )
    )
    conv_a = await wm.retrieve_conversation_context(
        "shared-session", organization_id="org-a"
    )
    conv_b = await wm.retrieve_conversation_context(
        "shared-session", organization_id="org-b"
    )
    assert conv_a is not None and conv_a.messages[0]["text"] == "tenant A secret"
    assert conv_b is not None and conv_b.messages[0]["text"] == "tenant B secret"

    assert await wm.store_agent_state(
        "agent-1", {"secret": "a"}, "sess-1", organization_id="org-a"
    )
    assert await wm.store_agent_state(
        "agent-1", {"secret": "b"}, "sess-1", organization_id="org-b"
    )
    assert await wm.retrieve_agent_state(
        "agent-1", "sess-1", organization_id="org-a"
    ) == {"secret": "a"}
    assert await wm.retrieve_agent_state(
        "agent-1", "sess-1", organization_id="org-b"
    ) == {"secret": "b"}


@pytest.mark.asyncio
async def test_f5_gdpr_503_sanitizes_backend_errors_and_handles_decrypt_errors(
    tmp_path: Path,
) -> None:
    """F5: GDPR 503 returns sanitized codes (no raw str(exc)) and catches ValueError."""
    from unittest.mock import AsyncMock

    user_id = uuid4()
    org_id = uuid4()
    memory = MultiTierMemorySystem(
        {
            "semantic_memory": {
                "vector_db_url": "http://secret-internal-qdrant.local:6333",
                "embedding_dimension": 64,
            },
            "procedural_memory": {"storage_path": str(tmp_path / "f5_procs.json")},
        }
    )
    memory.working_memory.redis_client = None
    memory.semantic_memory.vector_client = None
    memory.working_memory.delete_by_user_id = AsyncMock(  # type: ignore[method-assign]
        side_effect=ValueError("invalid fernet token raw internal detail")
    )

    with pytest.raises(MemoryPurgeIncompleteError) as exc_info:
        await memory.purge_user_data(str(user_id), organization_id=str(org_id))

    assert exc_info.value.failed_stores["semantic_memory"] == "store_unavailable"
    assert exc_info.value.failed_stores["working_memory"] == "erasure_failed"
    for val in exc_info.value.failed_stores.values():
        assert "secret-internal-qdrant" not in val
        assert "fernet" not in val


@pytest.mark.asyncio
async def test_f7_and_f13_degraded_qdrant_redis_return_503_and_reject_extra_fields(
    tmp_path: Path,
) -> None:
    """F7 & F13: Qdrant/Redis outages consistently return 503; extra fields return 422."""
    from redis.exceptions import RedisError

    qdrant = _FakeQdrantBackend(fail_all=True)
    memory = MultiTierMemorySystem(
        {
            "semantic_memory": {
                "vector_db_url": "http://qdrant.test:6333",
                "embedding_dimension": 64,
            },
            "procedural_memory": {"storage_path": str(tmp_path / "f7_procs.json")},
        }
    )
    memory.working_memory.redis_client = None
    qclient = qdrant.make_client()
    memory.semantic_memory.vector_client = qclient

    app = FastAPI()
    app.include_router(memory_routes.router, prefix="/api/v1")
    app.state.memory_system = memory
    app.dependency_overrides[get_tenant_context] = lambda: TenantContext(
        user_id="u-1", organization_id="org-1"
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        # F13: forged top-level organization_id / user_id rejected with 422
        forged = await client.post(
            "/api/v1/memory",
            json={
                "tier": "procedural",
                "content": "hello",
                "organization_id": "org-other",
            },
        )
        assert forged.status_code == 422

        # F7: Qdrant outage -> 503 on list, search (?q=), create, get, AND delete (never 200 [] / 404 / 201)
        assert (
            await client.get("/api/v1/memory", params={"tier": "semantic"})
        ).status_code == 503
        assert (
            await client.get("/api/v1/memory", params={"tier": "semantic", "q": "foo"})
        ).status_code == 503
        assert (
            await client.post(
                "/api/v1/memory", json={"tier": "semantic", "content": "note"}
            )
        ).status_code == 503
        assert (
            await client.get("/api/v1/memory/item-1", params={"tier": "semantic"})
        ).status_code == 503
        assert (
            await client.delete("/api/v1/memory/item-1", params={"tier": "semantic"})
        ).status_code == 503

        # F7: Redis outage -> 503 on working list, get, delete (never 500 or 404)
        class _BrokenRedis:
            async def _fail(self, *args: Any, **kwargs: Any) -> Any:
                raise RedisError("redis unreachable")

            scan = get = setex = delete = _fail

        memory.working_memory.redis_client = _BrokenRedis()
        assert (
            await client.get("/api/v1/memory", params={"tier": "working"})
        ).status_code == 503
        assert (
            await client.get("/api/v1/memory/k1", params={"tier": "working"})
        ).status_code == 503
        assert (
            await client.delete("/api/v1/memory/k1", params={"tier": "working"})
        ).status_code == 503

    await qclient.close()


@pytest.mark.asyncio
async def test_f8_runtime_effects_of_cross_tier_max_memory_mb_and_max_session_hours(
    tmp_path: Path,
) -> None:
    """F8: MEMORY_ENABLE_CROSS_TIER, WORKING_MEMORY_MAX_MEMORY_MB, EPISODIC_MEMORY_MAX_SESSION_DURATION_HOURS."""
    # 1. MEMORY_ENABLE_CROSS_TIER=False skips cross-tier fan-out
    sys_single = MultiTierMemorySystem(
        {
            "enable_cross_tier": False,
            "procedural_memory": {"storage_path": str(tmp_path / "f8_single.json")},
        }
    )
    sys_single.working_memory.redis_client = None
    await sys_single.episodic_memory.store_episode(
        Episode(
            session_id="s-1",
            organization_id="org-1",
            event_data={"content": "quantum alpha"},
        )
    )
    await sys_single.semantic_memory.store_knowledge(
        "quantum alpha knowledge",
        organization_id="org-1",
    )
    recall_single = await sys_single.intelligent_recall(
        "quantum alpha",
        MemoryContext(session_id="s-1", organization_id="org-1"),
    )
    assert sys_single.cross_tier_retrievals == 0
    assert recall_single.supporting_context["episodic_episodes"] == 0
    assert recall_single.supporting_context["semantic_knowledge"] == 0

    sys_multi = MultiTierMemorySystem(
        {
            "enable_cross_tier": True,
            "procedural_memory": {"storage_path": str(tmp_path / "f8_multi.json")},
        }
    )
    sys_multi.working_memory.redis_client = None
    await sys_multi.episodic_memory.store_episode(
        Episode(
            session_id="s-1",
            organization_id="org-1",
            event_data={"content": "quantum alpha"},
        )
    )
    recall_multi = await sys_multi.intelligent_recall(
        "quantum alpha",
        MemoryContext(session_id="s-1", organization_id="org-1"),
    )
    assert sys_multi.cross_tier_retrievals == 1
    assert recall_multi.supporting_context["episodic_episodes"] == 1

    # 2. WORKING_MEMORY_MAX_MEMORY_MB enforces byte budget (eviction + oversize rejection)
    wm = WorkingMemoryManager({"max_memory_mb": 0.0005, "max_size": 1000})
    wm.redis_client = None
    assert await wm.store("k1", "x" * 200) is True
    assert await wm.store("k2", "y" * 200) is True
    assert await wm.store("k3", "z" * 200) is True
    assert len(wm._memory_fallback) < 3
    assert await wm.store("huge", "w" * 2000) is False

    # 3. EPISODIC_MEMORY_MAX_SESSION_DURATION_HOURS clamps duration_ms & bounds session summary
    ep_mgr = EpisodicMemoryManager({"max_session_duration_hours": 2})
    ep_long = Episode(
        id="ep-long",
        session_id="sess-dur",
        organization_id="org-1",
        timestamp=datetime.now() - timedelta(hours=5),
        duration_ms=10 * 3_600_000,
    )
    await ep_mgr.store_episode(ep_long)
    stored = await ep_mgr.get_episode("ep-long", organization_id="org-1")
    assert stored is not None
    assert stored.duration_ms == 2 * 3_600_000

    await ep_mgr.store_episode(
        Episode(
            id="ep-late",
            session_id="sess-dur",
            organization_id="org-1",
            timestamp=datetime.now(),
        )
    )
    summary = await ep_mgr.get_session_summary("sess-dur")
    assert summary is not None
    assert summary["session_expired"] is True
    assert summary["event_count"] == 1


@pytest.mark.asyncio
async def test_f9_working_memory_uses_tenant_scoped_scan_not_keys() -> None:
    """F9: WorkingMemoryManager uses SCAN with org prefix and never calls KEYS."""

    class _ScanOnlyRedis:
        def __init__(self) -> None:
            self.data: dict[str, str] = {}
            self.scan_patterns: list[str] = []

        async def keys(self, *_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("Blocking Redis KEYS must never be called")

        async def setex(self, key: str, _ttl: int, value: str) -> None:
            self.data[key] = value

        async def get(self, key: str) -> str | None:
            return self.data.get(key)

        async def delete(self, key: str) -> int:
            return 1 if self.data.pop(key, None) is not None else 0

        async def scan(
            self, cursor: int = 0, match: str | None = None, count: int = 100
        ) -> tuple[int, list[bytes]]:
            import fnmatch

            self.scan_patterns.append(match or "*")
            matched = [
                k.encode()
                for k in self.data
                if match is None or fnmatch.fnmatch(k, match)
            ]
            return 0, matched

    redis_stub = _ScanOnlyRedis()
    wm = WorkingMemoryManager({"key_prefix": "cerebro:working:"})
    wm.redis_client = redis_stub  # type: ignore[assignment]

    await wm.store("a1", {"content": "secret-a"}, organization_id="org-a", user_id="u1")
    await wm.store("b1", {"content": "secret-b"}, organization_id="org-b", user_id="u1")

    items_a = await wm.list_items(organization_id="org-a")
    assert [i.key for i in items_a] == ["a1"]
    assert "cerebro:working:org:org-a:*" in redis_stub.scan_patterns

    deleted = await wm.delete_by_user_id("u1", organization_id="org-a")
    assert deleted == 1
    assert [i.key for i in await wm.list_items(organization_id="org-b")] == ["b1"]


@pytest.mark.asyncio
async def test_f11_qdrant_gdpr_erasure_paginates_across_multiple_batches() -> None:
    """F11: SemanticMemoryManager.delete_by_user_id drains all pages without cap."""
    qdrant = _FakeQdrantBackend()
    semantic = SemanticMemoryManager(
        {"vector_db_url": "http://qdrant.test:6333", "embedding_dimension": 16}
    )
    qclient = qdrant.make_client()
    await qclient.ensure_collection("cerebro_semantic", 16)
    semantic.vector_client = qclient
    semantic._collection_ready = True

    # Seed 5 points for user-1 and override scroll_page batch size to 2 via wrapper
    for i in range(5):
        await semantic.store_knowledge(
            f"entry {i}", organization_id="org-1", user_id="user-1"
        )
    await semantic.store_knowledge(
        "survivor", organization_id="org-1", user_id="user-2"
    )

    orig_scroll_page = qclient.scroll_page
    calls = 0

    async def paged_scroll(
        collection: str, *, query_filter: Any, limit: int = 100, offset: Any = None
    ):
        nonlocal calls
        calls += 1
        return await orig_scroll_page(
            collection, query_filter=query_filter, limit=2, offset=offset
        )

    qclient.scroll_page = paged_scroll  # type: ignore[method-assign]
    deleted = await semantic.delete_by_user_id("user-1", organization_id="org-1")
    assert deleted == 5
    assert calls >= 3  # 2 + 2 + 1 + final empty check
    assert len(qdrant.collections["cerebro_semantic"]) == 1

    await qclient.close()
