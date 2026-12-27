"""
Tests for Literature Review Agent.

Following TDD principles - tests written before implementation.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agents.models import AgentResult, AgentTask
from src.agents.schemas.literature_review import (
    AcademicSource,
)
from src.core.acquisition.search_result import source_ref
from src.core.config import settings


def _mock_gemini_two_call(
    sources,
    key_findings=None,
    research_gaps=None,
    methodologies_used=None,
    quality_assessment="Good",
):
    """Stub a search that retrieved ``sources`` and a model reply analysing them.

    Returns ``(mcp_integration, reply_builder)`` for ``_agent``.
    """
    mcp = MagicMock(enable_fallback=False)
    mcp.search_academic_sources = AsyncMock(
        return_value={
            "success": True,
            "data_source": "mcp_tools",
            "sources": [
                {**s.model_dump(), "url": f"https://example.org/{i}"}
                for i, s in enumerate(sources)
            ],
            "total_found": len(sources),
        }
    )
    mcp.format_citations = AsyncMock(return_value={"citations": []})

    def _build_reply(prompt: str = "") -> str:
        shown_refs = [
            line.split("Ref:", 1)[1].strip()
            for line in prompt.splitlines()
            if line.startswith("Ref:")
        ]
        bound_findings = [
            {"finding": f, "refs": shown_refs[:1]} for f in (key_findings or [])
        ]
        return json.dumps(
            {
                "literature_analysis": {
                    "key_findings": bound_findings,
                    "research_gaps": research_gaps or [],
                    "methodologies_used": methodologies_used or [],
                    "quality_assessment": quality_assessment,
                }
            }
        )

    return mcp, _build_reply


def _agent(grounded, **kwargs):
    from src.agents.literature_review_agent import LiteratureReviewAgent

    mcp, reply_builder = grounded
    agent = LiteratureReviewAgent(config={"mcp_integration": mcp}, **kwargs)

    async def _send(prompt: str, *_args, **_kwargs):
        return reply_builder(prompt), 0.9

    agent._send_with_routing = AsyncMock(side_effect=_send)
    return agent


@pytest.fixture(autouse=True)
def _no_live_provider_routing(monkeypatch):
    """These agents execute a plain, plan-less ``AgentTask``. Without
    this, a real MULTI_PROVIDER_ROUTING_ENABLED/OPENROUTER_API_KEY in
    the test environment routes execute() through a live ModelRouter
    instead of the mock gemini fixtures below, making these tests
    nondeterministic and dependent on a paid network call. Module-level
    so any future test added outside the class is covered too."""
    monkeypatch.setattr(settings, "MULTI_PROVIDER_ROUTING_ENABLED", False)


class TestLiteratureReviewAgent:
    """Test cases for Literature Review Agent."""

    @pytest.mark.asyncio
    async def test_execute_literature_review(self):
        """Test successful literature review execution."""

        mock_gemini = _mock_gemini_two_call(
            sources=[
                AcademicSource(
                    title="AI in Healthcare",
                    authors=["Smith J"],
                    year=2024,
                    relevance_score=0.95,
                ),
                AcademicSource(
                    title="Machine Learning Applications",
                    authors=["Doe A"],
                    year=2023,
                    relevance_score=0.88,
                ),
            ],
            key_findings=[
                "AI improves diagnostic accuracy by 30%",
                "ML models reduce processing time significantly",
            ],
            methodologies_used=["Systematic review", "Meta-analysis"],
            research_gaps=["Limited long-term studies", "Lack of diverse datasets"],
            quality_assessment="High quality sources with peer review",
        )

        agent = _agent(mock_gemini)

        task = AgentTask(
            id="lit-001",
            agent_type="literature_review",
            input_data={
                "query": "AI applications in healthcare",
                "domains": ["AI", "Healthcare"],
                "max_sources": 50,
            },
            context={"project_id": "proj-001"},
        )

        result = await agent.execute(task)

        assert result.task_id == "lit-001"
        assert result.status == "success"
        assert "sources_found" in result.output
        assert len(result.output["sources_found"]) == 2
        assert result.confidence > 0.5
        assert "key_findings" in result.output
        assert "research_gaps" in result.output

    @pytest.mark.asyncio
    async def test_source_ranking(self):
        """Test that sources are ranked by relevance."""

        mock_gemini = _mock_gemini_two_call(
            sources=[
                AcademicSource(
                    title="Paper C", authors=["C"], year=2020, relevance_score=0.5
                ),
                AcademicSource(
                    title="Paper A", authors=["A"], year=2024, relevance_score=0.95
                ),
                AcademicSource(
                    title="Paper B", authors=["B"], year=2023, relevance_score=0.75
                ),
            ],
            key_findings=["Finding 1"],
            methodologies_used=["Review"],
            research_gaps=["Gap 1"],
            quality_assessment="Good",
        )

        agent = _agent(mock_gemini)

        task = AgentTask(
            id="lit-002",
            agent_type="literature_review",
            input_data={"query": "Test query", "domains": ["Test"]},
            context={},
        )

        result = await agent.execute(task)

        sources = result.output["sources_found"]
        assert sources[0]["title"] == "Paper A"
        assert sources[1]["title"] == "Paper B"
        assert sources[2]["title"] == "Paper C"

    @pytest.mark.asyncio
    async def test_research_gap_identification(self):

        mock_gemini = _mock_gemini_two_call(
            sources=[
                AcademicSource(
                    title="Study 1", authors=["Author1"], year=2024, relevance_score=0.9
                ),
            ],
            key_findings=["Current state of research"],
            methodologies_used=["Survey"],
            research_gaps=[
                "No longitudinal studies found",
                "Limited geographical diversity",
                "Lack of interdisciplinary approaches",
            ],
            quality_assessment="Moderate",
        )

        agent = _agent(mock_gemini)

        task = AgentTask(
            id="lit-003",
            agent_type="literature_review",
            input_data={"query": "Research gaps test", "domains": ["Research"]},
            context={},
        )

        result = await agent.execute(task)

        gaps = result.output["research_gaps"]
        assert len(gaps) == 3
        assert "longitudinal" in gaps[0].lower()
        assert result.output["gap_analysis"] is not None

    @pytest.mark.asyncio
    async def test_empty_query_handling(self):
        """Test handling of empty or invalid queries."""
        from src.agents.literature_review_agent import LiteratureReviewAgent

        agent = LiteratureReviewAgent()

        task = AgentTask(
            id="lit-004",
            agent_type="literature_review",
            input_data={"query": "", "domains": []},
            context={},
        )

        result = await agent.execute(task)

        assert result.status == "failed"
        assert "error" in result.output
        assert result.confidence == 0.0

    @pytest.mark.asyncio
    async def test_caching_literature_search(self):
        """Test that literature searches are cached."""

        mock_cache = AsyncMock()
        mock_cache.get = AsyncMock(return_value=None)
        mock_cache.setex = AsyncMock()

        mock_gemini = _mock_gemini_two_call(
            sources=[
                AcademicSource(
                    title="Cached", authors=["A"], year=2024, relevance_score=0.9
                ),
            ],
            key_findings=["Finding"],
            methodologies_used=["Method"],
            research_gaps=["Gap"],
            quality_assessment="Good",
        )

        agent = _agent(mock_gemini, cache_client=mock_cache)

        task = AgentTask(
            id="lit-005",
            agent_type="literature_review",
            input_data={"query": "Cacheable query", "domains": ["Test"]},
            context={},
        )

        await agent.execute(task)

        mock_cache.get.assert_called_once()
        mock_cache.setex.assert_called_once()
        cache_call_args = mock_cache.setex.call_args
        assert cache_call_args[0][1] == 86400  # 24 hours TTL

    @pytest.mark.asyncio
    async def test_confidence_scoring(self):
        """Test confidence scoring based on source quality and quantity."""

        mock_gemini_high = _mock_gemini_two_call(
            sources=[
                AcademicSource(
                    title=f"Paper {i}", authors=["A"], year=2024, relevance_score=0.9
                )
                for i in range(20)
            ],
            key_findings=["Finding 1", "Finding 2", "Finding 3"],
            methodologies_used=["Systematic review", "Meta-analysis"],
            research_gaps=["Gap 1"],
            quality_assessment="High quality peer-reviewed sources",
        )

        agent_high = _agent(mock_gemini_high)

        task = AgentTask(
            id="lit-006",
            agent_type="literature_review",
            input_data={
                "query": "High confidence test",
                "domains": ["Test"],
                "max_sources": 50,
            },
            context={},
        )

        result_high = await agent_high.execute(task)
        assert result_high.confidence > 0.7

        mock_gemini_low = _mock_gemini_two_call(
            sources=[
                AcademicSource(
                    title="Paper 1", authors=["A"], year=2020, relevance_score=0.5
                ),
            ],
            key_findings=["Finding 1"],
            methodologies_used=["Basic review"],
            research_gaps=["Many gaps"],
            quality_assessment="Limited sources available",
        )

        agent_low = _agent(mock_gemini_low)

        result_low = await agent_low.execute(task)
        assert result_low.confidence < result_high.confidence

    @pytest.mark.asyncio
    async def test_validate_result(self):
        """Test result validation."""
        from src.agents.literature_review_agent import LiteratureReviewAgent

        agent = LiteratureReviewAgent()

        valid_result = AgentResult(
            task_id="test-001",
            status="success",
            output={
                "sources_found": [{"title": "Test"}],
                "key_findings": ["Finding"],
                "research_gaps": ["Gap"],
            },
            confidence=0.8,
            execution_time=1.0,
            metadata={},
        )

        assert await agent.validate_result(valid_result)

        invalid_result = AgentResult(
            task_id="test-002",
            status="success",
            output={"sources_found": []},  # Missing key_findings and research_gaps
            confidence=0.8,
            execution_time=1.0,
            metadata={},
        )

        assert not await agent.validate_result(invalid_result)

    @pytest.mark.asyncio
    async def test_gemini_error_handling(self):
        """A failing model call is reported as a failed task, not as zero sources."""

        agent = _agent(
            _mock_gemini_two_call(
                [
                    AcademicSource(
                        title="P", authors=["A"], year=2024, relevance_score=0.9
                    )
                ]
            )
        )
        agent._send_with_routing = AsyncMock(side_effect=Exception("Gemini API error"))

        task = AgentTask(
            id="lit-007",
            agent_type="literature_review",
            input_data={"query": "Test query", "domains": ["Test"]},
            context={},
        )

        result = await agent.execute(task)

        assert result.status == "failed"
        assert result.output["error"] == "Gemini API error"

    @pytest.mark.asyncio
    async def test_depth_level_handling(self):
        """Test that agent respects research depth level."""
        from src.models.research_project import ResearchDepth

        mock_gemini = _mock_gemini_two_call(
            sources=[
                AcademicSource(
                    title=f"Paper {i}", authors=["A"], year=2024, relevance_score=0.8
                )
                for i in range(100)
            ],
            key_findings=["Many findings"],
            methodologies_used=["Comprehensive"],
            research_gaps=["Few gaps"],
            quality_assessment="Extensive coverage",
        )

        agent = _agent(mock_gemini)

        task = AgentTask(
            id="lit-008",
            agent_type="literature_review",
            input_data={
                "query": "Exhaustive test",
                "domains": ["Test"],
                "depth_level": ResearchDepth.EXHAUSTIVE.value,
                "max_sources": 200,
            },
            context={},
        )

        result = await agent.execute(task)

        assert len(result.output["sources_found"]) > 50
        assert "exhaustive" in result.output.get("search_strategy", "").lower()


class TestModelNamedSourcesAreNeverEvidence:
    """A model asked for papers invents them; with no search tool the agent
    fails rather than let it."""

    @pytest.mark.asyncio
    async def test_an_llm_without_a_search_tool_fails_with_no_sources(self):
        from src.agents.literature_review_agent import LiteratureReviewAgent

        gemini = AsyncMock()
        agent = LiteratureReviewAgent(gemini_service=gemini)
        agent._send_with_routing = AsyncMock()

        result = await agent.execute(
            AgentTask(
                id="lit-gk-1",
                agent_type="literature_review",
                input_data={"query": "inflation"},
            )
        )

        assert result.status == "failed"
        assert result.output["error_code"] == "INSUFFICIENT_EVIDENCE"
        assert result.output["analysis_status"] == "no_evidence"
        assert result.output["sources_found"] == []
        assert result.output["key_findings"] == []
        gemini.generate_structured_content.assert_not_awaited()
        agent._send_with_routing.assert_not_awaited()


class TestToolPathSearchesForReal:
    """#165: with a tool path configured, the agent searches through it even
    when an LLM is configured, and never substitutes model-named sources for
    a search that retrieved nothing."""

    SOURCE = {
        "title": "GNNs for inflation",
        "abstract": "We show that graph neural networks forecast inflation.",
        "url": "https://arxiv.org/abs/2401.00001",
    }
    ANALYSIS = json.dumps(
        {
            "literature_analysis": {
                "key_findings": [
                    {
                        "finding": "GNNs forecast inflation",
                        "refs": [source_ref(SOURCE)],
                    }
                ],
                "research_gaps": ["No out-of-sample test"],
                "methodologies_used": [],
                "quality_assessment": "One retrieved source",
            }
        }
    )

    @staticmethod
    def _agent(search_result=None, search_error=None):
        from unittest.mock import MagicMock

        from src.agents.literature_review_agent import LiteratureReviewAgent

        mcp = MagicMock()
        mcp.search_academic_sources = AsyncMock(
            return_value=search_result, side_effect=search_error
        )
        mcp.format_citations = AsyncMock(return_value={"citations": []})
        gemini = AsyncMock()
        agent = LiteratureReviewAgent(
            gemini_service=gemini, config={"mcp_integration": mcp}
        )
        return agent, mcp, gemini

    @staticmethod
    def _task():
        return AgentTask(
            id="lit-tool-001",
            agent_type="literature_review",
            input_data={"query": "inflation forecasting"},
        )

    @pytest.mark.asyncio
    async def test_retrieved_sources_are_analysed_and_the_llm_names_none(self):
        agent, mcp, gemini = self._agent(
            {
                "success": True,
                "data_source": "mcp_tools",
                "sources": [self.SOURCE],
                "total_found": 1,
            }
        )

        with patch.object(
            agent,
            "_send_with_routing",
            AsyncMock(return_value=(self.ANALYSIS, 0.9)),
        ) as model:
            result = await agent.execute(self._task())

        mcp.search_academic_sources.assert_awaited_once()
        gemini.generate_structured_content.assert_not_awaited()
        model.assert_awaited_once()
        assert result.status == "success"
        assert result.output["data_source"] == "mcp_tools"
        assert [s["url"] for s in result.output["sources_found"]] == [
            self.SOURCE["url"]
        ]
        assert result.output["key_findings"] == ["GNNs forecast inflation"]

    @pytest.mark.asyncio
    async def test_a_degraded_search_is_recorded_as_no_evidence(self):
        # The shape MCPIntegration returns for a failed call with
        # enable_fallback=True: stand-in sources that were never retrieved.
        agent, _mcp, gemini = self._agent(
            {
                "success": False,
                "degraded": True,
                "fallback": True,
                "data_source": "fallback",
                "tool_outcome": "failed",
                "error_code": "tool_error",
                "sources": [{"title": "Stand-in", "source": "fallback"}],
                "total_found": 1,
            }
        )

        with patch.object(agent, "_send_with_routing", AsyncMock()) as model:
            result = await agent.execute(self._task())

        gemini.generate_structured_content.assert_not_awaited()
        model.assert_not_awaited()
        assert result.output["data_source"] == "no_evidence"
        assert result.output["sources_found"] == []
        assert result.output["total_sources"] == 0
        assert result.status == "failed"
        assert result.output["error_code"] == "INSUFFICIENT_EVIDENCE"

    @pytest.mark.asyncio
    async def test_a_search_that_raises_is_recorded_as_no_evidence(self):
        agent, _mcp, gemini = self._agent(search_error=ConnectionError("mcp down"))

        with patch.object(agent, "_send_with_routing", AsyncMock()) as model:
            result = await agent.execute(self._task())

        gemini.generate_structured_content.assert_not_awaited()
        model.assert_not_awaited()
        assert result.output["data_source"] == "no_evidence"
        assert result.output["sources_found"] == []
        assert result.status == "failed"
        assert result.output["error_code"] == "INSUFFICIENT_EVIDENCE"


class TestDetermineDatabases:
    """Domain-to-database routing for academic searches."""

    @pytest.mark.parametrize("domain", ["research", "Research"])
    def test_research_domain_searches_arxiv_semantic_scholar_and_pubmed(
        self, domain: str
    ) -> None:
        from src.agents.literature_review_agent import LiteratureReviewAgent

        agent = LiteratureReviewAgent()

        assert agent._determine_databases([domain]) == [
            "arxiv",
            "semantic_scholar",
            "pubmed",
        ]

    @pytest.mark.parametrize(
        ("domains", "expected"),
        [
            ([], {"arxiv"}),
            (["ai"], {"arxiv"}),
            (["computer science"], {"arxiv"}),
            (["physics"], {"arxiv"}),
            (["engineering"], {"arxiv"}),
            (["medicine"], {"arxiv", "pubmed"}),
            (["health"], {"arxiv", "pubmed"}),
            (["biology"], {"arxiv", "pubmed"}),
            (["general"], {"arxiv", "pubmed"}),
            (["finance"], {"arxiv"}),
        ],
    )
    def test_other_domains_keep_existing_database_mapping(
        self, domains: list[str], expected: set[str]
    ) -> None:
        from src.agents.literature_review_agent import LiteratureReviewAgent

        agent = LiteratureReviewAgent()

        assert set(agent._determine_databases(domains)) == expected

    @pytest.mark.parametrize(
        ("domains", "expected"),
        [
            (["operations research"], ["arxiv"]),
            (["Operations Research"], ["arxiv"]),
            (["clinical research"], ["arxiv"]),
            (["health research"], ["arxiv", "pubmed"]),
            (["medicine research"], ["arxiv", "pubmed"]),
            (["RESEARCH"], ["arxiv", "semantic_scholar", "pubmed"]),
        ],
    )
    def test_compound_research_domains_do_not_match_research_entry(
        self, domains: list[str], expected: list[str]
    ) -> None:
        from src.agents.literature_review_agent import LiteratureReviewAgent

        agent = LiteratureReviewAgent()

        assert agent._determine_databases(domains) == expected

    @pytest.mark.asyncio
    async def test_search_academic_sources_passes_doi_sources_for_research_domain(
        self,
    ) -> None:
        from src.agents.literature_review_agent import LiteratureReviewAgent

        mcp = MagicMock()
        mcp.search_academic_sources = AsyncMock(
            return_value={"success": True, "sources": [], "total_found": 0}
        )
        agent = LiteratureReviewAgent(config={"mcp_integration": mcp})

        await agent._search_academic_sources(
            {"query": "protein folding", "domains": ["research"]}
        )

        mcp.search_academic_sources.assert_awaited_once()
        call_kwargs = mcp.search_academic_sources.call_args.kwargs
        assert call_kwargs["databases"] == ["arxiv", "semantic_scholar", "pubmed"]
