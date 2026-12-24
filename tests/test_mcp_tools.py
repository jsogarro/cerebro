"""
Tests for MCP tools.

Following TDD principles - tests written before implementation.
"""

import importlib.util
from unittest.mock import MagicMock, patch

import pytest


class TestAcademicSearchTool:
    """Test cases for Academic Search Tool."""

    @pytest.mark.asyncio
    async def test_search_pubmed(self):
        """Test PubMed search functionality."""
        from src.mcp.tools.academic_search_tool import AcademicSearchTool

        tool = AcademicSearchTool()

        # Mock PubMed API responses
        with patch("httpx.AsyncClient.get") as mock_get:
            # First call - search for IDs
            search_response = MagicMock()
            search_response.status_code = 200
            search_response.json.return_value = {
                "esearchresult": {"idlist": ["12345", "67890"], "count": "2"}
            }

            # Second call - fetch summaries
            summary_response = MagicMock()
            summary_response.status_code = 200
            summary_response.json.return_value = {
                "result": {
                    "12345": {
                        "uid": "12345",
                        "title": "COVID-19 Vaccine Study 1",
                        "authors": [{"name": "Author A"}],
                        "pubdate": "2024",
                    },
                    "67890": {
                        "uid": "67890",
                        "title": "COVID-19 Vaccine Study 2",
                        "authors": [{"name": "Author B"}],
                        "pubdate": "2024",
                    },
                }
            }

            # Return different responses for each call
            mock_get.side_effect = [search_response, summary_response]

            result = await tool.execute(
                query="COVID-19 vaccines", databases=["pubmed"], max_results=10
            )

            assert result["success"]
            assert "results" in result
            assert len(result["results"]) > 0
            assert result["source"] == "pubmed"

    @pytest.mark.asyncio
    async def test_search_arxiv(self):
        """Test arXiv search functionality."""
        from src.mcp.tools.academic_search_tool import AcademicSearchTool

        tool = AcademicSearchTool()

        # Mock arXiv API response
        with patch("httpx.AsyncClient.get") as mock_get:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.text = """<?xml version="1.0"?>
            <feed xmlns="http://www.w3.org/2005/Atom">
                <entry>
                    <title>Test Paper</title>
                    <author><name>Test Author</name></author>
                    <summary>Test abstract</summary>
                    <id>http://arxiv.org/abs/2024.12345</id>
                </entry>
            </feed>"""
            mock_get.return_value = mock_response

            result = await tool.execute(
                query="machine learning", databases=["arxiv"], max_results=5
            )

            assert result["success"]
            assert "results" in result
            assert result["source"] == "arxiv"

    @pytest.mark.asyncio
    async def test_search_multiple_databases(self):
        """Test searching multiple databases.

        Every mocked response carries a nonsense marker string that no real
        PubMed/arXiv record could ever contain, so this test can only pass
        against the mock — a live response would leave the marker assertions
        unsatisfied rather than silently pass. `httpx.AsyncClient.get` is
        fully replaced for the duration of the test, so no call this tool
        makes can leave the process; a call beyond the two we script would
        raise `StopIteration` from the `side_effect` list rather than reach
        the network.
        """
        from src.mcp.tools.academic_search_tool import AcademicSearchTool

        tool = AcademicSearchTool()

        pubmed_marker = "zz-characterization-marker-pubmed-4f2e1a"
        arxiv_marker = "zz-characterization-marker-arxiv-9b3c7d"

        pubmed_esearch_response = MagicMock()
        pubmed_esearch_response.status_code = 200
        pubmed_esearch_response.json.return_value = {
            "esearchresult": {"idlist": ["777"], "count": "1"}
        }

        pubmed_esummary_response = MagicMock()
        pubmed_esummary_response.status_code = 200
        pubmed_esummary_response.json.return_value = {
            "result": {
                "777": {
                    "uid": "777",
                    "title": pubmed_marker,
                    "authors": [{"name": "Marker Author"}],
                    "pubdate": "2024",
                }
            }
        }

        arxiv_response = MagicMock()
        arxiv_response.status_code = 200
        arxiv_response.text = f"""<?xml version="1.0"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
            <entry>
                <title>{arxiv_marker}</title>
                <author><name>Marker Author</name></author>
                <summary>Marker abstract</summary>
                <id>http://arxiv.org/abs/0000.00000</id>
                <published>2024-01-01T00:00:00Z</published>
            </entry>
        </feed>"""

        with patch("httpx.AsyncClient.get") as mock_get:
            mock_get.side_effect = [
                pubmed_esearch_response,
                pubmed_esummary_response,
                arxiv_response,
            ]

            result = await tool.execute(
                query="artificial intelligence",
                databases=["pubmed", "arxiv"],
                max_results=20,
            )

        assert result["success"]
        assert mock_get.call_count == 3
        titles = [r["title"] for r in result["results"]]
        assert pubmed_marker in titles
        assert arxiv_marker in titles
        assert result["sources"] == ["pubmed", "arxiv"]

    @pytest.mark.asyncio
    async def test_search_with_filters(self):
        """Test search with filters.

        The marker title makes the result assertion self-protecting (see
        `test_search_multiple_databases`); the `search_query` assertion
        additionally proves the category filters actually reached the
        outgoing request, which the original unmocked version of this test
        never verified.
        """
        from src.mcp.tools.academic_search_tool import AcademicSearchTool

        tool = AcademicSearchTool()

        arxiv_marker = "zz-characterization-marker-filtered-1a2b3c"
        arxiv_response = MagicMock()
        arxiv_response.status_code = 200
        arxiv_response.text = f"""<?xml version="1.0"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
            <entry>
                <title>{arxiv_marker}</title>
                <author><name>Marker Author</name></author>
                <summary>Marker abstract</summary>
                <id>http://arxiv.org/abs/1111.11111</id>
                <published>2023-06-01T00:00:00Z</published>
            </entry>
        </feed>"""

        with patch("httpx.AsyncClient.get") as mock_get:
            mock_get.return_value = arxiv_response

            result = await tool.execute(
                query="deep learning",
                databases=["arxiv"],
                filters={
                    "year_start": 2023,
                    "year_end": 2024,
                    "categories": ["cs.LG", "cs.AI"],
                },
                max_results=10,
            )

        assert result["success"]
        assert mock_get.call_count == 1
        assert result["results"][0]["title"] == arxiv_marker

        sent_params = mock_get.call_args.kwargs["params"]
        assert "cat:cs.LG" in sent_params["search_query"]
        assert "cat:cs.AI" in sent_params["search_query"]

    @pytest.mark.asyncio
    async def test_invalid_database(self):
        """Test handling of invalid database."""
        from src.mcp.tools.academic_search_tool import AcademicSearchTool

        tool = AcademicSearchTool()

        result = await tool.execute(
            query="test", databases=["invalid_db"], max_results=5
        )

        assert not result["success"]
        assert "error" in result

    def test_tool_input_schema_contract(self):
        from pydantic import ValidationError

        from src.agents.integrations.mcp_tool_specs import AcademicSearchInput

        parsed = AcademicSearchInput(query="machine learning")
        assert parsed.query == "machine learning"
        assert "query" in AcademicSearchInput.model_fields
        with pytest.raises(ValidationError):
            AcademicSearchInput(query="q", undeclared_param="nope")  # type: ignore[call-arg]


class TestCitationTool:
    """Test cases for Citation Tool."""

    @pytest.mark.asyncio
    async def test_format_apa_citation(self):
        """Test APA citation formatting."""
        from src.mcp.tools.citation_tool import CitationTool

        tool = CitationTool()

        result = await tool.execute(
            sources=[
                {
                    "title": "Test Article",
                    "authors": ["Smith, J.", "Doe, A."],
                    "year": 2024,
                    "journal": "Test Journal",
                    "volume": 10,
                    "pages": "1-10",
                }
            ],
            style="APA",
        )

        assert result["success"]
        assert "citations" in result
        assert len(result["citations"]) == 1
        assert "Smith" in result["citations"][0]
        assert "2024" in result["citations"][0]

    @pytest.mark.asyncio
    async def test_format_mla_citation(self):
        """Test MLA citation formatting."""
        from src.mcp.tools.citation_tool import CitationTool

        tool = CitationTool()

        result = await tool.execute(
            sources=[
                {
                    "title": "Test Book",
                    "authors": ["Author, Test"],
                    "year": 2023,
                    "publisher": "Test Publisher",
                    "city": "New York",
                }
            ],
            style="MLA",
        )

        assert result["success"]
        assert "citations" in result
        assert "Author" in result["citations"][0]

    @pytest.mark.asyncio
    async def test_doi_resolution(self):
        import httpx

        from src.mcp.tools.citation_tool import CitationTool

        tool = CitationTool()
        tool.client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "message": {
                            "title": ["Resolved Article"],
                            "author": [{"given": "John", "family": "Smith"}],
                            "published-print": {"date-parts": [[2024, 1, 1]]},
                        }
                    },
                    request=req,
                )
            )
        )

        result = await tool.execute(doi="10.1234/test", style="APA")

        assert result["success"] is True
        assert result["metadata"]["title"] == "Resolved Article"
        assert result["metadata"]["authors"] == ["Smith, John"]
        assert result["metadata"]["year"] == 2024
        assert "Resolved Article" in result["citation"]
        assert "Smith, John" in result["citation"]
        assert "2024" in result["citation"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "payload",
        [
            {"message": {"title": []}},
            {"message": {"title": ["Paper"], "container-title": []}},
            {"message": {"title": ["Paper"], "published-print": {"date-parts": []}}},
            {"message": {"title": ["Paper"], "published-print": {"date-parts": [[]]}}},
            {"message": {"title": ["Paper"], "author": ["not-a-dict"]}},
        ],
    )
    async def test_doi_resolution_handles_empty_or_malformed_crossref_arrays(
        self, payload: dict[str, object]
    ) -> None:
        import httpx

        from src.mcp.tools.citation_tool import CitationTool

        tool = CitationTool()
        tool.client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json=payload, request=req)
            )
        )

        result = await tool.execute(doi="10.1234/empty-arrays", style="APA")

        assert result["success"] is True
        assert isinstance(result["citation"], str)
        assert result["doi"] == "10.1234/empty-arrays"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "payload",
        [
            {},
            {"message": None},
            {"message": ["not-a-dict"]},
        ],
    )
    async def test_doi_resolution_rejects_missing_or_non_dict_message(
        self, payload: dict[str, object]
    ) -> None:
        import httpx

        from src.mcp.tools.citation_tool import CitationTool

        tool = CitationTool()
        tool.client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json=payload, request=req)
            )
        )

        result = await tool.execute(doi="10.1234/missing-message", style="APA")

        assert result["success"] is False
        assert "message" in result["error"]
        assert "citation" not in result

    @pytest.mark.asyncio
    async def test_doi_resolution_rejects_compressed_crossref_response(self) -> None:
        import gzip

        import httpx

        from src.mcp.tools.citation_tool import CitationTool

        gzip_body = gzip.compress(b'{"message": {"title": ["Compressed"]}}')
        seen_accept_encodings: list[list[str]] = []

        class _SingleChunkStream(httpx.AsyncByteStream):
            def __init__(self) -> None:
                self.reads = 0

            async def __aiter__(self):
                self.reads += 1
                yield gzip_body

            async def aclose(self) -> None:
                return None

        stream = _SingleChunkStream()

        def handler(req: httpx.Request) -> httpx.Response:
            seen_accept_encodings.append(req.headers.get_list("accept-encoding"))
            return httpx.Response(
                200,
                headers={
                    "content-encoding": "gzip",
                    "content-type": "application/json",
                },
                stream=stream,
                request=req,
            )

        tool = CitationTool()
        tool.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

        result = await tool.execute(doi="10.1234/gzip-response", style="APA")

        assert result["success"] is False
        assert "Content-Encoding" in result["error"]
        assert seen_accept_encodings == [["identity"]]
        assert stream.reads == 0

    @pytest.mark.asyncio
    async def test_bibtex_export(self):
        """Test BibTeX export."""
        from src.mcp.tools.citation_tool import CitationTool

        tool = CitationTool()

        result = await tool.execute(
            sources=[
                {
                    "title": "Test Article",
                    "authors": ["Smith, J."],
                    "year": 2024,
                    "journal": "Test Journal",
                }
            ],
            format="bibtex",
        )

        assert result["success"]
        assert "bibtex" in result
        assert "@article" in result["bibtex"]


@pytest.mark.skipif(
    importlib.util.find_spec("scipy") is None,
    reason="StatisticsTool depends on scipy, declared in the [stats] extra",
)
class TestStatisticsTool:
    """Test cases for Statistics Tool.

    The scipy guard is a class decorator, not a ``pytest.importorskip`` in the
    class body. A class body executes at *import*, so the call that used to sit
    here raised ``Skipped`` during collection of the **module** and took all
    four classes with it — including three that have nothing to do with scipy.
    The comment above it said it skipped "the whole class cleanly", which is an
    intent the code did not implement, and nothing went red to say so: a module
    that collects zero tests reports no failures for the same reason a passing
    one does.
    """

    @pytest.mark.asyncio
    async def test_descriptive_statistics(self):
        """Test descriptive statistics calculation."""
        from src.mcp.tools.statistics_tool import StatisticsTool

        tool = StatisticsTool()

        result = await tool.execute(
            operation="descriptive", data=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        )

        assert result["success"]
        assert "mean" in result
        assert result["mean"] == 5.5
        assert "median" in result
        assert "std" in result

    @pytest.mark.asyncio
    async def test_t_test(self):
        """Test t-test calculation."""
        from src.mcp.tools.statistics_tool import StatisticsTool

        tool = StatisticsTool()

        result = await tool.execute(
            operation="t_test", group1=[1, 2, 3, 4, 5], group2=[6, 7, 8, 9, 10]
        )

        assert result["success"]
        assert "t_statistic" in result
        assert "p_value" in result
        assert result["p_value"] < 0.05  # Significant difference

    @pytest.mark.asyncio
    async def test_correlation_analysis(self):
        from src.mcp.tools.statistics_tool import StatisticsTool

        tool = StatisticsTool()

        result = await tool.execute(
            operation="correlation",
            x=list(range(1, 11)),
            y=[i * 2 for i in range(1, 11)],
        )

        assert result["success"]
        assert "correlation" in result
        assert result["n"] == 10
        assert result["correlation"] > 0.99  # Perfect correlation

        too_short = await tool.execute(
            operation="correlation",
            x=list(range(1, 10)),
            y=[i * 2 for i in range(1, 10)],
        )
        assert too_short["success"] is False
        assert "10" in too_short["error"]

    @pytest.mark.asyncio
    async def test_generate_plot(self):
        """Test plot generation."""
        from src.mcp.tools.statistics_tool import StatisticsTool

        tool = StatisticsTool()

        result = await tool.execute(
            operation="plot", plot_type="histogram", data=[1, 2, 2, 3, 3, 3, 4, 4, 5]
        )

        assert result["success"]
        assert "plot_html" in result or "plot_path" in result


class TestKnowledgeGraphTool:
    """Test cases for Knowledge Graph Tool."""

    @pytest.mark.asyncio
    async def test_entity_extraction(self):
        """Test entity extraction from text."""
        from src.mcp.tools.knowledge_graph_tool import KnowledgeGraphTool

        tool = KnowledgeGraphTool()

        result = await tool.execute(
            operation="extract_entities",
            text="Apple Inc. was founded by Steve Jobs in Cupertino, California.",
        )

        assert result["success"]
        assert "entities" in result
        assert len(result["entities"]) > 0
        assert any(e["text"] == "Apple Inc." for e in result["entities"])

    @pytest.mark.asyncio
    async def test_build_graph(self):
        """Test knowledge graph building."""
        from src.mcp.tools.knowledge_graph_tool import KnowledgeGraphTool

        tool = KnowledgeGraphTool()

        result = await tool.execute(
            operation="build_graph",
            entities=[
                {"id": "1", "text": "AI", "type": "concept"},
                {"id": "2", "text": "Machine Learning", "type": "concept"},
                {"id": "3", "text": "Deep Learning", "type": "concept"},
            ],
            relationships=[
                {"source": "1", "target": "2", "type": "includes"},
                {"source": "2", "target": "3", "type": "includes"},
            ],
        )

        assert result["success"]
        assert "graph" in result
        assert result["graph"]["nodes"] == 3
        assert result["graph"]["edges"] == 2

    @pytest.mark.asyncio
    async def test_graph_analysis(self):
        """Test graph analysis metrics."""
        from src.mcp.tools.knowledge_graph_tool import KnowledgeGraphTool

        tool = KnowledgeGraphTool()

        await tool.execute(
            operation="build_graph",
            entities=[
                {"id": "1", "text": "A", "type": "node"},
                {"id": "2", "text": "B", "type": "node"},
                {"id": "3", "text": "C", "type": "node"},
            ],
            relationships=[
                {"source": "1", "target": "2", "type": "connected"},
                {"source": "2", "target": "3", "type": "connected"},
                {"source": "1", "target": "3", "type": "connected"},
            ],
        )

        result = await tool.execute(operation="analyze_graph")

        assert result["success"]
        assert "metrics" in result
        assert "centrality" in result["metrics"]
        assert "communities" in result["metrics"]

    @pytest.mark.asyncio
    async def test_graph_visualization(self):
        """Test graph visualization generation."""
        from src.mcp.tools.knowledge_graph_tool import KnowledgeGraphTool

        tool = KnowledgeGraphTool()

        await tool.execute(
            operation="build_graph",
            entities=[
                {"id": "1", "text": "Node1", "type": "concept"},
                {"id": "2", "text": "Node2", "type": "concept"},
            ],
            relationships=[{"source": "1", "target": "2", "type": "related"}],
        )

        result = await tool.execute(operation="visualize")

        assert result["success"]
        assert "visualization" in result or "html" in result
