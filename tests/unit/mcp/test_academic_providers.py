"""Academic providers: identity survives, filters reach the request, bad filters never dispatch.

The HTTP client is replaced by a recorder, so these assert what the adapters
*send* and what they *keep* from the provider's body; nothing touches a network.
"""

import asyncio
import json
from typing import Any

import pytest
from pydantic import ValidationError

from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import AcademicSearchInput
from src.agents.tools.mediation import ToolCallIdentity
from src.mcp.tools.academic_search_tool import AcademicSearchTool, _parse_pubmed_xml

ATOM = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
{entries}
</feed>"""


def _entry(arxiv_id: str, published: str | None, doi: str | None = None) -> str:
    date = f"<published>{published}</published>" if published else ""
    doi_tag = f"<arxiv:doi>{doi}</arxiv:doi>" if doi else ""
    return (
        f"<entry><id>http://arxiv.org/abs/{arxiv_id}</id><title>T {arxiv_id}</title>"
        f"<summary>S {arxiv_id}</summary><author><name>A</name></author>"
        f"{date}{doi_tag}</entry>"
    )


class _Response:
    def __init__(self, body: Any) -> None:
        self.status_code = 200
        self._body = body

    @property
    def text(self) -> str:
        return self._body

    def json(self) -> Any:
        return self._body


class _Http:
    """Records every request and answers from a queue of canned bodies."""

    def __init__(self, *bodies: Any) -> None:
        self._bodies = list(bodies)
        self.requests: list[tuple[str, dict[str, Any]]] = []

    async def get(self, url: str, params: dict[str, Any] | None = None) -> _Response:
        self.requests.append((url, dict(params or {})))
        return _Response(self._bodies.pop(0))


def _tool(*bodies: Any) -> tuple[AcademicSearchTool, _Http]:
    tool = AcademicSearchTool()
    http = _Http(*bodies)
    tool.client = http  # type: ignore[assignment]
    return tool, http


async def test_arxiv_uses_https_and_keeps_identity() -> None:
    tool, http = _tool(
        ATOM.format(entries=_entry("2301.00001v2", "2023-05-01T00:00:00Z", "10.1/x"))
    )

    result = await tool.execute(query="gnn", databases=["arxiv"])

    url, _ = http.requests[0]
    assert url.startswith("https://export.arxiv.org/")
    (source,) = result["results"]
    assert source["url"] == "https://arxiv.org/abs/2301.00001v2"
    assert source["doi"] == "10.1/x"
    assert source["id"] == "2301.00001v2"
    assert source["year"] == 2023


async def test_arxiv_year_bounds_are_sent_and_backstopped() -> None:
    tool, http = _tool(
        ATOM.format(
            entries=_entry("in", "2022-03-01T00:00:00Z")
            + _entry("early", "2019-03-01T00:00:00Z")
            + _entry("undated", None)
        )
    )

    result = await tool.execute(
        query="gnn", databases=["arxiv"], filters={"year_start": 2020, "year_end": 2022}
    )

    query = http.requests[0][1]["search_query"]
    assert "submittedDate:[202001010000 TO 202212312359]" in query
    assert [r["id"] for r in result["results"]] == ["in"]
    assert result["excluded"] == {"out_of_range": 1, "unknown_year": 1}
    assert result["filters_applied"] == {"year_start": 2020, "year_end": 2022}


async def test_unbounded_search_keeps_undated_sources() -> None:
    tool, _ = _tool(ATOM.format(entries=_entry("undated", None)))

    result = await tool.execute(query="gnn", databases=["arxiv"])

    assert [r["id"] for r in result["results"]] == ["undated"]
    assert result["excluded"] == {"out_of_range": 0, "unknown_year": 0}


async def test_semantic_scholar_keeps_url_doi_and_requests_them() -> None:
    tool, http = _tool(
        {
            "data": [
                {
                    "paperId": "abc",
                    "title": "T",
                    "abstract": "S",
                    "authors": [{"name": "A"}],
                    "year": 2021,
                    "url": "https://www.semanticscholar.org/paper/abc",
                    "externalIds": {"DOI": "10.2/y", "ArXiv": "2101.1"},
                },
                {"paperId": "nodate", "title": "U", "abstract": "V", "year": None},
            ]
        }
    )

    result = await tool.execute(
        query="gnn", databases=["semantic_scholar"], filters={"year_start": 2020}
    )

    params = http.requests[0][1]
    assert "externalIds" in params["fields"]
    assert "url" in params["fields"].split(",")
    assert params["year"] == "2020-"  # open-ended, not capped at a fixed year
    (source,) = result["results"]
    assert source["url"] == "https://www.semanticscholar.org/paper/abc"
    assert source["doi"] == "10.2/y"
    assert source["year"] == 2021
    assert result["excluded"]["unknown_year"] == 1


async def test_semantic_scholar_preserves_arxiv_id_and_pmid_from_external_ids() -> None:
    tool, _ = _tool(
        {
            "data": [
                {
                    "paperId": "s2-j1",
                    "title": "Journal Version",
                    "abstract": "Published abstract.",
                    "authors": [{"name": "A"}],
                    "year": 2024,
                    "url": "https://www.semanticscholar.org/paper/s2-j1",
                    "externalIds": {
                        "DOI": "10.1000/journal",
                        "ArXiv": "2401.00011v2",
                        "PubMed": "38123456",
                    },
                }
            ]
        }
    )

    result = await tool.execute(query="gnn", databases=["semantic_scholar"])

    (source,) = result["results"]
    assert source["doi"] == "10.1000/journal"
    assert source["arxiv_id"] == "2401.00011v2"
    assert source["pmid"] == "38123456"


async def test_pubmed_keeps_pmid_url_doi_and_bounds_dates() -> None:
    tool, http = _tool(
        {"esearchresult": {"idlist": ["99"]}},
        {
            "result": {
                "99": {
                    "title": "T",
                    "pubdate": "2022 Jan 5",
                    "articleids": [
                        {"idtype": "pubmed", "value": "99"},
                        {"idtype": "doi", "value": "10.3/z"},
                    ],
                }
            }
        },
        """<?xml version="1.0" ?>
<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2025//EN" "https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd">
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">99</PMID>
      <Article>
        <Abstract>
          <AbstractText>Abstract for PMID 99.</AbstractText>
        </Abstract>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>""",
    )

    result = await tool.execute(
        query="gnn",
        databases=["pubmed"],
        filters={"year_start": 2020, "year_end": 2022},
    )

    assert "2020:2022[pdat]" in http.requests[0][1]["term"]
    (source,) = result["results"]
    assert source["url"] == "https://pubmed.ncbi.nlm.nih.gov/99/"
    assert source["doi"] == "10.3/z"
    assert source["year"] == 2022
    assert source["abstract"] == "Abstract for PMID 99."


async def test_pubmed_fetches_abstracts_via_batched_efetch_xml() -> None:
    esearch_body = {"esearchresult": {"idlist": ["39000001", "39000002"]}}
    esummary_body = {
        "result": {
            "39000001": {
                "title": "Ortho-Substituted Phenols and Tyrosinase",
                "authors": [{"name": "Montenegro MF"}],
                "pubdate": "2024 Jun 23",
                "source": "Int J Mol Sci",
                "articleids": [
                    {"idtype": "pubmed", "value": "39000001"},
                    {"idtype": "doi", "value": "10.3390/ijms25136891"},
                ],
            },
            "39000002": {
                "title": "Record Without Abstract",
                "authors": [{"name": "Doe J"}],
                "pubdate": "2024 Jul 1",
                "source": "J Test",
                "articleids": [{"idtype": "pubmed", "value": "39000002"}],
            },
        }
    }
    efetch_xml = """<?xml version="1.0" ?>
<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2025//EN" "https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd">
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation Status="MEDLINE" Owner="NLM">
      <PMID Version="1">39000001</PMID>
      <Article>
        <Abstract>
          <AbstractText>Active in catalytic <i>o</i>-diphenol and H<sub>2</sub>O<sub>2</sub> assays.</AbstractText>
        </Abstract>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">39000002</PMID>
      <Article/>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>"""
    tool, http = _tool(esearch_body, esummary_body, efetch_xml)

    result = await tool.execute(
        query="tyrosinase",
        databases=["pubmed"],
        allowed_hosts=("eutils.ncbi.nlm.nih.gov",),
    )

    assert result["success"] is True
    assert len(http.requests) == 3
    efetch_url, efetch_params = http.requests[2]
    assert efetch_url == "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    assert efetch_params == {
        "db": "pubmed",
        "id": "39000001,39000002",
        "rettype": "abstract",
        "retmode": "xml",
    }
    by_id = {row["id"]: row for row in result["results"]}
    assert (
        by_id["39000001"]["abstract"]
        == "Active in catalytic o-diphenol and H2O2 assays."
    )
    assert by_id["39000002"]["abstract"] == ""


async def test_pubmed_joins_structured_abstract_labelled_sections() -> None:
    esearch_body = {"esearchresult": {"idlist": ["41000001"]}}
    esummary_body = {
        "result": {
            "41000001": {
                "title": "Structured Clinical Trial",
                "authors": [{"name": "Smith A"}],
                "pubdate": "2024 Mar",
                "source": "NEJM",
                "articleids": [{"idtype": "doi", "value": "10.1056/NEJMoa2400001"}],
            }
        }
    }
    efetch_xml = """<?xml version="1.0" ?>
<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2025//EN" "https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd">
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">41000001</PMID>
      <Article>
        <Abstract>
          <AbstractText Label="BACKGROUND" NlmCategory="BACKGROUND">Primary outcomes in <i>phase 3</i> cohorts remain uncertain.</AbstractText>
          <AbstractText Label="METHODS" NlmCategory="METHODS">Randomized double-blind trial across 12 centers.</AbstractText>
          <AbstractText Label="RESULTS" NlmCategory="RESULTS">Hazard ratio was 0.72 (p &lt; 0.01).</AbstractText>
          <AbstractText Label="CONCLUSIONS" NlmCategory="CONCLUSIONS">Treatment reduced mortality.</AbstractText>
        </Abstract>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>"""
    tool, _ = _tool(esearch_body, esummary_body, efetch_xml)

    result = await tool.execute(query="clinical trial", databases=["pubmed"])

    assert result["success"] is True
    (source,) = result["results"]
    assert source["abstract"] == (
        "BACKGROUND: Primary outcomes in phase 3 cohorts remain uncertain. "
        "METHODS: Randomized double-blind trial across 12 centers. "
        "RESULTS: Hazard ratio was 0.72 (p < 0.01). "
        "CONCLUSIONS: Treatment reduced mortality."
    )


_NLM_DOCTYPE_EMPTY_INTERNAL_SUBSET_XML = (
    '<?xml version="1.0"?>'
    '<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2025//EN" '
    '"https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd" []>'
    "<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>51000001</PMID>"
    "<Article><Abstract><AbstractText>Should not parse.</AbstractText></Abstract></Article>"
    "</MedlineCitation></PubmedArticle></PubmedArticleSet>"
)
_BILLION_LAUGHS_XML = (
    '<?xml version="1.0"?>'
    '<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2025//EN" '
    '"https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd" ['
    '<!ENTITY lol "lol">'
    '<!ENTITY lol1 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">'
    '<!ENTITY lol2 "&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;">'
    '<!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">'
    "]>"
    "<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>51000001</PMID>"
    "<Article><Abstract><AbstractText>&lol3;</AbstractText></Abstract></Article>"
    "</MedlineCitation></PubmedArticle></PubmedArticleSet>"
)
_EXTERNAL_ENTITY_XML = (
    '<?xml version="1.0"?>'
    '<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2025//EN" '
    '"https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd" ['
    '<!ENTITY xxe SYSTEM "file:///etc/passwd">'
    "]>"
    "<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>51000001</PMID>"
    "<Article><Abstract><AbstractText>&xxe;</AbstractText></Abstract></Article>"
    "</MedlineCitation></PubmedArticle></PubmedArticleSet>"
)


@pytest.mark.parametrize(
    "xml_payload",
    [
        _NLM_DOCTYPE_EMPTY_INTERNAL_SUBSET_XML,
        _BILLION_LAUGHS_XML,
        _EXTERNAL_ENTITY_XML,
    ],
    ids=[
        "nlm_doctype_empty_internal_subset",
        "billion_laughs",
        "external_entity",
    ],
)
def test_parse_pubmed_xml_rejects_internal_subset_and_entity_payloads(
    xml_payload: str,
) -> None:
    with pytest.raises(ValueError, match="Disallowed DOCTYPE"):
        _parse_pubmed_xml(xml_payload)


@pytest.mark.parametrize(
    ("efetch_status", "efetch_body"),
    [
        (503, "Service Unavailable"),
        (None, None),
        (200, "<PubmedArticleSet><broken>"),
        (
            200,
            '<?xml version="1.0"?><!DOCTYPE foo SYSTEM "https://evil.example/x.dtd">'
            "<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>51000001</PMID>"
            "<Article><Abstract><AbstractText>Should not parse.</AbstractText></Abstract></Article>"
            "</MedlineCitation></PubmedArticle></PubmedArticleSet>",
        ),
        (
            200,
            '<?xml version="1.0"?><!DOCTYPE PubmedArticleSet [<!ENTITY xxe "secret">]>'
            "<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>51000001</PMID>"
            "<Article><Abstract><AbstractText>&xxe;</AbstractText></Abstract></Article>"
            "</MedlineCitation></PubmedArticle></PubmedArticleSet>",
        ),
        (200, _NLM_DOCTYPE_EMPTY_INTERNAL_SUBSET_XML),
        (200, _BILLION_LAUGHS_XML),
        (200, _EXTERNAL_ENTITY_XML),
    ],
    ids=[
        "status_503",
        "network_error",
        "malformed_xml",
        "disallowed_doctype",
        "entity_declaration",
        "nlm_doctype_empty_internal_subset",
        "billion_laughs",
        "external_entity",
    ],
)
async def test_pubmed_efetch_failure_degrades_to_empty_abstract(
    efetch_status: int | None,
    efetch_body: str | None,
) -> None:
    import httpx

    esearch_body = {"esearchresult": {"idlist": ["51000001"]}}
    esummary_body = {
        "result": {
            "51000001": {
                "title": "Resilient PubMed Hit",
                "authors": [{"name": "Lee K"}],
                "pubdate": "2024 Apr",
                "source": "Lancet",
                "articleids": [
                    {"idtype": "doi", "value": "10.1016/S0140-6736(24)00001"}
                ],
            }
        }
    }

    class _StatusResponse:
        def __init__(self, status_code: int, body: Any) -> None:
            self.status_code = status_code
            self._body = body

        @property
        def text(self) -> str:
            return str(self._body)

        def json(self) -> Any:
            return self._body

    class _DegradingHttp:
        def __init__(self) -> None:
            self.urls: list[str] = []

        async def get(
            self, url: str, params: dict[str, Any] | None = None
        ) -> _StatusResponse:
            del params
            self.urls.append(url)
            if "esearch.fcgi" in url:
                return _StatusResponse(200, esearch_body)
            if "esummary.fcgi" in url:
                return _StatusResponse(200, esummary_body)
            if efetch_status is None:
                raise httpx.ConnectError("efetch unavailable")
            return _StatusResponse(efetch_status, efetch_body or "")

    tool = AcademicSearchTool()
    http = _DegradingHttp()
    tool.client = http  # type: ignore[assignment]

    result = await tool.execute(query="resilience", databases=["pubmed"])

    assert result["success"] is True
    assert any("efetch.fcgi" in url for url in http.urls)
    (source,) = result["results"]
    assert source["id"] == "51000001"
    assert source["title"] == "Resilient PubMed Hit"
    assert source["doi"] == "10.1016/S0140-6736(24)00001"
    assert source["abstract"] == ""


async def test_pubmed_slow_efetch_returns_summaries_within_timeout() -> None:
    esearch_body = {"esearchresult": {"idlist": ["61000001"]}}
    esummary_body = {
        "result": {
            "61000001": {
                "title": "Summary Kept On Slow Efetch",
                "authors": [{"name": "Patel R"}],
                "pubdate": "2024 May",
                "source": "BMJ",
                "articleids": [{"idtype": "doi", "value": "10.1136/bmj-2024-00001"}],
            }
        }
    }
    never = asyncio.Event()
    efetch_called = False
    efetch_cancelled = False

    class _SlowEfetchHttp:
        async def get(
            self, url: str, params: dict[str, Any] | None = None
        ) -> _Response:
            nonlocal efetch_called, efetch_cancelled
            del params
            if "esearch.fcgi" in url:
                return _Response(esearch_body)
            if "esummary.fcgi" in url:
                return _Response(esummary_body)
            if "efetch.fcgi" in url:
                efetch_called = True
                try:
                    await never.wait()
                except asyncio.CancelledError:
                    efetch_cancelled = True
                    raise
                raise AssertionError("unreachable")
            raise AssertionError(f"unexpected url: {url}")

    tool = AcademicSearchTool()
    tool.client = _SlowEfetchHttp()  # type: ignore[assignment]

    result = await asyncio.wait_for(
        tool.execute(
            query="slow efetch",
            databases=["pubmed"],
            timeout_seconds=0.1,
        ),
        timeout=0.5,
    )

    assert result["success"] is True
    assert "timed_out" not in result
    assert efetch_called is True
    assert efetch_cancelled is True
    (source,) = result["results"]
    assert source["id"] == "61000001"
    assert source["title"] == "Summary Kept On Slow Efetch"
    assert source["doi"] == "10.1136/bmj-2024-00001"
    assert source["abstract"] == ""


async def test_pubmed_fast_efetch_populates_abstract_within_timeout() -> None:
    esearch_body = {"esearchresult": {"idlist": ["61000002"]}}
    esummary_body = {
        "result": {
            "61000002": {
                "title": "Fast Efetch Hit",
                "authors": [{"name": "Chen L"}],
                "pubdate": "2024 Jun",
                "source": "JAMA",
                "articleids": [{"idtype": "doi", "value": "10.1001/jama.2024.1"}],
            }
        }
    }
    efetch_xml = """<?xml version="1.0"?>
<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2025//EN" "https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd">
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>61000002</PMID>
      <Article><Abstract><AbstractText>Completed inside budget.</AbstractText></Abstract></Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>"""

    class _FastAsyncHttp:
        async def get(
            self, url: str, params: dict[str, Any] | None = None
        ) -> _Response:
            del params
            if "esearch.fcgi" in url:
                return _Response(esearch_body)
            if "esummary.fcgi" in url:
                return _Response(esummary_body)
            if "efetch.fcgi" in url:
                await asyncio.sleep(0.01)
                return _Response(efetch_xml)
            raise AssertionError(f"unexpected url: {url}")

    tool = AcademicSearchTool()
    tool.client = _FastAsyncHttp()  # type: ignore[assignment]

    result = await tool.execute(
        query="fast efetch",
        databases=["pubmed"],
        timeout_seconds=0.2,
    )

    assert result["success"] is True
    (source,) = result["results"]
    assert source["abstract"] == "Completed inside budget."


@pytest.mark.parametrize(
    ("databases", "filters"),
    [
        (["pubmed"], {"year_start": 2023, "year_end": 2020}),
        (["pubmed"], {"year_start": "soon"}),
        (["pubmed"], {"year_start": True}),
        (["pubmed"], {"language": "en"}),
        (["arxiv"], {"categories": ["cs.LG) OR (all:x"]}),
        (["pubmed"], {"categories": ["cs.LG"]}),  # categories are arxiv-only
    ],
)
async def test_invalid_filters_are_refused_before_any_request(
    databases: list[str], filters: dict[str, Any]
) -> None:
    tool, http = _tool()

    result = await tool.execute(query="gnn", databases=databases, filters=filters)

    assert result["success"] is False
    assert http.requests == []


def test_the_input_model_refuses_unsupported_filters() -> None:
    with pytest.raises(ValidationError):
        AcademicSearchInput(query="q", databases=["arxiv"], filters={"language": "en"})
    with pytest.raises(ValidationError):
        AcademicSearchInput(
            query="q", databases=["pubmed"], filters={"categories": ["cs.LG"]}
        )
    AcademicSearchInput(
        query="q", databases=["arxiv"], filters={"categories": ["cs.LG"]}
    )


class _Client:
    """Stands in for ``MCPClient`` and answers from the real tool + fake HTTP."""

    def __init__(self, tool: AcademicSearchTool) -> None:
        self._tool = tool
        self.calls: list[dict[str, Any]] = []

    async def health_check(self) -> dict[str, str]:
        return {"client": "healthy"}

    async def search_academic(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return await self._tool.execute(**kwargs)


_IDENTITY = ToolCallIdentity("run-1", "task-1", "attempt-1", None)


async def test_filters_travel_from_the_integration_to_the_provider_request() -> None:
    tool, http = _tool(ATOM.format(entries=_entry("in", "2022-03-01T00:00:00Z")))
    client = _Client(tool)

    result = await MCPIntegration(mcp_client=client).search_academic_sources(
        "gnn", filters={"year_start": 2022, "year_end": 2022}, identity=_IDENTITY
    )

    assert client.calls[0]["filters"] == {"year_start": 2022, "year_end": 2022}
    assert "202201010000 TO 202212312359" in http.requests[0][1]["search_query"]
    assert result["success"] is True
    assert result["excluded"] == {"out_of_range": 0, "unknown_year": 0}
    assert json.dumps(result["sources"][0]["year"]) == "2022"


async def test_an_invalid_filter_never_reaches_the_client_or_the_network() -> None:
    tool, http = _tool()
    client = _Client(tool)

    result = await MCPIntegration(mcp_client=client).search_academic_sources(
        "gnn", filters={"year_start": 2024, "year_end": 2020}, identity=_IDENTITY
    )

    assert result["success"] is False
    assert client.calls == []
    assert http.requests == []


async def test_default_tool_set_forwards_filters_to_the_tool() -> None:
    from src.agents.integrations.mcp_tool_specs import ResearchToolSet

    tool, http = _tool(ATOM.format(entries=_entry("in", "2020-06-01T00:00:00Z")))
    integration = MCPIntegration(
        mcp_client=ResearchToolSet(academic_search=tool), enable_fallback=False
    )

    result = await integration.search_academic_sources(
        "q", ["arxiv"], 5, {"year_start": 2020}, identity=_IDENTITY
    )

    assert result["success"] is True
    assert (
        "submittedDate:[202001010000 TO 999912312359]"
        in (http.requests[0][1]["search_query"])
    )


async def test_multi_provider_search_runs_providers_concurrently() -> None:
    """All requested providers must be in flight concurrently rather than serially."""
    tool = AcademicSearchTool()
    in_flight = 0
    all_started = asyncio.Event()

    class _BarrierHttp:
        async def get(
            self, url: str, params: dict[str, Any] | None = None
        ) -> _Response:
            nonlocal in_flight
            del params
            if "esummary.fcgi" not in url and "efetch.fcgi" not in url:
                in_flight += 1
                if in_flight == 3:
                    all_started.set()
                await asyncio.wait_for(all_started.wait(), timeout=0.5)
            if "export.arxiv.org" in url:
                return _Response(
                    ATOM.format(entries=_entry("a1", "2024-01-01T00:00:00Z"))
                )
            if "api.semanticscholar.org" in url:
                return _Response(
                    {
                        "data": [
                            {
                                "paperId": "s1",
                                "title": "S2 Paper",
                                "abstract": "S2 abstract",
                                "year": 2024,
                                "url": "https://www.semanticscholar.org/paper/s1",
                                "externalIds": {"DOI": "10.1000/s1"},
                            }
                        ]
                    }
                )
            if "esearch.fcgi" in url:
                return _Response({"esearchresult": {"idlist": ["101"]}})
            if "efetch.fcgi" in url:
                return _Response(
                    "<PubmedArticleSet><PubmedArticle><MedlineCitation>"
                    "<PMID>101</PMID><Article><Abstract>"
                    "<AbstractText>PM abstract</AbstractText>"
                    "</Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"
                )
            return _Response(
                {
                    "result": {
                        "101": {
                            "title": "PM Paper",
                            "pubdate": "2024",
                            "articleids": [{"idtype": "doi", "value": "10.1000/p1"}],
                        }
                    }
                }
            )

    tool.client = _BarrierHttp()  # type: ignore[assignment]
    result = await tool.execute(
        query="gnn",
        databases=["arxiv", "semantic_scholar", "pubmed"],
        max_results=10,
        timeout_seconds=1.0,
    )

    assert result["success"] is True
    assert result["sources"] == ["arxiv", "semantic_scholar", "pubmed"]
    assert {r["source"] for r in result["results"]} == {
        "arxiv",
        "semantic_scholar",
        "pubmed",
    }


async def test_all_providers_timing_out_returns_failure() -> None:
    tool = AcademicSearchTool()
    never = asyncio.Event()

    class _HangingHttp:
        async def get(
            self, url: str, params: dict[str, Any] | None = None
        ) -> _Response:
            del url, params
            await never.wait()
            raise AssertionError("unreachable")

    tool.client = _HangingHttp()  # type: ignore[assignment]
    result = await asyncio.wait_for(
        tool.execute(
            query="gnn",
            databases=["arxiv", "pubmed"],
            max_results=5,
            timeout_seconds=0.05,
        ),
        timeout=0.5,
    )

    assert result["success"] is False
    assert result["timed_out"] == ["arxiv", "pubmed"]


async def test_multi_provider_search_caps_aggregate_results_across_providers() -> None:
    tool = AcademicSearchTool()

    class _MultiHitHttp:
        async def get(
            self, url: str, params: dict[str, Any] | None = None
        ) -> _Response:
            del params
            if "export.arxiv.org" in url:
                return _Response(
                    ATOM.format(
                        entries=_entry("a1", "2024-01-01T00:00:00Z")
                        + _entry("a2", "2024-01-02T00:00:00Z")
                        + _entry("a3", "2024-01-03T00:00:00Z")
                    )
                )
            if "api.semanticscholar.org" in url:
                return _Response(
                    {
                        "data": [
                            {
                                "paperId": f"s{i}",
                                "title": f"S{i}",
                                "abstract": f"Abs S{i}",
                                "year": 2024,
                                "url": f"https://www.semanticscholar.org/paper/s{i}",
                                "externalIds": {"DOI": f"10.1000/s{i}"},
                            }
                            for i in (1, 2, 3)
                        ]
                    }
                )
            if "esearch.fcgi" in url:
                return _Response({"esearchresult": {"idlist": ["1", "2", "3"]}})
            if "efetch.fcgi" in url:
                articles = "".join(
                    f"<PubmedArticle><MedlineCitation><PMID>{i}</PMID>"
                    f"<Article><Abstract><AbstractText>Abs P{i}</AbstractText>"
                    f"</Abstract></Article></MedlineCitation></PubmedArticle>"
                    for i in (1, 2, 3)
                )
                return _Response(f"<PubmedArticleSet>{articles}</PubmedArticleSet>")
            return _Response(
                {
                    "result": {
                        str(i): {
                            "title": f"P{i}",
                            "pubdate": "2024",
                            "articleids": [{"idtype": "doi", "value": f"10.1000/p{i}"}],
                        }
                        for i in (1, 2, 3)
                    }
                }
            )

    tool.client = _MultiHitHttp()  # type: ignore[assignment]
    result = await tool.execute(
        query="gnn",
        databases=["arxiv", "semantic_scholar", "pubmed"],
        max_results=4,
    )

    assert result["success"] is True
    assert result["total"] == 4
    assert len(result["results"]) == 4
    assert [r["source"] for r in result["results"]] == [
        "arxiv",
        "semantic_scholar",
        "pubmed",
        "arxiv",
    ]


async def test_integration_caps_results_from_custom_client_to_max_results() -> None:
    class _OverReturningClient:
        async def health_check(self) -> dict[str, str]:
            return {"client": "healthy"}

        async def search_academic(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "success": True,
                "results": [
                    {
                        "id": f"id-{i}",
                        "title": f"Paper {i}",
                        "abstract": f"Abstract {i}",
                        "url": f"https://arxiv.org/abs/2401.{i:05d}",
                        "source": "arxiv",
                    }
                    for i in range(10)
                ],
            }

    integration = MCPIntegration(
        mcp_client=_OverReturningClient(), enable_fallback=False
    )
    result = await integration.search_academic_sources(
        "gnn", databases=["arxiv"], max_results=3, identity=_IDENTITY
    )

    assert result["success"] is True
    assert len(result["sources"]) == 3
    assert result["total_found"] == 3
