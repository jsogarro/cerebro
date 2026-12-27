"""
Academic Search Tool for MCP.

Provides search capabilities across multiple academic databases.
"""

import asyncio
import re
from collections.abc import Mapping, Sequence
from itertools import zip_longest
from typing import Any, Final
from xml.etree import ElementTree as ET
from xml.parsers import expat

import httpx
from structlog import get_logger

from src.core.tools.outbound import (
    ACADEMIC_SEARCH_DATABASE_HOSTS,
    ACADEMIC_SEARCH_OUTBOUND_HOSTS,
    ARXIV_HOST,
    PUBMED_HOST,
    SEMANTIC_SCHOLAR_HOST,
    checked_get,
    require_allowed_outbound_host,
)
from src.mcp.academic_filters import AcademicSearchFilters

logger = get_logger()

_NCBI_PUBMED_DTD_SYSTEM_RE: Final[re.Pattern[str]] = re.compile(
    r"^https?://dtd\.nlm\.nih\.gov/ncbi/pubmed/out/pubmed_\d+\.dtd$"
)


def _parse_pubmed_xml(xml_text: str) -> ET.Element:
    """Parse PubMed efetch XML while rejecting entity declarations and non-NLM DOCTYPEs."""
    builder = ET.TreeBuilder()
    parser = expat.ParserCreate()
    parser.buffer_text = True
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)

    def _check_doctype(
        name: str,
        system_id: str | None,
        public_id: str | None,
        has_internal_subset: bool,
    ) -> None:
        is_ncbi_dtd = (
            not has_internal_subset
            and name == "PubmedArticleSet"
            and bool(public_id and public_id.startswith("-//NLM//DTD PubMedArticle,"))
            and bool(system_id and _NCBI_PUBMED_DTD_SYSTEM_RE.fullmatch(system_id))
        )
        if not is_ncbi_dtd:
            raise ValueError("Disallowed DOCTYPE declaration in PubMed XML")

    def _forbid_entity(*_args: object) -> None:
        raise ValueError("Entity declarations are forbidden in PubMed XML")

    parser.StartDoctypeDeclHandler = _check_doctype
    parser.EntityDeclHandler = _forbid_entity
    parser.UnparsedEntityDeclHandler = _forbid_entity
    parser.NotationDeclHandler = _forbid_entity
    parser.StartElementHandler = builder.start
    parser.EndElementHandler = builder.end
    parser.CharacterDataHandler = builder.data
    parser.Parse(xml_text, True)
    return builder.close()


def _extract_pubmed_abstract(article: ET.Element) -> str:
    sections: list[str] = []
    for elem in article.findall(".//Abstract/AbstractText"):
        text = " ".join("".join(elem.itertext()).split())
        if not text:
            continue
        label = (elem.get("Label") or "").strip()
        sections.append(f"{label}: {text}" if label else text)
    return " ".join(sections)


def _parse_pubmed_abstracts(xml_text: str) -> dict[str, str]:
    if not xml_text.strip():
        return {}
    root = _parse_pubmed_xml(xml_text)
    abstracts: dict[str, str] = {}
    for article in root.findall(".//PubmedArticle"):
        pmid_elem = article.find("MedlineCitation/PMID")
        if pmid_elem is None:
            continue
        pmid = "".join(pmid_elem.itertext()).strip()
        if not pmid:
            continue
        abstract = _extract_pubmed_abstract(article)
        if abstract:
            abstracts[pmid] = abstract
    return abstracts


def _year(value: Any) -> int | None:
    """The four-digit year a provider reported, or ``None`` when it did not."""

    match = re.match(r"\s*(\d{4})", str(value or ""))
    return int(match.group(1)) if match else None


def _compact(record: dict[str, Any]) -> dict[str, Any]:
    """Drop unknown identity fields so absence is absence, not an empty string."""

    return {k: v for k, v in record.items() if v is not None}


def _interleave_capped(
    provider_results: Sequence[Sequence[dict[str, Any]]],
    limit: int,
) -> list[dict[str, Any]]:
    """Round-robin provider hits so an aggregate cap does not starve later providers."""
    if limit <= 0:
        return []
    kept: list[dict[str, Any]] = []
    for slot in zip_longest(*provider_results):
        for item in slot:
            if item is None:
                continue
            kept.append(item)
            if len(kept) >= limit:
                return kept
    return kept


async def _cancel_tasks(
    tasks: Sequence[asyncio.Task[list[dict[str, Any]]]]
    | set[asyncio.Task[list[dict[str, Any]]]],
) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


def _raise_first_task_error(
    done: set[asyncio.Task[list[dict[str, Any]]]],
) -> None:
    for task in done:
        exc = task.exception()
        if exc is not None:
            raise exc


async def _await_provider_tasks(
    tasks: Sequence[tuple[str, asyncio.Task[list[dict[str, Any]]]]],
    deadline: float | None,
) -> tuple[list[tuple[str, list[dict[str, Any]]]], list[str]]:
    pending = {task for _, task in tasks}
    loop = asyncio.get_running_loop()
    try:
        while pending:
            wait_timeout = None if deadline is None else deadline - loop.time()
            if wait_timeout is not None and wait_timeout <= 0:
                break
            done, pending = await asyncio.wait(
                pending,
                timeout=wait_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                break
            _raise_first_task_error(done)
    except BaseException:
        await _cancel_tasks([task for _, task in tasks])
        raise

    await _cancel_tasks(pending)
    completed = [(db, task.result()) for db, task in tasks if task not in pending]
    timed_out = [db for db, task in tasks if task in pending]
    return completed, timed_out


class AcademicSearchTool:
    """Search PubMed, arXiv, and Semantic Scholar."""

    DATABASE_HOSTS: Final[Mapping[str, str]] = ACADEMIC_SEARCH_DATABASE_HOSTS
    OUTBOUND_HOSTS: Final[tuple[str, ...]] = ACADEMIC_SEARCH_OUTBOUND_HOSTS

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.client = httpx.AsyncClient(timeout=30.0, follow_redirects=False)

        self.pubmed_base = f"https://{PUBMED_HOST}/entrez/eutils"
        self.arxiv_base = f"https://{ARXIV_HOST}/api/query"
        self.semantic_scholar_base = f"https://{SEMANTIC_SCHOLAR_HOST}/graph/v1"

    async def _search_database(
        self,
        db: str,
        query: str,
        max_results: int,
        filters: AcademicSearchFilters,
        *,
        allowed_hosts: Sequence[str] | None,
        deadline: float | None = None,
    ) -> list[dict[str, Any]]:
        if db == "pubmed":
            return await self._search_pubmed(
                query,
                max_results,
                filters,
                allowed_hosts=allowed_hosts,
                deadline=deadline,
            )
        if db == "arxiv":
            return await self._search_arxiv(
                query, max_results, filters, allowed_hosts=allowed_hosts
            )
        if db == "semantic_scholar":
            return await self._search_semantic_scholar(
                query, max_results, filters, allowed_hosts=allowed_hosts
            )
        return []

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        query = kwargs.get("query", "")
        databases = kwargs.get("databases", ["arxiv"])
        max_results = kwargs.get("max_results", 10)
        allowed_hosts: Sequence[str] | None = kwargs.get("allowed_hosts")
        raw_timeout = kwargs.get("timeout_seconds")
        timeout_seconds = (
            float(raw_timeout)
            if raw_timeout is not None and not isinstance(raw_timeout, bool)
            else None
        )

        if not query:
            return {"success": False, "error": "Query is required"}

        invalid_dbs = [db for db in databases if db not in self.DATABASE_HOSTS]
        if invalid_dbs:
            return {"success": False, "error": f"Invalid databases: {invalid_dbs}"}

        try:
            filters = AcademicSearchFilters.model_validate(
                kwargs.get("filters") or {}
            ).require_supported_by(databases)
        except ValueError as error:
            return {"success": False, "error": f"Invalid filters: {error}"}

        deadline = (
            asyncio.get_running_loop().time() + timeout_seconds
            if timeout_seconds is not None
            else None
        )
        tasks = [
            (
                db,
                asyncio.create_task(
                    self._search_database(
                        db,
                        query,
                        max_results,
                        filters,
                        allowed_hosts=allowed_hosts,
                        deadline=deadline,
                    )
                ),
            )
            for db in databases
        ]
        completed_by_db, timed_out_dbs = await _await_provider_tasks(tasks, deadline)
        if not completed_by_db and timed_out_dbs:
            return {
                "success": False,
                "error": (
                    "Academic search timed out across all databases: "
                    f"{', '.join(timed_out_dbs)}"
                ),
                "timed_out": timed_out_dbs,
            }

        # Providers' own date handling is approximate (arXiv filters on
        # submission date, PubMed on several), so the bound is re-checked here.
        admitted_by_db: list[list[dict[str, Any]]] = []
        sources_used: list[str] = []
        excluded = {"out_of_range": 0, "unknown_year": 0}
        for db, results in completed_by_db:
            sources_used.append(db)
            admitted: list[dict[str, Any]] = []
            for r in results:
                if filters.admits(r.get("year")):
                    admitted.append(r)
                else:
                    excluded[
                        "unknown_year" if r.get("year") is None else "out_of_range"
                    ] += 1
            admitted_by_db.append(admitted)

        kept = _interleave_capped(admitted_by_db, max_results)
        payload: dict[str, Any] = {
            "success": True,
            "results": kept,
            "query": query,
            "total": len(kept),
            "filters_applied": filters.applied(),
            "excluded": excluded,
        }
        if len(databases) == 1:
            payload["source"] = databases[0]
        else:
            payload["sources"] = sources_used
        if timed_out_dbs:
            payload["timed_out"] = timed_out_dbs
        return payload

    async def _search_pubmed(
        self,
        query: str,
        max_results: int,
        filters: AcademicSearchFilters,
        *,
        allowed_hosts: Sequence[str] | None = None,
        deadline: float | None = None,
    ) -> list[dict[str, Any]]:
        """Search PubMed database.

        Args:
            query: Search query
            max_results: Maximum results
            filters: Validated search filters
            allowed_hosts: Authority-approved outbound hosts, or ``None`` for direct calls

        Returns:
            List of results
        """
        search_url = f"{self.pubmed_base}/esearch.fcgi"
        summary_url = f"{self.pubmed_base}/esummary.fcgi"
        try:
            search_query = query
            if filters.bounded:
                # PubMed date ranges need both ends; 1000/3000 are open-ended.
                start = filters.year_start or 1000
                end = filters.year_end or 3000
                search_query += f" AND {start}:{end}[pdat]"

            # Search for IDs
            search_params: dict[str, str | int] = {
                "db": "pubmed",
                "term": search_query,
                "retmode": "json",
                "retmax": max_results,
            }

            response = await checked_get(
                self.client,
                search_url,
                declared_hosts=(PUBMED_HOST,),
                allowed_hosts=allowed_hosts,
                params=search_params,
            )
            if response.status_code != 200:
                logger.error(f"PubMed search failed: {response.status_code}")
                return []

            search_data = response.json()
            id_list = search_data.get("esearchresult", {}).get("idlist", [])

            if not id_list:
                return []

            # Fetch summaries
            summary_params = {
                "db": "pubmed",
                "id": ",".join(id_list),
                "retmode": "json",
            }

            response = await checked_get(
                self.client,
                summary_url,
                declared_hosts=(PUBMED_HOST,),
                allowed_hosts=allowed_hosts,
                params=summary_params,
            )
            if response.status_code != 200:
                return []

            summary_data = response.json()
            summary_result = summary_data.get("result", {})
            matched_pmids = [pmid for pmid in id_list if pmid in summary_result]
            abstracts = await self._fetch_pubmed_abstracts(
                matched_pmids,
                allowed_hosts=allowed_hosts,
                deadline=deadline,
            )
            results = []

            for pmid in matched_pmids:
                article = summary_result[pmid]
                doi = next(
                    (
                        i.get("value")
                        for i in article.get("articleids", [])
                        if i.get("idtype") == "doi"
                    ),
                    None,
                )
                results.append(
                    _compact(
                        {
                            "id": pmid,
                            "title": article.get("title", ""),
                            "authors": [
                                author.get("name", "")
                                for author in article.get("authors", [])
                            ],
                            "abstract": abstracts.get(pmid, ""),
                            "year": _year(article.get("pubdate")),
                            "journal": article.get("source", ""),
                            "doi": doi,
                            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                            "source": "pubmed",
                        }
                    )
                )

            return results

        except (httpx.HTTPError, ValueError) as e:
            logger.error(f"PubMed search error: {e!s}")
            return []

    async def _fetch_pubmed_abstracts(
        self,
        pmids: Sequence[str],
        *,
        allowed_hosts: Sequence[str] | None = None,
        deadline: float | None = None,
    ) -> dict[str, str]:
        if not pmids:
            return {}
        efetch_timeout: float | None = None
        if deadline is not None:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                logger.warning("pubmed_efetch_failed", error="TimeoutError")
                return {}
            # Reserve headroom inside the provider deadline so completed
            # summaries return before the outer provider wait cancels the task.
            efetch_timeout = remaining - min(1.0, remaining * 0.2)
        fetch_url = f"{self.pubmed_base}/efetch.fcgi"
        fetch_params = {
            "db": "pubmed",
            "id": ",".join(pmids),
            "rettype": "abstract",
            "retmode": "xml",
        }
        try:
            async with asyncio.timeout(efetch_timeout):
                response = await checked_get(
                    self.client,
                    fetch_url,
                    declared_hosts=(PUBMED_HOST,),
                    allowed_hosts=allowed_hosts,
                    params=fetch_params,
                )
            if response.status_code != 200:
                logger.warning(
                    "pubmed_efetch_non_200", status_code=response.status_code
                )
                return {}
            abstracts = _parse_pubmed_abstracts(response.text)
        except (
            TimeoutError,
            httpx.HTTPError,
            expat.ExpatError,
            ET.ParseError,
            ValueError,
        ) as exc:
            logger.warning("pubmed_efetch_failed", error=type(exc).__name__)
            return {}
        else:
            return abstracts

    async def _search_arxiv(
        self,
        query: str,
        max_results: int,
        filters: AcademicSearchFilters,
        *,
        allowed_hosts: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Search arXiv database.

        Args:
            query: Search query
            max_results: Maximum results
            filters: Validated search filters
            allowed_hosts: Authority-approved outbound hosts, or ``None`` for direct calls

        Returns:
            List of results
        """
        try:
            search_query = f"all:{query}"

            if filters.categories:
                cat_query = " OR ".join(f"cat:{cat}" for cat in filters.categories)
                search_query += f" AND ({cat_query})"
            if filters.bounded:
                start = filters.year_start or 1900
                end = filters.year_end or 9999
                search_query += f" AND submittedDate:[{start}01010000 TO {end}12312359]"

            params: dict[str, str | int] = {
                "search_query": search_query,
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
                "sortOrder": "descending",
            }

            response = await checked_get(
                self.client,
                self.arxiv_base,
                declared_hosts=(ARXIV_HOST,),
                allowed_hosts=allowed_hosts,
                params=params,
            )
            if response.status_code != 200:
                logger.error(f"arXiv search failed: {response.status_code}")
                return []

            root = ET.fromstring(response.text)
            ns = {
                "atom": "http://www.w3.org/2005/Atom",
                "arxiv": "http://arxiv.org/schemas/atom",
            }

            results = []
            for entry in root.findall("atom:entry", ns):
                # Extract authors
                authors = []
                for author in entry.findall("atom:author", ns):
                    name = author.find("atom:name", ns)
                    if name is not None:
                        authors.append(name.text)

                # Extract ID
                entry_id = entry.find("atom:id", ns)
                arxiv_id = (
                    entry_id.text.split("/")[-1]
                    if entry_id is not None and entry_id.text is not None
                    else ""
                )

                # Extract publication date
                published = entry.find("atom:published", ns)
                year = _year(published.text if published is not None else None)

                title_elem = entry.find("atom:title", ns)
                title_text = (
                    title_elem.text.strip()
                    if title_elem is not None and title_elem.text is not None
                    else ""
                )

                summary_elem = entry.find("atom:summary", ns)
                abstract_text = (
                    summary_elem.text.strip()
                    if summary_elem is not None and summary_elem.text is not None
                    else ""
                )

                url_text = (
                    entry_id.text.replace("http://", "https://", 1)
                    if entry_id is not None and entry_id.text is not None
                    else ""
                )
                doi_elem = entry.find("arxiv:doi", ns)

                results.append(
                    _compact(
                        {
                            "id": arxiv_id,
                            "title": title_text,
                            "authors": authors,
                            "abstract": abstract_text,
                            "year": year,
                            "url": url_text,
                            "doi": doi_elem.text if doi_elem is not None else None,
                            "source": "arxiv",
                        }
                    )
                )

            return results

        except (httpx.HTTPError, ET.ParseError) as e:
            logger.error(f"arXiv search error: {e!s}")
            return []

    async def _search_semantic_scholar(
        self,
        query: str,
        max_results: int,
        filters: AcademicSearchFilters,
        *,
        allowed_hosts: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Search Semantic Scholar database.

        Args:
            query: Search query
            max_results: Maximum results
            filters: Validated search filters
            allowed_hosts: Authority-approved outbound hosts, or ``None`` for direct calls

        Returns:
            List of results
        """
        search_url = f"{self.semantic_scholar_base}/paper/search"
        try:
            # Search papers
            params: dict[str, str | int] = {
                "query": query,
                "limit": max_results,
                "fields": (
                    "paperId,title,abstract,authors,year,venue,citationCount,url,"
                    "externalIds"
                ),
            }

            if filters.bounded:
                # "2020-2022", "2020-" and "-2022" are the provider's range forms.
                params["year"] = f"{filters.year_start or ''}-{filters.year_end or ''}"
                if filters.year_start == filters.year_end:
                    params["year"] = str(filters.year_start)

            response = await checked_get(
                self.client,
                search_url,
                declared_hosts=(SEMANTIC_SCHOLAR_HOST,),
                allowed_hosts=allowed_hosts,
                params=params,
            )
            if response.status_code != 200:
                logger.error(f"Semantic Scholar search failed: {response.status_code}")
                return []

            data = response.json()
            results = []

            for paper in data.get("data", []):
                raw_external = paper.get("externalIds")
                external_ids = raw_external if isinstance(raw_external, Mapping) else {}
                results.append(
                    _compact(
                        {
                            "id": paper.get("paperId", ""),
                            "title": paper.get("title", ""),
                            "authors": [
                                author.get("name", "")
                                for author in paper.get("authors", [])
                            ],
                            "abstract": paper.get("abstract", ""),
                            "year": _year(paper.get("year")),
                            "venue": paper.get("venue", ""),
                            "citations": paper.get("citationCount", 0),
                            "url": paper.get("url"),
                            "doi": external_ids.get("DOI"),
                            "arxiv_id": external_ids.get("ArXiv"),
                            "pmid": external_ids.get("PubMed"),
                            "source": "semantic_scholar",
                        }
                    )
                )

            return results

        except (httpx.HTTPError, ValueError) as e:
            logger.error(f"Semantic Scholar search error: {e!s}")
            return []

    def __del__(self) -> None:
        """Cleanup HTTP client."""
        # Note: We can't use async in __del__, so client cleanup
        # should be handled explicitly in production code


__all__ = ["AcademicSearchTool", "require_allowed_outbound_host"]
