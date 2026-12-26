"""
Citation Tool for MCP.

Provides citation formatting and DOI resolution capabilities.
"""

from collections.abc import Sequence
from typing import Any, Final

import httpx
from structlog import get_logger

from src.core.acquisition.doi import encode_doi_path, is_valid_citation_doi
from src.core.tools.outbound import (
    CITATION_OUTBOUND_HOSTS,
    CROSSREF_HOST,
    checked_stream_get,
)

logger = get_logger()

MAX_CROSSREF_RESPONSE_BYTES: Final[int] = 2 * 1024 * 1024
MAX_CROSSREF_REFERENCE_DOIS: Final[int] = 500


def _extract_year(message: dict[str, Any]) -> int | None:
    for key in ("published-print", "published-online", "issued"):
        block = message.get(key)
        if not isinstance(block, dict):
            continue
        date_parts = block.get("date-parts")
        if (
            isinstance(date_parts, list)
            and date_parts
            and isinstance(date_parts[0], list)
            and date_parts[0]
            and isinstance(date_parts[0][0], int)
        ):
            return date_parts[0][0]
    return None


def _extract_authors(message: dict[str, Any]) -> tuple[list[str], list[str]]:
    author_families: list[str] = []
    authors: list[str] = []
    raw_authors = message.get("author")
    if not isinstance(raw_authors, list):
        return author_families, authors
    for entry in raw_authors:
        if not isinstance(entry, dict):
            continue
        family = entry.get("family")
        given = entry.get("given")
        org_name = entry.get("name")
        if isinstance(family, str) and family:
            author_families.append(family)
            authors.append(
                f"{family}, {given}" if isinstance(given, str) and given else family
            )
        elif isinstance(org_name, str) and org_name:
            author_families.append(org_name)
            authors.append(org_name)
    return author_families, authors


def _extract_reference_dois(
    message: dict[str, Any],
) -> tuple[list[str], bool, int, int, int]:
    reference_dois: list[str] = []
    without_doi = 0
    invalid_doi = 0
    dropped_over_limit = 0
    raw_refs = message.get("reference")
    if not isinstance(raw_refs, list):
        return reference_dois, False, without_doi, invalid_doi, dropped_over_limit
    for ref in raw_refs:
        if not isinstance(ref, dict):
            without_doi += 1
            continue
        ref_doi = ref.get("DOI")
        if ref_doi is None or (isinstance(ref_doi, str) and not ref_doi):
            without_doi += 1
            continue
        if not isinstance(ref_doi, str) or not is_valid_citation_doi(ref_doi):
            invalid_doi += 1
            continue
        if len(reference_dois) < MAX_CROSSREF_REFERENCE_DOIS:
            reference_dois.append(ref_doi)
        else:
            dropped_over_limit += 1
    return (
        reference_dois,
        dropped_over_limit > 0,
        without_doi,
        invalid_doi,
        dropped_over_limit,
    )


def _extract_preprint_relations(message: dict[str, Any]) -> tuple[list[str], int]:
    relation = message.get("relation")
    if not isinstance(relation, dict):
        return [], 0
    preprint_entries = relation.get("is-preprint-of")
    if not isinstance(preprint_entries, list):
        return [], 0
    valid: list[str] = []
    invalid_count = 0
    for rel in preprint_entries:
        if not isinstance(rel, dict) or rel.get("id-type") != "doi":
            continue
        rel_id = rel.get("id")
        if isinstance(rel_id, str) and is_valid_citation_doi(rel_id):
            if len(valid) < MAX_CROSSREF_REFERENCE_DOIS:
                valid.append(rel_id)
        elif rel_id is not None:
            invalid_count += 1
    return valid, invalid_count


def _first_string(value: Any, *, default: str | None) -> str | None:
    if isinstance(value, list) and value and isinstance(value[0], str):
        return value[0]
    return default


def _build_crossref_record(
    requested_doi: str, message: dict[str, Any]
) -> dict[str, Any]:
    raw_doi = message.get("DOI")
    crossref_doi = raw_doi if isinstance(raw_doi, str) and raw_doi else None
    title = _first_string(message.get("title"), default="") or ""
    author_families, authors = _extract_authors(message)
    journal = _first_string(message.get("container-title"), default=None)
    (
        reference_dois,
        references_truncated,
        references_without_doi,
        references_invalid_doi,
        references_dropped_over_limit,
    ) = _extract_reference_dois(message)
    is_preprint_of, relations_invalid_doi = _extract_preprint_relations(message)

    return {
        "crossref_doi": crossref_doi,
        "requested_doi": requested_doi,
        "title": title,
        "author_families": author_families,
        "authors": authors,
        "year": _extract_year(message),
        "journal": journal,
        "reference_dois": reference_dois,
        "references_truncated": references_truncated,
        "references_without_doi": references_without_doi,
        "references_invalid_doi": references_invalid_doi,
        "references_dropped_over_limit": references_dropped_over_limit,
        "is_preprint_of": is_preprint_of,
        "relations_invalid_doi": relations_invalid_doi,
    }


def _validate_crossref_response_headers(
    response: httpx.Response, *, max_bytes: int
) -> None:
    encodings = [
        value.strip().lower()
        for value in response.headers.get_list("content-encoding", split_commas=True)
        if value.strip()
    ]
    if any(encoding != "identity" for encoding in encodings):
        raise ValueError(
            f"Crossref response used unsupported Content-Encoding: {', '.join(encodings)}"
        )

    for raw_length in response.headers.get_list("content-length", split_commas=True):
        try:
            content_length = int(raw_length.strip())
        except ValueError:
            continue
        if content_length > max_bytes:
            raise ValueError(f"Crossref response exceeded {max_bytes} byte limit")


async def _read_bounded_crossref_body(
    response: httpx.Response,
    *,
    max_bytes: int,
    collect: bool,
) -> bytes | None:
    """Stream raw bytes from ``response`` while rejecting compression and enforcing ``max_bytes``."""
    _validate_crossref_response_headers(response, max_bytes=max_bytes)

    if hasattr(response, "_content"):
        content = response._content
        if len(content) > max_bytes:
            raise ValueError(f"Crossref response exceeded {max_bytes} byte limit")
        return bytes(content) if collect else None

    total_bytes = 0
    buf = bytearray() if collect else None
    async for chunk in response.aiter_raw():
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise ValueError(f"Crossref response exceeded {max_bytes} byte limit")
        if buf is not None:
            buf.extend(chunk)
    return bytes(buf) if buf is not None else None


class CitationTool:
    """Format APA, MLA, Chicago, or BibTeX citations and resolve DOIs."""

    OUTBOUND_HOSTS: Final[tuple[str, ...]] = CITATION_OUTBOUND_HOSTS

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.client = httpx.AsyncClient(timeout=30.0, follow_redirects=False)
        self.crossref_base = f"https://{CROSSREF_HOST}/works"

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        allowed_hosts: Sequence[str] | None = kwargs.get("allowed_hosts")
        doi = kwargs.get("doi")
        if doi:
            return await self._resolve_doi(
                str(doi),
                kwargs.get("style", "APA"),
                allowed_hosts=allowed_hosts,
            )

        sources = kwargs.get("sources", [])
        style = kwargs.get("style", "APA")
        output_format = kwargs.get("format", "text")

        if not sources:
            return {"success": False, "error": "No sources provided"}

        if output_format == "bibtex":
            return self._format_bibtex(sources)
        return self._format_citations(sources, style)

    def _format_citations(
        self, sources: list[dict[str, Any]], style: str
    ) -> dict[str, Any]:
        """Format citations in specified style."""
        citations = []

        for source in sources:
            if style == "APA":
                citation = self._format_apa(source)
            elif style == "MLA":
                citation = self._format_mla(source)
            elif style == "Chicago":
                citation = self._format_chicago(source)
            else:
                citation = self._format_apa(source)  # Default to APA

            citations.append(citation)

        return {
            "success": True,
            "citations": citations,
            "style": style,
            "count": len(citations),
        }

    def _format_apa(self, source: dict[str, Any]) -> str:
        """Format citation in APA style."""
        authors = source.get("authors", [])
        year = source.get("year", "n.d.")
        title = source.get("title", "Untitled")
        journal = source.get("journal", "")
        volume = source.get("volume", "")
        pages = source.get("pages", "")

        # Format authors
        if authors:
            if len(authors) == 1:
                author_str = authors[0]
            elif len(authors) == 2:
                author_str = f"{authors[0]} & {authors[1]}"
            else:
                author_str = f"{authors[0]} et al."
        else:
            author_str = "Unknown"

        citation = f"{author_str} ({year}). {title}."
        if journal:
            citation += f" {journal}"
            if volume:
                citation += f", {volume}"
            if pages:
                citation += f", {pages}"
        citation += "."

        return citation

    def _format_mla(self, source: dict[str, Any]) -> str:
        """Format citation in MLA style."""
        authors = source.get("authors", [])
        title = source.get("title", "Untitled")
        publisher = source.get("publisher", "")
        year = source.get("year", "")

        # Format authors
        if authors:
            author_str = authors[0] if len(authors) == 1 else f"{authors[0]}, et al"
        else:
            author_str = "Unknown"

        citation = f'{author_str}. "{title}."'
        if publisher:
            citation += f" {publisher},"
        if year:
            citation += f" {year}"
        citation += "."

        return citation

    def _format_chicago(self, source: dict[str, Any]) -> str:
        """Format citation in Chicago style."""
        authors = source.get("authors", [])
        title = source.get("title", "Untitled")
        year = source.get("year", "")

        # Format authors
        author_str = ", ".join(authors) if authors else "Unknown"

        citation = f'{author_str}. "{title}."'
        if year:
            citation += f" ({year})"
        citation += "."

        return citation

    def _format_bibtex(self, sources: list[dict[str, Any]]) -> dict[str, Any]:
        """Format sources as BibTeX."""
        bibtex_entries = []

        for i, source in enumerate(sources):
            entry_type = "@article" if source.get("journal") else "@book"
            key = f"ref{i + 1}"

            entry = f"{entry_type}{{{key},\n"
            if source.get("title"):
                entry += f'  title = "{source["title"]}",\n'
            if source.get("authors"):
                entry += f'  author = "{" and ".join(source["authors"])}",\n'
            if source.get("year"):
                entry += f"  year = {source['year']},\n"
            if source.get("journal"):
                entry += f'  journal = "{source["journal"]}",\n'
            if source.get("volume"):
                entry += f"  volume = {source['volume']},\n"
            if source.get("pages"):
                entry += f'  pages = "{source["pages"]}",\n'
            entry += "}"

            bibtex_entries.append(entry)

        return {
            "success": True,
            "bibtex": "\n\n".join(bibtex_entries),
            "count": len(bibtex_entries),
        }

    async def _resolve_doi(
        self,
        doi: str,
        style: str,
        *,
        allowed_hosts: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Resolve DOI against Crossref and format citation.

        Args:
            doi: Digital Object Identifier to look up
            style: Citation style (APA, MLA, Chicago)
            allowed_hosts: Authority-approved outbound hosts, or ``None`` for direct calls
        """
        url = f"{self.crossref_base}/{encode_doi_path(doi)}"
        try:
            async with checked_stream_get(
                self.client,
                url,
                declared_hosts=(CROSSREF_HOST,),
                allowed_hosts=allowed_hosts,
                headers={"Accept-Encoding": "identity"},
            ) as response:
                if response.status_code != 200:
                    return {"success": False, "error": f"DOI not found: {doi}"}
                raw_body = await _read_bounded_crossref_body(
                    response,
                    max_bytes=MAX_CROSSREF_RESPONSE_BYTES,
                    collect=True,
                )
                if raw_body is not None and not hasattr(response, "_content"):
                    response._content = raw_body
                data = response.json()

            if not isinstance(data, dict):
                return {
                    "success": False,
                    "error": "Crossref response is not a JSON object",
                }
            raw_message = data.get("message")
            if not isinstance(raw_message, dict):
                return {
                    "success": False,
                    "error": "Crossref response missing message object",
                }
            message: dict[str, Any] = raw_message

            _, authors = _extract_authors(message)
            raw_volume = message.get("volume")
            raw_pages = message.get("page")
            source = {
                "title": _first_string(message.get("title"), default="") or "",
                "authors": authors,
                "year": _extract_year(message),
                "journal": _first_string(message.get("container-title"), default="")
                or "",
                "volume": raw_volume if isinstance(raw_volume, str) else "",
                "pages": raw_pages if isinstance(raw_pages, str) else "",
                "doi": doi,
            }

            # Format citation
            if style == "APA":
                citation = self._format_apa(source)
            elif style == "MLA":
                citation = self._format_mla(source)
            else:
                citation = self._format_chicago(source)

            return {
                "success": True,
                "citation": citation,
                "metadata": source,
                "doi": doi,
            }

        except (httpx.HTTPError, ValueError) as e:
            logger.error(f"DOI resolution failed: {e!s}")
            return {"success": False, "error": str(e)}

    async def resolve_doi_record(
        self,
        doi: str,
        *,
        allowed_hosts: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Resolve a DOI against Crossref and return the structured record.

        404 returns ``{"resolved": False, "reason": "not_found", "record": None}``.
        Any other non-200 status, transport error, or response larger than 2 MiB
        raises so the tool boundary records the call as failed.
        """
        url = f"{self.crossref_base}/{encode_doi_path(doi)}"
        async with checked_stream_get(
            self.client,
            url,
            declared_hosts=(CROSSREF_HOST,),
            allowed_hosts=allowed_hosts,
            headers={"Accept-Encoding": "identity"},
        ) as response:
            status_code = response.status_code
            if status_code not in {200, 404}:
                raise RuntimeError(f"Crossref returned HTTP {status_code}")
            raw_body = await _read_bounded_crossref_body(
                response,
                max_bytes=MAX_CROSSREF_RESPONSE_BYTES,
                collect=status_code == 200,
            )
            if status_code == 404:
                return {"resolved": False, "reason": "not_found", "record": None}
            if raw_body is not None and not hasattr(response, "_content"):
                response._content = raw_body
            data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
            raise TypeError("Crossref response missing message object")
        return {
            "resolved": True,
            "reason": None,
            "record": _build_crossref_record(doi, data["message"]),
        }

    def __del__(self) -> None:
        """Cleanup HTTP client."""
        # Note: We can't use async in __del__, so client cleanup
        # should be handled explicitly in production code
