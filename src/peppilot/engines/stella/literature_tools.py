"""
Literature search tools: PubMed, OpenAlex, Europe PMC, Semantic Scholar, paper summarization.
"""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
import math
import os
import re
from threading import Lock
from time import monotonic, sleep
from typing import Optional

import requests
from pydantic import Field, model_validator

from peppilot.engines.base import ToolInput, peppilot_tool
from peppilot.engines.stella._runtime import check, remaining
from peppilot.engines.errors import ToolError, requests_tool_error


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _is_int(value: object) -> bool:
    return type(value) is int


class _RateLimitedClient:
    """Thread-safe pacing + exponential backoff retry helper for external literature APIs."""

    def __init__(self, *, min_interval: float = 0.0, max_attempts: int = 3):
        self.lock = Lock()
        self.next_request = 0.0
        self.min_interval = min_interval
        self.max_attempts = max_attempts

    def get(self, url: str, *, params: dict | None = None, headers: dict | None = None,
            timeout: float = 20.0, interval_override: float | None = None) -> requests.Response:
        interval = self.min_interval if interval_override is None else interval_override
        last_exc: Exception | None = None
        last_resp: requests.Response | None = None
        for attempt in range(self.max_attempts):
            if interval > 0:
                with self.lock:
                    now = monotonic()
                    wait = max(0.0, self.next_request - now)
                    if wait > 0:
                        sleep(wait)
                        now = monotonic()
                    self.next_request = now + interval
            try:
                kwargs: dict = {"timeout": timeout}
                if params is not None:
                    kwargs["params"] = params
                if headers is not None:
                    kwargs["headers"] = headers
                resp = requests.get(url, **kwargs)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_exc = exc
                if attempt + 1 < self.max_attempts:
                    sleep(min(4.0, 0.75 * (2 ** attempt)))
                    continue
                raise
            if resp.status_code in {429, 500, 502, 503, 504}:
                last_resp = resp
                if attempt + 1 < self.max_attempts:
                    retry_after_raw = (getattr(resp, "headers", None) or {}).get("Retry-After")
                    delay = None
                    if retry_after_raw is not None:
                        try:
                            delay = float(retry_after_raw)
                        except (TypeError, ValueError):
                            delay = None
                    if delay is None or not math.isfinite(delay) or delay <= 0:
                        delay = min(5.0, 0.8 * (2 ** attempt))
                    else:
                        delay = min(5.0, delay)
                    # Do not sleep on OpenAlex daily-budget exhaustion
                    if resp.status_code == 429 and "insufficient budget" in (getattr(resp, "text", "") or "").lower():
                        return resp
                    if interval > 0:
                        with self.lock:
                            self.next_request = max(self.next_request, monotonic() + delay)
                    sleep(delay)
                    continue
                return resp
            return resp
        if last_resp is not None:
            return last_resp
        raise last_exc  # pragma: no cover


_pubmed_client = _RateLimitedClient(min_interval=0.38, max_attempts=4)
_epmc_client = _RateLimitedClient(min_interval=0.10, max_attempts=3)
_openalex_client = _RateLimitedClient(min_interval=0.15, max_attempts=2)


def _parse_papers_input(value):
    """Parse a literature tool's paper payload with the same rules the summarizer uses."""
    if isinstance(value, str):
        try:
            data = json.loads(value)
        except json.JSONDecodeError:
            return [{"title": value}]
    else:
        data = value
    papers = data.get("papers", data) if isinstance(data, dict) else data
    if isinstance(papers, list):
        return [p if isinstance(p, dict) else {"title": str(p)} for p in papers]
    return [{"title": str(papers)}]


class PubMedInput(ToolInput):
    query: str = Field(min_length=1, description="PubMed search query with optional Boolean operators")
    max_results: int = Field(default=10, ge=1, le=50, description="Maximum number of results (1-50)")
    years: int = Field(default=5, ge=1, le=100, description="Filter to papers from last N years")
    limit: int = Field(default=0, ge=0, le=50, description="Optional alias for max_results (0 uses max_results)")
    num_results: int = Field(default=0, ge=0, le=50, description="Optional alias for max_results (0 uses max_results)")


@peppilot_tool(
    name="search_pubmed",
    description="Search PubMed for scientific literature. Returns titles, abstracts, and PMIDs.",
    category="literature",
    version="2.1.0",
    author="STELLA Team",
    args_schema=PubMedInput,
    requires_network=True,
    tags=["pubmed", "literature", "retrieval"],
)
def search_pubmed(query: str, max_results: int = 10, years: int = 5, limit: int = 0, num_results: int = 0) -> dict:
    """Search NCBI PubMed using E-utilities with shared pacing and retry on rate limits."""
    import datetime

    eff_max = limit if limit > 0 else (num_results if num_results > 0 else max_results)
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    current_year = datetime.datetime.now().year
    date_filter = f"{current_year - years}/01/01:{current_year}/12/31[dp]"
    full_query = f"({query}) AND {date_filter}"
    ncbi_key = os.environ.get("NCBI_API_KEY", "").strip()
    interval = 0.12 if ncbi_key else 0.38

    try:
        esearch_params = {
            "db": "pubmed", "term": full_query, "retmax": eff_max,
            "retmode": "json", "tool": "bioagent", "email": "bioagent@lab.edu",
        }
        if ncbi_key:
            esearch_params["api_key"] = ncbi_key
        search_resp = _pubmed_client.get(
            f"{base_url}/esearch.fcgi",
            params=esearch_params,
            timeout=20.0,
            interval_override=interval,
        )
        search_resp.raise_for_status()
        ids = (search_resp.json().get("esearchresult") or {}).get("idlist") or []

        if not ids:
            return {
                "status": "ok",
                "query": query,
                "max_results": eff_max,
                "years": years,
                "source": "pubmed",
                "operation": "retrieval",
                "pmids": [],
                "result_count": 0,
                "abstracts_text": "",
                "abstracts_truncated": False,
            }

        efetch_params = {
            "db": "pubmed", "id": ",".join(ids), "rettype": "abstract",
            "retmode": "text", "tool": "bioagent", "email": "bioagent@lab.edu",
        }
        if ncbi_key:
            efetch_params["api_key"] = ncbi_key
        fetch_resp = _pubmed_client.get(
            f"{base_url}/efetch.fcgi",
            params=efetch_params,
            timeout=25.0,
            interval_override=interval,
        )
        fetch_resp.raise_for_status()
        abstracts = fetch_resp.text
        return {
            "status": "ok",
            "query": query,
            "max_results": eff_max,
            "years": years,
            "source": "pubmed",
            "operation": "retrieval",
            "pmids": list(ids),
            "result_count": len(ids),
            "abstracts_text": abstracts[:3000],
            "abstracts_truncated": len(abstracts) > 3000,
        }
    except requests.RequestException as exc:
        raise requests_tool_error(exc, backend="PubMed") from exc


class SemScholarInput(ToolInput):
    query: str = Field(min_length=1, description="Semantic Scholar search query")
    max_results: int = Field(default=10, ge=1, le=100, description="Maximum number of results")


class _ScholarGate:
    """One search lane for the rollout threads sharing this registered tool."""

    def __init__(self):
        self.lock = Lock()
        self.next_request = 0.0
        self.cache = OrderedDict()

    @staticmethod
    def _limited(delay):
        return ToolError(f'Semantic Scholar rate limited; wait {delay:.1f}s before another request.',
                         error_type='rate_limit', retriable=True, backend='Semantic Scholar',
                         retry_after_seconds=delay)

    def search(self, query, limit):
        # Keep the original 20s request budget across queueing, backoff and retries.
        check()
        left = remaining()
        end = monotonic() + (20 if left is None else min(20, left))
        key = os.environ.get('SEMANTIC_SCHOLAR_API_KEY', '').strip()
        cache_key = (_sha256(key), query, limit)
        if not self.lock.acquire(timeout=max(0, min(8, end - monotonic() - 0.1))):
            raise self._limited(max(1.0, self.next_request - monotonic()))
        try:
            cached = self.cache.get(cache_key)
            if cached and cached[0] > monotonic():
                self.cache.move_to_end(cache_key)
                return {**deepcopy(cached[1]), 'cache_hit': True, 'http_attempts': 0}
            for attempt in range(1, 4):
                wait = max(0.0, self.next_request - monotonic())
                if wait > 8 or wait + 0.1 >= end - monotonic():
                    raise self._limited(wait)
                if wait:
                    sleep(wait)
                check()
                now = monotonic()
                if now >= end:
                    raise self._limited(max(0.0, self.next_request - now))
                self.next_request = now + 1.0
                try:
                    result = _scholar_request(query, limit, key, end - now)
                except ToolError as exc:
                    if exc.error_type != 'rate_limit':
                        raise
                    delay = exc.retry_after_seconds
                    if delay is None or not math.isfinite(delay):
                        delay = 2 ** attempt if attempt < 3 else 30.0
                    self.next_request = max(self.next_request, monotonic() + max(1.0, delay))
                    if attempt == 3:
                        raise self._limited(self.next_request - monotonic()) from exc
                    continue
                if not validate_semantic_scholar_result(result, {'query': query, 'max_results': limit}):
                    raise ToolError('Invalid Semantic Scholar response', error_type='internal',
                                    retriable=False, backend='Semantic Scholar')
                self.cache[cache_key] = (monotonic() + 300, deepcopy(result))
                self.cache.move_to_end(cache_key)
                if len(self.cache) > 128:
                    self.cache.popitem(last=False)
                return {**result, 'cache_hit': False, 'http_attempts': attempt}
        finally:
            self.lock.release()


_scholar_gate = _ScholarGate()


def validate_semantic_scholar_result(result, arguments):
    """Bind the Semantic Scholar source set to the requested query/limit."""
    try:
        papers = result.get("papers")
        if not isinstance(papers, list):
            return False
        for paper in papers:
            if not isinstance(paper, dict):
                return False
            if not isinstance(paper.get("title"), str):
                return False
            if not isinstance(paper.get("authors"), list):
                return False
            if not isinstance(paper.get("doi"), str):
                return False
            if not isinstance(paper.get("abstract_preview"), str):
                return False
            if not isinstance(paper.get("citations"), int) or isinstance(paper.get("citations"), bool):
                return False
            if paper.get("citations") < 0:
                return False
            if not (paper.get("year") is None or isinstance(paper.get("year"), int)):
                return False
        return (
            isinstance(result, dict)
            and result.get("status") == "ok"
            and result.get("source") == "semantic_scholar"
            and result.get("operation") == "retrieval"
            and result.get("query") == arguments["query"]
            and result.get("max_results") == arguments.get("max_results")
            and _is_int(result.get("paper_count"))
            and result["paper_count"] == len(papers)
            and result["paper_count"] <= int(arguments.get("max_results") or 10)
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


@peppilot_tool(
    name="search_semantic_scholar",
    description=(
        "Search Semantic Scholar for papers. Respects shared rate limits; identical validated searches "
        "may be cached for 5 minutes. A rate limit is not an empty search. "
        "If Semantic Scholar is rate-limited without SEMANTIC_SCHOLAR_API_KEY, prefer search_openalex or search_europe_pmc."
    ),
    category="literature",
    version="2.1.0",
    author="STELLA Team",
    args_schema=SemScholarInput,
    requires_network=True,
    tags=["semantic-scholar", "literature", "retrieval"],
)
def search_semantic_scholar(query: str, max_results: int = 10) -> dict:
    """Search Semantic Scholar without substituting a different source on failure."""
    args = SemScholarInput(query=query, max_results=max_results)
    return _scholar_gate.search(args.query, args.max_results)


def _scholar_request(query, max_results, api_key, timeout):
    try:
        resp = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            headers={'x-api-key': api_key} if api_key else {},
            allow_redirects=False,
            params={
                "query": query,
                "limit": max_results,
                "fields": "title,authors,year,citationCount,abstract,externalIds",
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if (resp.status_code != 200 or not isinstance(data, dict) or 'error' in data
                or not isinstance(data.get('data', [] if data.get('total') == 0 else None), list)):
            raise ToolError('Invalid Semantic Scholar response', error_type='internal',
                            retriable=False, backend='Semantic Scholar')

        papers = []
        for paper in data.get("data", []):
            papers.append({
                "title": paper.get("title", ""),
                "authors": [a["name"] for a in paper.get("authors", [])[:3]],
                "year": paper.get("year"),
                "citations": paper.get("citationCount", 0),
                "doi": paper.get("externalIds", {}).get("DOI", ""),
                "abstract_preview": (paper.get("abstract") or "")[:200],
            })

        return {
            "status": "ok",
            "query": query,
            "max_results": max_results,
            "source": "semantic_scholar",
            "operation": "retrieval",
            "total": data.get("total", 0),
            "papers": papers,
            "paper_count": len(papers),
        }
    except requests.exceptions.RequestException as exc:
        raise requests_tool_error(exc, backend="Semantic Scholar") from exc


def _reconstruct_openalex_abstract(inverted_index: object) -> str:
    """Reconstruct plain-text abstract from an OpenAlex abstract_inverted_index."""
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    positioned: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            continue
        for pos in positions:
            if type(pos) is int and pos >= 0:
                positioned.append((pos, word))
    positioned.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positioned)


class OpenAlexInput(ToolInput):
    query: str = Field(min_length=1, description="OpenAlex scholarly search query")
    max_results: int = Field(default=10, ge=1, le=50, description="Maximum number of results (1-50)")
    limit: int = Field(default=0, ge=0, le=50, description="Optional alias for max_results (0 uses max_results)")
    num_results: int = Field(default=0, ge=0, le=50, description="Optional alias for max_results (0 uses max_results)")


def _sanitize_openalex_query(raw: str) -> str:
    cleaned = re.sub(r'["\*\:\(\)\[\]\{\}\^~\\/]+', " ", raw)
    cleaned = re.sub(r"\b(?:AND|OR|NOT)\b", " ", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    return cleaned or raw.strip()


@peppilot_tool(
    name="search_openalex",
    description=(
        "Search OpenAlex for scholarly papers across all disciplines (drop-in alternative to Semantic Scholar). "
        "Returns titles, authors, year, citation counts, DOIs, OpenAlex IDs, and abstract previews."
    ),
    category="literature",
    version="1.1.0",
    author="BioMA Team",
    args_schema=OpenAlexInput,
    requires_network=True,
    tags=["openalex", "semantic-scholar-alternative", "literature", "citations", "retrieval"],
)
def search_openalex(query: str, max_results: int = 10, limit: int = 0, num_results: int = 0) -> dict:
    """Search the OpenAlex Works API."""
    args = OpenAlexInput(query=query, max_results=max_results, limit=limit, num_results=num_results)
    eff_max = args.limit if args.limit > 0 else (args.num_results if args.num_results > 0 else args.max_results)
    headers = {"User-Agent": "BioMA/2.0 (mailto:bioagent@lab.edu)"}
    oa_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    try:
        params: dict = {"search": args.query, "per-page": eff_max}
        if oa_key:
            params["api_key"] = oa_key
        resp = _openalex_client.get(
            "https://api.openalex.org/works",
            params=params,
            headers=headers,
            timeout=25.0,
        )
        if resp.status_code == 400:
            sanitized = _sanitize_openalex_query(args.query)
            if sanitized and sanitized != args.query:
                retry_params = dict(params, search=sanitized)
                resp = _openalex_client.get(
                    "https://api.openalex.org/works",
                    params=retry_params,
                    headers=headers,
                    timeout=25.0,
                )
        resp.raise_for_status()
        data = resp.json()

        papers = []
        for work in (data.get("results") or [])[:eff_max]:
            authors = []
            for authorship in (work.get("authorships") or [])[:3]:
                name = ((authorship or {}).get("author") or {}).get("display_name")
                if isinstance(name, str) and name:
                    authors.append(name)
            doi_raw = work.get("doi") or ""
            doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", str(doi_raw)).strip()
            year = work.get("publication_year")
            citations = work.get("cited_by_count")
            abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
            papers.append({
                "title": str(work.get("title") or work.get("display_name") or ""),
                "authors": authors,
                "year": year if _is_int(year) else None,
                "citations": citations if _is_int(citations) and citations >= 0 else 0,
                "doi": doi,
                "openalex_id": str(work.get("id") or ""),
                "abstract_preview": abstract[:400],
            })

        total_raw = (data.get("meta") or {}).get("count", len(papers))
        total = total_raw if _is_int(total_raw) and total_raw >= 0 else len(papers)
        return {
            "status": "ok",
            "query": args.query,
            "max_results": eff_max,
            "source": "openalex",
            "operation": "retrieval",
            "total": total,
            "papers": papers,
            "paper_count": len(papers),
        }
    except requests.exceptions.RequestException as exc:
        raise requests_tool_error(exc, backend="OpenAlex") from exc


class EuropePMCInput(ToolInput):
    query: str = Field(min_length=1, description="Europe PMC biomedical literature search query")
    max_results: int = Field(default=10, ge=1, le=50, description="Maximum number of results (1-50)")
    limit: int = Field(default=0, ge=0, le=50, description="Optional alias for max_results (0 uses max_results)")
    num_results: int = Field(default=0, ge=0, le=50, description="Optional alias for max_results (0 uses max_results)")


@peppilot_tool(
    name="search_europe_pmc",
    description=(
        "Search Europe PMC for biomedical and life-science papers and preprints (free, high rate limit). "
        "Returns titles, authors, year, citation counts, DOIs, PMIDs/PMCIDs, and abstract previews."
    ),
    category="literature",
    version="1.1.0",
    author="BioMA Team",
    args_schema=EuropePMCInput,
    requires_network=True,
    tags=["europe-pmc", "biomedical", "preprints", "literature", "retrieval"],
)
def search_europe_pmc(query: str, max_results: int = 10, limit: int = 0, num_results: int = 0) -> dict:
    """Search Europe PMC REST API with retry on transient timeouts and 5xx errors."""
    args = EuropePMCInput(query=query, max_results=max_results, limit=limit, num_results=num_results)
    eff_max = args.limit if args.limit > 0 else (args.num_results if args.num_results > 0 else args.max_results)
    try:
        resp = _epmc_client.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={
                "query": args.query,
                "format": "json",
                "pageSize": eff_max,
                "resultType": "core",
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()

        papers = []
        for item in ((data.get("resultList") or {}).get("result") or [])[:eff_max]:
            author_nodes = ((item.get("authorList") or {}).get("author") or [])
            authors = []
            for node in author_nodes[:3]:
                if not isinstance(node, dict):
                    continue
                name = node.get("fullName") or node.get("collectiveName") or ""
                if isinstance(name, str) and name:
                    authors.append(name)
            if not authors and isinstance(item.get("authorString"), str) and item["authorString"].strip():
                authors = [part.strip().rstrip(".") for part in item["authorString"].split(",")[:3] if part.strip()]
            year_raw = item.get("pubYear")
            try:
                year = int(year_raw) if year_raw not in (None, "") else None
            except (TypeError, ValueError):
                year = None
            citations_raw = item.get("citedByCount", 0)
            citations = citations_raw if _is_int(citations_raw) and citations_raw >= 0 else 0
            abstract_clean = re.sub(r"<[^>]+>", " ", str(item.get("abstractText") or ""))
            abstract_clean = re.sub(r"\s+", " ", abstract_clean).strip()
            papers.append({
                "title": str(item.get("title") or ""),
                "authors": authors,
                "year": year,
                "citations": citations,
                "doi": str(item.get("doi") or ""),
                "pmid": str(item.get("pmid") or ""),
                "pmcid": str(item.get("pmcid") or ""),
                "abstract_preview": abstract_clean[:400],
            })

        total_raw = data.get("hitCount", len(papers))
        total = total_raw if _is_int(total_raw) and total_raw >= 0 else len(papers)
        return {
            "status": "ok",
            "query": args.query,
            "max_results": eff_max,
            "source": "europe_pmc",
            "operation": "retrieval",
            "total": total,
            "papers": papers,
            "paper_count": len(papers),
        }
    except requests.exceptions.RequestException as exc:
        raise requests_tool_error(exc, backend="Europe PMC") from exc


def _resolve_abstract_id(arguments: dict) -> str:
    if not isinstance(arguments, dict):
        return ""
    for key in ("pmid", "paper_id", "identifier", "pmid_or_pmcid", "pmcid", "doi"):
        val = arguments.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


class AbstractInput(ToolInput):
    pmid: str = Field(default="", description="PubMed ID (PMID), PMCID (e.g. PMC5920612), or DOI (e.g. 10.1021/ml400333a)")
    paper_id: str = Field(default="", description="Optional alias for pmid / pmcid / doi")
    identifier: str = Field(default="", description="Optional alias for pmid / pmcid / doi")
    pmcid: str = Field(default="", description="Optional PubMed Central ID (e.g. PMC5920612)")
    doi: str = Field(default="", description="Optional DOI (e.g. 10.1021/ml400333a)")
    pmid_or_pmcid: str = Field(default="", description="Optional alias for PMID or PMCID")

    @model_validator(mode="after")
    def _require_identifier(self):
        if not any(v.strip() for v in (self.pmid, self.paper_id, self.identifier, self.pmid_or_pmcid, self.pmcid, self.doi)):
            raise ValueError("Provide a non-empty paper identifier in 'pmid' (or 'pmcid', 'doi', 'paper_id', 'identifier').")
        return self


def _fetch_abstract_via_epmc(raw_id: str, epmc_query: str) -> dict:
    resp = _epmc_client.get(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
        params={"query": epmc_query, "format": "json", "resultType": "core", "pageSize": 1},
        timeout=25.0,
    )
    resp.raise_for_status()
    items = ((resp.json().get("resultList") or {}).get("result") or [])
    if not items:
        return {
            "status": "ok",
            "pmid": raw_id,
            "source": "europe_pmc",
            "operation": "retrieval",
            "abstract": "",
            "found": False,
        }
    item = items[0]
    abstract_clean = re.sub(r"<[^>]+>", " ", str(item.get("abstractText") or ""))
    abstract_clean = re.sub(r"\s+", " ", abstract_clean).strip()[:2000]
    return {
        "status": "ok",
        "pmid": raw_id,
        "resolved_pmid": str(item.get("pmid") or ""),
        "pmcid": str(item.get("pmcid") or ""),
        "doi": str(item.get("doi") or ""),
        "title": str(item.get("title") or ""),
        "source": "europe_pmc",
        "operation": "retrieval",
        "abstract": abstract_clean,
        "found": abstract_clean != "",
    }


@peppilot_tool(
    name="fetch_paper_abstract",
    description=(
        "Fetch the abstract of a biomedical paper by PMID, PMCID (e.g. PMC5920612), or DOI "
        "(accepts pmid, pmcid, doi, paper_id, identifier, or pmid_or_pmcid)."
    ),
    category="literature",
    version="2.1.0",
    author="STELLA Team",
    args_schema=AbstractInput,
    requires_network=True,
    tags=["pubmed", "europe-pmc", "abstract", "retrieval"],
)
def fetch_paper_abstract(
    pmid: str = "",
    paper_id: str = "",
    identifier: str = "",
    pmcid: str = "",
    doi: str = "",
    pmid_or_pmcid: str = "",
) -> dict:
    """Fetch abstract text for a specific paper by PMID, PMCID, or DOI."""
    raw_id = _resolve_abstract_id({
        "pmid": pmid,
        "paper_id": paper_id,
        "identifier": identifier,
        "pmid_or_pmcid": pmid_or_pmcid,
        "pmcid": pmcid,
        "doi": doi,
    })
    if not raw_id:
        raise ToolError("No paper identifier provided.", error_type="invalid_input", retriable=False, backend="PubMed")

    clean = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", raw_id, flags=re.IGNORECASE).strip()
    clean = re.sub(r"^(?:pmid|doi)\s*:\s*", "", clean, flags=re.IGNORECASE).strip()
    ncbi_key = os.environ.get("NCBI_API_KEY", "").strip()
    interval = 0.12 if ncbi_key else 0.38

    try:
        # 1. Numeric PMID -> PubMed efetch (paced + retried), with Europe PMC fallback on persistent 429/5xx
        if clean.isdigit():
            efetch_params = {
                "db": "pubmed", "id": clean, "rettype": "abstract",
                "retmode": "text", "tool": "bioagent", "email": "bioagent@lab.edu",
            }
            if ncbi_key:
                efetch_params["api_key"] = ncbi_key
            try:
                resp = _pubmed_client.get(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                    params=efetch_params,
                    timeout=20.0,
                    interval_override=interval,
                )
                resp.raise_for_status()
                text = resp.text.strip()[:2000]
                return {
                    "status": "ok",
                    "pmid": raw_id,
                    "source": "pubmed",
                    "operation": "retrieval",
                    "abstract": text,
                    "found": text != "",
                }
            except requests.RequestException:
                # Fallback to Europe PMC EXT_ID lookup when NCBI rate-limits or drops connection
                return _fetch_abstract_via_epmc(raw_id, f"EXT_ID:{clean}")

        # 2. PMCID -> Europe PMC lookup
        if re.fullmatch(r"PMC\d+", clean, flags=re.IGNORECASE):
            return _fetch_abstract_via_epmc(raw_id, f"PMCID:{clean.upper()}")

        # 3. DOI -> Europe PMC DOI lookup
        if "/" in clean or (doi and doi.strip()):
            return _fetch_abstract_via_epmc(raw_id, f'DOI:"{clean}"')

        # 4. Generic external ID fallback via Europe PMC
        return _fetch_abstract_via_epmc(raw_id, f'EXT_ID:"{clean}"')
    except requests.RequestException as exc:
        raise requests_tool_error(exc, backend="PubMed") from exc


class SummarizePapersInput(ToolInput):
    papers_json: str = Field(description="JSON string of a paper list returned by an available literature search tool")
    focus: Optional[str] = Field(default=None, description="Specific aspect to focus the summary on")


@peppilot_tool(
    name="summarize_papers",
    description="Synthesize a list of papers into a structured research summary.",
    category="literature",
    version="2.0.0",
    author="STELLA Team",
    args_schema=SummarizePapersInput,
    tags=["literature", "synthesis"],
)
def summarize_papers(papers_json: str, focus: str | None = None) -> dict:
    """Create a narrative summary from a list of papers (local deterministic transform)."""
    papers = _parse_papers_input(papers_json)
    summarized = papers[:10]

    focus_str = f" (focusing on {focus})" if focus else ""
    if not summarized:
        summary = "No papers provided for summarization."
    else:
        lines = [f"Research Summary{focus_str} — {len(summarized)} papers\n"]
        lines.append("=" * 50)

        for i, p in enumerate(summarized, 1):
            title = p.get("title", "Unknown title")
            year = p.get("year", "")
            authors = p.get("authors", [])
            if not isinstance(authors, list):
                authors = []
            author_str = ", ".join(str(a) for a in authors[:2]) + (" et al." if len(authors) > 2 else "")
            abstract = p.get("abstract_preview", "")
            lines.append(f"\n{i}. {title}")
            if author_str or year:
                lines.append(f"   {author_str} ({year})")
            if abstract:
                lines.append(f"   {abstract[:200]}...")

        summary = "\n".join(lines)

    return {
        "status": "ok",
        "focus": focus,
        "source": "local_synthesis",
        "paper_count": len(summarized),
        "total_papers": len(papers),
        "summary": summary,
    }


class KeyFindingsInput(ToolInput):
    text: str = Field(description="Abstract or paper text to extract findings from")


@peppilot_tool(
    name="extract_key_findings",
    description=(
        "Extract key findings, methods, and conclusions from already-retrieved paper abstract text "
        "(requires text=...; to fetch an abstract by PMID/PMCID/DOI, call fetch_paper_abstract first)."
    ),
    category="literature",
    version="2.0.0",
    author="STELLA Team",
    args_schema=KeyFindingsInput,
    tags=["literature", "extraction"],
)
def extract_key_findings(text: str) -> dict:
    """Parse abstract sections into structured findings (local deterministic transform)."""
    sections = {"Background": "", "Methods": "", "Results": "", "Conclusions": ""}

    for section in sections:
        pattern = re.compile(
            rf"(?:{section}|{section.upper()})[:\.]\s*(.*?)(?=Background|BACKGROUND|Methods|METHODS|Results|RESULTS|Conclusions|CONCLUSIONS|$)",
            re.DOTALL | re.IGNORECASE,
        )
        m = pattern.search(text)
        if m:
            sections[section] = m.group(1).strip()[:300]

    structured = not all(v == "" for v in sections.values())
    if structured:
        findings_text = "\n".join(f"**{k}**: {v}" for k, v in sections.items() if v)
    else:
        findings_text = f"Unstructured abstract:\n{text[:500]}"

    return {
        "status": "ok",
        "source": "local_extraction",
        "input_sha256": _sha256(text),
        "input_length": len(text),
        "structured": structured,
        "sections": sections,
        "findings_text": findings_text,
    }
