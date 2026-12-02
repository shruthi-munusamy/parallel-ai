"""
Web search via Tavily.

Without TAVILY_API_KEY this serves the built-in mock corpus so everything runs
offline; `is_mock` is reported through /health and each response. Results are
{url, title, snippet, date}.
"""

import asyncio
import logging
from typing import Any

from backend.config import config
from backend.services.mock_corpus import search_mock_corpus

logger = logging.getLogger(__name__)


class SearchService:
    def __init__(self, api_key: str | None = None):
        key = config.TAVILY_API_KEY if api_key is None else api_key
        self.is_mock = not key
        self.client: Any = None

        if self.is_mock:
            logger.warning(
                "TAVILY_API_KEY not set - serving mock corpus. "
                "Results are illustrative, not live web data."
            )
            return

        try:
            from tavily import TavilyClient

            self.client = TavilyClient(api_key=key)
            logger.info("Search service ready (Tavily)")
        except Exception as e:
            # A bad key or missing package should degrade, not crash startup.
            logger.error("Tavily init failed (%s) - falling back to mock corpus", e)
            self.is_mock = True

    async def search(self, query: str, max_results: int = 10) -> list[dict]:
        """
        Returns [{url, title, snippet, date}]. Never raises: a failed search
        yields [] so one bad sub-query cannot abort the whole verification.
        """
        if self.is_mock:
            return search_mock_corpus(query, max_results)

        try:
            # TavilyClient is blocking.
            response = await asyncio.to_thread(
                self.client.search,
                query=query,
                max_results=max_results,
                include_raw_content=False,
            )
        except Exception as e:
            logger.error("Search failed for %r: %s", query, e)
            return []

        return [
            {
                "url": r.get("url", ""),
                "title": r.get("title", "") or "Untitled",
                "snippet": r.get("content", "") or "",
                "date": r.get("published_date"),
            }
            for r in (response or {}).get("results", [])
            if r.get("url")
        ]

    async def search_many(self, queries: list[str], max_results: int = 5) -> list[dict]:
        """
        Run queries concurrently and merge round-robin, deduplicating by URL.

        Each round takes every query's next not-yet-seen result, so when the
        caller truncates, each query has a share of the kept results. Merging
        in first-seen order let the first one or two queries fill every slot,
        and the refutation-seeking queries later in the list rarely
        contributed.
        """
        if not queries:
            return []

        batches = await asyncio.gather(
            *(self.search(q, max_results) for q in queries),
            return_exceptions=True,
        )

        pending: list[list[dict]] = []
        for query, batch in zip(queries, batches):
            if isinstance(batch, BaseException):
                logger.warning("Sub-query %r failed: %s", query, batch)
                continue
            pending.append(list(batch))

        merged: list[dict] = []
        seen: set[str] = set()
        while any(pending):
            for batch in pending:
                while batch:
                    result = batch.pop(0)
                    if result["url"] not in seen:
                        seen.add(result["url"])
                        merged.append(result)
                        break
        return merged
