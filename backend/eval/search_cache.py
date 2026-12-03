"""
Record live search once, then replay it for every code variant.

Live LIAR runs mix two sources of change: the code under test and the web,
which shifts from day to day (the same code changed 7 of 31 verdicts between
two consecutive days). This module removes the second one.

`record` searches every claim's queries once and downloads every page any
query returned, not only the pages the current code keeps, so a variant that
merges results differently still finds its pages in the cache. `replay`
patches the two places the pipeline touches the network, so all pipeline code
runs unchanged:

  SearchService.client   the Tavily client; replay serves the raw response
                         recorded for the same call arguments
  EvidenceRetriever._fetch_page
                         one page download; replay serves the recorded HTTP
                         status, content type and body, and the retriever's
                         own _html_to_text does the stripping

Replay also freezes the clock that recency weighting reads to the recording
time, so a replay a week later scores identically. A cache miss is never
filled from the live web: it is counted and makes the eval exit with an
error, so a variant cannot quietly run on different evidence.

Record (costs one Tavily credit per query at basic depth):
    ANTHROPIC_API_KEY= python -m backend.eval.search_cache record --n 40 --seed 0
Replay:
    python -m backend.eval.eval_liar --n 40 --seed 0 --replay data/liar/search_cache/test_n40_seed0_ms5
"""

import argparse
import asyncio
import gzip
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

LIAR_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "liar"
CACHE_ROOT = LIAR_DIR / "search_cache"  # gitignored: holds third-party page content


def default_cache_dir(split: str, n: int, seed: int, max_sources: int) -> Path:
    return CACHE_ROOT / f"{split}_n{n}_seed{seed}_ms{max_sources}"


def results_per_query(max_sources: int) -> int:
    """Mirrors run_pipeline's search_many(max_results=...) argument."""
    return max(5, max_sources // 2)


def _search_key(kwargs: dict) -> str:
    return json.dumps(kwargs, sort_keys=True)


# ── Cache files ─────────────────────────────────────────────────────────────

def write_claim(cache_dir: Path, entry: dict) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache_dir / f"{entry['id']}.json.gz", "wt", encoding="utf-8") as f:
        json.dump(entry, f)


def load_cache(cache_dir: Path) -> dict:
    """Merge every claim file into {searches, pages, recorded_at, claims}."""
    files = sorted(cache_dir.glob("*.json.gz"))
    if not files:
        raise FileNotFoundError(f"no cached claims in {cache_dir}")
    searches, pages, times, claims = {}, {}, [], {}
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            entry = json.load(f)
        claims[entry["id"]] = entry["queries"]
        for s in entry["searches"]:
            searches[_search_key(s["kwargs"])] = s["response"]
        pages.update(entry["pages"])
        times.append(entry["recorded_at"])
    return {"searches": searches, "pages": pages, "recorded_at": max(times), "claims": claims}


# ── Replay ──────────────────────────────────────────────────────────────────

class CacheMisses:
    def __init__(self):
        self.searches: list[str] = []
        self.pages: list[str] = []

    def __bool__(self):
        return bool(self.searches or self.pages)


class ReplayClient:
    """Stands in for TavilyClient. Raises on a miss; SearchService turns that into []."""

    def __init__(self, searches: dict, misses: CacheMisses):
        self._searches = searches
        self._misses = misses

    def search(self, **kwargs):
        key = _search_key(kwargs)
        if key not in self._searches:
            self._misses.searches.append(kwargs.get("query", key))
            raise LookupError(f"search not in cache: {kwargs.get('query')!r}")
        return self._searches[key]


def page_text(retriever, record: dict | None) -> str:
    """Apply _fetch_page's acceptance rules to a recorded response."""
    if not record or record.get("error"):
        return ""
    if record.get("status") != 200:
        return ""
    content_type = record.get("content_type", "")
    if "html" not in content_type and "text" not in content_type:
        return ""
    return retriever._html_to_text(record.get("body", ""))


def _frozen_datetime(instant: datetime):
    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant if tz is None else instant.astimezone(tz)
    return FrozenDatetime


def install_replay(cache_dir: Path) -> CacheMisses:
    """Patch the pipeline's network calls to serve from `cache_dir`. Call before the app starts."""
    from backend.models import synthesizer
    from backend.models.retriever import EvidenceRetriever
    from backend.services.search_service import SearchService

    cache = load_cache(cache_dir)
    misses = CacheMisses()

    original_init = SearchService.__init__

    def init(self, api_key=None):
        original_init(self, api_key=api_key)
        self.is_mock = False
        self.client = ReplayClient(cache["searches"], misses)

    async def fetch_page(self, session, url):
        if not url:
            return ""
        if url not in cache["pages"]:
            misses.pages.append(url)
            return ""
        return page_text(self, cache["pages"][url])

    SearchService.__init__ = init
    EvidenceRetriever._fetch_page = fetch_page

    recorded_at = datetime.fromisoformat(cache["recorded_at"])
    if hasattr(synthesizer, "datetime"):
        synthesizer.datetime = _frozen_datetime(recorded_at)
    else:
        logger.warning("synthesizer has no module-level datetime; recency clock not frozen")

    logger.info(
        "Replaying %d claims, %d searches, %d pages from %s (recorded %s)",
        len(cache["claims"]), len(cache["searches"]), len(cache["pages"]), cache_dir, cache["recorded_at"],
    )
    return misses


# ── Record ──────────────────────────────────────────────────────────────────

class RecordingClient:
    """Wraps TavilyClient and keeps every call's arguments and raw response."""

    def __init__(self, client):
        self._client = client
        self.calls: list[dict] = []
        self.failures: list[str] = []

    def search(self, **kwargs):
        try:
            response = self._client.search(**kwargs)
        except Exception as e:
            self.failures.append(f"{kwargs.get('query')!r}: {e}")
            raise
        self.calls.append({"kwargs": kwargs, "response": response})
        return response


async def fetch_raw(urls: list[str]) -> dict:
    """Download each URL with the retriever's own headers, timeout and concurrency."""
    import aiohttp
    from backend.config import config
    from backend.models.retriever import _HEADERS

    semaphore = asyncio.Semaphore(config.FETCH_CONCURRENCY)
    timeout = aiohttp.ClientTimeout(total=config.FETCH_TIMEOUT_S)

    async def one(session, url):
        async with semaphore:
            try:
                async with session.get(url, allow_redirects=True) as response:
                    record = {"status": response.status, "content_type": response.headers.get("Content-Type", "")}
                    if response.status == 200:
                        record["body"] = await response.text(errors="ignore")
                    return url, record
            except Exception as e:
                return url, {"error": f"{type(e).__name__}: {e}"}

    async with aiohttp.ClientSession(timeout=timeout, headers=_HEADERS) as session:
        return dict(await asyncio.gather(*(one(session, u) for u in urls)))


async def record_claim(claim: dict, decomposer, search, max_sources: int) -> dict:
    queries = await decomposer.decompose(claim["statement"])
    recorder = search.client
    recorder.calls.clear()
    recorder.failures.clear()
    batches = await asyncio.gather(*(search.search(q, results_per_query(max_sources)) for q in queries))
    if recorder.failures:
        raise RuntimeError(f"claim {claim['id']}: {len(recorder.failures)} searches failed: {recorder.failures[0]}")

    urls = list(dict.fromkeys(r["url"] for batch in batches for r in batch if r["url"]))
    pages = await fetch_raw(urls)
    return {
        "id": claim["id"],
        "statement": claim["statement"],
        "queries": queries,
        "searches": list(recorder.calls),
        "pages": pages,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }


def record(args) -> None:
    from backend.eval.eval_liar import load_liar_split, stratified_sample
    from backend.models.query_decomposer import QueryDecomposer
    from backend.services.search_service import SearchService

    if os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("Set ANTHROPIC_API_KEY= so queries come from the rule-based decomposer, as in the evals.")
    search = SearchService()
    if search.is_mock:
        raise SystemExit("TAVILY_API_KEY is not set; nothing to record.")
    search.client = RecordingClient(search.client)
    decomposer = QueryDecomposer(api_key="")

    sample = stratified_sample(load_liar_split(args.split), args.n, args.seed)
    cache_dir = Path(args.out) if args.out else default_cache_dir(args.split, args.n, args.seed, args.max_sources)
    done = {p.name.removesuffix(".json.gz") for p in cache_dir.glob("*.json.gz")}

    for i, claim in enumerate(sample, 1):
        if claim["id"] in done:
            logger.info("[%d/%d] %s already cached", i, len(sample), claim["id"])
            continue
        entry = asyncio.run(record_claim(claim, decomposer, search, args.max_sources))
        write_claim(cache_dir, entry)
        fetched = sum(1 for p in entry["pages"].values() if p.get("status") == 200)
        logger.info(
            "[%d/%d] %s: %d searches, %d pages (%d fetched)",
            i, len(sample), claim["id"], len(entry["searches"]), len(entry["pages"]), fetched,
        )
    logger.info("Cache complete: %s", cache_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record", help="search and download once, write the cache")
    rec.add_argument("--n", type=int, default=40)
    rec.add_argument("--split", default="test", choices=["train", "valid", "test"])
    rec.add_argument("--seed", type=int, default=0)
    rec.add_argument("--max-sources", type=int, default=5)
    rec.add_argument("--out", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    record(args)


if __name__ == "__main__":
    main()
