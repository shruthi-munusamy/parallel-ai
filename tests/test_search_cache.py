"""
Record/replay harness for the LIAR eval. No network: Tavily and page downloads
are faked, and the retriever's HTML stripping is used without loading models.
"""

from datetime import datetime, timezone

import pytest

from backend.eval import search_cache
from backend.eval.search_cache import (
    CacheMisses,
    RecordingClient,
    ReplayClient,
    install_replay,
    load_cache,
    page_text,
    record_claim,
    write_claim,
)
from backend.models import synthesizer
from backend.models.retriever import EvidenceRetriever
from backend.services.search_service import SearchService

RECORDED_AT = "2026-12-02T12:00:00+00:00"


class _Stripper:
    """Just the retriever's HTML-to-text step, without loading its model."""
    _html_to_text = EvidenceRetriever._html_to_text


def _tavily_response(*urls):
    return {"results": [{"url": u, "title": u, "content": f"snippet {u}", "published_date": None} for u in urls]}


def _entry(claim_id="c1"):
    kwargs = {"query": "q1", "max_results": 5, "include_raw_content": False}
    return {
        "id": claim_id,
        "statement": "claim",
        "queries": ["q1"],
        "searches": [{"kwargs": kwargs, "response": _tavily_response("https://a.example/1")}],
        "pages": {
            "https://a.example/1": {"status": 200, "content_type": "text/html", "body": "<p>Hello <b>world</b></p><script>x()</script>"},
            "https://a.example/404": {"status": 404, "content_type": "text/html"},
        },
        "recorded_at": RECORDED_AT,
    }


@pytest.fixture
def restore_patches(monkeypatch):
    """install_replay patches classes globally; put them back after each test."""
    monkeypatch.setattr(SearchService, "__init__", SearchService.__init__)
    monkeypatch.setattr(EvidenceRetriever, "_fetch_page", EvidenceRetriever._fetch_page)
    monkeypatch.setattr(synthesizer, "datetime", synthesizer.datetime)


class TestCacheFiles:
    def test_round_trip(self, tmp_path):
        write_claim(tmp_path, _entry("c1"))
        write_claim(tmp_path, _entry("c2"))
        cache = load_cache(tmp_path)
        assert set(cache["claims"]) == {"c1", "c2"}
        assert len(cache["searches"]) == 1
        assert cache["recorded_at"] == RECORDED_AT

    def test_empty_cache_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_cache(tmp_path)


class TestReplayClient:
    def test_hit_returns_recorded_response(self):
        response = _tavily_response("https://a.example/1")
        key = search_cache._search_key({"query": "q", "max_results": 5})
        client = ReplayClient({key: response}, CacheMisses())
        assert client.search(max_results=5, query="q") == response  # argument order doesn't matter

    def test_miss_raises_and_is_counted(self):
        misses = CacheMisses()
        with pytest.raises(LookupError):
            ReplayClient({}, misses).search(query="q", max_results=5)
        assert misses.searches == ["q"] and misses


class TestPageText:
    def test_applies_fetch_page_rules(self):
        s = _Stripper()
        assert page_text(s, {"status": 200, "content_type": "text/html", "body": "<p>Hi</p><script>x()</script>"}) == "Hi"
        assert page_text(s, {"status": 404, "content_type": "text/html"}) == ""
        assert page_text(s, {"status": 200, "content_type": "application/pdf", "body": "%PDF"}) == ""
        assert page_text(s, {"error": "TimeoutError"}) == ""
        assert page_text(s, None) == ""


class TestInstallReplay:
    async def test_search_service_serves_cache_without_a_key(self, tmp_path, restore_patches):
        write_claim(tmp_path, _entry())
        misses = install_replay(tmp_path)
        search = SearchService(api_key="")
        assert not search.is_mock
        results = await search.search("q1", max_results=5)
        assert [r["url"] for r in results] == ["https://a.example/1"]
        assert await search.search("not recorded", max_results=5) == []
        assert misses.searches == ["not recorded"]

    async def test_fetch_page_serves_cache_and_counts_misses(self, tmp_path, restore_patches):
        write_claim(tmp_path, _entry())
        misses = install_replay(tmp_path)
        stripper = _Stripper()
        assert await EvidenceRetriever._fetch_page(stripper, None, "https://a.example/1") == "Hello world"
        assert await EvidenceRetriever._fetch_page(stripper, None, "https://a.example/404") == ""
        assert await EvidenceRetriever._fetch_page(stripper, None, "https://never.example/") == ""
        assert misses.pages == ["https://never.example/"]

    def test_recency_clock_is_frozen_at_recording_time(self, tmp_path, restore_patches):
        write_claim(tmp_path, _entry())
        install_replay(tmp_path)
        recorded = datetime.fromisoformat(RECORDED_AT)
        assert synthesizer.recency_weight("2021-12-02") == synthesizer.recency_weight("2021-12-02", now=recorded)
        assert synthesizer.datetime.now(timezone.utc) == recorded


class _FakeTavily:
    def __init__(self, fail_on=None):
        self.fail_on = fail_on

    def search(self, query, max_results, include_raw_content):
        if query == self.fail_on:
            raise RuntimeError("usage limit")
        return _tavily_response(*(f"https://{query}.example/{i}" for i in range(max_results)))


class _FakeDecomposer:
    async def decompose(self, claim):
        return ["a", "b"]


class TestRecord:
    def _search(self, fail_on=None):
        search = SearchService(api_key="")
        search.is_mock = False
        search.client = RecordingClient(_FakeTavily(fail_on))
        return search

    async def test_downloads_every_returned_url_not_just_the_kept_ones(self, monkeypatch):
        fetched = []

        async def fake_fetch(urls):
            fetched.extend(urls)
            return {u: {"status": 200, "content_type": "text/html", "body": u} for u in urls}

        monkeypatch.setattr(search_cache, "fetch_raw", fake_fetch)
        entry = await record_claim({"id": "c1", "statement": "s"}, _FakeDecomposer(), self._search(), max_sources=5)
        assert entry["queries"] == ["a", "b"]
        assert len(entry["searches"]) == 2
        # 2 queries x 5 results, although the pipeline keeps only 5 sources
        assert len(fetched) == 10 and set(entry["pages"]) == set(fetched)

    async def test_any_failed_search_aborts_the_claim(self, monkeypatch):
        async def fake_fetch(urls):
            return {}

        monkeypatch.setattr(search_cache, "fetch_raw", fake_fetch)
        with pytest.raises(RuntimeError, match="1 searches failed"):
            await record_claim({"id": "c1", "statement": "s"}, _FakeDecomposer(), self._search(fail_on="b"), max_sources=5)
