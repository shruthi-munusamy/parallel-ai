"""
LIAR eval output. A fake client stands in for the app, so no models load and
nothing touches the network.
"""

import json

from backend.eval.eval_liar import run_eval, summarize, write_results

CLAIMS = [
    {"id": "101.json", "label": "false", "statement": "The moon is made of cheese, officials say."},
    {"id": "202.json", "label": "true", "statement": "Water boils at 100 degrees Celsius at sea level."},
]


class _Response:
    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


class _FakeClient:
    """Answers the first claim and fails the second, to cover both row shapes."""

    def __init__(self):
        self.sent = []

    def post(self, path, json, timeout):
        self.sent.append(json["claim"])
        if len(self.sent) == 2:
            raise RuntimeError("pipeline down")
        return _Response({
            "verdict": "REFUTED", "confidence": 0.9, "sources_analyzed": 5,
            "passages_analyzed": 12, "processing_time_ms": 100, "mock_search": False,
        })


class TestResultFilesOmitStatement:
    async def test_new_result_files_have_ids_and_labels_but_no_statement_text(self, tmp_path):
        """
        LIAR is research-use-only and result files are committed publicly, so
        a new run must not write claim text. The id and label stay so every
        row can be looked up in the TSVs.
        """
        client = _FakeClient()
        results = await run_eval(client, CLAIMS, max_sources=5)
        assert client.sent == [c["statement"] for c in CLAIMS]  # the pipeline still gets the claim

        out = tmp_path / "results.json"
        write_results(out, summarize(results), results)
        text = out.read_text()
        rows = json.loads(text)["results"]

        assert [r["verdict"] for r in rows] == ["REFUTED", "ERROR"]  # success and error rows
        assert all("statement" not in r for r in rows)
        assert [(r["id"], r["label"]) for r in rows] == [(c["id"], c["label"]) for c in CLAIMS]
        for c in CLAIMS:
            assert c["statement"] not in text
