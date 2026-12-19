import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from ieka.api.app import Settings, create_app
from ieka.cli import main
from ieka.contracts import Chunk, Completion, ProviderError
from ieka.indexing.store import write_chunks

CHUNKS = [
    Chunk("0000000000000001", "pumps.pdf", "Cavitation", 5, 5, "cavitation forms vapor bubbles"),
    Chunk("0000000000000002", "nist.pdf", "Remote Access", 9, 10, "use a vpn for remote access"),
]


class Model:
    def __init__(self, *replies):
        self.replies = list(replies)

    def complete(self, system, user):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Completion(reply, "claude-opus-5-5", 1000, 100)


@pytest.fixture
def settings(tmp_path):
    index = tmp_path / "chunks.jsonl"
    write_chunks(index, CHUNKS)
    return Settings(
        index=index,
        database=tmp_path / "none.db",
        store=tmp_path / "qdrant",
        embedder="hash",
        retrieval="bm25",
        model="scripted",
        hosts=("testserver",),
    )


def client(settings, provider=None):
    return TestClient(create_app(settings, provider))


def test_health_names_the_retrieval_and_the_model(settings):
    with client(settings) as api:
        assert api.get("/api/health").json() == {
            "status": "ok",
            "retrieval": "bm25",
            "model": "scripted",
        }


def test_search_returns_passages_with_their_pages(settings):
    with client(settings) as api:
        hits = api.get("/api/search", params={"q": "remote access", "k": 1}).json()

    assert [hit["passage"]["document"] for hit in hits] == ["nist.pdf"]
    assert (hits[0]["passage"]["page_start"], hits[0]["passage"]["page_end"]) == (9, 10)


@pytest.mark.parametrize("params", [{}, {"q": ""}, {"q": "x", "k": 0}, {"q": "x", "k": 1000}])
def test_search_rejects_a_bad_request(settings, params):
    with client(settings) as api:
        assert api.get("/api/search", params=params).status_code == 422


def test_ask_returns_the_answer_with_only_the_cited_sources(settings):
    model = Model(
        '{"documents": true, "sql": null}',
        '{"answer": "Use a VPN.", "citations": ["D1", "D7"]}',
    )
    with client(settings, model) as api:
        body = api.post("/api/ask", json={"question": "remote access?"}).json()

    assert body["answer"] == "Use a VPN."
    assert body["refusal"] is None
    assert [source["label"] for source in body["sources"]] == ["D1"]
    assert body["sources"][0]["passage"]["section"] == "Remote Access"


def test_ask_shows_the_query_it_ran(settings, tmp_path):
    import sqlite3

    database = sqlite3.connect(settings.database)
    database.execute("CREATE TABLE readings (type TEXT)")
    database.execute("INSERT INTO readings VALUES ('L')")
    database.commit()
    database.close()
    model = Model(
        '{"documents": false, "sql": "SELECT COUNT(*) AS n FROM readings"}',
        '{"answer": "One.", "citations": ["S1"]}',
    )
    with client(settings, model) as api:
        source = api.post("/api/ask", json={"question": "how many?"}).json()["sources"][0]

    assert source["query"] == {
        "sql": "SELECT COUNT(*) AS n FROM readings",
        "columns": ["n"],
        "rows": [[1]],
        "truncated": False,
    }


@pytest.mark.parametrize("body", [{}, {"question": "   "}, {"question": "x" * 2001}])
def test_ask_rejects_a_bad_question_without_calling_the_model(settings, body):
    with client(settings, Model()) as api:
        assert api.post("/api/ask", json=body).status_code == 422


def test_ask_needs_a_json_content_type(settings):
    """A form on another website can send text, not application/json, without permission."""
    with client(settings, Model()) as api:
        reply = api.post(
            "/api/ask", content='{"question": "x"}', headers={"content-type": "text/plain"}
        )
    assert reply.status_code == 422


def test_ask_without_a_model_is_unavailable(settings):
    with client(settings) as api:
        assert api.post("/api/ask", json={"question": "x"}).status_code == 503


def test_a_provider_failure_is_a_bad_gateway(settings):
    with client(settings, Model(ProviderError("no credit"))) as api:
        reply = api.post("/api/ask", json={"question": "x"})
    assert (reply.status_code, reply.json()["detail"]) == (502, "no credit")


def test_a_request_for_another_host_name_is_refused(settings):
    with client(settings) as api:
        assert api.get("/api/health", headers={"host": "evil.example"}).status_code == 400


def test_the_built_page_is_served_at_the_root(settings, tmp_path):
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("<h1>ieka</h1>")
    from dataclasses import replace

    with client(replace(settings, web=tmp_path / "web")) as api:
        assert "ieka" in api.get("/").text
        assert api.get("/api/health").status_code == 200


def test_serve_without_an_index_fails_cleanly(tmp_path, capsys):
    assert main(["serve", "--index", str(tmp_path / "none.jsonl")]) == 1
    assert "ieka index" in capsys.readouterr().err


def test_ask_reports_its_usage_and_records_a_trace(settings, tmp_path):
    from dataclasses import replace

    model = Model('{"documents": true, "sql": null}', '{"answer": "A", "citations": ["D1"]}')
    traced = replace(settings, traces=tmp_path / "traces.jsonl")
    with client(traced, model) as api:
        usage = api.post("/api/ask", json={"question": "remote access?"}).json()["usage"]

    assert (usage["input_tokens"], usage["output_tokens"], usage["tools"]) == (
        2000,
        200,
        ["search"],
    )
    assert "remote access?" in (tmp_path / "traces.jsonl").read_text(encoding="utf-8")
