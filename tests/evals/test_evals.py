import json

import pytest

from ieka.agent.agent import Agent
from ieka.cli import main
from ieka.contracts import Chunk, Completion, SearchHit
from ieka.evals.answers import score_answers
from ieka.evals.gate import compare, read_baseline, write_baseline
from ieka.evals.golden import DocumentQuestion, Place, load_golden
from ieka.evals.retrieval import same_rows, score_retrieval
from ieka.indexing.store import write_chunks

GOLDEN = """
[[document]]
id = "pump"
question = "what causes cavitation"
places = [{ document = "pumps.pdf", pages = [5] }]

[[unanswerable]]
id = "cup"
question = "who won"
"""


def chunk(text: str, page: int, document: str = "pumps.pdf", number: int = 1) -> Chunk:
    return Chunk(f"{number:016x}", document, "Pumps", page, page, text)


def question(identifier: str, page: int) -> DocumentQuestion:
    return DocumentQuestion(identifier, identifier, (Place("pumps.pdf", frozenset({page})),))


def test_a_place_matches_by_document_and_page_overlap():
    place = Place("pumps.pdf", frozenset({5}))
    assert place.covers(Chunk("1", "pumps.pdf", "", 4, 6, "x"))
    assert not place.covers(chunk("x", 6))
    assert not place.covers(chunk("x", 5, document="valves.pdf"))


def test_hit_at_k_and_mrr_follow_the_rank_of_the_first_right_passage():
    pages = {"first": [1], "third": [9, 9, 3], "never": [9]}

    def search(query, k):
        return [SearchHit(chunk("x", page), 1.0) for page in pages[query]]

    report = score_retrieval(
        [question("first", 1), question("third", 3), question("never", 2)], search
    )

    assert report.hit_at == {
        1: pytest.approx(1 / 3),
        5: pytest.approx(2 / 3),
        10: pytest.approx(2 / 3),
    }
    assert report.mrr == pytest.approx((1 + 1 / 3) / 3)
    assert report.missed == ("never",)


@pytest.mark.parametrize(
    ("found", "expected", "same"),
    [
        ([("L", 235), ("H", 21)], [("H", 21), ("L", 235)], True),
        ([(235, "L")], [("L", 235)], True),
        ([(40,)], [(40.0,)], True),
        ([(41,)], [(40,)], False),
        ([("L", 235)], [("L", 235), ("H", 21)], False),
    ],
)
def test_same_rows_ignores_order_but_not_values(found, expected, same):
    assert same_rows(found, expected) is same


def test_load_golden_rejects_a_repeated_id(tmp_path):
    path = tmp_path / "golden.toml"
    path.write_text(GOLDEN + '\n[[unanswerable]]\nid = "cup"\nquestion = "again"\n')
    with pytest.raises(ValueError, match="cup"):
        load_golden(path)


def test_the_gate_fails_on_a_drop_a_missing_mode_and_another_golden_set(tmp_path):
    path = tmp_path / "baseline.json"
    write_baseline(path, {"bm25": {"hit@5": 0.8}}, questions=10)
    baseline = read_baseline(path)

    assert compare(baseline, {"bm25": {"hit@5": 0.9}}, 10) == []
    assert "below" in compare(baseline, {"bm25": {"hit@5": 0.7}}, 10)[0]
    assert "no baseline" in compare(baseline, {"hybrid-bge": {"hit@5": 1.0}}, 10)[0]
    assert "rewrite" in compare(baseline, {"bm25": {"hit@5": 1.0}}, 11)[0]


def test_writing_one_mode_keeps_the_others(tmp_path):
    path = tmp_path / "baseline.json"
    write_baseline(path, {"bm25": {"mrr": 0.5}}, questions=3)
    write_baseline(path, {"hybrid-bge": {"mrr": 0.6}}, questions=3)
    assert set(json.loads(path.read_text())["modes"]) == {"bm25", "hybrid-bge"}


def test_cli_writes_a_baseline_then_the_gate_catches_a_worse_index(tmp_path, capsys):
    golden, index, baseline = tmp_path / "g.toml", tmp_path / "c.jsonl", tmp_path / "b.json"
    golden.write_text(GOLDEN)
    write_chunks(index, [chunk("cavitation is caused by low pressure", 5)])
    command = ["eval", "retrieval", "--golden", str(golden), "--index", str(index)]
    command += ["--baseline", str(baseline)]

    assert main([*command, "--write-baseline"]) == 0
    assert main([*command, "--gate"]) == 0
    write_chunks(index, [chunk("cavitation is caused by low pressure", 6)])
    assert main([*command, "--gate"]) == 1
    assert "below" in capsys.readouterr().err


class Replies:
    """A scripted model: replies in order."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)

    def complete(self, system: str, user: str) -> Completion:
        return Completion(self.replies.pop(0))


def test_answer_scores_count_citations_refusals_and_the_judge(tmp_path):
    path = tmp_path / "golden.toml"
    path.write_text(GOLDEN)
    hits = [SearchHit(chunk("right", 5), 2.0), SearchHit(chunk("wrong", 9, number=2), 1.0)]
    model = Replies(
        '{"documents": true, "sql": null}',
        '{"answer": "Low pressure.", "citations": ["D1", "D2"]}',
        '{"documents": false, "sql": null}',
    )
    agent = Agent(model, lambda q, k: hits, tmp_path / "none.db")

    report = score_answers(load_golden(path), agent, Replies('{"supported": true}'))

    assert report.metrics() == {
        "answered": 1.0,
        "refused": 1.0,
        "citation_accuracy": 0.5,
        "faithfulness": 1.0,
        "sql_correctness": 0.0,
    }


def test_the_committed_golden_set_loads():
    golden = load_golden(__import__("pathlib").Path(__file__).parents[2] / "evals/golden.toml")
    assert len(golden.documents) >= 30
    assert golden.data and golden.unanswerable
