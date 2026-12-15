import math

import pytest

from ieka.contracts import Chunk
from ieka.retrieval.bm25 import K1, B, Bm25Index, tokenize


def chunk(identifier: str, text: str, section: str = "") -> Chunk:
    return Chunk(identifier, "doc.pdf", section, 1, 1, text)


def idf(documents: int, containing: int) -> float:
    return math.log(1 + (documents - containing + 0.5) / (containing + 0.5))


def test_tokenize_lowercases_and_splits_on_everything_but_letters_and_digits():
    assert tokenize("SP 800-82r3: Remote-Access, (OT)!") == [
        "sp",
        "800",
        "82r3",
        "remote",
        "access",
        "ot",
    ]


def test_tokenize_keeps_accented_letters_and_drops_the_replacement_character():
    assert tokenize("pression � élevée") == ["pression", "élevée"]


def test_the_score_is_the_bm25_formula_computed_by_hand():
    # Three chunks, average length (4 + 6 + 2) / 3 = 4, one query term in two of them.
    chunks = [
        chunk("a", "pump pump seal leak"),
        chunk("b", "valve seal stem packing gland nut"),
        chunk("c", "cooling water"),
    ]
    index = Bm25Index(chunks)

    hits = index.search("pump", k=3)

    term_weight = idf(3, 1)
    expected = term_weight * 2 * (K1 + 1) / (2 + K1 * (1 - B + B * 4 / 4))
    assert [hit.chunk.id for hit in hits] == ["a"]
    assert hits[0].score == pytest.approx(expected)

    both = {hit.chunk.id: hit.score for hit in index.search("seal", k=3)}
    shared = idf(3, 2)
    assert both["a"] == pytest.approx(shared * 1 * (K1 + 1) / (1 + K1 * (1 - B + B * 4 / 4)))
    assert both["b"] == pytest.approx(shared * 1 * (K1 + 1) / (1 + K1 * (1 - B + B * 6 / 4)))
    assert both["a"] > both["b"], "the same single occurrence counts for more in a shorter chunk"


def test_a_term_in_every_chunk_still_scores_above_zero():
    index = Bm25Index([chunk("a", "pump"), chunk("b", "pump pump")])

    hits = index.search("pump")

    assert all(hit.score > 0 for hit in hits)


def test_a_rarer_term_outweighs_a_common_one():
    chunks = [chunk("a", "pump alpha"), chunk("b", "pump beta"), chunk("c", "pump gamma")]

    [top, *_] = Bm25Index(chunks).search("pump gamma")

    assert top.chunk.id == "c"


def test_a_repeated_query_term_does_not_count_twice():
    index = Bm25Index([chunk("a", "pump seal"), chunk("b", "seal")])

    once = index.search("pump")[0].score
    twice = index.search("pump pump")[0].score

    assert twice == pytest.approx(once)


def test_the_section_title_is_searchable_even_when_the_text_does_not_repeat_it():
    chunks = [chunk("a", "Keep the valve closed.", "REMOTE ACCESS"), chunk("b", "Other text.")]

    [hit] = Bm25Index(chunks).search("remote access")

    assert hit.chunk.id == "a"


def test_unknown_terms_and_an_empty_query_return_nothing():
    index = Bm25Index([chunk("a", "pump seal")])

    assert index.search("turbine") == []
    assert index.search("") == []
    assert index.search("   !?") == []


def test_k_limits_the_results_and_the_best_comes_first():
    chunks = [chunk(str(n), " ".join(["pump"] * n + ["filler"] * (5 - n))) for n in range(1, 5)]

    hits = Bm25Index(chunks).search("pump", k=2)

    assert [hit.chunk.id for hit in hits] == ["4", "3"]


def test_equal_scores_are_ordered_by_chunk_id():
    chunks = [chunk("b", "pump"), chunk("a", "pump"), chunk("c", "pump")]

    hits = Bm25Index(chunks).search("pump")

    assert [hit.chunk.id for hit in hits] == ["a", "b", "c"]


def test_an_empty_index_finds_nothing():
    assert Bm25Index([]).search("pump") == []


def test_k_must_be_positive():
    with pytest.raises(ValueError, match="k must be at least 1"):
        Bm25Index([chunk("a", "pump")]).search("pump", k=0)
