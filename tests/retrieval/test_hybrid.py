import pytest

from ieka.contracts import Chunk
from ieka.indexing.vectors import QdrantStore, sync_vectors
from ieka.retrieval.bm25 import Bm25Index
from ieka.retrieval.hybrid import HybridSearch, reciprocal_rank_fusion


def test_rrf_adds_one_over_k_plus_rank_for_every_list_a_chunk_is_in():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], k=60)

    assert dict(fused) == pytest.approx(
        {
            "a": 1 / 61,
            "b": 1 / 62 + 1 / 61,
            "c": 1 / 63 + 1 / 62,
            "d": 1 / 63,
        }
    )
    assert [identifier for identifier, _ in fused] == ["b", "c", "a", "d"]


def test_rrf_uses_only_the_order_inside_each_list():
    # Two lists that disagree about the order cancel out: the tie goes to the smaller id.
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]])

    assert [identifier for identifier, _ in fused] == ["a", "b"]
    assert fused[0][1] == pytest.approx(fused[1][1])


def test_rrf_breaks_ties_by_id():
    fused = reciprocal_rank_fusion([["z"], ["a"]])

    assert [identifier for identifier, _ in fused] == ["a", "z"]


def test_rrf_of_nothing_is_nothing():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_rrf_needs_a_positive_k():
    with pytest.raises(ValueError, match="k must be at least 1"):
        reciprocal_rank_fusion([["a"]], k=0)


class ScriptedEmbedder:
    """Meaning decided by hand: what a real model would learn, written down."""

    name = "scripted"
    dimension = 2

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors

    def embed_documents(self, texts):
        return [self.vectors[text] for text in texts]

    def embed_query(self, text):
        return self.vectors[text]


VPN = "connecting from outside the plant through a vendor VPN"
CATALOGUE = "ACCESS CONTROL AC remote access remote access catalogue"


def chunk(identifier: str, text: str) -> Chunk:
    return Chunk(identifier, "doc.pdf", "", 1, 1, text)


@pytest.fixture
def search():
    chunks = [
        chunk("00000000000000a1", VPN),
        chunk("00000000000000b2", CATALOGUE),
        chunk("00000000000000c3", "thermocouple junction"),
    ]
    vectors = {
        "remote access": [1.0, 0.1],
        VPN: [1.0, 0.0],
        CATALOGUE: [0.0, 1.0],
        "thermocouple junction": [-1.0, 0.0],
    }
    with QdrantStore.in_memory("scripted", dimension=2) as store:
        embedder = ScriptedEmbedder(vectors)
        sync_vectors(chunks, embedder, store)
        yield HybridSearch(Bm25Index(chunks), store, embedder)


def ids(hits):
    return [hit.chunk.id for hit in hits]


def test_keywords_alone_miss_the_passage_that_uses_other_words(search):
    assert ids(search.bm25.search("remote access")) == ["00000000000000b2"]


def test_the_vector_search_finds_it_by_meaning(search):
    assert ids(search.vector("remote access", k=2))[0] == "00000000000000a1"


def test_the_hybrid_search_has_both_in_its_top_results(search):
    hits = search.hybrid("remote access", k=2)

    assert set(ids(hits)) == {"00000000000000a1", "00000000000000b2"}
    assert hits[0].score > hits[1].score > 0


def test_a_chunk_found_by_both_searches_ranks_above_one_found_by_a_single_search():
    chunks = [chunk("00000000000000a1", VPN), chunk("00000000000000b2", CATALOGUE)]
    # The keyword match is also the closest in meaning.
    embedder = ScriptedEmbedder(
        {"remote access": [0.0, 1.0], VPN: [1.0, 0.0], CATALOGUE: [0.1, 1.0]}
    )
    with QdrantStore.in_memory("scripted", dimension=2) as store:
        sync_vectors(chunks, embedder, store)
        hits = HybridSearch(Bm25Index(chunks), store, embedder).hybrid("remote access", k=2)

    assert ids(hits) == ["00000000000000b2", "00000000000000a1"]


def test_hybrid_returns_at_most_k_chunks(search):
    assert len(search.hybrid("remote access", k=1)) == 1


def test_a_query_that_matches_nothing_gives_nothing():
    chunks = [chunk("00000000000000c3", "thermocouple junction")]

    embedder = ScriptedEmbedder({"thermocouple junction": [1.0, 0.0], "remote access": [0.0, 0.0]})
    with QdrantStore.in_memory("scripted", dimension=2) as store:
        sync_vectors(chunks, embedder, store)

        assert HybridSearch(Bm25Index(chunks), store, embedder).hybrid("remote access") == []
