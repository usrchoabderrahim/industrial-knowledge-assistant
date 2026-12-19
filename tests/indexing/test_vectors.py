from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from ieka.contracts import Chunk
from ieka.indexing.vectors import QdrantStore, is_server, sync_vectors


class CountingEmbedder:
    """Two dimensions: how many times "pump" and "valve" occur. Remembers what it embedded."""

    name = "counting"
    dimension = 2

    def __init__(self) -> None:
        self.embedded: list[str] = []

    def embed_documents(self, texts):
        self.embedded.extend(texts)
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        words = text.lower().split()
        return [float(words.count("pump")), float(words.count("valve"))]


def chunk(identifier: str, text: str, section: str = "S") -> Chunk:
    return Chunk(identifier, "doc.pdf", section, 3, 4, text)


@pytest.fixture
def store():
    with QdrantStore.in_memory("counting", dimension=2) as store:
        yield store


def test_a_search_returns_the_closest_chunk_first_with_all_its_fields(store):
    pump = chunk("00000000000000a1", "pump pump", "PUMPS é")
    store.add([pump, chunk("00000000000000b2", "valve")], [[1.0, 0.0], [0.0, 1.0]])

    hits = store.search([1.0, 0.2], k=2)

    assert hits[0].chunk == pump, "section, pages and text survive the store"
    assert hits[0].score > hits[1].score


def test_k_limits_the_results(store):
    store.add([chunk("00000000000000a1", "p"), chunk("00000000000000b2", "v")], [[1, 0], [0, 1]])

    assert len(store.search([1.0, 1.0], k=1)) == 1


def test_a_zero_vector_finds_nothing(store):
    store.add([chunk("00000000000000a1", "p")], [[1.0, 0.0]])

    assert store.search([0.0, 0.0], k=3) == []


def test_ids_come_back_as_the_chunk_ids(store):
    store.add([chunk("00000000000000a1", "p"), chunk("ffffffffffffffff", "v")], [[1, 0], [0, 1]])

    assert store.ids() == {"00000000000000a1", "ffffffffffffffff"}


def test_removed_chunks_are_gone(store):
    store.add([chunk("00000000000000a1", "p"), chunk("00000000000000b2", "v")], [[1, 0], [0, 1]])

    store.remove({"00000000000000a1"})

    assert store.ids() == {"00000000000000b2"}


def test_adding_the_same_chunk_twice_keeps_one(store):
    one = chunk("00000000000000a1", "p")
    store.add([one], [[1, 0]])
    store.add([one], [[1, 0]])

    assert store.ids() == {"00000000000000a1"}


def test_the_store_survives_being_closed_and_reopened_on_disk(tmp_path):
    with QdrantStore.on_disk(tmp_path / "q", "counting", dimension=2) as store:
        store.add([chunk("00000000000000a1", "pump")], [[1.0, 0.0]])

    with QdrantStore.on_disk(tmp_path / "q", "counting", dimension=2) as again:
        assert again.ids() == {"00000000000000a1"}
        assert again.search([1.0, 0.0], k=1)[0].chunk.text == "pump"


def test_a_store_made_for_another_dimension_is_refused(tmp_path):
    with QdrantStore.on_disk(tmp_path / "q", "counting", dimension=2):
        pass

    with pytest.raises(ValueError, match="2 dimensions, not 3"):
        QdrantStore.on_disk(tmp_path / "q", "counting", dimension=3)


def test_the_first_sync_embeds_every_chunk(store):
    embedder = CountingEmbedder()
    chunks = [chunk("00000000000000a1", "pump"), chunk("00000000000000b2", "valve")]

    report = sync_vectors(chunks, embedder, store)

    assert (report.added, report.kept, report.removed) == (2, 0, 0)
    assert sorted(embedder.embedded) == ["pump", "valve"]


def test_a_second_sync_embeds_nothing(store):
    chunks = [chunk("00000000000000a1", "pump"), chunk("00000000000000b2", "valve")]
    sync_vectors(chunks, CountingEmbedder(), store)
    embedder = CountingEmbedder()

    report = sync_vectors(chunks, embedder, store)

    assert (report.added, report.kept, report.removed) == (0, 2, 0)
    assert embedder.embedded == []


def test_a_sync_embeds_only_the_new_chunks_and_drops_the_vanished_ones(store):
    sync_vectors(
        [chunk("00000000000000a1", "pump"), chunk("00000000000000b2", "valve")],
        CountingEmbedder(),
        store,
    )
    embedder = CountingEmbedder()

    report = sync_vectors(
        [chunk("00000000000000b2", "valve"), chunk("00000000000000c3", "pump valve")],
        embedder,
        store,
    )

    assert (report.added, report.kept, report.removed) == (1, 1, 1)
    assert embedder.embedded == ["pump valve"]
    assert store.ids() == {"00000000000000b2", "00000000000000c3"}


def test_sync_works_in_batches(store):
    embedder = CountingEmbedder()
    chunks = [chunk(f"{n:016x}", f"pump {n}") for n in range(1, 8)]

    report = sync_vectors(chunks, embedder, store, batch_size=3)

    assert report.added == 7
    assert len(store.ids()) == 7


@pytest.mark.parametrize(
    ("location", "server"),
    [
        ("http://qdrant:6333", True),
        ("https://example.org", True),
        ("data/index/qdrant", False),
        (Path("http-notes"), False),
    ],
)
def test_a_url_is_a_server_and_anything_else_a_folder(location, server):
    assert is_server(location) is server


def test_open_uses_the_url_for_a_server_and_a_folder_otherwise(tmp_path, monkeypatch):
    opened = []

    def client(**kwargs):
        opened.append(kwargs)
        return QdrantClient(":memory:")

    monkeypatch.setattr("ieka.indexing.vectors.QdrantClient", client)
    QdrantStore.open("http://qdrant:6333", "hash-4", 4).close()
    QdrantStore.open(tmp_path / "v", "hash-4", 4).close()

    assert opened == [{"url": "http://qdrant:6333"}, {"path": str(tmp_path / "v")}]
