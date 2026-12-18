"""Build the search function for a mode, from the files `ieka index` and `ieka embed` wrote."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ieka.agent.agent import Search
from ieka.indexing.embedders import make_embedder
from ieka.indexing.store import read_chunks
from ieka.indexing.vectors import QdrantStore, is_server
from ieka.retrieval.bm25 import Bm25Index
from ieka.retrieval.hybrid import HybridSearch

MODES = ("bm25", "vector", "hybrid")


@contextmanager
def open_searcher(
    index: Path, mode: str, store: str | Path, embedder_name: str
) -> Iterator[Search]:
    """The search function for `mode`, with the vector store open for as long as it is used."""
    bm25 = Bm25Index(read_chunks(index))
    if mode == "bm25":
        yield bm25.search
        return
    if not is_server(store) and not Path(store).is_dir():
        raise FileNotFoundError(f"no vector store at {store}: run `ieka embed` first")
    embedder = make_embedder(embedder_name)
    with QdrantStore.open(store, embedder.name, embedder.dimension) as vectors:
        search = HybridSearch(bm25, vectors, embedder)
        yield search.vector if mode == "vector" else search.hybrid
