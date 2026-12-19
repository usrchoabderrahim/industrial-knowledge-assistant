"""The vector index: Qdrant, with one point per chunk, and the sync that keeps it up to date.

Qdrant runs here as a library, in a folder (or in memory for the tests): no server to start.
The same client talks to a Qdrant server when the store is a URL, which is what Docker does.
"""

import uuid
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType

from qdrant_client import QdrantClient, models

from ieka.contracts import Chunk, Embedder, SearchHit, VectorStore

DEFAULT_STORE = Path("data/index/qdrant")
BATCH_SIZE = 64


def is_server(location: str | Path) -> bool:
    return str(location).startswith(("http://", "https://"))


def point_id(chunk_id: str) -> str:
    """A Qdrant id is an integer or a UUID. A chunk id is 16 hex digits: the UUID with the same
    number, so the id goes back and forth without a lookup table."""
    return str(uuid.UUID(int=int(chunk_id, 16)))


def chunk_id(point: str) -> str:
    return f"{uuid.UUID(point).int:016x}"


class QdrantStore:
    """One collection per embedder name: vectors of two models are never mixed."""

    def __init__(self, client: QdrantClient, embedder_name: str, dimension: int) -> None:
        self.client = client
        self.collection = f"chunks-{embedder_name}"
        if client.collection_exists(self.collection):
            existing = client.get_collection(self.collection).config.params.vectors.size
            if existing != dimension:
                client.close()
                raise ValueError(
                    f"{self.collection} holds vectors of {existing} dimensions, not {dimension}: "
                    "delete the store folder and run `ieka embed` again"
                )
        else:
            client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
            )

    @classmethod
    def in_memory(cls, embedder_name: str, dimension: int) -> "QdrantStore":
        return cls(QdrantClient(":memory:"), embedder_name, dimension)

    @classmethod
    def on_disk(cls, path: Path, embedder_name: str, dimension: int) -> "QdrantStore":
        return cls(QdrantClient(path=str(path)), embedder_name, dimension)

    @classmethod
    def open(cls, location: str | Path, embedder_name: str, dimension: int) -> "QdrantStore":
        """`location` is the URL of a Qdrant server, or a folder."""
        if is_server(location):
            return cls(QdrantClient(url=str(location)), embedder_name, dimension)
        return cls.on_disk(Path(location), embedder_name, dimension)

    def __enter__(self) -> "QdrantStore":
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self.client.close()

    def ids(self) -> set[str]:
        found: set[str] = set()
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=1000, offset=offset, with_payload=False, with_vectors=False
            )
            found.update(chunk_id(str(point.id)) for point in points)
            if offset is None:
                return found

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        points = [
            models.PointStruct(id=point_id(chunk.id), vector=list(vector), payload=asdict(chunk))
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(self.collection, points=points)

    def remove(self, ids: set[str]) -> None:
        if ids:
            selector = models.PointIdsList(points=[point_id(identifier) for identifier in ids])
            self.client.delete(self.collection, points_selector=selector)

    def search(self, vector: Sequence[float], k: int) -> list[SearchHit]:
        if not any(vector):  # cosine of a zero vector is undefined: a query without words
            return []
        response = self.client.query_points(
            self.collection, query=list(vector), limit=k, with_payload=True
        )
        return [SearchHit(Chunk(**(point.payload or {})), point.score) for point in response.points]


@dataclass(frozen=True)
class SyncReport:
    added: int
    kept: int
    removed: int


def batches(items: Sequence[Chunk], size: int) -> Iterator[Sequence[Chunk]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def sync_vectors(
    chunks: Sequence[Chunk],
    embedder: Embedder,
    store: VectorStore,
    batch_size: int = BATCH_SIZE,
) -> SyncReport:
    """Make the store hold exactly these chunks, embedding only the ones it does not have yet.

    A chunk id is a hash of its document, section and text: the same id is the same text, so
    its vector is still valid. An edited passage gets a new id, and the old vector goes.
    """
    wanted = {chunk.id for chunk in chunks}
    present = store.ids()
    stale = present - wanted
    new = [chunk for chunk in chunks if chunk.id not in present]
    store.remove(stale)
    for batch in batches(new, batch_size):
        store.add(batch, embedder.embed_documents([chunk.text for chunk in batch]))
    return SyncReport(added=len(new), kept=len(wanted & present), removed=len(stale))
