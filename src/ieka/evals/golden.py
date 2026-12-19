"""The golden set: questions whose right answers were written down by a human reader.

A document question names the places that answer it, as a file and PDF page numbers, never as
chunk ids: an id is a hash of the chunk's text, so a change to the chunker would silently empty
the golden set. A data question carries the SQL that answers it and the rows it must give. An
unanswerable question has nothing: the right behaviour is to refuse.
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from ieka.contracts import Chunk

DEFAULT_GOLDEN = Path("evals/golden.toml")


@dataclass(frozen=True)
class Place:
    document: str
    pages: frozenset[int]

    def covers(self, chunk: Chunk) -> bool:
        """True if the chunk comes from this file and touches one of these pages."""
        if chunk.document != self.document:
            return False
        return any(chunk.page_start <= page <= chunk.page_end for page in self.pages)


@dataclass(frozen=True)
class DocumentQuestion:
    id: str
    question: str
    places: tuple[Place, ...]
    """Any one of them answers the question."""

    def answered_by(self, chunk: Chunk) -> bool:
        return any(place.covers(chunk) for place in self.places)


@dataclass(frozen=True)
class DataQuestion:
    id: str
    question: str
    sql: str
    expected: tuple[tuple[object, ...], ...]


@dataclass(frozen=True)
class UnanswerableQuestion:
    id: str
    question: str


@dataclass(frozen=True)
class GoldenSet:
    documents: tuple[DocumentQuestion, ...]
    data: tuple[DataQuestion, ...]
    unanswerable: tuple[UnanswerableQuestion, ...]


def load_golden(path: Path) -> GoldenSet:
    """ValueError naming the file when an entry is incomplete or an id is used twice."""
    with path.open("rb") as file:
        raw = tomllib.load(file)
    try:
        golden = GoldenSet(
            documents=tuple(
                DocumentQuestion(
                    entry["id"],
                    entry["question"],
                    tuple(Place(p["document"], frozenset(p["pages"])) for p in entry["places"]),
                )
                for entry in raw.get("document", [])
            ),
            data=tuple(
                DataQuestion(
                    entry["id"],
                    entry["question"],
                    entry["sql"],
                    tuple(tuple(row) for row in entry["expected"]),
                )
                for entry in raw.get("data", [])
            ),
            unanswerable=tuple(
                UnanswerableQuestion(entry["id"], entry["question"])
                for entry in raw.get("unanswerable", [])
            ),
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path}: an entry is incomplete or malformed ({error})") from error
    ids = [q.id for q in (*golden.documents, *golden.data, *golden.unanswerable)]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ValueError(f"{path}: ids used twice: {', '.join(repeated)}")
    return golden
