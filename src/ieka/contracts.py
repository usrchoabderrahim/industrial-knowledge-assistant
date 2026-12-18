"""Types shared between modules. A type is added here when the first feature needs it."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class SourceFile:
    """A document found on disk, before it is read."""

    path: Path
    """The file's location: the search root joined with its relative path."""
    extension: str
    """Lowercase, with the leading dot, for example ".pdf"."""
    size_bytes: int


@dataclass(frozen=True)
class CorpusSource:
    """One document of the corpus, as the manifest describes it."""

    filename: str
    """The name it is saved under, without folders."""
    url: str
    sha256: str
    """Lowercase hexadecimal digest of the exact bytes expected from `url`."""
    license: str
    source_page: str
    """The publisher's page about the document, for a human to check the license."""


@dataclass(frozen=True)
class Page:
    """The text of one page of a document."""

    number: int
    """1-based position in the file, the number a PDF viewer shows. Not the printed folio:
    page 30 of NIST SP 800-82r3 is printed "13". Every citation uses this number."""
    text: str
    """Extracted text, one line per line of the page, without trailing spaces."""


@dataclass(frozen=True)
class Section:
    """Where a heading starts. A section runs until the next one starts."""

    title: str
    level: int
    """1 for a top-level heading, 2 below it, and so on."""
    page: int
    """1-based, as in `Page.number`."""
    line: int
    """0-based index into `page.text.splitlines()` of the heading's first line."""


@dataclass(frozen=True)
class Chunk:
    """A passage small enough to retrieve and cite. It never spans two sections."""

    id: str
    """Derived from the document, the section and the text: the same input always gives
    the same id, so an index can tell what changed between two runs."""
    document: str
    """The file name, as cited."""
    section: str
    """Title of the section it comes from, "" for text before the first heading."""
    page_start: int
    page_end: int
    """Equal to page_start unless the passage runs onto the next pages."""
    text: str


@dataclass(frozen=True)
class SqlResult:
    """What a read-only query returned, with the query itself: an answer shows the SQL it ran."""

    sql: str
    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]
    truncated: bool
    """True if the query had more rows than the limit, and only the first ones are here."""


@dataclass(frozen=True)
class SearchHit:
    """A chunk a search found, with the score that ranked it. Scores of different searches
    are not comparable: only the order inside one result list means something."""

    chunk: Chunk
    score: float


class Embedder(Protocol):
    """Turns text into vectors where texts with a similar meaning point the same way."""

    name: str
    """Identifies the model: vectors from two names are never compared or mixed."""
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]:
        """A question is not phrased like a passage, and some models embed it differently."""
        ...


class VectorStore(Protocol):
    """Holds one vector per chunk and finds the closest ones to a query vector."""

    def ids(self) -> set[str]:
        """The ids of the chunks that already have a vector."""
        ...

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None: ...

    def remove(self, ids: set[str]) -> None: ...

    def search(self, vector: Sequence[float], k: int) -> list[SearchHit]: ...


class ProviderError(Exception):
    """The language model could not be reached, or declined to answer."""


@dataclass(frozen=True)
class Completion:
    """What a language model replied, and what the request used."""

    text: str
    model: str = ""
    """The model that served the request, "" if the provider does not say."""
    input_tokens: int = 0
    output_tokens: int = 0


class LlmProvider(Protocol):
    """One request to a language model: text in, text out. Swappable, and faked in tests."""

    def complete(self, system: str, user: str) -> Completion: ...


@dataclass(frozen=True)
class Step:
    name: str
    """"route", "fetch" or "answer"."""
    seconds: float


@dataclass(frozen=True)
class Trace:
    """What it took to produce one answer: where the time and the money went."""

    steps: tuple[Step, ...]
    tools: tuple[str, ...]
    """"search" and "sql", as far as they were used."""
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    """None when the model is not in the price table, so the cost is unknown, not zero."""
    models: tuple[str, ...]

    @property
    def seconds(self) -> float:
        return sum(step.seconds for step in self.steps)


@dataclass(frozen=True)
class Evidence:
    """One thing an answer can rest on: a passage of a document, or the result of a query."""

    label: str
    """"D1", "D2", ... for passages, "S1" for the query result. The answer cites these."""
    chunk: Chunk | None = None
    result: SqlResult | None = None


@dataclass(frozen=True)
class Answer:
    text: str
    evidence: tuple[Evidence, ...]
    """Only the evidence the answer cites, and every one of them was really retrieved."""
    refusal: str | None
    """None for an answer. Otherwise why there is none: the text then says "not enough evidence"."""
    trace: Trace | None = None
