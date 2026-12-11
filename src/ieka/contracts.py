"""Types shared between modules. A type is added here when the first feature needs it."""

from dataclasses import dataclass
from pathlib import Path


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
