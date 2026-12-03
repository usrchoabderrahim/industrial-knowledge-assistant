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
