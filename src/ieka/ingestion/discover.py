"""Find the documents the assistant can read."""

from collections.abc import Iterable
from pathlib import Path

from ieka.contracts import SourceFile

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".docx"})


def normalize_extensions(extensions: Iterable[str]) -> frozenset[str]:
    """Turn "PDF", "pdf" or ".pdf" into ".pdf". Rejects an empty list and empty entries."""
    normalized = set()
    for raw in extensions:
        ext = raw.strip().lower()
        if ext in ("", "."):
            raise ValueError(f"empty extension in {list(extensions)!r}")
        normalized.add(ext if ext.startswith(".") else f".{ext}")
    if not normalized:
        raise ValueError("no extensions given; pass None to use the supported ones")
    return frozenset(normalized)


def discover_files(root: Path, extensions: Iterable[str] | None = None) -> list[SourceFile]:
    """Every non-hidden file under root whose extension is allowed, sorted by relative POSIX path.

    Raises FileNotFoundError if root is missing, NotADirectoryError if it is a file,
    ValueError if extensions is empty or contains an empty string.
    """
    allowed = SUPPORTED_EXTENSIONS if extensions is None else normalize_extensions(list(extensions))
    if not root.exists():
        raise FileNotFoundError(f"folder not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"not a folder: {root}")

    found: list[tuple[str, SourceFile]] = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if not path.is_file():
            continue
        extension = path.suffix.lower()
        if extension not in allowed:
            continue
        source = SourceFile(path=path, extension=extension, size_bytes=path.stat().st_size)
        found.append((relative.as_posix(), source))

    found.sort(key=lambda item: item[0])
    return [source for _, source in found]
