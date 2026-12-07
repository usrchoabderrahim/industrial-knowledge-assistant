"""Read the manifest: the list of documents the corpus is made of, and their checksums."""

import re
import tomllib
from pathlib import Path

from ieka.contracts import CorpusSource

FIELDS = ("filename", "url", "sha256", "license", "source_page")

# A plain file name: no folders, no drive letter, not hidden, no trailing dot.
PLAIN_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def load_manifest(path: Path) -> list[CorpusSource]:
    """Return the sources in manifest order. Raise ValueError on anything doubtful."""
    with path.open("rb") as file:
        data = tomllib.load(file)
    entries = data.get("source")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: no [[source]] entries")
    sources = [parse_source(entry, f"{path}: source {n}") for n, entry in enumerate(entries, 1)]

    seen: set[str] = set()
    for source in sources:
        # Windows treats "A.pdf" and "a.pdf" as the same file.
        if source.filename.lower() in seen:
            raise ValueError(f"{path}: filename {source.filename!r} is listed more than once")
        seen.add(source.filename.lower())
    return sources


def parse_source(entry: object, where: str) -> CorpusSource:
    if not isinstance(entry, dict):
        raise ValueError(f"{where}: a source must be a [[source]] table")
    if missing := [name for name in FIELDS if name not in entry]:
        raise ValueError(f"{where}: missing {', '.join(missing)}")
    if unknown := sorted(set(entry) - set(FIELDS)):
        raise ValueError(f"{where}: unknown field {', '.join(unknown)}")
    for name in FIELDS:
        if not isinstance(entry[name], str) or not entry[name].strip():
            raise ValueError(f"{where}: {name} must be a non-empty string")

    if not PLAIN_NAME.fullmatch(entry["filename"]):
        raise ValueError(f"{where}: filename {entry['filename']!r} must be a plain file name")
    if not entry["url"].startswith("https://"):
        raise ValueError(f"{where}: url must start with https://")
    sha256 = entry["sha256"].lower()
    if not SHA256_HEX.fullmatch(sha256):
        raise ValueError(f"{where}: sha256 must be 64 hexadecimal characters")
    return CorpusSource(**(entry | {"sha256": sha256}))
