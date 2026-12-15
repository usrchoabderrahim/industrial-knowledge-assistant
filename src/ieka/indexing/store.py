"""Build the chunks of the whole corpus once, and keep them in one file.

Reading a 316-page PDF takes seconds, so searching must not do it again: `ieka index` writes
every chunk to a JSON Lines file and the search commands read that file back. One chunk per
line keeps the file diffable and lets a later feature embed only the ids it has not seen.
"""

import json
from dataclasses import asdict
from pathlib import Path

from ieka.contracts import Chunk
from ieka.indexing.chunks import chunk_document
from ieka.ingestion.discover import discover_files
from ieka.ingestion.pdf import read_outline, read_pages
from ieka.ingestion.sections import choose_sections

DEFAULT_INDEX = Path("data/index/chunks.jsonl")


def build_chunks(root: Path) -> list[Chunk]:
    """Every PDF under `root`, in path order, cut into chunks."""
    chunks: list[Chunk] = []
    for source in discover_files(root, ["pdf"]):
        pages = read_pages(source.path)
        sections, _ = choose_sections(pages, read_outline(source.path))
        chunks.extend(chunk_document(source.path.name, pages, sections))
    return chunks


def write_chunks(path: Path, chunks: list[Chunk]) -> None:
    """Replace the file as a whole: a failed run leaves the previous index in place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.part")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        for chunk in chunks:
            file.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    temporary.replace(path)


def read_chunks(path: Path) -> list[Chunk]:
    if not path.is_file():
        raise FileNotFoundError(f"no index at {path}: run `ieka index` first")
    chunks: list[Chunk] = []
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            try:
                chunks.append(Chunk(**json.loads(line)))
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}, line {number}: not a chunk ({error})") from error
    return chunks
