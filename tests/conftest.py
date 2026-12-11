"""Small real PDFs for the tests: the corpus in data/raw is never available in CI."""

from collections.abc import Sequence
from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

Outline = Sequence[tuple[str, int, int]]
"""(title, 1-based page, level), level 1 being the top."""


def escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_pdf(path: Path, pages: Sequence[Sequence[str]], outline: Outline = ()) -> Path:
    """One PDF page per entry of `pages`, one text line per string, in Helvetica."""
    writer = PdfWriter()
    helvetica = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
            NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
        }
    )
    for lines in pages:
        page = writer.add_blank_page(612, 792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): helvetica})}
        )
        operators = ["BT", "/F1 11 Tf", "14 TL", "72 740 Td"]
        operators += [f"({escape(line)}) Tj T*" for line in lines]
        operators.append("ET")
        content = DecodedStreamObject()
        content.set_data("\n".join(operators).encode("cp1252"))
        page.replace_contents(content)

    parents: dict[int, object] = {}
    for title, page_number, level in outline:
        item = writer.add_outline_item(
            title=title, page_number=page_number - 1, parent=parents.get(level - 1)
        )
        parents[level] = item
    with path.open("wb") as file:
        writer.write(file)
    return path


@pytest.fixture
def make_pdf(tmp_path):
    def make(pages: Sequence[Sequence[str]], outline: Outline = (), name: str = "doc.pdf") -> Path:
        return write_pdf(tmp_path / name, pages, outline)

    return make
