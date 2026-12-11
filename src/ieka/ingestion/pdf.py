"""Read the text of a PDF, page by page. The only module that knows about pypdf."""

from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from ieka.contracts import Page


def clean(text: str) -> str:
    """Unify line endings and drop the trailing spaces pypdf leaves at the end of lines."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(line.rstrip() for line in lines).strip("\n")


def open_pdf(path: Path) -> PdfReader:
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"{path}: not a PDF")
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    try:
        return PdfReader(path)
    except PyPdfError as error:
        raise ValueError(f"{path}: unreadable PDF ({error})") from error


def read_page(path: Path, number: int) -> tuple[Page, int]:
    """The page at 1-based `number`, and the file's page count. ValueError if out of range."""
    reader = open_pdf(path)
    if not 1 <= number <= len(reader.pages):
        raise ValueError(f"{path}: page {number} does not exist, it has {len(reader.pages)}")
    return extract(reader, number, path), len(reader.pages)


def read_pages(path: Path) -> list[Page]:
    """Every page, in order. A page without text (a scan, a blank page) has text ""."""
    reader = open_pdf(path)
    return [extract(reader, number, path) for number in range(1, len(reader.pages) + 1)]


def extract(reader: PdfReader, number: int, path: Path) -> Page:
    try:
        text = reader.pages[number - 1].extract_text() or ""
    except PyPdfError as error:
        raise ValueError(f"{path}: page {number} is unreadable ({error})") from error
    return Page(number=number, text=clean(text))
