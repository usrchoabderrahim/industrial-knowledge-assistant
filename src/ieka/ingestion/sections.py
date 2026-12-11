"""Find where each section of a document starts.

Two sources, best first:
1. the PDF outline (bookmarks), written by the publisher: exact when it exists;
2. headings detected in the text, for PDFs without a usable outline.

Detection is a set of rules (regexes and filters), so every false positive can be traced to
the rule that let it through. Running headers and footers are removed before looking for
headings, because they repeat a heading's words on every page of its section.
"""

import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from ieka.contracts import Page, Section
from ieka.ingestion.pdf import read_outline, read_pages

MIN_OUTLINE_ENTRIES = 3
"""Fewer bookmarks than this is not an outline: the DOE handbooks have one, "ABSTRACT"."""

EDGE_LINES = 2
"""Running headers and footers live in the first and last lines of a page."""
MIN_REPEATS = 3
"""A line at the edge of this many pages, or more, is a running header or footer."""

ROMAN = re.compile(r"[ivxlcdm]+")
NUMBERED = re.compile(r"((?:[A-Z]\.)?\d{1,2}(?:\.\d{1,2}){0,3})\.?\s+(\S.*)")
LEADERS = re.compile(r"\.{4,}|(?:\. ){4,}")
ENDS_WITH_PAGE_NUMBER = re.compile(r"\s(?:\d{1,4}|[ivxlc]{1,6})$")
CAPTION = re.compile(r"(?:figure|fig\.|table)\s", re.IGNORECASE)
SYMBOL = re.compile(r"[^\w\s,&()'/.:-]")
"""Math and arrows ("NPSHA ≥ NPSHR", "∆E") belong to equations, not headings."""
LIST_ITEM = re.compile(r"[a-z0-9]\.\s|\(")
NOT_HEADINGS = frozenset({"NONE", "N/A", "NOTE", "NOTES"})
MAX_WRAPPED_LINES = 3
CONTENTS_SHARE = 0.3
MAX_TITLE_CHARS = 90
MAX_TITLE_WORDS = 12


def find_sections(path: Path) -> tuple[list[Section], str]:
    """The sections of a PDF, and where they came from: "outline" or "text"."""
    return choose_sections(read_pages(path), read_outline(path))


def choose_sections(
    pages: Sequence[Page], outline: Sequence[tuple[str, int, int]]
) -> tuple[list[Section], str]:
    """The outline if it has enough entries, else headings detected in `pages`."""
    if len(outline) >= MIN_OUTLINE_ENTRIES:
        return from_outline(outline, pages), "outline"
    return detect_sections(pages), "text"


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def from_outline(outline: Sequence[tuple[str, int, int]], pages: Sequence[Page]) -> list[Section]:
    """Bookmarks give the page only. The heading's line is found by matching its text."""
    by_number = {page.number: page for page in pages}
    sections = []
    for title, level, number in outline:
        page = by_number.get(number)
        line = locate(title, page.text.splitlines()) if page else 0
        sections.append(Section(title=title, level=level, page=number, line=line))
    return sections


def locate(title: str, lines: Sequence[str]) -> int:
    """First line that starts the title. Numbers and spaces are ignored: pypdf may drop
    "2.1." and split a word ("S upply Chain Risk Management").
    """
    wanted = compact(NUMBERED.sub(r"\2", title))
    for index, line in enumerate(lines):
        text = compact(NUMBERED.sub(r"\2", line.strip()))
        if len(text) >= 3 and (wanted.startswith(text) or text.startswith(wanted)):
            return index
    return 0


def compact(text: str) -> str:
    return "".join(text.lower().split())


def edge_key(line: str) -> tuple[str, ...]:
    """The words of a header line, sorted, without numbers: DOE handbooks swap the order of
    the two halves of their header on odd and even pages, and every page has its own number.
    """
    words = re.findall(r"[a-z]+", line.lower())
    return tuple(sorted(word for word in words if not ROMAN.fullmatch(word)))


def boilerplate(pages: Sequence[Page]) -> set[tuple[int, int]]:
    """(page, line) of every running header, footer and bare page number."""
    edges: dict[tuple[int, int], tuple[str, ...]] = {}
    for page in pages:
        lines = page.text.splitlines()
        for index in {*range(min(EDGE_LINES, len(lines))), *range(len(lines))[-EDGE_LINES:]}:
            edges[(page.number, index)] = edge_key(lines[index])
    pages_per_key = Counter(key for _, key in {(number, key) for (number, _), key in edges.items()})
    return {spot for spot, key in edges.items() if not key or pages_per_key[key] >= MIN_REPEATS}


def looks_like_title(text: str) -> bool:
    words = text.split()
    return (
        0 < len(text) <= MAX_TITLE_CHARS
        and len(words) <= MAX_TITLE_WORDS
        and not LEADERS.search(text)
        and not ENDS_WITH_PAGE_NUMBER.search(text)
        and not CAPTION.match(text)
        and "(cont" not in text.lower()
        and text[-1] not in ".;:"
    )


def is_caps(text: str) -> bool:
    """Every word in capitals, outside parentheses: "RESISTANCE TEMPERATURE DETECTORS (RTDs)".

    Mostly letters, so that "Q  3.8x 105  BTU", an equation, is not a heading.
    """
    bare = re.sub(r"\([^)]*\)", "", text)
    words = re.findall(r"[^\W\d_]{2,}", bare)
    letters = sum(char.isalpha() for char in bare)
    visible = sum(not char.isspace() for char in bare)
    return (
        any(len(word) >= 3 for word in words)
        and all(word.isupper() for word in words)
        and letters > 0.7 * visible
        and not SYMBOL.search(text)
        and not LIST_ITEM.match(text)
        and text.strip() not in NOT_HEADINGS
    )


def is_title_case(text: str) -> bool:
    """Most long words capitalized. A numbered sentence is not a heading: the DOE learning
    objectives read "1.7 DESCRIBE how the mechanical-hydraulic governor ... controls".
    """
    words = [word for word in re.findall(r"[A-Za-z][\w-]*", text) if len(word) >= 4]
    capitalized = sum(word[0].isupper() for word in words)
    return text[0].isupper() and capitalized >= 0.6 * len(words)


def numbered_heading(text: str) -> tuple[tuple[int, ...], str] | None:
    """("2.3.1", "SCADA Systems") for "2.3.1. SCADA Systems", else None."""
    match = NUMBERED.fullmatch(text)
    if not match or not looks_like_title(text) or text.endswith(","):
        return None
    number, title = match.groups()
    # "70  BTU" is a table row: a section number has a dot, "2." or "2.1".
    if "." not in text[: len(number) + 1] or not is_title_case(title):
        return None
    # "F.7.9" sorts after every numbered chapter: appendices come last.
    prefix = (100 + ord(number[0]),) if number[0].isalpha() else ()
    digits = number[2:] if number[0].isalpha() else number
    return prefix + tuple(int(part) for part in digits.split(".")), title


def is_contents_page(page: Page) -> bool:
    """A table of contents or a list of figures: many lines end in dot leaders. Its entries
    look exactly like headings, and a long one wraps and loses its leaders.
    """
    lines = [line for line in page.text.splitlines() if line.strip()]
    leaders = sum(1 for line in lines if LEADERS.search(line))
    return leaders >= 3 and leaders >= CONTENTS_SHARE * len(lines)


def detect_sections(pages: Sequence[Page]) -> list[Section]:
    """Numbered headings if the document has at least three, else headings in capitals."""
    skip = boilerplate(pages)
    candidates = [
        (page.number, index, line.strip())
        for page in pages
        if not is_contents_page(page)
        for index, line in enumerate(page.text.splitlines())
        if (page.number, index) not in skip and line.strip()
    ]
    numbered = detect_numbered(candidates)
    return numbered if len(numbered) >= MIN_OUTLINE_ENTRIES else detect_caps(candidates)


def detect_numbered(candidates: Sequence[tuple[int, int, str]]) -> list[Section]:
    sections: list[Section] = []
    last: tuple[int, ...] = ()
    for number, index, text in candidates:
        heading = numbered_heading(text)
        # Numbers only go up: "3.2 Pumps" after 4.1 is a cross-reference or a list item.
        if heading is None or heading[0] <= last:
            continue
        last = heading[0]
        # "2.3.1" is level 3, and so is "F.7.9": the appendix letter counts as a level.
        sections.append(Section(title=text, level=len(heading[0]), page=number, line=index))
    return sections


def detect_caps(candidates: Sequence[tuple[int, int, str]]) -> list[Section]:
    sections: list[Section] = []
    position = 0
    while position < len(candidates):
        number, start, text = candidates[position]
        position += 1
        if not is_caps(text):
            continue
        # A long heading wraps onto the next lines: "PROPORTIONAL-INTEGRAL-DERIVATIVE" /
        # "CONTROL SYSTEMS". Capitals on consecutive lines are read as one heading.
        end = start
        while position < len(candidates) and end - start + 1 < MAX_WRAPPED_LINES:
            next_number, next_index, next_text = candidates[position]
            if next_number != number or next_index != end + 1 or not is_caps(next_text):
                break
            text, end = f"{text} {next_text}", next_index
            position += 1
        if looks_like_title(text) and not text.endswith(","):
            sections.append(Section(title=text, level=1, page=number, line=start))
    return dedupe(sections)


def dedupe(sections: list[Section]) -> list[Section]:
    """The same heading twice in a row is one section that restates its title."""
    kept: list[Section] = []
    for section in sections:
        if kept and normalize(kept[-1].title) == normalize(section.title):
            continue
        kept.append(section)
    return kept
