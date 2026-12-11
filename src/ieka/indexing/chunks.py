"""Cut a document into chunks that each stay inside one section.

A chunk is a window of words. Windows overlap, so a sentence cut at the end of one chunk
is whole at the start of the next, and a window prefers to end at the end of a sentence.
Each word remembers its page, so a chunk knows the pages it spans.
"""

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass

from ieka.contracts import Chunk, Page, Section
from ieka.ingestion.sections import boilerplate, is_contents_page

MAX_WORDS = 200
OVERLAP_WORDS = 40
SENTENCE_END = re.compile(r"[.!?:][\"')\]]*$")
EARLIEST_BREAK = 0.6
"""A window may end early, at a sentence end, but not before 60% of its length."""


@dataclass(frozen=True)
class Span:
    """The text of one section, as (word, page) pairs."""

    title: str
    words: list[tuple[str, int]]


def section_spans(pages: Sequence[Page], sections: Sequence[Section]) -> list[Span]:
    """Every line of the document, outside boilerplate and contents pages, under the section
    it belongs to. A line hyphenated at its end is joined to the next one.
    """
    starts = {(section.page, section.line): section.title for section in sections}
    skip = boilerplate(pages)
    spans = [Span(title="", words=[])]
    for page in pages:
        if is_contents_page(page):
            continue
        for index, line in enumerate(page.text.splitlines()):
            if (page.number, index) in starts:
                spans.append(Span(title=starts[(page.number, index)], words=[]))
            if (page.number, index) in skip or not line.strip():
                continue
            words = spans[-1].words
            tokens = line.split()
            if words and words[-1][0].endswith("-") and words[-1][1] == page.number:
                # "point-" + "to-point": one word, cut by the line break.
                words[-1] = (words[-1][0] + tokens.pop(0), page.number)
            words.extend((token, page.number) for token in tokens)
    return [span for span in spans if span.words]


def windows(count: int, max_words: int, overlap: int, ends: Sequence[bool]) -> list[range]:
    """[start, end) ranges covering `count` words, each at most `max_words` long."""
    ranges: list[range] = []
    start = 0
    while start < count:
        end = min(start + max_words, count)
        if end < count:
            earliest = start + int(max_words * EARLIEST_BREAK)
            end = next((i + 1 for i in range(end - 1, earliest - 1, -1) if ends[i]), end)
        ranges.append(range(start, end))
        if end == count:
            break
        start = max(end - overlap, start + 1)
    return ranges


def only_heading(span: Span) -> bool:
    """ "2. OT Overview" followed at once by "2.1. Evolution of OT": a section with a title
    and no text of its own. As a chunk it would match queries and say nothing.
    """
    text = "".join(word for word, _ in span.words).lower()
    return bool(span.title) and "".join(span.title.split()).lower().endswith(text)


def chunk_id(document: str, section: str, text: str) -> str:
    """Hash of what the chunk is, never of the order it was made in."""
    key = "\x1f".join((document, section, " ".join(text.split())))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def chunk_document(
    document: str,
    pages: Sequence[Page],
    sections: Sequence[Section],
    max_words: int = MAX_WORDS,
    overlap: int = OVERLAP_WORDS,
) -> list[Chunk]:
    if max_words < 1 or not 0 <= overlap < max_words:
        raise ValueError(
            f"need max_words >= 1 and 0 <= overlap < max_words, got {max_words}, {overlap}"
        )
    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for span in section_spans(pages, sections):
        if only_heading(span):
            continue
        ends = [bool(SENTENCE_END.search(word)) for word, _ in span.words]
        for window in windows(len(span.words), max_words, overlap, ends):
            words = span.words[window.start : window.stop]
            text = " ".join(word for word, _ in words)
            identifier = chunk_id(document, span.title, text)
            # The same passage twice in a section (a repeated warning) still needs two ids.
            seen[identifier] = seen.get(identifier, 0) + 1
            if seen[identifier] > 1:
                identifier = chunk_id(document, span.title, f"{text}\x1f{seen[identifier]}")
            chunks.append(
                Chunk(
                    id=identifier,
                    document=document,
                    section=span.title,
                    page_start=words[0][1],
                    page_end=words[-1][1],
                    text=text,
                )
            )
    return chunks
