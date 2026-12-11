import itertools

import pytest

from ieka.contracts import Page, Section
from ieka.indexing.chunks import chunk_document, chunk_id, windows


def pages_of(*pages: list[str]) -> list[Page]:
    return [Page(number, "\n".join(lines)) for number, lines in enumerate(pages, 1)]


def sentence(n: int, words: int = 10) -> str:
    return " ".join(f"w{n}_{i}" for i in range(words - 1)) + f" end{n}."


def test_a_chunk_never_spans_two_sections():
    pages = pages_of(["PUMPS", "Pumps move fluid."], ["VALVES", "Valves stop fluid."])
    sections = [Section("PUMPS", 1, 1, 0), Section("VALVES", 1, 2, 0)]

    chunks = chunk_document("doc.pdf", pages, sections, max_words=100, overlap=10)

    assert [(c.section, c.text) for c in chunks] == [
        ("PUMPS", "PUMPS Pumps move fluid."),
        ("VALVES", "VALVES Valves stop fluid."),
    ]


def test_a_section_cut_mid_page_starts_at_its_heading_line():
    pages = pages_of(["PUMPS", "Pumps move fluid.", "VALVES", "Valves stop it."])
    sections = [Section("PUMPS", 1, 1, 0), Section("VALVES", 1, 1, 2)]

    chunks = chunk_document("doc.pdf", pages, sections)

    assert [c.text for c in chunks] == ["PUMPS Pumps move fluid.", "VALVES Valves stop it."]


def test_pages_are_kept_when_a_chunk_runs_onto_the_next_page():
    pages = pages_of(["PUMPS", "Pumps move", "fluid."], ["They need power."])

    [chunk] = chunk_document("doc.pdf", pages, [Section("PUMPS", 1, 1, 0)])

    assert (chunk.page_start, chunk.page_end) == (1, 2)
    assert chunk.text == "PUMPS Pumps move fluid. They need power."


def test_text_before_the_first_heading_has_an_empty_section():
    pages = pages_of(["JANUARY 1993", "PUMPS", "Text."])

    chunks = chunk_document("doc.pdf", pages, [Section("PUMPS", 1, 1, 1)])

    assert [(c.section, c.text) for c in chunks] == [("", "JANUARY 1993"), ("PUMPS", "PUMPS Text.")]


def test_a_section_with_only_its_heading_gives_no_chunk():
    pages = pages_of(["OT Overview", "2.1. Evolution of OT", "History."])
    sections = [Section("2. OT Overview", 1, 1, 0), Section("2.1. Evolution of OT", 2, 1, 1)]

    chunks = chunk_document("doc.pdf", pages, sections)

    assert [c.section for c in chunks] == ["2.1. Evolution of OT"]


def test_running_headers_and_contents_pages_are_left_out():
    header = "Pumps DOE-HDBK-1018 MECHANICAL SCIENCE"
    contents = ["CONTENTS", "PUMPS .......... 1", "VALVES ......... 2", "FANS ........... 3"]
    pages = pages_of(
        contents, [header, "PUMPS", "Text one."], [header, "Text two."], [header, "Text three."]
    )

    chunks = chunk_document("doc.pdf", pages, [Section("PUMPS", 1, 2, 1)])

    assert [c.text for c in chunks] == ["PUMPS Text one. Text two. Text three."]


def test_a_word_hyphenated_at_the_end_of_a_line_is_joined():
    pages = pages_of(["TOPOLOGIES", "Point-", "to-point links are simple."])

    [chunk] = chunk_document("doc.pdf", pages, [Section("TOPOLOGIES", 1, 1, 0)])

    assert chunk.text == "TOPOLOGIES Point-to-point links are simple."


def test_long_sections_overlap_and_end_at_sentences():
    text = " ".join(sentence(n) for n in range(10))  # 100 words, 10 sentences
    pages = pages_of(["LONG", text])

    chunks = chunk_document("doc.pdf", pages, [Section("LONG", 1, 1, 0)], max_words=35, overlap=5)

    words = [c.text.split() for c in chunks]
    assert all(len(w) <= 35 for w in words)
    assert all(w[-1].endswith(".") for w in words)
    assert all(a[-5:] == b[:5] for a, b in itertools.pairwise(words))
    assert words[-1][-1] == "end9."


def test_windows_cover_every_word_with_the_given_overlap():
    assert windows(10, 4, 1, [False] * 10) == [range(0, 4), range(3, 7), range(6, 10)]
    assert windows(3, 4, 1, [False] * 3) == [range(0, 3)]
    assert windows(0, 4, 1, []) == []


def test_ids_depend_on_content_not_on_order():
    pages = pages_of(["PUMPS", "Pumps move fluid."])
    sections = [Section("PUMPS", 1, 1, 0)]
    first = chunk_document("doc.pdf", pages, sections)
    again = chunk_document("doc.pdf", pages, sections)
    edited = chunk_document("doc.pdf", pages_of(["PUMPS", "Pumps move water."]), sections)

    assert first[0].id == again[0].id
    assert first[0].id != edited[0].id
    assert first[0].id == chunk_id("doc.pdf", "PUMPS", "PUMPS  Pumps move fluid.")


def test_the_same_passage_twice_gets_two_ids():
    pages = pages_of(["WARNING", "Do not open."], ["WARNING", "Do not open."])
    sections = [Section("WARNING", 1, 1, 0), Section("WARNING", 1, 2, 0)]

    chunks = chunk_document("doc.pdf", pages, sections)

    assert chunks[0].text == chunks[1].text
    assert chunks[0].id != chunks[1].id


@pytest.mark.parametrize(("max_words", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_impossible_sizes_are_refused(max_words, overlap):
    with pytest.raises(ValueError, match="max_words"):
        chunk_document("doc.pdf", [], [], max_words=max_words, overlap=overlap)
