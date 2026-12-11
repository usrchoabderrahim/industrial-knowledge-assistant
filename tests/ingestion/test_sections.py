from ieka.contracts import Page, Section
from ieka.ingestion.sections import (
    boilerplate,
    detect_sections,
    edge_key,
    find_sections,
    is_caps,
    is_contents_page,
    locate,
)


def pages_of(*pages: list[str]) -> list[Page]:
    return [Page(number, "\n".join(lines)) for number, lines in enumerate(pages, 1)]


def titles(sections: list[Section]) -> list[str]:
    return [section.title for section in sections]


# The outline


def test_the_outline_is_used_when_the_pdf_has_one(make_pdf):
    path = make_pdf(
        [["Cover"], ["Intro text", "2.1. Pumps", "Pumps move fluid."], ["2.2. Valves"]],
        outline=[("1. Introduction", 1, 1), ("2.1. Pumps", 2, 2), ("2.2. Valves", 3, 2)],
    )

    sections, origin = find_sections(path)

    assert origin == "outline"
    assert sections == [
        Section("1. Introduction", level=1, page=1, line=0),
        Section("2.1. Pumps", level=2, page=2, line=1),
        Section("2.2. Valves", level=2, page=3, line=0),
    ]


def test_an_outline_heading_is_found_even_when_its_number_was_not_extracted(make_pdf):
    path = make_pdf(
        [["Header", "Purpose and Scope", "Text."], ["b"], ["c"]],
        outline=[("1.1. Purpose and Scope", 1, 2), ("B", 2, 1), ("C", 3, 1)],
    )

    sections, _ = find_sections(path)

    assert sections[0].line == 1


def test_an_outline_of_one_bookmark_is_ignored(make_pdf):
    path = make_pdf(
        [["ABSTRACT", "Text."], ["THERMOCOUPLES", "A thermocouple is made of two metals."]],
        outline=[("ABSTRACT", 1, 1)],
    )

    sections, origin = find_sections(path)

    assert origin == "text"
    assert titles(sections) == ["ABSTRACT", "THERMOCOUPLES"]


# Numbered headings


def test_numbered_headings_and_their_levels():
    pages = pages_of(
        ["2.1. Evolution of OT", "Text about history."],
        ["2.3.1. OT System Design Considerations", "More text."],
        ["F.7.9. Maintenance Controls", "Appendix text."],
    )

    sections = detect_sections(pages)

    assert [(s.title, s.level, s.page, s.line) for s in sections] == [
        ("2.1. Evolution of OT", 2, 1, 0),
        ("2.3.1. OT System Design Considerations", 3, 2, 0),
        ("F.7.9. Maintenance Controls", 3, 3, 0),
    ]


def test_a_number_going_backwards_is_a_reference_not_a_heading():
    pages = pages_of(
        ["3.1. Pumps", "x"], ["3.2. Valves", "2.1. Evolution of OT", "x"], ["3.3. Fans"]
    )

    assert titles(detect_sections(pages)) == ["3.1. Pumps", "3.2. Valves", "3.3. Fans"]


def test_numbered_sentences_and_table_rows_are_not_headings():
    pages = pages_of(
        ["1.1. Pumps", "1.7 DESCRIBE how the governor on a diesel engine controls engine"],
        ["3. To boil a liquid by means of a hotter fluid", "70 BTU", "1.2. Valves"],
        ["1.3. Fans", "1.4. Reading the table on page 12."],
    )

    assert titles(detect_sections(pages)) == ["1.1. Pumps", "1.2. Valves", "1.3. Fans"]


# Headings in capitals


def test_capital_headings_when_there_are_no_numbered_ones():
    pages = pages_of(
        ["RESISTANCE TEMPERATURE DETECTORS (RTDs)", "The resistance of metals changes."],
        ["Text continues here.", "THERMOCOUPLES", "Two metals."],
    )

    sections = detect_sections(pages)

    assert [(s.title, s.page, s.line) for s in sections] == [
        ("RESISTANCE TEMPERATURE DETECTORS (RTDs)", 1, 0),
        ("THERMOCOUPLES", 2, 1),
    ]


def test_a_heading_wrapped_on_two_lines_is_one_heading():
    pages = pages_of(["x", "PROPORTIONAL-INTEGRAL-DERIVATIVE", "CONTROL SYSTEMS", "Text."])

    sections = detect_sections(pages)

    assert titles(sections) == ["PROPORTIONAL-INTEGRAL-DERIVATIVE CONTROL SYSTEMS"]
    assert sections[0].line == 1


def test_is_caps_rejects_what_only_looks_like_a_heading():
    assert is_caps("GEIGER-MÜLLER DETECTOR")
    assert is_caps("RESET (INTEGRAL) CONTROL SYSTEMS")
    assert not is_caps("NPSHA ≥ NPSHR")  # an equation
    assert not is_caps("Q  3.8x 105  BTU")  # mostly numbers
    assert not is_caps("a. RTD")  # a list item
    assert not is_caps("Pumps DOE-HDBK-1018/1-93 TABLE OF CONTENTS")  # a mixed header
    assert not is_caps("NONE")


def test_a_continued_heading_is_not_a_new_section():
    pages = pages_of(["ENABLING OBJECTIVES", "x"], ["y", "ENABLING OBJECTIVES (Cont.)", "z"])

    assert titles(detect_sections(pages)) == ["ENABLING OBJECTIVES"]


# Boilerplate and contents pages


def test_running_headers_are_ignored_even_when_their_halves_swap():
    pages = pages_of(
        ["Temperature Detectors THERMOCOUPLES", "THERMOCOUPLES", "Text.", "IC-01 Page 1 Rev. 0"],
        ["THERMOCOUPLES Temperature Detectors", "Text.", "Rev. 0 Page 2 IC-01"],
        ["Temperature Detectors THERMOCOUPLES", "Text.", "IC-01 Page 3 Rev. 0"],
    )

    sections = detect_sections(pages)

    assert [(s.title, s.page, s.line) for s in sections] == [("THERMOCOUPLES", 1, 1)]


def test_edge_key_ignores_order_numbers_and_roman_folios():
    assert edge_key("IC-01 Page 2 Rev. 0") == edge_key("Rev. 0 Page vi IC-01")
    assert edge_key("13") == ()


def test_bare_page_numbers_are_boilerplate():
    pages = pages_of(["12", "Text"], ["Other text", "xiv"])

    assert {(1, 0), (2, 1)} <= boilerplate(pages)


def test_a_table_of_contents_is_not_read_as_headings():
    contents = [
        "Table of Contents",
        "2.1. Evolution of OT ........................ 8",
        "2.2. OT-Based Systems ........................ 9",
        "2.3. OT System Operation, Architectures, and Components",
        "and More .................................... 10",
    ]
    pages = pages_of(
        contents, ["2.1. Evolution of OT", "x"], ["2.2. OT-Based Systems", "2.3. Fans"]
    )

    assert is_contents_page(pages[0])
    assert titles(detect_sections(pages)) == [
        "2.1. Evolution of OT",
        "2.2. OT-Based Systems",
        "2.3. Fans",
    ]


def test_an_outline_heading_is_found_when_pypdf_split_a_word():
    assert (
        locate("6.1.5. Supply Chain Risk Management", ["Header", "6.1.5. S upply Chain Risk"]) == 1
    )
