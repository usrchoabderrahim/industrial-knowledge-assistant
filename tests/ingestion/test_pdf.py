import pytest

from ieka.ingestion.pdf import clean, read_page, read_pages


def test_pages_are_numbered_from_one_in_file_order(make_pdf):
    path = make_pdf([["Cover"], ["Pumps move fluid."], ["Valves stop it."]])

    pages = read_pages(path)

    assert [page.number for page in pages] == [1, 2, 3]
    assert pages[1].text == "Pumps move fluid."


def test_read_page_returns_one_page_and_the_count(make_pdf):
    path = make_pdf([["first"], ["second line one", "second line two"]])

    page, count = read_page(path, 2)

    assert page.number == 2
    assert page.text.splitlines() == ["second line one", "second line two"]
    assert count == 2


def test_text_outside_ascii_survives(make_pdf):
    path = make_pdf([["Température (°C) ± 0,5"]])

    assert read_pages(path)[0].text == "Température (°C) ± 0,5"


def test_a_page_without_text_is_empty_not_missing(make_pdf):
    path = make_pdf([["text"], []])

    assert read_pages(path)[1].text == ""


@pytest.mark.parametrize("number", [0, -1, 3])
def test_a_page_outside_the_file_is_refused(make_pdf, number):
    path = make_pdf([["one"], ["two"]])

    with pytest.raises(ValueError, match=f"page {number} does not exist, it has 2"):
        read_page(path, number)


def test_a_missing_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"nope\.pdf"):
        read_pages(tmp_path / "nope.pdf")


def test_a_file_that_is_not_a_pdf_is_refused(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="not a PDF"):
        read_pages(path)


def test_a_broken_pdf_is_a_value_error(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is not a pdf at all")

    with pytest.raises(ValueError, match="unreadable PDF"):
        read_pages(path)


def test_clean_unifies_line_endings_and_trailing_spaces():
    assert clean("\nA title  \r\nbody \rend \n\n") == "A title\nbody\nend"
