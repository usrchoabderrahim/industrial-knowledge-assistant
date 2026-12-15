import pytest

from ieka.contracts import Chunk
from ieka.indexing.store import build_chunks, read_chunks, write_chunks


def test_chunks_survive_a_round_trip_including_non_ascii_text(tmp_path):
    chunks = [
        Chunk("a1", "doc.pdf", "PUMPS", 3, 4, "pression � élevée — 25 °C"),
        Chunk("b2", "doc.pdf", "", 5, 5, "text"),
    ]
    path = tmp_path / "index" / "chunks.jsonl"

    write_chunks(path, chunks)

    assert read_chunks(path) == chunks


def test_reading_a_missing_index_says_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="ieka index"):
        read_chunks(tmp_path / "chunks.jsonl")


def test_a_corrupt_line_names_its_line_number(tmp_path):
    path = tmp_path / "chunks.jsonl"
    path.write_text('{"not": "a chunk"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="line 1"):
        read_chunks(path)


def test_build_chunks_reads_every_pdf_under_a_folder_and_ignores_other_files(tmp_path, make_pdf):
    make_pdf([["PUMPS", "Pumps move fluid."]], name="a.pdf")
    make_pdf([["VALVES", "Valves stop fluid."]], name="b.pdf")
    (tmp_path / "ai4i2020.zip").write_bytes(b"not a document")

    chunks = build_chunks(tmp_path)

    assert sorted({chunk.document for chunk in chunks}) == ["a.pdf", "b.pdf"]
    assert all(chunk.text for chunk in chunks)


def test_build_chunks_is_deterministic(tmp_path, make_pdf):
    make_pdf([["PUMPS", "Pumps move fluid.", "VALVES", "Valves stop it."]], name="a.pdf")

    assert build_chunks(tmp_path) == build_chunks(tmp_path)
