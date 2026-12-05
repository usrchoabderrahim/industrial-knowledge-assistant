from pathlib import Path

import pytest

from ieka.ingestion.discover import discover_files


def make(root: Path, *relative_paths: str, content: bytes = b"x") -> None:
    for relative in relative_paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def relative_names(root: Path, extensions=None) -> list[str]:
    return [s.path.relative_to(root).as_posix() for s in discover_files(root, extensions)]


def test_finds_supported_files_in_nested_folders(tmp_path):
    make(tmp_path, "a.pdf", "sub/b.txt", "sub/deep/c.docx")
    assert relative_names(tmp_path) == ["a.pdf", "sub/b.txt", "sub/deep/c.docx"]


def test_ignores_unsupported_extensions(tmp_path):
    make(tmp_path, "a.pdf", "b.csv", "c.png", "no_extension")
    assert relative_names(tmp_path) == ["a.pdf"]


def test_extension_case_does_not_matter(tmp_path):
    make(tmp_path, "REPORT.PDF")
    [source] = discover_files(tmp_path)
    assert source.extension == ".pdf"


@pytest.mark.parametrize("given", [["PDF"], [".pdf"], ["pdf"], [" .Pdf "], ("pdf",)])
def test_extensions_argument_is_normalized(tmp_path, given):
    make(tmp_path, "a.pdf", "b.txt")
    assert relative_names(tmp_path, given) == ["a.pdf"]


def test_hidden_files_and_folders_are_skipped(tmp_path):
    make(tmp_path, ".git/x.pdf", ".hidden.pdf", "sub/.cache/y.pdf", "ok.pdf")
    assert relative_names(tmp_path) == ["ok.pdf"]


def test_order_is_sorted_by_relative_path(tmp_path):
    make(tmp_path, "z.pdf", "a.pdf", "m/b.pdf")
    assert relative_names(tmp_path) == ["a.pdf", "m/b.pdf", "z.pdf"]


def test_size_is_reported_in_bytes(tmp_path):
    make(tmp_path, "five.txt", content=b"12345")
    [source] = discover_files(tmp_path)
    assert source.size_bytes == 5


def test_folder_named_like_a_document_is_not_a_file(tmp_path):
    (tmp_path / "folder.pdf").mkdir()
    assert discover_files(tmp_path) == []


def test_empty_folder_gives_empty_list(tmp_path):
    assert discover_files(tmp_path) == []


def test_missing_folder_raises_with_its_name(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope"):
        discover_files(tmp_path / "nope")


def test_file_instead_of_folder_raises(tmp_path):
    make(tmp_path, "a.pdf")
    with pytest.raises(NotADirectoryError, match=r"a\.pdf"):
        discover_files(tmp_path / "a.pdf")


@pytest.mark.parametrize("given", [[], [""], ["pdf", "  "], ["."]])
def test_empty_extensions_are_rejected(tmp_path, given):
    with pytest.raises(ValueError):
        discover_files(tmp_path, given)


def test_import_has_no_side_effects(capsys):
    import importlib

    import ieka.ingestion.discover as module

    importlib.reload(module)
    assert capsys.readouterr() == ("", "")
