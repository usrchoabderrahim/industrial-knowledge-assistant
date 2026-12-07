from pathlib import Path

import pytest

from ieka.contracts import CorpusSource
from ieka.ingestion.manifest import load_manifest

DIGEST = "a" * 64


def entry(**overrides: str) -> str:
    fields = {
        "filename": "manual.pdf",
        "url": "https://example.org/manual.pdf",
        "sha256": DIGEST,
        "license": "Public domain",
        "source_page": "https://example.org/manual",
    } | overrides
    return "[[source]]\n" + "".join(f"{key} = '{value}'\n" for key, value in fields.items())


def write(folder: Path, text: str) -> Path:
    path = folder / "manifest.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_reads_every_source_in_order(tmp_path):
    path = write(tmp_path, entry() + entry(filename="data.zip"))

    first, second = load_manifest(path)

    assert first == CorpusSource(
        filename="manual.pdf",
        url="https://example.org/manual.pdf",
        sha256=DIGEST,
        license="Public domain",
        source_page="https://example.org/manual",
    )
    assert second.filename == "data.zip"


def test_checksum_is_lowercased(tmp_path):
    [source] = load_manifest(write(tmp_path, entry(sha256="A" * 64)))
    assert source.sha256 == DIGEST


@pytest.mark.parametrize(
    "filename",
    ["../escape.pdf", "sub/a.pdf", "sub\\a.pdf", "/etc/passwd", "C:a.pdf", ".hidden", "..", "a."],
)
def test_rejects_a_filename_that_is_not_a_plain_name(tmp_path, filename):
    with pytest.raises(ValueError, match="filename"):
        load_manifest(write(tmp_path, entry(filename=filename)))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("url", "http://example.org/manual.pdf"),
        ("url", "file:///etc/passwd"),
        ("sha256", "abc"),
        ("sha256", "g" * 64),
        ("license", "   "),
    ],
)
def test_rejects_an_invalid_value(tmp_path, field, value):
    with pytest.raises(ValueError, match=field):
        load_manifest(write(tmp_path, entry(**{field: value})))


def test_rejects_a_missing_field(tmp_path):
    text = entry().replace("license = 'Public domain'\n", "")
    with pytest.raises(ValueError, match="license"):
        load_manifest(write(tmp_path, text))


def test_rejects_an_unknown_field(tmp_path):
    with pytest.raises(ValueError, match="sha265"):
        load_manifest(write(tmp_path, entry() + "sha265 = 'typo'\n"))


def test_rejects_two_sources_with_the_same_filename(tmp_path):
    with pytest.raises(ValueError, match="more than once"):
        load_manifest(write(tmp_path, entry() + entry(filename="MANUAL.pdf")))


@pytest.mark.parametrize("text", ["", "source = 'nope'\n", "source = [1]\n"])
def test_rejects_a_manifest_without_sources(tmp_path, text):
    with pytest.raises(ValueError, match="source"):
        load_manifest(write(tmp_path, text))


def test_missing_manifest_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "nope.toml")


def test_the_committed_manifest_is_valid():
    manifest = Path(__file__).parents[2] / "data" / "manifest.toml"

    sources = load_manifest(manifest)

    assert "NIST.SP.800-82r3.pdf" in [source.filename for source in sources]
