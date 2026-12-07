"""No test here touches the network: `fetch_source` takes the function that opens a URL."""

import hashlib
import http.client
import io
import os

import pytest

from ieka.contracts import CorpusSource
from ieka.ingestion.fetch import FetchError, fetch_source

CONTENT = b"pump maintenance manual" * 10_000


def source_for(content: bytes = CONTENT) -> CorpusSource:
    return CorpusSource(
        filename="manual.pdf",
        url="https://example.org/manual.pdf",
        sha256=hashlib.sha256(content).hexdigest(),
        license="Public domain",
        source_page="https://example.org/manual",
    )


def serving(content: bytes):
    return lambda url: io.BytesIO(content)


def no_network(url: str):
    raise AssertionError(f"the network must not be used, but {url} was opened")


class DropsHalfway(io.BytesIO):
    def read(self, size=-1):
        if self.tell() > 0:
            raise http.client.IncompleteRead(b"")
        return super().read(size)


def names(folder) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def test_downloads_a_missing_file(tmp_path):
    dest = tmp_path / "data" / "raw"

    assert fetch_source(source_for(), dest, serving(CONTENT)) is True

    assert (dest / "manual.pdf").read_bytes() == CONTENT
    assert names(dest) == ["manual.pdf"]


def test_a_verified_file_is_not_downloaded_again(tmp_path):
    (tmp_path / "manual.pdf").write_bytes(CONTENT)

    assert fetch_source(source_for(), tmp_path, no_network) is False


def test_a_damaged_file_is_replaced(tmp_path):
    (tmp_path / "manual.pdf").write_bytes(CONTENT[:100])

    assert fetch_source(source_for(), tmp_path, serving(CONTENT)) is True

    assert (tmp_path / "manual.pdf").read_bytes() == CONTENT


def test_wrong_bytes_never_reach_the_final_name(tmp_path):
    with pytest.raises(FetchError, match="checksum"):
        fetch_source(source_for(), tmp_path, serving(b"<html>Sign in</html>"))

    assert names(tmp_path) == []


def test_a_failed_download_keeps_the_previous_file(tmp_path):
    (tmp_path / "manual.pdf").write_bytes(b"previous version")

    with pytest.raises(FetchError, match=r"manual\.pdf"):
        fetch_source(source_for(), tmp_path, lambda url: DropsHalfway(CONTENT))

    assert (tmp_path / "manual.pdf").read_bytes() == b"previous version"
    assert names(tmp_path) == ["manual.pdf"]


def test_a_network_error_is_reported_with_the_file_name(tmp_path):
    def refused(url: str):
        raise ConnectionRefusedError("connection refused")

    with pytest.raises(FetchError, match=r"manual\.pdf.*connection refused"):
        fetch_source(source_for(), tmp_path, refused)

    assert names(tmp_path) == []


def test_an_interrupted_download_leaves_nothing_behind(tmp_path):
    def interrupted(url: str):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        fetch_source(source_for(), tmp_path, interrupted)

    assert names(tmp_path) == []


def test_a_destination_that_is_a_file_is_reported(tmp_path):
    (tmp_path / "raw").write_bytes(b"")

    with pytest.raises(FetchError):
        fetch_source(source_for(), tmp_path / "raw", serving(CONTENT))


@pytest.mark.skipif(os.name == "nt", reason="Windows has no POSIX permission bits")
def test_downloaded_files_are_readable_by_others(tmp_path):
    fetch_source(source_for(), tmp_path, serving(CONTENT))

    assert (tmp_path / "manual.pdf").stat().st_mode & 0o777 == 0o644
