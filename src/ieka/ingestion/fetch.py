"""Download one source of the corpus, and keep it only if it matches its checksum."""

import hashlib
import http.client
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import IO

from ieka.contracts import CorpusSource

CHUNK_BYTES = 64 * 1024
TIMEOUT_SECONDS = 60

Opener = Callable[[str], IO[bytes]]


class FetchError(Exception):
    """A source could not be downloaded, or the bytes received were not the expected ones."""


def open_url(url: str) -> IO[bytes]:
    # A GET straight away: some servers (nvlpubs.nist.gov) answer 404 to a HEAD request.
    request = urllib.request.Request(url, headers={"User-Agent": "ieka"})
    return urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS)


def sha256_of(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch_source(source: CorpusSource, dest_dir: Path, opener: Opener | None = None) -> bool:
    """Make `dest_dir / source.filename` match the manifest. Return True if it was downloaded.

    A file that already matches is left alone, without touching the network. Bytes go to a
    temporary file first, so the final name only ever holds a complete, verified file.
    """
    target = dest_dir / source.filename
    partial: Path | None = None
    try:
        if target.is_file() and sha256_of(target) == source.sha256:
            return False
        dest_dir.mkdir(parents=True, exist_ok=True)
        # Same folder as the target, so the final rename never crosses a disk. The leading
        # dot keeps a leftover from a killed process out of `ieka discover`.
        with tempfile.NamedTemporaryFile(
            dir=dest_dir, prefix=f".{source.filename}.", suffix=".part", delete=False
        ) as out:
            partial = Path(out.name)
            digest = hashlib.sha256()
            with (opener or open_url)(source.url) as response:
                while chunk := response.read(CHUNK_BYTES):
                    digest.update(chunk)
                    out.write(chunk)
        if digest.hexdigest() != source.sha256:
            raise FetchError(
                f"{source.filename}: checksum mismatch, expected {source.sha256} "
                f"but received {digest.hexdigest()}"
            )
        partial.chmod(0o644)  # temporary files are created readable by their owner only
        partial.replace(target)
    except (OSError, http.client.HTTPException) as error:
        raise FetchError(f"{source.filename}: {error}") from error
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
    return True
