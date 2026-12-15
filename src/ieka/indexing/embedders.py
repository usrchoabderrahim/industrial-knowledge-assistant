"""Embedders: text in, vector out. Two implementations behind `contracts.Embedder`.

`HashEmbedder` is a stand-in that needs nothing installed: it spreads the words of a text over
a fixed number of dimensions, so texts that share words point the same way. It has no notion of
meaning, which makes it fit for tests and for trying the commands, never for judging results.
`SentenceTransformerEmbedder` is the real one, and the only code that imports the heavy
library, so everything else runs without it.
"""

import hashlib
import math
from collections.abc import Callable, Sequence

from ieka.contracts import Embedder
from ieka.retrieval.bm25 import tokenize

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
"""bge models are trained to see a question with this prefix, and a passage without it."""
DEFAULT_EMBEDDER = "bge"


class HashEmbedder:
    def __init__(self, dimension: int = 256) -> None:
        self.dimension = dimension
        self.name = f"hash-{dimension}"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in tokenize(text):
            # sha256, not hash(): Python's hash of a string changes between two runs.
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            slot = int.from_bytes(digest[:4], "big") % self.dimension
            vector[slot] += 1.0 if digest[4] & 1 else -1.0
        length = math.sqrt(sum(value * value for value in vector))
        return [value / length for value in vector] if length else vector


class SentenceTransformerEmbedder:
    """BGE small: 33 million parameters, 384 dimensions, 512 tokens, MIT license. Chunks are up
    to 200 words, about 270 tokens: a model that reads only 256 would cut them short."""

    def __init__(self, model: str = MODEL) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError(
                'the bge embedder needs sentence-transformers: pip install -e ".[embed]"'
            ) from error
        self.model = SentenceTransformer(model)
        self.name = model.rsplit("/", 1)[-1].lower()
        self.dimension = int(self.model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self.model.encode(list(texts), normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(QUERY_PREFIX + text, normalize_embeddings=True).tolist()


EMBEDDERS: dict[str, Callable[[], Embedder]] = {
    "bge": SentenceTransformerEmbedder,
    "hash": HashEmbedder,
}


def make_embedder(name: str) -> Embedder:
    if name not in EMBEDDERS:
        raise ValueError(
            f"unknown embedder {name!r}, choose one of: {', '.join(sorted(EMBEDDERS))}"
        )
    return EMBEDDERS[name]()
