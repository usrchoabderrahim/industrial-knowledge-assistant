"""BM25 keyword search, written out so every number in a ranking can be checked by hand.

For a query term t and a chunk d:

    score(d, t) = idf(t) * tf * (K1 + 1) / (tf + K1 * (1 - B + B * len(d) / avg_len))
    idf(t)      = ln(1 + (N - n + 0.5) / (n + 0.5))

`tf` is how often t occurs in d, `N` the number of chunks and `n` how many contain t. The
score of a chunk is the sum over the distinct terms of the query. A term in many chunks says
little (low idf); a term repeated in one chunk helps with diminishing returns (K1 caps it);
a long chunk is discounted because it holds more words by chance (B sets how much).
"""

import heapq
import math
import re
from collections import Counter
from collections.abc import Sequence

from ieka.contracts import Chunk, SearchHit

K1 = 1.5
B = 0.75
TOKEN = re.compile(r"[^\W_]+")
"""A run of letters or digits, in any script. U+FFFD, which pypdf emits for a glyph it cannot
map, is not a letter, so it separates tokens instead of becoming one."""


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class Bm25Index:
    """Built in memory from the chunks: a few thousand chunks take a fraction of a second."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        # The section title is indexed too: a chunk in the middle of "REMOTE ACCESS" rarely
        # repeats the title, and the title is the best summary of what it is about.
        counts = [Counter(tokenize(f"{chunk.section} {chunk.text}")) for chunk in self.chunks]
        self.lengths = [sum(count.values()) for count in counts]
        total = len(self.chunks)
        self.average_length = sum(self.lengths) / total if total else 0.0
        # term -> [(position of the chunk, term frequency)]: a query only visits its own terms.
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for position, count in enumerate(counts):
            for term, frequency in count.items():
                self.postings.setdefault(term, []).append((position, frequency))
        self.idf = {
            term: math.log(1 + (total - len(rows) + 0.5) / (len(rows) + 0.5))
            for term, rows in self.postings.items()
        }

    def search(self, query: str, k: int = 10) -> list[SearchHit]:
        """The `k` best chunks, best first. Ties go to the smaller chunk id, so the order does
        not depend on the order the chunks were given in, or on the operating system."""
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        scores: dict[int, float] = {}
        for term in dict.fromkeys(tokenize(query)):  # distinct terms, in order
            for position, frequency in self.postings.get(term, ()):
                length_norm = 1 - B + B * self.lengths[position] / self.average_length
                gain = self.idf[term] * frequency * (K1 + 1) / (frequency + K1 * length_norm)
                scores[position] = scores.get(position, 0.0) + gain
        best = heapq.nsmallest(
            k, scores.items(), key=lambda item: (-item[1], self.chunks[item[0]].id)
        )
        return [SearchHit(self.chunks[position], score) for position, score in best]
