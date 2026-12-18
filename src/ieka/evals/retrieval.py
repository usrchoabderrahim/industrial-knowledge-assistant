"""Score a search, and the machine data, without any model: the same input gives the same score.

hit@k   the share of questions with at least one right passage in the first k results. A question
        may have several right places; finding one is enough to answer it.
MRR     mean reciprocal rank: 1 for a right passage in first place, 1/2 in second, ... 0 if none
        is in the first 10. It tells two searches apart when their hit@10 is the same.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ieka.agent.agent import Search
from ieka.evals.golden import DataQuestion, DocumentQuestion
from ieka.machine_data.sql_tool import SqlError, run_query

CUTOFFS = (1, 5, 10)


@dataclass(frozen=True)
class RetrievalReport:
    hit_at: dict[int, float]
    mrr: float
    missed: tuple[str, ...]
    """Ids of the questions with no right passage in the first max(CUTOFFS) results."""

    def metrics(self) -> dict[str, float]:
        scores = {f"hit@{k}": value for k, value in self.hit_at.items()}
        return {**scores, "mrr": self.mrr}


def score_retrieval(questions: Sequence[DocumentQuestion], search: Search) -> RetrievalReport:
    if not questions:
        raise ValueError("no document questions to score")
    ranks: list[int | None] = []
    for question in questions:
        hits = search(question.question, max(CUTOFFS))
        ranks.append(
            next((n for n, hit in enumerate(hits, 1) if question.answered_by(hit.chunk)), None)
        )
    total = len(questions)
    return RetrievalReport(
        hit_at={k: sum(r is not None and r <= k for r in ranks) / total for k in CUTOFFS},
        mrr=sum(1 / r for r in ranks if r is not None) / total,
        missed=tuple(q.id for q, r in zip(questions, ranks, strict=True) if r is None),
    )


def same_rows(found: Sequence[Sequence[object]], expected: Sequence[Sequence[object]]) -> bool:
    """The same values, whatever the order of rows or the names of columns. Numbers are compared
    to 6 decimals, so 40 and 40.0 are equal."""

    def key(rows: Sequence[Sequence[object]]) -> list[str]:
        return sorted(
            repr(
                sorted(
                    repr(round(float(v), 6)) if isinstance(v, int | float) else repr(v) for v in row
                )
            )
            for row in rows
        )

    return key(found) == key(expected)


def check_data(questions: Sequence[DataQuestion], database: Path) -> list[str]:
    """The ids of the questions whose SQL no longer gives the expected rows: a failure here means
    the loading or the query tool changed what the data says."""
    wrong = []
    for question in questions:
        try:
            rows = run_query(database, question.sql).rows
        except SqlError:
            wrong.append(question.id)
            continue
        if not same_rows(rows, question.expected):
            wrong.append(question.id)
    return wrong
