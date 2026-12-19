"""The JSON of the API: what comes in is validated here, what goes out is typed."""

from pydantic import BaseModel, Field

from ieka.contracts import Answer, Chunk, Evidence, SearchHit

MAX_QUESTION = 2000
"""Characters. A question is a sentence or two; a long one only makes the model call dearer."""
MAX_K = 20


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION, pattern=r"\S")


class Passage(BaseModel):
    document: str
    section: str
    page_start: int
    page_end: int
    text: str

    @classmethod
    def of(cls, chunk: Chunk) -> "Passage":
        return cls(
            document=chunk.document,
            section=chunk.section,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            text=chunk.text,
        )


class Query(BaseModel):
    sql: str
    columns: list[str]
    rows: list[list[str | int | float | None]]
    truncated: bool


class Source(BaseModel):
    """What one label of an answer points at: a passage, or the query that was run."""

    label: str
    passage: Passage | None = None
    query: Query | None = None

    @classmethod
    def of(cls, item: Evidence) -> "Source":
        if item.chunk:
            return cls(label=item.label, passage=Passage.of(item.chunk))
        assert item.result is not None
        result = item.result
        rows = [
            [v if v is None or isinstance(v, str | int | float) else str(v) for v in row]
            for row in result.rows
        ]
        query = Query(
            sql=result.sql, columns=list(result.columns), rows=rows, truncated=result.truncated
        )
        return cls(label=item.label, query=query)


class AskResponse(BaseModel):
    answer: str
    refusal: str | None
    sources: list[Source]

    @classmethod
    def of(cls, answer: Answer) -> "AskResponse":
        return cls(
            answer=answer.text,
            refusal=answer.refusal,
            sources=[Source.of(item) for item in answer.evidence],
        )


class Hit(BaseModel):
    score: float
    passage: Passage

    @classmethod
    def of(cls, hit: SearchHit) -> "Hit":
        return cls(score=hit.score, passage=Passage.of(hit.chunk))


class Health(BaseModel):
    status: str
    retrieval: str
    model: str
