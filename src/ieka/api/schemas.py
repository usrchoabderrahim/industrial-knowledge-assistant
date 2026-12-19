"""The JSON of the API: what comes in is validated here, what goes out is typed."""

from pydantic import BaseModel, Field

from ieka.contracts import Answer, Chunk, Evidence, SearchHit, Trace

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


class Usage(BaseModel):
    seconds: float
    tools: list[str]
    input_tokens: int
    output_tokens: int
    cost_usd: float | None

    @classmethod
    def of(cls, trace: Trace) -> "Usage":
        return cls(
            seconds=trace.seconds,
            tools=list(trace.tools),
            input_tokens=trace.input_tokens,
            output_tokens=trace.output_tokens,
            cost_usd=trace.cost_usd,
        )


class AskResponse(BaseModel):
    answer: str
    refusal: str | None
    sources: list[Source]
    usage: Usage | None

    @classmethod
    def of(cls, answer: Answer) -> "AskResponse":
        return cls(
            answer=answer.text,
            refusal=answer.refusal,
            sources=[Source.of(item) for item in answer.evidence],
            usage=Usage.of(answer.trace) if answer.trace else None,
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
