"""The web API: /api/health, /api/search and /api/ask, plus the built web page at /.

There are no user accounts, and every /api/ask costs money. So the server answers only requests
addressed to a known host name (by default this machine's own), which stops a web page from
reaching it through DNS tricks, and it sends no CORS headers, so another site cannot read it.
Do not expose it to a network without putting authentication in front of it.
"""

import logging
import threading
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles

from ieka.agent.agent import TOP_K, Agent
from ieka.api.schemas import MAX_K, MAX_QUESTION, AskRequest, AskResponse, Health, Hit
from ieka.contracts import LlmProvider, ProviderError, SearchHit
from ieka.ops.trace import append_trace
from ieka.retrieval.open import open_searcher

LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]")


@dataclass(frozen=True)
class Settings:
    index: Path
    database: Path
    store: str | Path
    """Folder of the vector store, or the URL of a Qdrant server."""
    embedder: str
    retrieval: str
    model: str
    top_k: int = TOP_K
    traces: Path | None = None
    """File that gets one line per question. None records nothing."""
    web: Path | None = None
    """Folder of the built web page. Without it, only the API is served."""
    hosts: Sequence[str] = LOCAL_HOSTS


def create_app(settings: Settings, provider: LlmProvider | None) -> FastAPI:
    """`provider` is None when no language model can be used: search still works."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Read once at start: a missing index must stop the server, not the first request.
        with open_searcher(
            settings.index, settings.retrieval, settings.store, settings.embedder
        ) as search:
            lock = threading.Lock()

            def locked(query: str, k: int) -> list[SearchHit]:
                # The embedded Qdrant client and the embedding model are not thread safe.
                with lock:
                    return search(query, k)

            app.state.search = locked
            yield

    app = FastAPI(title="Industrial Knowledge Assistant", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.hosts))

    @app.get("/api/health")
    def health() -> Health:
        return Health(status="ok", retrieval=settings.retrieval, model=settings.model)

    @app.get("/api/search")
    def search(
        request: Request,
        q: Annotated[str, Query(min_length=1, max_length=MAX_QUESTION)],
        k: Annotated[int, Query(ge=1, le=MAX_K)] = TOP_K,
    ) -> list[Hit]:
        return [Hit.of(hit) for hit in request.app.state.search(q, k)]

    @app.post("/api/ask")
    def ask(request: Request, body: AskRequest) -> AskResponse:
        if provider is None:
            raise HTTPException(503, "no language model is configured on this server")
        agent = Agent(provider, request.app.state.search, settings.database, settings.top_k)
        try:
            answer = agent.ask(body.question.strip())
        except ProviderError as error:
            raise HTTPException(502, str(error)) from error
        if settings.traces is not None:
            try:
                append_trace(settings.traces, body.question.strip(), answer)
            except OSError as error:
                logging.getLogger(__name__).warning("the trace was not saved: %s", error)
        return AskResponse.of(answer)

    if settings.web is not None:
        # Mounted last, so /api/... is matched first.
        app.mount("/", StaticFiles(directory=settings.web, html=True), name="web")
    return app
