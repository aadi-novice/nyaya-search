"""FastAPI application, `nyaya-api` (design file 37).

Endpoints:
    POST /ask                                AskRequest -> AskResponse
    POST /ask/stream                         AskRequest -> NDJSON events, then the
                                             AskResponse (`llm.stream`; 404 when off)
    POST /search                             AskRequest -> SearchResponse (no LLM)
    POST /rewrite                            RewriteRequest -> RewriteResponse (one LLM
                                             call; the page's "Plain language" switch)
    GET  /judgment/{path}?highlight=chunk_id JudgmentRecord + the chunk's span + the
                                             cases it cites (`cited`, CitedCase list)
    GET  /health                             active version, models, fallback
    /                                        the static page in web/

Each /ask runs in a worker thread under `asyncio.wait_for` with the
`timeouts.request_s` limit. On a timeout or an exception the response has
status `error` and the API writes the trace itself; on success the pipeline
writes it. /search runs the same way under the same limit and writes no trace;
the page calls it first so the passages show while the answer is written.
The server binds 127.0.0.1 unless `--host` says otherwise (the Docker image
passes 0.0.0.0 inside its container; compose still publishes the port on the
host's 127.0.0.1 only).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from nyaya.config import Settings, load_settings
from nyaya.contracts import (
    AskRequest,
    AskResponse,
    ChunkRecord,
    CitedCase,
    JudgmentRecord,
    RewriteRequest,
    RewriteResponse,
    Route,
    SearchResponse,
    Status,
    Versions,
)

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parents[3] / "web"
HOST = "127.0.0.1"
DEFAULT_PORT = 8000

ERROR_NOTICE_TIMEOUT = "The request took longer than {s} seconds and was stopped. Please try again."
ERROR_NOTICE_FAILURE = "The request failed because of an internal error. Please try again."


class Backend(Protocol):
    """What the API needs from the rest of the system."""

    def ask(self, request: AskRequest) -> AskResponse: ...
    def ask_stream(
        self, request: AskRequest, on_event: Callable[[dict[str, Any]], None]
    ) -> AskResponse: ...
    def search(self, request: AskRequest) -> SearchResponse: ...
    def rewrite(self, request: RewriteRequest) -> RewriteResponse: ...
    def get_judgment(self, path: str) -> JudgmentRecord | None: ...
    def get_chunk(self, chunk_id: str) -> ChunkRecord | None: ...
    def get_cited(self, path: str) -> list[CitedCase]: ...
    def health(self) -> dict[str, Any]: ...
    def versions(self) -> Versions: ...
    def write_trace(
        self, request: AskRequest, response: AskResponse, error: str | None
    ) -> None: ...


class PipelineBackend:
    """The real backend: `nyaya.pipeline.ask(request, deps)` and the search engine.

    * `nyaya.pipeline.build_deps(settings)` loads the models and the engine
      once and runs the startup checks;
    * `nyaya.pipeline.ask(request, deps)` writes its own trace;
    * `deps.engine` is the SearchEngine (`get_judgment`, `get_chunks`);
    * error responses built here are traced with
      `trace.write_trace(deps.connect, trace.record_from_response(...))`.
    """

    def __init__(self, settings: Settings) -> None:
        from nyaya import pipeline

        self._pipeline = pipeline
        self.settings = settings
        self.deps = pipeline.build_deps(settings)
        # the page sends /search then /ask for the same question: retrieve once
        self.deps.retrieval_cache = pipeline.RetrievalCache()

    def ask(self, request: AskRequest) -> AskResponse:
        return self._pipeline.ask(request, self.deps)

    def ask_stream(
        self, request: AskRequest, on_event: Callable[[dict[str, Any]], None]
    ) -> AskResponse:
        return self._pipeline.ask(request, self.deps, on_event=on_event)

    def search(self, request: AskRequest) -> SearchResponse:
        return self._pipeline.search(request, self.deps)

    def rewrite(self, request: RewriteRequest) -> RewriteResponse:
        return self._pipeline.rewrite(request, self.deps)

    def get_judgment(self, path: str) -> JudgmentRecord | None:
        return self.deps.engine.get_judgment(path)

    def get_chunk(self, chunk_id: str) -> ChunkRecord | None:
        chunks = self.deps.engine.get_chunks([chunk_id])
        return chunks[0] if chunks else None

    def get_cited(self, path: str) -> list[CitedCase]:
        # optional on the reader page: a database without migration 004 (or any
        # other failure here) shows the judgment without its cited cases
        try:
            return self.deps.engine.cited_cases(path)
        except Exception:
            log.warning("cited cases unavailable for %s", path, exc_info=True)
            return []

    def health(self) -> dict[str, Any]:
        return dict(self.deps.health())

    def versions(self) -> Versions:
        return self.deps.versions()

    def write_trace(self, request: AskRequest, response: AskResponse, error: str | None) -> None:
        from nyaya import trace

        if self.deps.connect is None:
            log.error("no database connection for the trace of %s", response.request_id)
            return
        trace.write_trace(self.deps.connect, trace.record_from_response(request, response, error))


def build_backend(settings: Settings) -> Backend:
    return PipelineBackend(settings)


def _versions(backend: Backend, settings: Settings) -> Versions:
    try:
        versions = backend.versions()
    except Exception:
        log.exception("could not read versions for an error response")
        versions = Versions(
            index_version="unknown",
            config_version=settings.versions.config,
            prompt_version=settings.versions.prompt,
            llm_model=settings.secrets.llm_model or "unknown",
            reranker_model=settings.rerank.model,
            reranker_fallback_used=False,
            embed_model=settings.embed.model,
        )
    return versions


def _error_fields(
    backend: Backend,
    settings: Settings,
    request_id: str,
    request: AskRequest,
    notice: str,
    elapsed_ms: float,
) -> dict[str, Any]:
    filters = request.filters.model_dump(exclude_none=True) if request.filters else {}
    return {
        "request_id": request_id,
        "status": Status.ERROR,
        "notices": [notice, *settings.notices],
        "route": Route.HYBRID,
        "filters_applied": filters,
        "versions": _versions(backend, settings),
        "timings_ms": {"total": elapsed_ms},
    }


def _wants_html(request: Request) -> bool:
    accept = request.headers.get("accept", "")
    return "text/html" in accept.split(",")[0]


def create_app(
    backend: Backend,
    settings: Settings | None = None,
    request_timeout_s: float | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    timeout_s = float(request_timeout_s or settings.timeouts.request_s)

    app = FastAPI(title="Nyaya Search", docs_url=None, redoc_url=None)

    @app.post("/ask", response_model=AskResponse, response_model_exclude_none=False)
    async def ask(request: AskRequest) -> AskResponse:
        started = time.perf_counter()
        try:
            return await asyncio.wait_for(asyncio.to_thread(backend.ask, request), timeout_s)
        except TimeoutError:
            notice = ERROR_NOTICE_TIMEOUT.format(s=f"{timeout_s:g}")
            error = f"timeout after {timeout_s:g} s"
        except Exception as exc:
            log.exception("pipeline failed")
            notice = ERROR_NOTICE_FAILURE
            error = f"{type(exc).__name__}: {exc}"
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        resp = AskResponse(
            **_error_fields(backend, settings, uuid.uuid4().hex, request, notice, elapsed_ms)
        )
        try:
            await asyncio.to_thread(backend.write_trace, request, resp, error)
        except Exception:
            log.exception("trace write failed for request %s", resp.request_id)
        return resp

    @app.post("/ask/stream", response_model=None)
    async def ask_stream(request: AskRequest) -> StreamingResponse:
        """Stream, then replace: NDJSON, one event per line.

        {"type": "draft", "index": i, "sentence": "..."}  an unchecked sentence
        {"type": "reset"}       the stream failed; drop the drafts (the answer is
                                then written without streaming)
        {"type": "final", "response": {...}}  the checked AskResponse, as /ask
                                gives it; always the last line

        Off (`llm.stream = false`): 404, and the page uses POST /ask.
        """
        if not settings.llm.stream:
            raise HTTPException(404, "answer streaming is off (llm.stream)")
        return StreamingResponse(_stream_events(request), media_type="application/x-ndjson")

    async def _stream_events(request: AskRequest) -> AsyncIterator[str]:
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        def on_event(event: dict[str, Any]) -> None:  # called from the worker thread
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def line(event: dict[str, Any]) -> str:
            return json.dumps(event, ensure_ascii=False) + "\n"

        task = asyncio.ensure_future(
            asyncio.wait_for(asyncio.to_thread(backend.ask_stream, request, on_event), timeout_s)
        )
        getter: asyncio.Future[dict[str, Any]] | None = None
        try:
            while not task.done():
                getter = asyncio.ensure_future(queue.get())
                await asyncio.wait({task, getter}, return_when=asyncio.FIRST_COMPLETED)
                if getter.done():
                    yield line(getter.result())
                else:
                    getter.cancel()
            while not queue.empty():
                yield line(queue.get_nowait())
            error = None
            try:
                resp = task.result()
            except TimeoutError:
                notice = ERROR_NOTICE_TIMEOUT.format(s=f"{timeout_s:g}")
                error = f"timeout after {timeout_s:g} s"
            except Exception as exc:
                log.exception("pipeline failed (stream)")
                notice = ERROR_NOTICE_FAILURE
                error = f"{type(exc).__name__}: {exc}"
            if error is not None:
                elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
                resp = AskResponse(
                    **_error_fields(
                        backend, settings, uuid.uuid4().hex, request, notice, elapsed_ms
                    )
                )
                try:
                    await asyncio.to_thread(backend.write_trace, request, resp, error)
                except Exception:
                    log.exception("trace write failed for request %s", resp.request_id)
            yield line({"type": "final", "response": resp.model_dump(mode="json")})
        finally:
            if getter is not None and not getter.done():
                getter.cancel()
            if not task.done():  # the client went away: stop waiting (the thread runs on)
                task.cancel()

    @app.post("/search", response_model=SearchResponse, response_model_exclude_none=False)
    async def search(request: AskRequest) -> SearchResponse:
        started = time.perf_counter()
        try:
            return await asyncio.wait_for(asyncio.to_thread(backend.search, request), timeout_s)
        except TimeoutError:
            notice = ERROR_NOTICE_TIMEOUT.format(s=f"{timeout_s:g}")
        except Exception:
            log.exception("search failed")
            notice = ERROR_NOTICE_FAILURE
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        return SearchResponse(
            **_error_fields(backend, settings, uuid.uuid4().hex, request, notice, elapsed_ms)
        )

    @app.post("/rewrite", response_model=RewriteResponse)
    async def rewrite(request: RewriteRequest) -> RewriteResponse:
        # The page's "Plain language" switch. Never an error: on a timeout or a
        # failure the question comes back unchanged and the page searches it as typed.
        started = time.perf_counter()
        try:
            return await asyncio.wait_for(asyncio.to_thread(backend.rewrite, request), timeout_s)
        except TimeoutError:
            note = f"kept your words (no rewrite within {timeout_s:g} s)"
        except Exception:
            log.exception("rewrite failed")
            note = "kept your words (the rewrite failed)"
        question = request.question.strip()
        return RewriteResponse(
            question=question,
            legal_question=question,
            rewritten=False,
            note=note,
            timings_ms={"total": round((time.perf_counter() - started) * 1000, 1)},
        )

    @app.get("/judgment/{path:path}", response_model=None)
    def judgment(
        path: str, request: Request, response: Response, highlight: str | None = None
    ) -> Any:
        # One URL, two bodies chosen by Accept: say so, or a cache may serve
        # the page where the JSON was asked for (or the other way round).
        vary = {"Vary": "Accept"}
        if _wants_html(request):
            # A citation link opened in the browser: the page renders the
            # judgment by fetching this same URL as JSON.
            return FileResponse(WEB_DIR / "index.html", media_type="text/html", headers=vary)
        response.headers.update(vary)
        record = backend.get_judgment(path)
        if record is None:
            raise HTTPException(404, f"judgment not found: {path}", headers=vary)
        span = None
        if highlight:
            chunk = backend.get_chunk(highlight)
            if chunk is None or chunk.judgment_id != path:
                raise HTTPException(404, f"chunk not found in {path}: {highlight}", headers=vary)
            span = {
                "chunk_id": chunk.chunk_id,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
            }
        cited = [c.model_dump(mode="json") for c in backend.get_cited(path)]
        return {**record.model_dump(mode="json"), "highlight": span, "cited": cited}

    @app.get("/health")
    def health() -> dict[str, Any]:
        # the page reads `stream` to choose POST /ask/stream over POST /ask
        return {
            "status": "ok",
            **backend.health(),
            "notices": settings.notices,
            "stream": settings.llm.stream,
            "rewrite_before_refusal": settings.rewrite.before_refusal,
        }

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="nyaya-api", description="Run the Nyaya Search API.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--host", default=HOST, help="default 127.0.0.1; 0.0.0.0 only inside a container"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    settings = load_settings()
    app = create_app(build_backend(settings), settings=settings)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
