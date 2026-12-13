"""API tests (design file 37, tests entry 48) with a fake backend.

The fake stands in for the search engine, the LLM and the pipeline, so every
status path is reachable without a database or a model.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from datetime import date
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nyaya.api.app import WEB_DIR, create_app
from nyaya.config import load_settings
from nyaya.contracts import (
    AnswerSentence,
    AskRequest,
    AskResponse,
    ChunkRecord,
    Citation,
    CitedCase,
    JudgmentRecord,
    OpinionType,
    PassageRef,
    RewriteRequest,
    RewriteResponse,
    Route,
    SearchPassage,
    SearchResponse,
    Status,
    UnverifiedReason,
    UnverifiedSentence,
    Versions,
    Zone,
)

NOTICES = ["This is not legal advice.", "Later overruling of a judgment is not tracked."]
CITATION_DETAIL_KEYS = {"case_name", "scr_citation", "quote", "chunk_id", "pages", "paras"}


def versions() -> Versions:
    return Versions(
        index_version="v2025",
        config_version="cfg1",
        prompt_version="answer_v1",
        llm_model="fake-llm",
        reranker_model="fake-reranker",
        reranker_fallback_used=False,
        embed_model="fake-embed",
    )


def passage(seq: int = 14, zone: Zone = Zone.JUDGMENT) -> PassageRef:
    return PassageRef(
        chunk_id=f"2025_1_230_238#{zone.value}#{seq:03d}",
        judgment_id="2025_1_230_238",
        case_name="Jit Vinayak Arolkar v. State of Goa",
        scr_citation="[2025] 1 S.C.R. 230",
        neutral_citation="2025 INSC 31",
        paras=["13"],
        pages=[236],
        zone=zone,
        opinion_type=OpinionType.MAJORITY if zone is Zone.JUDGMENT else None,
    )


def citation() -> Citation:
    return Citation(
        **passage().model_dump(),
        passage_label="P1",
        quote="the High Court ought to have quashed the proceedings as the dispute is civil",
    )


def response(status: Status, route: Route = Route.HYBRID, **fields: Any) -> AskResponse:
    base: dict[str, Any] = {
        "request_id": "req-1",
        "status": status,
        "notices": NOTICES,
        "route": route,
        "filters_applied": {},
        "versions": versions(),
        "timings_ms": {"search": 12.0, "rerank": 30.0, "llm": 900.0},
    }
    return AskResponse(**(base | fields))


UNVERIFIED = UnverifiedSentence(
    sentence="The landlord must refund the deposit.",
    labels=["P9"],
    reason=UnverifiedReason.UNKNOWN_LABEL,
)

ANSWERED = response(
    Status.ANSWERED,
    answer=[
        AnswerSentence(
            sentence="A criminal case over a civil dispute may be quashed.",
            citations=[citation()],
        )
    ],
    unverified=[UNVERIFIED],
    gaps=["The passages do not address limitation."],
)
PASSAGES_LOOKUP = response(
    Status.PASSAGES,
    route=Route.CITATION_LOOKUP,
    passages=[passage(1, Zone.ISSUE), passage(2, Zone.EDITORIAL)],
    passages_note="judgment found by citation",
)
PASSAGES_LLM_DOWN = response(
    Status.PASSAGES,
    passages=[passage(14), passage(15)],
    passages_note="no summary generated (LLM unavailable)",
)
REFUSED = response(Status.REFUSED, nearest_passages=[passage(14)], unverified=[UNVERIFIED])
NO_MATCH = response(
    Status.NO_MATCH_WITH_FILTERS,
    filters_applied={"year_from": 2018, "year_to": 2026, "act": "Code of Criminal Procedure"},
)

JUDGMENT = JudgmentRecord(
    path="2025_1_230_238",
    title="Jit Vinayak Arolkar v. State of Goa",
    petitioner="Jit Vinayak Arolkar",
    respondent="State of Goa",
    judges=["Abhay S. Oka", "Augustine George Masih"],
    author_judge="Abhay S. Oka",
    scr_citation="[2025] 1 S.C.R. 230",
    neutral_citation="2025 INSC 31",
    cnr="SCIN010000002025",
    disposal="Appeal(s) allowed",
    outcome="allowed",
    decision_date=date(2025, 1, 6),
    decision_year=2025,
    era=None,
    has_pdf=True,
    pages=9,
    clean_text="Header text. 13. The dispute is civil in nature.",
)
CITED = [
    CitedCase(
        ordinal=0,
        case_name="Kunhayammed v. State of Kerala",
        citation="[2000] Supp. 1 SCR 538 : (2000) 6 SCC 359",
        scr_norm="scr:2000:s1:538",
        treatment="relied on",
    ),
    CitedCase(
        ordinal=1,
        case_name="Surinder Pal Soni v. Sohan Lal",
        citation="[2019] 9 SCR 1036",
        scr_norm="scr:2019:9:1036",
        treatment="referred to",
        target_path="2019_9_1036_1050",
        target_title="SURINDER PAL SONI versus SOHAN LAL",
    ),
]

CHUNK = ChunkRecord(
    chunk_id="2025_1_230_238#judgment#014",
    judgment_id="2025_1_230_238",
    zone=Zone.JUDGMENT,
    para_labels=["13"],
    para_refs=[],
    text="13. The dispute is civil in nature.",
    header="Jit Vinayak Arolkar v. State of Goa",
    char_start=13,
    char_end=48,
    pages=[236],
    flags=[],
    clean_text_version="ct1",
    chunker_version="ch1",
)


def search_response(status: Status, **fields: Any) -> SearchResponse:
    base: dict[str, Any] = {
        "request_id": "srch-1",
        "status": status,
        "notices": NOTICES,
        "route": Route.HYBRID,
        "filters_applied": {},
        "versions": versions(),
        "timings_ms": {"embed": 5.0, "rerank": 30.0, "total": 40.0},
    }
    return SearchResponse(**(base | fields))


SEARCHED = search_response(
    Status.PASSAGES,
    passages=[
        SearchPassage(
            **passage(14).model_dump(),
            rank=1,
            rerank_score=0.91,
            text="13. The dispute is civil in nature.",
            decision_date=date(2025, 1, 6),
        )
    ],
    top_score=0.91,
    threshold=0.35,
)


class FakeBackend:
    """Returns canned responses chosen by the question text."""

    def __init__(self) -> None:
        self.by_question: dict[str, AskResponse] = {
            "civil fir": ANSWERED,
            "2025 INSC 31": PASSAGES_LOOKUP,
            "llm down": PASSAGES_LLM_DOWN,
            "unanswerable": REFUSED,
            "filtered": NO_MATCH,
        }
        self.release = threading.Event()
        self.asked: list[AskRequest] = []
        self.searched: list[AskRequest] = []
        self.traces: list[tuple[AskRequest, AskResponse, str | None]] = []
        self.fail_trace = False

    def ask(self, request: AskRequest) -> AskResponse:
        self.asked.append(request)
        if request.question == "slow":
            self.release.wait(5)
            return ANSWERED
        if request.question == "boom":
            raise RuntimeError("database went away")
        return self.by_question[request.question]

    def search(self, request: AskRequest) -> SearchResponse:
        self.searched.append(request)
        if request.question == "slow":
            self.release.wait(5)
        if request.question == "boom":
            raise RuntimeError("database went away")
        if request.question == "filtered":
            filters = request.filters.model_dump(exclude_none=True) if request.filters else {}
            return search_response(Status.NO_MATCH_WITH_FILTERS, filters_applied=filters)
        return SEARCHED

    def rewrite(self, request: RewriteRequest) -> RewriteResponse:
        if request.question == "slow":
            self.release.wait(5)
        if request.question == "boom":
            raise RuntimeError("llm went away")
        legal = "When can criminal proceedings in a civil dispute be quashed?"
        return RewriteResponse(
            question=request.question,
            legal_question=legal,
            rewritten=True,
            timings_ms={"total": 1.0},
        )

    def get_judgment(self, path: str) -> JudgmentRecord | None:
        return JUDGMENT if path == JUDGMENT.path else None

    def get_chunk(self, chunk_id: str) -> ChunkRecord | None:
        return CHUNK if chunk_id == CHUNK.chunk_id else None

    def get_cited(self, path: str) -> list[CitedCase]:
        return CITED if path == JUDGMENT.path else []

    def health(self) -> dict[str, Any]:
        return {"active_version": "v2025", "models_loaded": True, "fallback_configured": False}

    def versions(self) -> Versions:
        return versions()

    def write_trace(self, request: AskRequest, resp: AskResponse, error: str | None) -> None:
        if self.fail_trace:
            raise OSError("trace table missing")
        self.traces.append((request, resp, error))


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def client(backend: FakeBackend):
    app = create_app(backend, settings=load_settings(env_file=None), request_timeout_s=0.3)
    with TestClient(app) as c:
        yield c
    backend.release.set()


def ask(client: TestClient, question: str, **body: Any) -> dict[str, Any]:
    r = client.post("/ask", json={"question": question, **body})
    assert r.status_code == 200, r.text
    AskResponse.model_validate(r.json())  # the wire format is the contract
    return r.json()


# --- POST /ask: every status path ---------------------------------------------------


def test_answered(client: TestClient) -> None:
    data = ask(client, "civil fir")
    assert data["status"] == "answered"
    cit = data["answer"][0]["citations"][0]
    assert cit["case_name"] == "Jit Vinayak Arolkar v. State of Goa"
    assert cit["quote"].startswith("the High Court")
    assert data["notices"] == NOTICES


def test_answered_gaps_pass_through_without_changing_status(client: TestClient) -> None:
    data = ask(client, "civil fir")
    assert data["gaps"] == ["The passages do not address limitation."]
    assert data["status"] == "answered"
    assert data["answer"], "gaps never turn a verified answer into a refusal"


def test_unverified_sentences_carry_no_citation_details(client: TestClient) -> None:
    for question in ("civil fir", "unanswerable"):
        data = ask(client, question)
        assert data["unverified"]
        for item in data["unverified"]:
            assert set(item) == {"sentence", "labels", "reason"}
            assert not CITATION_DETAIL_KEYS & set(item)
            assert "citations" not in item


def test_passages_from_citation_lookup(client: TestClient) -> None:
    data = ask(client, "2025 INSC 31")
    assert data["status"] == "passages"
    assert data["route"] == "citation_lookup"
    assert [p["zone"] for p in data["passages"]] == ["issue", "editorial"]
    assert data["passages_note"] == "judgment found by citation"
    assert data["answer"] == []


def test_passages_from_llm_failure(client: TestClient) -> None:
    data = ask(client, "llm down")
    assert data["status"] == "passages"
    assert data["route"] == "hybrid"
    assert data["passages_note"] == "no summary generated (LLM unavailable)"
    assert len(data["passages"]) == 2


def test_refused(client: TestClient) -> None:
    data = ask(client, "unanswerable")
    assert data["status"] == "refused"
    assert data["answer"] == []
    assert data["nearest_passages"][0]["chunk_id"] == "2025_1_230_238#judgment#014"


def test_no_match_with_filters(client: TestClient, backend: FakeBackend) -> None:
    filters = {"year_from": 2018, "year_to": 2026, "act": "Code of Criminal Procedure"}
    data = ask(client, "filtered", filters=filters)
    assert data["status"] == "no_match_with_filters"
    assert data["filters_applied"] == filters
    assert backend.asked[-1].filters is not None
    assert backend.asked[-1].filters.act == "Code of Criminal Procedure"


def test_timeout_returns_error_and_writes_trace(client: TestClient, backend: FakeBackend) -> None:
    data = ask(client, "slow", filters={"judge": "Abhay S. Oka"})
    assert data["status"] == "error"
    assert data["answer"] == [] and data["passages"] == []
    assert data["filters_applied"] == {"judge": "Abhay S. Oka"}
    assert data["notices"][0].startswith("The request took longer than")
    assert data["notices"][1:] == load_settings(env_file=None).notices
    assert "total" in data["timings_ms"]
    assert data["versions"]["index_version"] == "v2025"
    assert len(backend.traces) == 1
    request, resp, error = backend.traces[0]
    assert request.question == "slow"
    assert resp.status is Status.ERROR
    assert resp.request_id == data["request_id"]
    assert error is not None and "timeout" in error


def test_pipeline_exception_returns_error_and_writes_trace(
    client: TestClient, backend: FakeBackend
) -> None:
    data = ask(client, "boom")
    assert data["status"] == "error"
    assert "database went away" not in " ".join(data["notices"])  # no internals on the page
    assert backend.traces[0][2] is not None and "database went away" in backend.traces[0][2]


def test_trace_failure_never_fails_the_request(client: TestClient, backend: FakeBackend) -> None:
    backend.fail_trace = True
    assert ask(client, "boom")["status"] == "error"


def test_successful_requests_leave_tracing_to_the_pipeline(
    client: TestClient, backend: FakeBackend
) -> None:
    ask(client, "civil fir")
    assert backend.traces == []


def test_invalid_request_is_rejected(client: TestClient) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "x", "extra": 1}).status_code == 422
    bad_years = {"question": "x", "filters": {"year_from": 2026, "year_to": 2018}}
    assert client.post("/ask", json=bad_years).status_code == 422


# --- POST /search -------------------------------------------------------------------


def search(client: TestClient, question: str, **body: Any) -> dict[str, Any]:
    r = client.post("/search", json={"question": question, **body})
    assert r.status_code == 200, r.text
    SearchResponse.model_validate(r.json())  # the wire format is the contract
    return r.json()


def test_search_returns_ranked_passages(client: TestClient, backend: FakeBackend) -> None:
    data = search(client, "civil fir")
    assert data["status"] == "passages"
    (p,) = data["passages"]
    assert (p["rank"], p["rerank_score"], p["chunk_id"]) == (1, 0.91, CHUNK.chunk_id)
    assert p["text"].startswith("13.") and p["decision_date"] == "2025-01-06"
    assert data["threshold"] == 0.35 and data["notices"] == NOTICES
    assert backend.asked == []  # /search never reaches the answer path
    assert backend.traces == []


def test_search_passes_filters(client: TestClient, backend: FakeBackend) -> None:
    filters = {"year_from": 2018, "year_to": 2026, "act": "Code of Criminal Procedure"}
    data = search(client, "filtered", filters=filters)
    assert data["status"] == "no_match_with_filters"
    assert data["filters_applied"] == filters
    assert backend.searched[-1].filters is not None
    assert backend.searched[-1].filters.year_from == 2018


def test_search_timeout_and_failure_are_clean_errors(
    client: TestClient, backend: FakeBackend
) -> None:
    data = search(client, "slow", filters={"judge": "Abhay S. Oka"})
    assert data["status"] == "error" and data["passages"] == []
    assert data["notices"][0].startswith("The request took longer than")
    assert data["filters_applied"] == {"judge": "Abhay S. Oka"}
    backend.release.set()
    data = search(client, "boom")
    assert data["status"] == "error"
    assert "database went away" not in " ".join(data["notices"])
    assert backend.traces == []  # /search is never traced


def test_search_rejects_invalid_requests(client: TestClient) -> None:
    assert client.post("/search", json={"question": ""}).status_code == 422
    bad_years = {"question": "x", "filters": {"year_from": 2026, "year_to": 2018}}
    assert client.post("/search", json=bad_years).status_code == 422


# --- GET /judgment/{path} ------------------------------------------------------------


def test_judgment_with_highlight(client: TestClient) -> None:
    r = client.get(
        "/judgment/2025_1_230_238",
        params={"highlight": CHUNK.chunk_id},
        headers={"accept": "application/json"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["title"] == JUDGMENT.title
    assert data["highlight"] == {"chunk_id": CHUNK.chunk_id, "char_start": 13, "char_end": 48}
    JudgmentRecord.model_validate(
        {k: v for k, v in data.items() if k not in ("highlight", "cited")}
    )
    assert [CitedCase.model_validate(c) for c in data["cited"]] == CITED


def test_judgment_without_highlight(client: TestClient) -> None:
    data = client.get("/judgment/2025_1_230_238").json()
    assert data["highlight"] is None


def test_judgment_not_found(client: TestClient) -> None:
    assert client.get("/judgment/9999_1_1_1").status_code == 404


def test_judgment_unknown_highlight(client: TestClient) -> None:
    r = client.get("/judgment/2025_1_230_238", params={"highlight": "2025_1_230_238#judgment#999"})
    assert r.status_code == 404


def test_judgment_highlight_from_another_judgment(client: TestClient, backend: FakeBackend) -> None:
    other = CHUNK.model_copy(update={"judgment_id": "2024_1_1_10"})
    backend.get_chunk = lambda chunk_id: other  # type: ignore[method-assign]
    r = client.get("/judgment/2025_1_230_238", params={"highlight": CHUNK.chunk_id})
    assert r.status_code == 404


def test_judgment_link_from_a_browser_gets_the_page(client: TestClient) -> None:
    r = client.get(
        "/judgment/2025_1_230_238",
        params={"highlight": CHUNK.chunk_id},
        headers={"accept": "text/html,application/xhtml+xml,*/*;q=0.8"},
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "app.js" in r.text


@pytest.mark.parametrize(
    ("path", "params", "accept", "status"),
    [
        ("2025_1_230_238", {}, "text/html,application/xhtml+xml,*/*;q=0.8", 200),
        ("2025_1_230_238", {}, "application/json", 200),
        ("9999_1_1_1", {}, "application/json", 404),
        ("2025_1_230_238", {"highlight": "2025_1_230_238#judgment#999"}, "application/json", 404),
    ],
)
def test_judgment_varies_on_accept(
    client: TestClient, path: str, params: dict, accept: str, status: int
) -> None:
    # the page and the JSON share one URL: a cache must key them on Accept
    r = client.get(f"/judgment/{path}", params=params, headers={"accept": accept})
    assert r.status_code == status
    assert "accept" in [v.strip().lower() for v in r.headers.get("vary", "").split(",")]


# --- POST /rewrite ---------------------------------------------------------------------


def test_rewrite(client: TestClient) -> None:
    r = client.post("/rewrite", json={"question": "my neighbour filed a police case over land"})
    assert r.status_code == 200
    data = r.json()
    assert data["question"] == "my neighbour filed a police case over land"
    assert data["legal_question"].startswith("When can criminal proceedings")
    assert data["rewritten"] is True and data["note"] is None


@pytest.mark.parametrize(("question", "note"), [("boom", "failed"), ("slow", "no rewrite within")])
def test_rewrite_failure_keeps_the_question(client: TestClient, question: str, note: str) -> None:
    data = client.post("/rewrite", json={"question": question}).json()
    assert data["legal_question"] == question and data["rewritten"] is False
    assert note in data["note"]


def test_rewrite_rejects_an_empty_question(client: TestClient) -> None:
    assert client.post("/rewrite", json={"question": ""}).status_code == 422


def test_page_rewrites_before_it_searches() -> None:
    """Plain-language mode: /rewrite first, then /search and /ask on its legal question."""
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    start = js.index("async function onSubmit")
    body = js[start : js.index("\n}\n", start)]
    assert 0 <= body.index('post("/rewrite"') < body.index('post("/search"')


# --- GET /health and the static page --------------------------------------------------


def test_health(client: TestClient) -> None:
    data = client.get("/health").json()
    assert data["status"] == "ok"
    assert data["active_version"] == "v2025"
    assert data["models_loaded"] is True
    assert data["fallback_configured"] is False
    assert data["notices"] == load_settings(env_file=None).notices


def test_static_page(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "Nyaya Search" in page.text
    for asset in ("app.js", "style.css"):
        assert asset in page.text
        r = client.get(f"/{asset}")
        assert r.status_code == 200 and r.text


def test_page_has_no_external_resources() -> None:
    for name in ("index.html", "app.js", "style.css"):
        text = (WEB_DIR / name).read_text(encoding="utf-8")
        assert "http://" not in text and "https://" not in text, name


def test_page_never_renders_response_text_as_html() -> None:
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js and "outerHTML" not in js and "insertAdjacentHTML" not in js


def _js_function(js: str, name: str) -> str:
    start = js.index(f"function {name}(")
    return js[start : js.index("\n}\n", start) + 2]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_relevance_bar_spreads_saturated_scores() -> None:
    """Saturated reranker probabilities (0.999x) must not all draw a full bar."""
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    cases = [[0.9995, 0.9995], [0.9992, 0.9995], [0.3, 0.9995], [1.0, 1.0], [0.4, 0.45]]
    script = (
        _js_function(js, "relevanceShare")
        + f"\nconst cases = {json.dumps(cases)};"
        + "\nconsole.log(JSON.stringify(cases.map(([s, t]) => relevanceShare(s, t))));"
    )
    out = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, check=True, timeout=30
    ).stdout
    top, saturated, weak, exact_one, below_half = json.loads(out)
    assert top == 1 and exact_one == 1
    assert 0.9 < saturated < 1  # a little shorter than the top, not identical
    assert weak == 0 and below_half == 0  # p <= 0.5 has no positive log-odds
    # the card shows the rank and keeps the raw probability for the tooltip and screen readers
    view = _js_function(js, "scoreView")
    assert '"rank " + p.rank' in view and "score.toFixed(4)" in view
    assert "visually-hidden" in view


def test_page_renders_unverified_without_citation_fields() -> None:
    """The unverified renderer reads only sentence, labels and reason."""
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    start = js.index("function renderUnverified")
    body = js[start : js.index("\n}\n", start)]
    for field in ("case_name", "scr_citation", "quote", "chunk_id", "pages", "paras"):
        assert field not in body


def test_main_binds_localhost(monkeypatch: pytest.MonkeyPatch, backend: FakeBackend) -> None:
    import nyaya.api.app as app_module

    seen: dict[str, Any] = {}
    monkeypatch.setattr(app_module, "build_backend", lambda settings: backend)
    monkeypatch.setattr(app_module.uvicorn, "run", lambda app, **kw: seen.update(kw))
    app_module.main(["--port", "8123"])
    assert seen["host"] == "127.0.0.1"
    assert seen["port"] == 8123
    app_module.main(["--host", "0.0.0.0"])  # the Docker image, inside its container
    assert seen["host"] == "0.0.0.0"


def test_error_response_survives_a_versions_failure(
    client: TestClient, backend: FakeBackend
) -> None:
    def broken() -> Versions:
        raise RuntimeError("no active index")

    backend.versions = broken  # type: ignore[method-assign]
    data = ask(client, "boom")
    assert data["status"] == "error"
    assert data["versions"]["index_version"] == "unknown"
    assert data["versions"]["config_version"] == load_settings(env_file=None).versions.config


def test_pipeline_backend_delegates(monkeypatch: pytest.MonkeyPatch) -> None:
    """PipelineBackend wires nyaya.pipeline, the engine and nyaya.trace."""
    import sys
    import types

    from nyaya.api.app import PipelineBackend

    calls: list[tuple[str, Any]] = []

    class Engine:
        def get_judgment(self, path: str) -> JudgmentRecord | None:
            return JUDGMENT if path == JUDGMENT.path else None

        def get_chunks(self, ids: list[str]) -> list[ChunkRecord]:
            return [CHUNK] if ids == [CHUNK.chunk_id] else []

        def cited_cases(self, path: str) -> list[CitedCase]:
            if path == "broken":
                raise RuntimeError('relation "cited_cases" does not exist')
            return CITED

    class Deps:
        engine = Engine()
        connect = "connect-fn"

        def health(self) -> dict[str, Any]:
            return {"active_version": "v2025"}

        def versions(self) -> Versions:
            return versions()

    deps = Deps()
    pipeline = types.ModuleType("nyaya.pipeline")
    pipeline.build_deps = lambda settings: deps  # type: ignore[attr-defined]
    pipeline.ask = lambda request, d: (calls.append(("ask", d)), ANSWERED)[1]  # type: ignore[attr-defined]
    pipeline.search = lambda request, d: SEARCHED  # type: ignore[attr-defined]
    pipeline.RetrievalCache = lambda: "cache"  # type: ignore[attr-defined]
    trace = types.ModuleType("nyaya.trace")
    trace.record_from_response = lambda req, resp, error=None: ("record", error)  # type: ignore[attr-defined]
    trace.write_trace = lambda connect, record: calls.append(("trace", connect, record))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nyaya.pipeline", pipeline)
    monkeypatch.setitem(sys.modules, "nyaya.trace", trace)
    import nyaya

    monkeypatch.setattr(nyaya, "pipeline", pipeline, raising=False)
    monkeypatch.setattr(nyaya, "trace", trace, raising=False)

    b = PipelineBackend(load_settings(env_file=None))
    req = AskRequest(question="q")
    assert b.ask(req) is ANSWERED
    assert b.search(req) is SEARCHED
    assert deps.retrieval_cache == "cache"
    assert b.get_judgment(JUDGMENT.path) is JUDGMENT
    assert b.get_judgment("nope") is None
    assert b.get_chunk(CHUNK.chunk_id) is CHUNK
    assert b.get_chunk("nope") is None
    assert b.health() == {"active_version": "v2025"}
    assert b.versions() == versions()
    b.write_trace(req, ANSWERED, "timeout")
    assert b.get_cited(JUDGMENT.path) == CITED
    assert b.get_cited("broken") == []  # the reader still opens without migration 004
    assert calls == [("ask", deps), ("trace", "connect-fn", ("record", "timeout"))]


def test_page_searches_before_it_asks() -> None:
    """The page shows /search passages first, then renders the /ask answer."""
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    start = js.index("async function onSubmit")
    body = js[start : js.index("\n}\n", start)]
    assert 0 <= body.index('post("/search"') < body.index('post("/ask"')
    # citation chips find their passage card by chunk_id
    assert "focusSource(c.chunk_id, c.quote)" in js


# --- POST /ask/stream (stream, then replace) and the flags on /health ------------------


def stream_settings(on: bool = True):
    s = load_settings(env_file=None)
    return s.model_copy(update={"llm": s.llm.model_copy(update={"stream": on})})


class StreamingBackend(FakeBackend):
    def ask_stream(self, request: AskRequest, on_event: Any) -> AskResponse:
        if request.question == "boom":
            raise RuntimeError("database went away")
        if request.question == "slow":
            self.release.wait(5)
        on_event({"type": "draft", "index": 0, "sentence": "A criminal case may be quashed."})
        on_event({"type": "reset"})
        on_event({"type": "draft", "index": 0, "sentence": "धारा 21 — again."})
        return self.ask(request)


def stream_client(backend: FakeBackend, on: bool = True) -> TestClient:
    return TestClient(create_app(backend, settings=stream_settings(on), request_timeout_s=0.3))


def events(r: Any) -> list[dict[str, Any]]:
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("application/x-ndjson")
    return [json.loads(line) for line in r.text.splitlines() if line.strip()]


def test_health_reports_both_flags_off_by_default(client: TestClient) -> None:
    data = client.get("/health").json()
    assert data["stream"] is False and data["rewrite_before_refusal"] is False


def test_ask_stream_is_404_when_the_flag_is_off(client: TestClient) -> None:
    assert client.post("/ask/stream", json={"question": "civil fir"}).status_code == 404


def test_ask_stream_sends_drafts_then_the_checked_response() -> None:
    backend = StreamingBackend()
    with stream_client(backend) as c:
        assert c.get("/health").json()["stream"] is True
        got = events(c.post("/ask/stream", json={"question": "civil fir"}))
    assert [e["type"] for e in got] == ["draft", "reset", "draft", "final"]
    assert got[2]["sentence"] == "धारा 21 — again."
    final = AskResponse.model_validate(got[-1]["response"])
    assert final == ANSWERED  # the same response /ask gives
    assert backend.traces == []  # the pipeline traces a finished request


def test_ask_stream_failure_ends_with_an_error_response_and_a_trace() -> None:
    backend = StreamingBackend()
    with stream_client(backend) as c:
        got = events(c.post("/ask/stream", json={"question": "boom"}))
    assert [e["type"] for e in got] == ["final"]
    assert got[0]["response"]["status"] == "error"
    (_, resp, error) = backend.traces[0]
    assert resp.status is Status.ERROR and "database went away" in (error or "")


def test_ask_stream_timeout_ends_with_an_error_response() -> None:
    backend = StreamingBackend()
    with stream_client(backend) as c:
        got = events(c.post("/ask/stream", json={"question": "slow"}))
        backend.release.set()
    assert got[-1]["type"] == "final" and got[-1]["response"]["status"] == "error"
    assert "timeout" in (backend.traces[0][2] or "")


def test_ask_stream_rejects_invalid_requests() -> None:
    with stream_client(StreamingBackend()) as c:
        assert c.post("/ask/stream", json={"question": ""}).status_code == 422


def test_ask_accepts_allow_rewrite(client: TestClient, backend: FakeBackend) -> None:
    ask(client, "civil fir", allow_rewrite=False)
    assert backend.asked[-1].allow_rewrite is False


def test_page_streams_only_when_the_server_says_so_and_falls_back_to_ask() -> None:
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    start = js.index("async function onSubmit")
    body = js[start : js.index("\n}\n", start)]
    # the stream is tried first, only with the flag, and /ask stays the fallback
    assert "if (streamAnswers)" in body
    assert body.index("askStream(body") < body.index('post("/ask"')
    assert 'post("/ask/stream"' not in body
    assert "streamAnswers = h.stream === true" in js
    stream = _js_function(js, "askStream")
    assert '"/ask/stream"' in stream and "getReader()" in stream
    drafts = _js_function(js, "renderDrafts")
    assert "Checking quotes" in drafts
    for field in (".quote", ".label", ".citations", "passage_label"):
        assert field not in drafts  # drafts show the sentence text only


def test_page_never_rewrites_twice() -> None:
    """Plain-language mode or "exact words": the server must not rewrite again."""
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    start = js.index("async function onSubmit")
    body = js[start : js.index("\n}\n", start)]
    assert "if (rewriteFirst || keepWordsOnce) body.allow_rewrite = false;" in body
    assert body.index("body.allow_rewrite") < body.index("keepWordsOnce = false")
    assert "s.data.searched_as" in body


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_page_reads_the_event_stream() -> None:
    """askStream with a fake fetch: lines split across reads, drafts, then the final."""
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    final = {"status": "answered", "answer": []}
    lines = [
        {"type": "draft", "index": 0, "sentence": "One — धारा."},
        {"type": "reset"},
        {"type": "draft", "index": 0, "sentence": "Two."},
        {"type": "final", "response": final},
    ]
    text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines)
    script = (
        "const shown = [];\n"
        "const $ = () => ({});\n"
        "const clear = () => {};\n"
        "const el = () => ({ append() {} });\n"
        + "async "
        + _js_function(js, "askStream")
        + "\nfunction renderDrafts(d) { shown.push(d.slice()); }\n"
        + f"const text = {json.dumps(text)};\n"
        + "const bytes = new TextEncoder().encode(text);\n"
        + "const cuts = [0, 5, 31, 32, 60, bytes.length];\n"
        + "function response(ok, parts) {\n"
        + "  let i = 0;\n"
        + "  const body = new ReadableStream({ pull(c) {\n"
        + "    if (i < parts.length) c.enqueue(parts[i++]); else c.close(); } });\n"
        + "  return { ok, body };\n"
        + "}\n"
        + "const parts = cuts.slice(1).map((end, k) => bytes.slice(cuts[k], end));\n"
        + "(async () => {\n"
        + "  globalThis.fetch = async () => response(true, parts);\n"
        + "  const good = await askStream({ question: 'q' });\n"
        + "  globalThis.fetch = async () => response(false, []);\n"
        + "  const off = await askStream({ question: 'q' });\n"
        + "  globalThis.fetch = async () => response(true, [bytes.slice(0, 40)]);\n"
        + "  const cut = await askStream({ question: 'q' });\n"
        + "  globalThis.fetch = async () => { throw new TypeError('network'); };\n"
        + "  const down = await askStream({ question: 'q' });\n"
        + "  console.log(JSON.stringify({ good, off, cut, down, shown }));\n"
        + "})();\n"
    )
    out = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
        encoding="utf-8",
    ).stdout
    got = json.loads(out)
    assert got["good"] == {"data": final}
    assert got["off"] == {"failed": True}  # 404: the page falls back to /ask
    assert got["cut"] == {"failed": True}  # no final event
    assert got["down"] == {"failed": True}
    assert got["shown"][:3] == [["One — धारा."], [], ["Two."]]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_reader_groups_cited_cases_and_links_only_loaded_ones() -> None:
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    fake_dom = (
        "class N { constructor(t) { this.tag = t; this.children = []; this.attrs = {};"
        " this.textContent = ''; this.className = ''; }"
        " setAttribute(k, v) { this.attrs[k] = v; } append(...c) { this.children.push(...c); }"
        " addEventListener() {} }\n"
        "const document = { createElement: (t) => new N(t), createTextNode: (s) => ({ s }) };\n"
    )
    cited = [c.model_dump(mode="json") for c in CITED] + [
        {"ordinal": 2, "citation": "[2007] (9) SCR 1113", "treatment": "relied on", "para": "27"}
    ]
    script = (
        fake_dom
        + _js_function(js, "el")
        + _js_function(js, "citedItem")
        + _js_function(js, "citedSection")
        + f"\nconst d = citedSection({json.dumps(cited)});"
        + "\nconst out = { summary: d.children[0].textContent, groups: [] };"
        + "\nfor (const n of d.children.slice(1)) {"
        + "\n  if (n.tag === 'h2') out.groups.push({ name: n.textContent, items: [] });"
        + "\n  else out.groups[out.groups.length - 1].items = n.children.map((li) =>"
        + "\n    [li.children[0].tag, li.children[0].attrs.href || null,"
        + "\n     li.children[0].textContent,"
        + "\n     li.children[1] ? li.children[1].textContent : null]);"
        + "\n}"
        + "\nconsole.log(JSON.stringify(out));"
    )
    out = json.loads(
        subprocess.run(
            ["node", "-e", script], capture_output=True, text=True, check=True, timeout=30
        ).stdout
    )
    assert out["summary"] == "Cases cited (3, 1 in this collection)"
    assert out["groups"] == [
        {
            "name": "Relied on",
            "items": [
                [
                    "span",
                    None,
                    "Kunhayammed v. State of Kerala",
                    "[2000] Supp. 1 SCR 538 : (2000) 6 SCC 359",
                ],
                ["span", None, "[2007] (9) SCR 1113", "para 27"],
            ],
        },
        {
            "name": "Referred to",
            "items": [
                [
                    "a",
                    "/judgment/2019_9_1036_1050",
                    "Surinder Pal Soni v. Sohan Lal",
                    "[2019] 9 SCR 1036",
                ]
            ],
        },
    ]
