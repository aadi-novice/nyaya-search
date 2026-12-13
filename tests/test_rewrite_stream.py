"""Two flagged features of the pipeline, with fakes only:

* one query rewrite before a refusal (`rewrite.before_refusal`);
* stream, then replace (`llm.stream`, `ask(..., on_event=...)`).
"""

from __future__ import annotations

import json

import pytest

from nyaya.answer.llm_client import LLMBadJSON, LLMUnavailable
from nyaya.contracts import AskRequest, Status
from nyaya.pipeline import RetrievalCache, ask, search
from test_pipeline import C1, GOOD_OUTPUT, QUOTE, SETTINGS, make_deps, req

LEGAL_Q = "Is the right to a speedy trial part of the right to life under Article 21?"
TYPED = "my case is taking forever, can they keep me waiting like this"


def settings(before_refusal=False, stream=False):
    return SETTINGS.model_copy(
        update={
            "rewrite": SETTINGS.rewrite.model_copy(update={"before_refusal": before_refusal}),
            "llm": SETTINGS.llm.model_copy(update={"stream": stream}),
        }
    )


class ScriptLLM:
    """complete_json returns (or raises) its scripted replies in order."""

    model = "fake-llm"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system, user, timeout, history=(), *, json_mode=None):
        self.calls.append((system, user))
        r = self.replies.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r


class QuestionReranker:
    """Scores the speedy-trial passage high only for questions containing `good`."""

    def __init__(self, good="Article 21", model="qwen"):
        self.good = good
        self.model = model
        self.questions: list[str] = []

    def score(self, question, documents):
        self.questions.append(question)
        hit = self.good is not None and self.good in question
        return [0.9 if hit and "speedy trial" in d else 0.1 for d in documents]


def rewrite_deps(llm, *, on=True, reranker=None, **kw):
    return make_deps(
        settings=settings(before_refusal=on),
        llm=llm,
        reranker=reranker or QuestionReranker(),
        **kw,
    )


# --- rewrite before refusal ---------------------------------------------------------


def test_off_by_default_no_extra_llm_call():
    assert SETTINGS.rewrite.before_refusal is False and SETTINGS.llm.stream is False
    llm = ScriptLLM()
    deps, traces = rewrite_deps(llm, on=False)
    resp = ask(req(TYPED), deps)
    assert resp.status is Status.REFUSED and resp.searched_as is None
    assert llm.calls == []
    assert "rewrite" not in traces[0].rows_returned
    assert search(req(TYPED), deps).status is Status.REFUSED and llm.calls == []


def test_refused_question_is_rescued_by_one_rewrite():
    llm = ScriptLLM({"legal_question": LEGAL_Q}, GOOD_OUTPUT)
    deps, traces = rewrite_deps(llm)
    resp = ask(req(TYPED), deps)
    assert resp.status is Status.ANSWERED
    assert resp.searched_as == LEGAL_Q
    assert resp.answer[0].citations[0].chunk_id == C1
    assert len(llm.calls) == 2  # the rewrite, then the answer
    assert "Never add a fact" in llm.calls[0][0] and TYPED in llm.calls[0][1]
    assert LEGAL_Q in llm.calls[1][1]  # the answer is written for the question searched
    assert deps.reranker.questions == [TYPED, LEGAL_Q]
    assert {"rewrite", "retry_rerank", "retry_embed", "rerank"} <= set(resp.timings_ms)
    (t,) = traces
    assert t.question == TYPED and t.status == "answered"
    rw = t.rows_returned["rewrite"]
    assert rw["rescued"] is True and rw["rewritten"] == LEGAL_Q and rw["question"] == TYPED
    assert rw["top_score_before"] == pytest.approx(0.1)
    assert rw["top_score_after"] == pytest.approx(0.9)
    assert rw["threshold_before"] == rw["threshold_after"] == 0.35
    assert t.top_score == pytest.approx(0.9)  # the gate saw the retry's score


def test_still_refused_after_the_rewrite():
    llm = ScriptLLM({"legal_question": "Some other legal question about delay?"})
    deps, traces = rewrite_deps(llm)
    resp = ask(req(TYPED), deps)
    assert resp.status is Status.REFUSED and resp.searched_as is None
    assert len(llm.calls) == 1  # the rewrite only, no answer call
    assert resp.nearest_passages  # the first retrieval's nearest passages
    rw = traces[0].rows_returned["rewrite"]
    assert rw["rescued"] is False
    assert rw["top_score_before"] == pytest.approx(0.1)
    assert rw["top_score_after"] == pytest.approx(0.1)


def test_a_passing_question_is_never_rewritten():
    llm = ScriptLLM(GOOD_OUTPUT)
    deps, traces = rewrite_deps(llm)
    assert ask(req(), deps).status is Status.ANSWERED
    assert len(llm.calls) == 1 and "rewrite" not in traces[0].rows_returned


def test_skipped_when_the_page_already_rewrote_it():
    llm = ScriptLLM()
    deps, traces = rewrite_deps(llm)
    resp = ask(AskRequest(question=TYPED, allow_rewrite=False), deps)
    assert resp.status is Status.REFUSED and llm.calls == []
    assert "rewrite" not in traces[0].rows_returned
    assert search(AskRequest(question=TYPED, allow_rewrite=False), deps).searched_as is None
    assert llm.calls == []


def test_skipped_for_a_citation_that_falls_back_to_hybrid():
    llm = ScriptLLM()
    deps, _ = rewrite_deps(llm)
    resp = ask(req("[2030] 9 S.C.R. 1 delay in trial"), deps)  # cites, but resolves to nothing
    assert resp.status is Status.REFUSED and llm.calls == []
    assert search(req("[2030] 9 S.C.R. 1 delay"), deps).status is Status.REFUSED
    assert llm.calls == []


def test_skipped_without_an_llm():
    deps, traces = rewrite_deps(None)
    resp = ask(req(TYPED), deps)
    assert resp.status is Status.REFUSED
    assert "rewrite" not in traces[0].rows_returned


def test_skipped_when_too_little_time_is_left():
    now = [0.0]

    def clock():
        now[0] += 4.0  # every stage takes 4 s
        return now[0]

    llm = ScriptLLM()
    deps, traces = rewrite_deps(llm, clock=clock)
    resp = ask(req(TYPED), deps)
    assert resp.status is Status.REFUSED and llm.calls == []
    assert traces[0].rows_returned["rewrite"]["note"].startswith("skipped")


@pytest.mark.parametrize(
    "reply",
    [
        {"legal_question": TYPED},  # unchanged
        LLMUnavailable("RateLimitError"),
        LLMBadJSON("invalid JSON", "x"),
        {"legal_question": ""},
    ],
)
def test_an_unusable_rewrite_keeps_the_refusal_without_a_second_search(reply):
    llm = ScriptLLM(reply)
    reranker = QuestionReranker()
    deps, traces = rewrite_deps(llm, reranker=reranker)
    assert ask(req(TYPED), deps).status is Status.REFUSED
    assert reranker.questions == [TYPED]
    rw = traces[0].rows_returned["rewrite"]
    assert rw["rescued"] is False and rw["note"]


def test_no_candidates_without_filters_is_also_rescued():
    from test_pipeline import FakeEngine

    class Engine(FakeEngine):
        def keyword(self, question, filters, k):
            return super().keyword(question, filters, k) if "Article 21" in question else []

        def vector(self, qvec, filters, k, exact):
            return []

    llm = ScriptLLM({"legal_question": LEGAL_Q}, GOOD_OUTPUT)
    deps, _ = rewrite_deps(llm, engine=Engine())
    resp = ask(req(TYPED), deps)
    assert resp.status is Status.ANSWERED and resp.searched_as == LEGAL_Q


def test_no_match_with_filters_is_not_rewritten():
    from test_pipeline import FakeEngine

    llm = ScriptLLM()
    deps, _ = rewrite_deps(llm, engine=FakeEngine(keyword=(), vector=()))
    assert ask(req(TYPED, year_from=2020), deps).status is Status.NO_MATCH_WITH_FILTERS
    assert llm.calls == []


def test_a_retry_with_the_fallback_reranker_uses_the_fallback_threshold():
    class FailsOnRewrite(QuestionReranker):
        def score(self, question, documents):
            if "Article 21" in question:
                raise RuntimeError("CUDA out of memory")
            return super().score(question, documents)

    from test_pipeline import FakeReranker

    llm = ScriptLLM({"legal_question": LEGAL_Q}, GOOD_OUTPUT)
    deps, traces = rewrite_deps(
        llm,
        reranker=FailsOnRewrite(),
        fallback_reranker=FakeReranker("cohere", {"speedy trial": 0.25}),
    )
    resp = ask(req(TYPED), deps)
    # 0.25 clears the fallback threshold 0.20, not the primary 0.35
    assert resp.status is Status.ANSWERED
    assert resp.versions.reranker_fallback_used and resp.versions.reranker_model == "cohere"
    rw = traces[0].rows_returned["rewrite"]
    assert rw["threshold_before"] == 0.35 and rw["threshold_after"] == 0.20


# --- /search then /ask: the cache carries the decision ----------------------------------


def test_search_rescues_and_ask_answers_the_same_rewritten_question():
    llm = ScriptLLM({"legal_question": LEGAL_Q}, GOOD_OUTPUT)
    deps, traces = rewrite_deps(llm, retrieval_cache=RetrievalCache())
    found = search(req(TYPED), deps)
    assert found.status is Status.PASSAGES and found.searched_as == LEGAL_Q
    assert found.passages[0].chunk_id == C1 and found.top_score == pytest.approx(0.9)
    assert len(llm.calls) == 1 and deps.reranker.questions == [TYPED, LEGAL_Q]
    resp = ask(req(TYPED), deps)  # the page sends the question as typed
    assert resp.status is Status.ANSWERED and resp.searched_as == LEGAL_Q
    assert len(llm.calls) == 2 and LEGAL_Q in llm.calls[1][1]  # no second rewrite
    assert deps.reranker.questions == [TYPED, LEGAL_Q]  # no second retrieval
    assert "retrieval_cache" in resp.timings_ms
    rw = traces[0].rows_returned["rewrite"]
    assert rw["rescued"] is True and rw["top_score_before"] == pytest.approx(0.1)


def test_search_still_refused_and_ask_refuses_without_another_rewrite():
    llm = ScriptLLM({"legal_question": "Another question?"})
    deps, traces = rewrite_deps(llm, retrieval_cache=RetrievalCache())
    assert search(req(TYPED), deps).status is Status.REFUSED
    resp = ask(req(TYPED), deps)
    assert resp.status is Status.REFUSED and resp.searched_as is None
    assert len(llm.calls) == 1
    assert traces[0].rows_returned["rewrite"]["rescued"] is False


def test_allow_rewrite_is_part_of_the_cache_key():
    llm = ScriptLLM({"legal_question": LEGAL_Q})
    deps, _ = rewrite_deps(llm, retrieval_cache=RetrievalCache())
    assert search(req(TYPED), deps).searched_as == LEGAL_Q
    # the reader asked for their exact words: not the rescued entry
    resp = ask(AskRequest(question=TYPED, allow_rewrite=False), deps)
    assert resp.status is Status.REFUSED and resp.searched_as is None
    assert len(llm.calls) == 1


# --- stream, then replace -------------------------------------------------------------


class StreamLLM(ScriptLLM):
    """stream_json sends the reply in small pieces; `fail_after` raises mid-stream."""

    def __init__(self, *replies, streamed=GOOD_OUTPUT, piece=7, fail_after=None):
        super().__init__(*replies)
        self.streamed = streamed
        self.piece = piece
        self.fail_after = fail_after
        self.stream_calls = 0

    def stream_json(self, system, user, timeout, *, on_text):
        self.stream_calls += 1
        text = json.dumps(self.streamed, ensure_ascii=False)
        for i in range(0, len(text), self.piece):
            if self.fail_after is not None and i >= self.fail_after:
                raise LLMUnavailable("RateLimitError: 429 mid-stream")
            on_text(text[i : i + self.piece])
        return json.loads(text)


def test_stream_emits_drafts_then_the_same_checked_answer():
    llm = StreamLLM()
    deps, traces = make_deps(settings=settings(stream=True), llm=llm)
    events: list[dict] = []
    resp = ask(req(), deps, on_event=events.append)
    assert llm.stream_calls == 1 and llm.calls == []
    assert [e["type"] for e in events] == ["draft", "draft"]
    assert [e["index"] for e in events] == [0, 1]
    assert [e["sentence"] for e in events] == [s["sentence"] for s in GOOD_OUTPUT["sentences"]]
    # the final response is the checked one, exactly as without streaming
    plain, _ = make_deps(llm=ScriptLLM(GOOD_OUTPUT))
    expected = ask(req(), plain)
    assert [s.sentence for s in resp.answer] == [s.sentence for s in expected.answer]
    assert [u.reason for u in resp.unverified] == [u.reason for u in expected.unverified]
    assert resp.status is Status.ANSWERED and "stream_error" not in traces[0].rows_returned


def test_stream_failure_mid_way_falls_back_to_the_plain_call():
    llm = StreamLLM(GOOD_OUTPUT, fail_after=80)
    deps, traces = make_deps(settings=settings(stream=True), llm=llm)
    events: list[dict] = []
    resp = ask(req(), deps, on_event=events.append)
    assert resp.status is Status.ANSWERED
    assert resp.answer[0].citations[0].quote == QUOTE
    assert events[-1] == {"type": "reset"}
    assert len(llm.calls) == 1  # the non-streamed call
    assert "429" in traces[0].rows_returned["stream_error"]


def test_stream_bad_json_falls_back_to_the_plain_call_with_its_repair():
    llm = StreamLLM(LLMBadJSON("invalid JSON", "x"), GOOD_OUTPUT, streamed={"answer": "x"})
    deps, _ = make_deps(settings=settings(stream=True), llm=llm)
    events: list[dict] = []
    resp = ask(req(), deps, on_event=events.append)
    assert resp.status is Status.ANSWERED and len(llm.calls) == 2  # the call and its repair
    assert events == [{"type": "reset"}]


def test_stream_flag_off_ignores_on_event():
    llm = StreamLLM(GOOD_OUTPUT)
    deps, _ = make_deps(llm=llm)
    events: list[dict] = []
    assert ask(req(), deps, on_event=events.append).status is Status.ANSWERED
    assert llm.stream_calls == 0 and events == []


def test_stream_with_an_llm_that_cannot_stream_uses_the_plain_call():
    llm = ScriptLLM(GOOD_OUTPUT)
    deps, _ = make_deps(settings=settings(stream=True), llm=llm)
    events: list[dict] = []
    assert ask(req(), deps, on_event=events.append).status is Status.ANSWERED
    assert events == [] and len(llm.calls) == 1
