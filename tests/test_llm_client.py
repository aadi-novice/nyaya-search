from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from nyaya.answer.llm_client import (
    LLMBadJSON,
    LLMClient,
    LLMUnavailable,
    generate_answer,
    parse_json_object,
)
from nyaya.config import load_settings

SETTINGS = load_settings(env_file=None)
GOOD = {"sentences": [{"sentence": "s", "citations": [{"label": "P1", "quote": "q"}]}], "gaps": []}
REQ = httpx.Request("POST", "http://llm.test/v1/chat/completions")


def reply(content, finish_reason="stop"):
    msg = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)])


class FakeOpenAI:
    """Stands in for openai.OpenAI: returns or raises the scripted results in order."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        r = self.results.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r


def client(*results):
    fake = FakeOpenAI(*results)
    return LLMClient(model="m", max_output_tokens=800, client=fake), fake


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


# --- complete_json -------------------------------------------------------------


def test_complete_json_sends_budget_temperature_and_json_mode():
    llm, fake = client(reply(json.dumps(GOOD)))
    assert llm.complete_json("SYS", "USER", timeout=7) == GOOD
    call = fake.calls[0]
    assert call["model"] == "m"
    assert call["temperature"] == 0
    assert call["max_tokens"] == 800
    assert call["timeout"] == 7
    assert call["response_format"] == {"type": "json_object"}
    assert call["messages"] == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USER"},
    ]


def test_json_mode_can_be_switched_off():
    fake = FakeOpenAI(reply("{}"))
    LLMClient(model="m", max_output_tokens=10, client=fake, json_mode=False).complete_json(
        "s", "u", timeout=1
    )
    assert "response_format" not in fake.calls[0]


@pytest.mark.parametrize(
    "exc",
    [
        openai.APITimeoutError(request=REQ),
        openai.APIConnectionError(request=REQ),
        openai.RateLimitError("slow down", response=httpx.Response(429, request=REQ), body=None),
        openai.InternalServerError("boom", response=httpx.Response(503, request=REQ), body=None),
        openai.BadRequestError("bad", response=httpx.Response(400, request=REQ), body=None),
        httpx.ReadTimeout("read timeout"),
    ],
)
def test_transport_and_server_errors_are_unavailable(exc):
    llm, _ = client(exc)
    with pytest.raises(LLMUnavailable):
        llm.complete_json("s", "u", timeout=1)


@pytest.mark.parametrize(
    "result",
    [
        reply("not json"),
        reply(None),
        reply("[1, 2]"),
        reply('{"sentences": ['),
        SimpleNamespace(choices=[]),
    ],
)
def test_bad_replies_raise_bad_json_with_raw_text(result):
    llm, _ = client(result)
    with pytest.raises(LLMBadJSON) as info:
        llm.complete_json("s", "u", timeout=1)
    assert info.value.error


def test_truncated_reply_says_so():
    llm, _ = client(reply('{"sentences": [', finish_reason="length"))
    with pytest.raises(LLMBadJSON, match="max_output_tokens"):
        llm.complete_json("s", "u", timeout=1)


def test_parse_strips_code_fences():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('```\n{"a": 1}\n```') == {"a": 1}


def test_history_is_appended_after_user():
    llm, fake = client(reply("{}"))
    extra = [{"role": "assistant", "content": "x"}, {"role": "user", "content": "fix"}]
    llm.complete_json("s", "u", timeout=1, history=extra)
    assert fake.calls[0]["messages"][2:] == extra


def test_from_settings_requires_llm_secrets(monkeypatch):
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(LLMUnavailable, match="LLM_MODEL"):
        LLMClient.from_settings(load_settings(env_file=None))


def test_from_settings_builds_client(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "gemini-test")
    llm = LLMClient.from_settings(load_settings(env_file=None))
    assert llm.model == "gemini-test"
    assert llm.max_output_tokens == SETTINGS.llm.max_output_tokens


# --- generate_answer (timeouts and the repair retry) ----------------------------


def test_generate_answer_first_try():
    llm, fake = client(reply(json.dumps(GOOD)))
    clock = Clock()
    result = generate_answer(llm, "s", "u", started_at=clock(), settings=SETTINGS, clock=clock)
    assert result.output == GOOD
    assert result.attempts == 1 and not result.repaired
    assert fake.calls[0]["timeout"] == SETTINGS.timeouts.llm_s


def test_first_call_timeout_capped_by_request_limit():
    llm, fake = client(reply(json.dumps(GOOD)))
    clock = Clock(100.0)
    started = 100.0 - (SETTINGS.timeouts.request_s - 5)  # 5 s of the hard limit left
    generate_answer(llm, "s", "u", started_at=started, settings=SETTINGS, clock=clock)
    assert fake.calls[0]["timeout"] == pytest.approx(5)


def test_no_time_left_is_unavailable():
    llm, fake = client()
    clock = Clock(100.0)
    started = 100.0 - SETTINGS.timeouts.request_s
    with pytest.raises(LLMUnavailable, match="no time"):
        generate_answer(llm, "s", "u", started_at=started, settings=SETTINGS, clock=clock)
    assert fake.calls == []


def test_repair_retry_sends_parse_error_back():
    llm, fake = client(reply("oops"), reply(json.dumps(GOOD)))
    clock = Clock()
    result = generate_answer(llm, "s", "u", started_at=clock(), settings=SETTINGS, clock=clock)
    assert result.output == GOOD and result.repaired and result.attempts == 2
    repair_msgs = fake.calls[1]["messages"]
    assert repair_msgs[2] == {"role": "assistant", "content": "oops"}
    assert repair_msgs[3]["role"] == "user" and "not valid" in repair_msgs[3]["content"]
    # the repair timeout is what is left before the answer deadline, at most llm_s
    assert fake.calls[1]["timeout"] <= SETTINGS.timeouts.llm_s


def test_wrong_shape_triggers_repair():
    llm, fake = client(reply('{"answer": "x"}'), reply(json.dumps(GOOD)))
    clock = Clock()
    result = generate_answer(llm, "s", "u", started_at=clock(), settings=SETTINGS, clock=clock)
    assert result.repaired
    assert "sentences" in fake.calls[1]["messages"][3]["content"]


def test_missing_gaps_and_bad_gaps_shape():
    llm, _ = client(reply('{"sentences": []}'))
    clock = Clock()
    out = generate_answer(llm, "s", "u", started_at=clock(), settings=SETTINGS, clock=clock)
    assert out.output == {"sentences": [], "gaps": []}
    llm, _ = client(reply('{"sentences": [], "gaps": "none"}'), reply('{"sentences": []}'))
    out = generate_answer(llm, "s", "u", started_at=clock(), settings=SETTINGS, clock=clock)
    assert out.repaired


def test_no_repair_when_too_little_time_remains():
    llm, fake = client(reply("oops"))
    clock = Clock(100.0)
    left = SETTINGS.llm.repair_min_seconds_left - 0.5
    started = 100.0 - (SETTINGS.timeouts.answer_deadline_s - left)
    with pytest.raises(LLMBadJSON):
        generate_answer(llm, "s", "u", started_at=started, settings=SETTINGS, clock=clock)
    assert len(fake.calls) == 1


def test_only_one_repair():
    llm, fake = client(reply("oops"), reply("still bad"))
    clock = Clock()
    with pytest.raises(LLMBadJSON):
        generate_answer(llm, "s", "u", started_at=clock(), settings=SETTINGS, clock=clock)
    assert len(fake.calls) == 2


def test_unavailable_during_repair_propagates():
    llm, _ = client(reply("oops"), openai.APITimeoutError(request=REQ))
    clock = Clock()
    with pytest.raises(LLMUnavailable):
        generate_answer(llm, "s", "u", started_at=clock(), settings=SETTINGS, clock=clock)


def test_reasoning_effort_is_sent_only_when_set():
    llm, fake = client(reply(json.dumps(GOOD)))
    llm.complete_json("s", "u", timeout=1)
    assert "reasoning_effort" not in fake.calls[0]
    fake2 = FakeOpenAI(reply(json.dumps(GOOD)))
    LLMClient(model="m", max_output_tokens=10, client=fake2, reasoning_effort="low").complete_json(
        "s", "u", timeout=1
    )
    assert fake2.calls[0]["reasoning_effort"] == "low"


def test_last_usage_is_kept_for_the_eval_harness():
    with_usage = reply(json.dumps(GOOD))
    with_usage.usage = SimpleNamespace(prompt_tokens=120, completion_tokens=30, total_tokens=150)
    bad = reply("not json")
    bad.usage = SimpleNamespace(prompt_tokens=100, completion_tokens=5, total_tokens=105)
    llm, _ = client(with_usage, reply(json.dumps(GOOD)), bad)
    llm.complete_json("s", "u", timeout=5)
    assert llm.last_usage == {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
    llm.complete_json("s", "u", timeout=5)
    assert llm.last_usage is None  # the provider sent no usage
    with pytest.raises(LLMBadJSON):
        llm.complete_json("s", "u", timeout=5)
    assert llm.last_usage["total_tokens"] == 105  # a bad reply still used tokens


# --- the provider's own JSON-mode rejection (Groq HTTP 400) ---------------------


def json_400(code="json_validate_failed", failed_generation="", wrapped=False):
    body = {
        "message": "Failed to validate JSON.",
        "type": "invalid_request_error",
        "code": code,
        "failed_generation": failed_generation,
    }
    if wrapped:
        body = {"error": body}
    return openai.BadRequestError(
        "Failed to validate JSON", response=httpx.Response(400, request=REQ), body=body
    )


@pytest.mark.parametrize("code", ["json_validate_failed", "json_generate_failed"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_provider_json_rejection_is_bad_json_not_unavailable(code, wrapped):
    llm, _ = client(json_400(code, wrapped=wrapped))
    with pytest.raises(LLMBadJSON, match=code) as info:
        llm.complete_json("s", "u", timeout=1)
    assert info.value.raw is None  # empty failed_generation: no reply text to send back


def test_provider_json_rejection_keeps_the_rejected_text():
    llm, _ = client(json_400(failed_generation='{"sentences": ['))
    with pytest.raises(LLMBadJSON) as info:
        llm.complete_json("s", "u", timeout=1)
    assert info.value.raw == '{"sentences": ['


def test_other_400s_stay_unavailable():
    exc = openai.BadRequestError(
        "context too long",
        response=httpx.Response(400, request=REQ),
        body={"code": "context_length_exceeded", "message": "too long"},
    )
    llm, _ = client(exc)
    with pytest.raises(LLMUnavailable):
        llm.complete_json("s", "u", timeout=1)


def test_provider_json_rejection_is_repaired_without_an_empty_assistant_turn():
    llm, fake = client(json_400(), reply(json.dumps(GOOD)))
    clock = Clock()
    result = generate_answer(llm, "s", "u", started_at=clock(), settings=SETTINGS, clock=clock)
    assert result.output == GOOD and result.repaired and result.attempts == 2
    repair_msgs = fake.calls[1]["messages"]
    assert [m["role"] for m in repair_msgs] == ["system", "user", "user"]
    assert "not valid" in repair_msgs[2]["content"]


def test_repair_after_provider_json_rejection_drops_json_mode():
    llm, fake = client(json_400(), reply(json.dumps(GOOD)))
    clock = Clock()
    generate_answer(llm, "s", "u", started_at=clock(), settings=SETTINGS, clock=clock)
    assert fake.calls[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in fake.calls[1]


def test_repair_after_an_ordinary_bad_reply_keeps_json_mode():
    llm, fake = client(reply("oops"), reply(json.dumps(GOOD)))
    clock = Clock()
    generate_answer(llm, "s", "u", started_at=clock(), settings=SETTINGS, clock=clock)
    assert fake.calls[1]["response_format"] == {"type": "json_object"}


def test_json_mode_can_be_switched_on_for_one_call():
    fake = FakeOpenAI(reply("{}"))
    llm = LLMClient(model="m", max_output_tokens=800, client=fake, json_mode=False)
    llm.complete_json("s", "u", timeout=1, json_mode=True)
    assert fake.calls[0]["response_format"] == {"type": "json_object"}


# --- stream_json and stream_answer (stream, then replace) ---------------------------


def chunk(text=None, finish_reason=None, choices=True):
    if not choices:
        return SimpleNamespace(choices=[], usage=None)
    delta = SimpleNamespace(content=text)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)], usage=None
    )


class FakeStream:
    """An SDK stream: yields the chunks, raises an exception item, records close()."""

    def __init__(self, items):
        self.items = list(items)
        self.closed = False

    def __iter__(self):
        for item in self.items:
            if isinstance(item, BaseException):
                raise item
            yield item

    def close(self):
        self.closed = True


def pieces(text, n=5):
    return [chunk(text[i : i + n]) for i in range(0, len(text), n)]


def test_stream_json_sends_the_same_request_with_stream_true():
    text = json.dumps(GOOD)
    stream = FakeStream([chunk(choices=False), *pieces(text), chunk(None, "stop")])
    llm, fake = client(stream)
    seen: list[str] = []
    assert llm.stream_json("SYS", "USER", 7, on_text=seen.append) == GOOD
    assert "".join(seen) == text and len(seen) > 1
    call = fake.calls[0]
    assert call["stream"] is True
    assert call["response_format"] == {"type": "json_object"}
    assert call["temperature"] == 0 and call["max_tokens"] == 800 and call["timeout"] == 7
    assert stream.closed


def test_stream_json_error_mid_stream_is_unavailable_and_closes():
    rate = openai.RateLimitError("slow down", response=httpx.Response(429, request=REQ), body=None)
    stream = FakeStream([*pieces('{"sentences": [{"sentence": "a"'), rate])
    llm, _ = client(stream)
    seen: list[str] = []
    with pytest.raises(LLMUnavailable, match="RateLimitError"):
        llm.stream_json("s", "u", 5, on_text=seen.append)
    assert seen and stream.closed


def test_stream_json_provider_json_400_is_bad_json():
    llm, _ = client(json_400())
    with pytest.raises(LLMBadJSON) as info:
        llm.stream_json("s", "u", 5, on_text=lambda t: None)
    assert info.value.json_mode is True


def test_stream_json_cut_off_reply_is_bad_json():
    llm, _ = client(FakeStream([*pieces('{"sentences": [{"sen'), chunk(None, "length")]))
    with pytest.raises(LLMBadJSON, match="cut off"):
        llm.stream_json("s", "u", 5, on_text=lambda t: None)


def test_stream_json_is_held_to_the_whole_timeout():
    clock = Clock(0.0)

    class Slow(FakeStream):
        def __iter__(self):
            for item in self.items:
                clock.t += 2.0  # each piece takes 2 s
                yield item

    stream = Slow(pieces(json.dumps(GOOD), 3))
    fake = FakeOpenAI(stream)
    llm = LLMClient(model="m", max_output_tokens=800, client=fake, clock=clock)
    with pytest.raises(LLMUnavailable, match="longer than 5 s"):
        llm.stream_json("s", "u", 5, on_text=lambda t: None)
    assert stream.closed


def test_stream_answer_drafts_then_result():
    from nyaya.answer.llm_client import stream_answer

    answer = {
        "sentences": [
            {"sentence": "One.", "citations": []},
            {"sentence": "Two.", "citations": []},
        ],
        "gaps": [],
    }
    llm, fake = client(FakeStream(pieces(json.dumps(answer), 4)))
    events: list[dict] = []
    clock = Clock()
    result = stream_answer(
        llm, "s", "u", started_at=clock(), settings=SETTINGS, on_event=events.append, clock=clock
    )
    assert result.output == answer and result.attempts == 1
    assert events == [
        {"type": "draft", "index": 0, "sentence": "One."},
        {"type": "draft", "index": 1, "sentence": "Two."},
    ]
    assert fake.calls[0]["timeout"] == SETTINGS.timeouts.llm_s


def test_stream_answer_falls_back_to_generate_answer():
    from nyaya.answer.llm_client import stream_answer

    boom = openai.APIConnectionError(request=REQ)
    llm, fake = client(
        FakeStream([*pieces('{"sentences": [{"sentence": "a"}'), boom]), reply(json.dumps(GOOD))
    )
    events: list[dict] = []
    errors: list[str] = []
    clock = Clock()
    result = stream_answer(
        llm,
        "s",
        "u",
        started_at=clock(),
        settings=SETTINGS,
        on_event=events.append,
        on_fallback=errors.append,
        clock=clock,
    )
    assert result.output == GOOD
    assert events == [{"type": "draft", "index": 0, "sentence": "a"}, {"type": "reset"}]
    assert "APIConnectionError" in errors[0]
    assert "stream" not in fake.calls[1]  # the fallback is the plain call


def test_stream_answer_no_time_left():
    from nyaya.answer.llm_client import stream_answer

    llm, fake = client()
    clock = Clock(1000.0)
    with pytest.raises(LLMUnavailable):
        stream_answer(
            llm, "s", "u", started_at=0.0, settings=SETTINGS, on_event=lambda e: None, clock=clock
        )
    assert fake.calls == []
