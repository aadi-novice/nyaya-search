"""The answer LLM: one OpenAI-compatible client, temperature 0, JSON object output.

Design, "Answer generation" and file 33.

* A network error, rate limit, timeout or server error (any API error, in
  fact) raises `LLMUnavailable`; the pipeline then returns `passages`.
* A reply that is not a JSON object raises `LLMBadJSON`, and so does the
  provider's own JSON-mode rejection (HTTP 400 `json_validate_failed` or
  `json_generate_failed`); other 400s stay `LLMUnavailable`. `generate_answer`
  allows one repair retry, sending the parse error back, but only if at least
  `llm.repair_min_seconds_left` seconds remain before
  `timeouts.answer_deadline_s`, measured from when the request arrived.
* No call is given more than `timeouts.llm_s` seconds, nor more than what is
  left of the `timeouts.request_s` hard limit.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import openai

from nyaya.config import Settings


class LLMError(Exception):
    pass


class LLMUnavailable(LLMError):
    """Network error, rate limit, timeout, server error, or no time left."""


class LLMBadJSON(LLMError):
    """The reply was not a JSON object of the expected shape."""

    def __init__(self, error: str, raw: str | None = None, *, json_mode: bool = False) -> None:
        super().__init__(error)
        self.error = error
        self.raw = raw
        # True when the provider's JSON mode itself rejected the reply; the
        # repair is then sent without JSON mode (see `generate_answer`)
        self.json_mode = json_mode


class JSONCompleter(Protocol):
    model: str

    def complete_json(
        self,
        system: str,
        user: str,
        timeout: float,
        history: Sequence[dict[str, str]] = (),
        *,
        json_mode: bool | None = None,
    ) -> dict[str, Any]: ...


_FENCE_RE = re.compile(r"^```(?:json)?\s*\n(.*?)\n?```\s*$", re.DOTALL)


def parse_json_object(raw: str) -> dict[str, Any]:
    """Parse one JSON object; a surrounding ``` fence is tolerated."""
    text = raw.strip()
    m = _FENCE_RE.match(text)
    if m:
        text = m.group(1)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMBadJSON(f"invalid JSON: {exc}", raw) from None
    if not isinstance(value, dict):
        raise LLMBadJSON(f"expected a JSON object, got {type(value).__name__}", raw)
    return value


class LLMClient:
    def __init__(
        self,
        *,
        model: str,
        max_output_tokens: int,
        client: Any = None,
        base_url: str | None = None,
        api_key: str | None = None,
        json_mode: bool = True,
        reasoning_effort: str = "",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model = model
        self._clock = clock
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.json_mode = json_mode
        # token counts of the last reply (None if the provider sent none); the
        # evaluation harness reads them to record tokens used per run
        self.last_usage: dict[str, int] | None = None
        # max_retries=0: the time budget is ours to manage, not the SDK's.
        self._client = client or openai.OpenAI(base_url=base_url, api_key=api_key, max_retries=0)

    @classmethod
    def from_settings(cls, settings: Settings, **kwargs: Any) -> LLMClient:
        s = settings.secrets
        missing = [
            name
            for name, value in (
                ("LLM_BASE_URL", s.llm_base_url),
                ("LLM_API_KEY", s.llm_api_key),
                ("LLM_MODEL", s.llm_model),
            )
            if not value
        ]
        if missing:
            raise LLMUnavailable(f"answer LLM not configured: {', '.join(missing)} missing")
        assert s.llm_api_key is not None and s.llm_model is not None
        return cls(
            model=s.llm_model,
            max_output_tokens=settings.llm.max_output_tokens,
            reasoning_effort=settings.llm.reasoning_effort,
            base_url=s.llm_base_url,
            api_key=s.llm_api_key.get_secret_value(),
            **kwargs,
        )

    def complete_json(
        self,
        system: str,
        user: str,
        timeout: float,
        history: Sequence[dict[str, str]] = (),
        *,
        json_mode: bool | None = None,
    ) -> dict[str, Any]:
        """One call. `json_mode` overrides the client's setting for this call."""
        kwargs = self._kwargs(system, user, timeout, history, json_mode)
        self.last_usage = None
        try:
            response = self._client.chat.completions.create(**kwargs)
        except openai.BadRequestError as exc:
            raise _bad_request(exc) from exc
        except (openai.OpenAIError, httpx.HTTPError) as exc:
            raise LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc
        self.last_usage = usage_dict(getattr(response, "usage", None))
        if not response.choices:
            raise LLMBadJSON("empty reply (no choices)")
        choice = response.choices[0]
        return self._parse_reply(choice.message.content, choice.finish_reason)

    def stream_json(
        self,
        system: str,
        user: str,
        timeout: float,
        *,
        on_text: Callable[[str], None],
    ) -> dict[str, Any]:
        """`complete_json` with `stream=True`: the same model, parameters and JSON
        mode, and the same errors. `on_text` gets each piece of the reply as it
        arrives. The SDK's timeout bounds each read, not the whole reply, so the
        whole reply is held to `timeout` seconds here (`LLMUnavailable`)."""
        kwargs = self._kwargs(system, user, timeout, (), None)
        kwargs["stream"] = True
        self.last_usage = None
        deadline = self._clock() + timeout
        parts: list[str] = []
        finish_reason: str | None = None
        try:
            stream = self._client.chat.completions.create(**kwargs)
            try:
                for chunk in stream:
                    if self._clock() > deadline:
                        raise LLMUnavailable(f"the streamed reply took longer than {timeout:g} s")
                    usage = usage_dict(getattr(chunk, "usage", None))
                    if usage is not None:
                        self.last_usage = usage
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    text = getattr(choice.delta, "content", None)
                    if text:
                        parts.append(text)
                        on_text(text)
                    if choice.finish_reason:
                        finish_reason = choice.finish_reason
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
        except openai.BadRequestError as exc:
            raise _bad_request(exc) from exc
        except (openai.OpenAIError, httpx.HTTPError) as exc:
            raise LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc
        return self._parse_reply("".join(parts), finish_reason)

    def _kwargs(
        self,
        system: str,
        user: str,
        timeout: float,
        history: Sequence[dict[str, str]],
        json_mode: bool | None,
    ) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            *history,
        ]
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_output_tokens,
            "timeout": timeout,
        }
        if self.json_mode if json_mode is None else json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        return kwargs

    def _parse_reply(self, raw: str | None, finish_reason: str | None) -> dict[str, Any]:
        if not raw:
            raise LLMBadJSON("empty reply", raw)
        try:
            return parse_json_object(raw)
        except LLMBadJSON as exc:
            if finish_reason == "length":
                raise LLMBadJSON(
                    f"reply cut off at max_output_tokens ({self.max_output_tokens}): {exc.error}",
                    raw,
                ) from None
            raise


def _bad_request(exc: openai.BadRequestError) -> LLMError:
    bad = provider_json_failure(exc)
    if bad is not None:
        return bad
    return LLMUnavailable(f"{type(exc).__name__}: {exc}")


PROVIDER_JSON_CODES = ("json_validate_failed", "json_generate_failed")


def provider_json_failure(exc: openai.BadRequestError) -> LLMBadJSON | None:
    """Groq's JSON mode rejects a reply it cannot parse with HTTP 400 and one of
    `PROVIDER_JSON_CODES`. That is a bad reply, not an outage, so it becomes
    `LLMBadJSON` (raw = the rejected text, often empty) and may be repaired."""
    body = exc.body if isinstance(exc.body, dict) else None
    if body is not None and isinstance(body.get("error"), dict):
        body = body["error"]  # some clients keep the {"error": {...}} wrapper
    if body is None or body.get("code") not in PROVIDER_JSON_CODES:
        return None
    raw = body.get("failed_generation")
    return LLMBadJSON(
        f"the provider rejected the reply as invalid JSON ({body['code']})",
        raw if isinstance(raw, str) and raw else None,
        json_mode=True,
    )


def usage_dict(usage: Any) -> dict[str, int] | None:
    """`prompt_tokens`, `completion_tokens` and `total_tokens` from a reply's usage."""
    if usage is None:
        return None
    out = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, key, None)
        if isinstance(value, int):
            out[key] = value
    return out or None


def validate_answer_shape(obj: dict[str, Any]) -> dict[str, Any]:
    """`{"sentences": [...], "gaps": [...]}`; items are checked by the citation check."""
    sentences = obj.get("sentences")
    if not isinstance(sentences, list):
        raise LLMBadJSON('the object needs a "sentences" list', json.dumps(obj))
    gaps = obj.get("gaps", [])
    if not isinstance(gaps, list):
        raise LLMBadJSON('"gaps" must be a list of strings', json.dumps(obj))
    return {"sentences": sentences, "gaps": gaps}


@dataclass(frozen=True)
class LLMResult:
    output: dict[str, Any]
    attempts: int
    repaired: bool


REPAIR_MESSAGE = (
    "Your reply was not valid: {error}. Reply again with only the JSON object "
    '{{"sentences": [{{"sentence": "...", "citations": [{{"label": "P1", "quote": "..."}}]}}], '
    '"gaps": ["..."]}}, following the same rules.'
)


def generate_answer(
    llm: JSONCompleter,
    system: str,
    user: str,
    *,
    started_at: float,
    settings: Settings,
    clock: Callable[[], float] = time.monotonic,
) -> LLMResult:
    """Call the LLM, with one repair retry on a bad reply if time allows."""
    t = settings.timeouts
    hard_left = started_at + t.request_s - clock()
    if hard_left <= 0:
        raise LLMUnavailable("no time left before the request limit")
    try:
        obj = llm.complete_json(system, user, timeout=min(t.llm_s, hard_left))
        return LLMResult(validate_answer_shape(obj), attempts=1, repaired=False)
    except LLMBadJSON as exc:
        first = exc
    left = started_at + t.answer_deadline_s - clock()
    if left < settings.llm.repair_min_seconds_left:
        raise first
    # no assistant turn when there is no reply text: an empty assistant message
    # can itself be rejected
    history = [
        *([{"role": "assistant", "content": first.raw}] if first.raw else []),
        {"role": "user", "content": REPAIR_MESSAGE.format(error=first.error)},
    ]
    if first.json_mode:
        # Measured on Groq (2026-12-13): with JSON mode, gpt-oss-120b spent 873
        # reasoning tokens and was cut off at max_output_tokens; the same prompt
        # without it used 117 and returned a valid object. The prompt already
        # asks for the JSON object only, and `parse_json_object` checks it.
        obj = llm.complete_json(
            system, user, timeout=min(t.llm_s, left), history=history, json_mode=False
        )
    else:
        obj = llm.complete_json(system, user, timeout=min(t.llm_s, left), history=history)
    return LLMResult(validate_answer_shape(obj), attempts=2, repaired=True)


class StreamingCompleter(JSONCompleter, Protocol):
    def stream_json(
        self, system: str, user: str, timeout: float, *, on_text: Callable[[str], None]
    ) -> dict[str, Any]: ...


def stream_answer(
    llm: StreamingCompleter,
    system: str,
    user: str,
    *,
    started_at: float,
    settings: Settings,
    on_event: Callable[[dict[str, Any]], None],
    on_fallback: Callable[[str], None] = lambda error: None,
    clock: Callable[[], float] = time.monotonic,
) -> LLMResult:
    """`generate_answer`, streamed (POST /ask/stream): each sentence goes to
    `on_event` as a draft, `{"type": "draft", "index": i, "sentence": s}`, as
    soon as the LLM has written it.

    On any failure of the streamed call (an API error, a stream cut off or too
    slow, a reply that is not the JSON object) it sends `{"type": "reset"}` (drop
    the drafts), tells `on_fallback` why, and runs `generate_answer`: a fresh
    call, with its one repair retry, within what is left of the time limits.
    """
    from nyaya.answer.stream_draft import DraftSentences

    t = settings.timeouts
    hard_left = started_at + t.request_s - clock()
    if hard_left <= 0:
        raise LLMUnavailable("no time left before the request limit")
    drafts = DraftSentences()

    def on_text(text: str) -> None:
        new = drafts.feed(text)
        first = drafts.count - len(new)
        for i, sentence in enumerate(new):
            on_event({"type": "draft", "index": first + i, "sentence": sentence})

    try:
        obj = llm.stream_json(system, user, min(t.llm_s, hard_left), on_text=on_text)
        return LLMResult(validate_answer_shape(obj), attempts=1, repaired=False)
    except Exception as exc:  # any failure: the non-streamed path decides
        error = f"stream: {type(exc).__name__}: {exc}"
    on_fallback(error)
    on_event({"type": "reset"})
    return generate_answer(llm, system, user, started_at=started_at, settings=settings, clock=clock)
