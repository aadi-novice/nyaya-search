"""Draft sentences from an answer that is still being written (stream, then replace).

The answer LLM writes one JSON object, `{"sentences": [{"sentence": "...",
"citations": [...]}], "gaps": [...]}`, a few characters at a time. `DraftSentences`
reads those pieces as they arrive and returns each `"sentence"` string as soon as
its closing quote has arrived. It never parses the whole object and never fails:
text that is not JSON (a ``` fence, a stray word) is skipped.

The drafts are unchecked LLM text. The page shows them marked as unchecked and
replaces them with the checked answer; they never carry labels or quotes.
"""

from __future__ import annotations

import json

KEY = "sentence"


class DraftSentences:
    """Feed it pieces of the reply; it returns the sentences each piece completes."""

    def __init__(self) -> None:
        self._in_string = False
        self._escape = False
        self._buf: list[str] = []  # the raw characters of the open string
        self._string_is_value = False  # the open string follows a ':'
        self._after_colon = False
        self._last_string: str | None = None  # a closed string that may be a key
        self._key: str | None = None  # the key of the value being read
        self.count = 0

    def feed(self, text: str) -> list[str]:
        out: list[str] = []
        for ch in text:
            if self._in_string:
                if self._escape:
                    self._escape = False
                    self._buf.append(ch)
                elif ch == "\\":
                    self._escape = True
                    self._buf.append(ch)
                elif ch == '"':
                    self._in_string = False
                    self._close_string(out)
                else:
                    self._buf.append(ch)
            elif ch == '"':
                self._in_string = True
                self._buf = []
                self._string_is_value = self._after_colon
                self._after_colon = False
            elif ch == ":":
                self._key = self._last_string
                self._last_string = None
                self._after_colon = True
            elif not ch.isspace():
                self._after_colon = False
                self._last_string = None
        return out

    def _close_string(self, out: list[str]) -> None:
        value = _decode("".join(self._buf))
        if self._string_is_value:
            self._last_string = None
            if self._key == KEY and value is not None:
                sentence = " ".join(value.split())
                if sentence:
                    out.append(sentence)
                    self.count += 1
        else:
            # a key, if a ':' follows; a list item (a gap) otherwise
            self._last_string = value


def _decode(raw: str) -> str | None:
    try:
        value = json.loads('"' + raw + '"')
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, str) else None
