"""DraftSentences: the "sentence" strings of a JSON answer that arrives in pieces."""

from __future__ import annotations

import json
import random

import pytest

from nyaya.answer.stream_draft import DraftSentences

ANSWER = {
    "sentences": [
        {
            "sentence": 'Delay is a ground for bail, and "jail is the exception".',
            "citations": [
                {"label": "P1", "quote": 'he said "sentence": not a key, and a \\ backslash'}
            ],
        },
        {
            "sentence": "धारा 21 के तहत त्वरित सुनवाई — a right 😀 too.",
            "citations": [{"label": "P2", "quote": "q"}],
        },
    ],
    "gaps": ["The passages do not address costs.", "sentence"],
}
SENTENCES = [s["sentence"] for s in ANSWER["sentences"]]


def run(text: str, size: int) -> list[str]:
    d = DraftSentences()
    out: list[str] = []
    for i in range(0, len(text), size):
        out += d.feed(text[i : i + size])
    assert d.count == len(out)
    return out


@pytest.mark.parametrize("ascii_only", [True, False])
@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 64, 10_000])
def test_every_split_gives_the_same_sentences(size, ascii_only):
    # ascii_only: unicode as \uXXXX escapes (and the emoji as a surrogate pair),
    # so pieces also split inside an escape
    text = json.dumps(ANSWER, ensure_ascii=ascii_only, indent=1)
    assert run(text, size) == SENTENCES


def test_random_splits():
    text = json.dumps(ANSWER, ensure_ascii=True)
    rng = random.Random(7)
    for _ in range(50):
        d = DraftSentences()
        out: list[str] = []
        i = 0
        while i < len(text):
            n = rng.randint(1, 9)
            out += d.feed(text[i : i + n])
            i += n
        assert out == SENTENCES


def test_a_sentence_is_given_only_once_its_closing_quote_arrives():
    d = DraftSentences()
    assert d.feed('{"sentences": [{"sentence": "Bail is the ru') == []
    assert d.feed("le") == []
    assert d.feed('", "citations": []}') == ["Bail is the rule"]
    assert d.feed('], "gaps": []}') == []


def test_split_after_a_backslash():
    d = DraftSentences()
    assert d.feed('{"sentence": "a \\') == []
    assert d.feed('"quoted\\" word"}') == ['a "quoted" word']


def test_fenced_reply_and_compact_spacing():
    text = '```json\n{"sentences":[{"sentence":"One.","citations":[]}],"gaps":[]}\n```'
    assert run(text, 4) == ["One."]


def test_key_sentences_and_other_strings_are_not_sentences():
    text = json.dumps({"sentences": "x", "note": "sentence", "s": ["sentence", "y"]})
    assert run(text, 3) == []


def test_whitespace_is_collapsed_and_empty_sentences_skipped():
    text = '{"sentences": [{"sentence": "  a\\n  b "}, {"sentence": "   "}]}'
    assert run(text, 5) == ["a b"]


def test_garbage_never_raises():
    d = DraftSentences()
    assert d.feed('not json at all : "x" "sentence": "\\uZZZZ" }]') == []
