"""nyaya-eval probe and the activation gate, with fakes only (no GPU, no database)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from nyaya import build
from nyaya.config import ProbeCfg, load_settings
from nyaya.eval import cli, runs, threshold, wiring
from nyaya.eval.datasets import DATASETS_DIR, DevItem, ProbeItem, read_jsonl, write_jsonl
from nyaya.eval.probe import check, run_probes, select_probes
from nyaya.eval.retrieval import Ranking

CFG = ProbeCfg(min_correct_refusal_share=0.7, max_wrong_refusal_share=0.3)


def probes(n_answer: int = 10, n_refuse: int = 10) -> list[ProbeItem]:
    out = [
        ProbeItem(id=f"a{i}", question=f"a{i}", expected="answer", source="dev")
        for i in range(n_answer)
    ]
    out += [
        ProbeItem(id=f"u{i}", question=f"u{i}", expected="refuse", source="unans")
        for i in range(n_refuse)
    ]
    return out


class ScoreRetriever:
    def __init__(self, scores, default=None):
        self.scores = scores
        self.default = default

    def run(self, method, question, filters):
        assert method == "hybrid_rerank"
        return Ranking(["x#judgment#1"], self.scores.get(question, self.default))


def scores(wrong: int = 0, missed: int = 0) -> dict[str, float]:
    """10 answer and 10 refuse probes at threshold 0.5: `wrong` answer probes
    score below it, `missed` refuse probes score above it."""
    s = {f"a{i}": (0.1 if i < wrong else 0.9) for i in range(10)}
    s.update({f"u{i}": (0.9 if i < missed else 0.1) for i in range(10)})
    return s


# --- selection ------------------------------------------------------------------------


def test_probes_v1_follows_the_selection_rule():
    dev = read_jsonl(DATASETS_DIR / "dev_draft_v0.jsonl", DevItem)
    unans = read_jsonl(DATASETS_DIR / "unanswerable_v1.jsonl", DevItem)
    want = select_probes(
        dev, unans, answerable_source="dev_draft_v0", unanswerable_source="unanswerable_v1"
    )
    got = read_jsonl(DATASETS_DIR / "probes_v1.jsonl", ProbeItem)
    assert got == want
    assert sum(p.expected == "answer" for p in got) == 10
    assert sum(p.expected == "refuse" for p in got) == 10
    assert [p.id for p in got][:3] == ["dev-0001", "dev-0005", "dev-0009"]


def test_selection_spreads_over_id_order_and_checks_types():
    items = [DevItem(id=f"u{i:02d}", question="q", type="unanswerable") for i in range(25)]
    answerable = [
        DevItem(id=f"a{i:02d}", question="q", type="answerable", gold=[{"path": "p"}])
        for i in range(5)
    ]
    out = select_probes(
        answerable, items[::-1], answerable_source="a", unanswerable_source="u", per_side=5
    )
    assert [p.id for p in out if p.expected == "refuse"] == ["u00", "u05", "u10", "u15", "u20"]
    with pytest.raises(ValueError, match="at least"):
        select_probes(answerable, items, answerable_source="a", unanswerable_source="u")
    with pytest.raises(ValueError, match="answerable side"):
        select_probes(items, items, answerable_source="a", unanswerable_source="u")


def test_settings_have_a_probe_section():
    s = load_settings(env_file=None)
    assert s.probe.min_correct_refusal_share == 0.7
    assert s.probe.max_wrong_refusal_share == 0.3
    assert s.probe.dataset.endswith("probes_v1.jsonl")


# --- scoring and bounds ---------------------------------------------------------------


def test_all_expected_outcomes_pass():
    r = run_probes(probes(), ScoreRetriever(scores()), 0.5)
    assert r.correct_refusal_share == 1.0 and r.wrong_refusal_share == 0.0
    assert all(row.ok for row in r.rows)
    assert check(r, CFG) == []


def test_bounds_are_inclusive():
    # exactly 3 wrong refusals (0.3) and 3 missed refusals (correct 0.7): passes
    r = run_probes(probes(), ScoreRetriever(scores(wrong=3, missed=3)), 0.5)
    assert r.wrong_refusal_share == pytest.approx(0.3)
    assert r.correct_refusal_share == pytest.approx(0.7)
    assert check(r, CFG) == []


def test_one_past_each_bound_fails():
    r = run_probes(probes(), ScoreRetriever(scores(wrong=4)), 0.5)
    (msg,) = check(r, CFG)
    assert msg.startswith("wrong refusals 0.40 > 0.30")
    r = run_probes(probes(), ScoreRetriever(scores(missed=4)), 0.5)
    (msg,) = check(r, CFG)
    assert msg.startswith("correct refusals 0.60 < 0.70")


def test_a_threshold_that_refuses_everything_or_nothing_fails():
    everything = run_probes(probes(), ScoreRetriever(scores()), 0.95)
    assert everything.wrong_refusal_share == 1.0
    assert any("wrong refusals" in m for m in check(everything, CFG))
    nothing = run_probes(probes(), ScoreRetriever(scores()), 0.05)
    assert nothing.correct_refusal_share == 0.0
    assert any("correct refusals" in m for m in check(nothing, CFG))


def test_score_equal_to_threshold_answers_and_no_score_refuses():
    r = run_probes(probes(1, 1), ScoreRetriever({"a0": 0.5, "u0": None}), 0.5)
    assert [row.got for row in r.rows] == ["answer", "refuse"]


def test_null_threshold_reads_as_one_like_the_pipeline():
    r = run_probes(probes(1, 1), ScoreRetriever({"a0": 0.99, "u0": 0.1}), None)
    assert r.threshold == 1.0 and r.threshold_stored is None
    assert r.wrong_refusal_share == 1.0


def test_a_one_sided_probe_set_fails():
    r = run_probes(probes(3, 0), ScoreRetriever({}, default=0.9), 0.5)
    assert "needs both" in check(r, CFG)[0]


# --- the command ----------------------------------------------------------------------


class FakeConn:
    """Answers the two reads the probe makes; records every statement."""

    def __init__(self, threshold=0.5, active="v-active"):
        self.sql: list[tuple[str, object]] = []
        self.threshold = threshold
        self.active = active

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    @contextmanager
    def transaction(self):
        yield

    def execute(self, q, p=None):
        self.sql.append((q, p))
        if "threshold_qwen" in q:
            row = None if p and p[0] == "missing" else (self.threshold,)
        elif "status = 'active'" in q:
            row = (self.active,)
        else:
            row = None

        class R:
            def fetchone(self):
                return row

        return R()


@pytest.fixture
def run_cli(monkeypatch, tmp_path):
    def no_writes(*a, **k):
        raise AssertionError("the probe must never write thresholds")

    monkeypatch.setattr(threshold, "write_thresholds", no_writes)
    monkeypatch.setattr(cli, "load_settings", lambda: load_settings(env_file=None))
    real_save = runs.save_run
    monkeypatch.setattr(runs, "save_run", lambda *a, **k: real_save(*a, runs_dir=tmp_path, **k))
    ds = write_jsonl(tmp_path / "probes.jsonl", probes())

    def go(score_map, *, stored=0.5, extra=()):
        conn = FakeConn(threshold=stored)
        seen = {}

        def retriever(s, **kw):
            seen.update(kw)
            return ScoreRetriever(score_map), None

        monkeypatch.setattr(cli, "_connect", lambda s: conn)
        monkeypatch.setattr(wiring, "make_encoders", lambda s, name: (name, name))
        monkeypatch.setattr(wiring, "make_engine_retriever", retriever)
        code = cli.main(["probe", "--dataset", str(ds), *extra])
        return code, conn, seen

    return go


def _no_threshold_writes(conn):
    """Every statement that names index_versions is a plain SELECT."""
    touched = [q for q, _ in conn.sql if "index_versions" in q]
    assert touched
    for q in touched:
        assert q.lstrip().upper().startswith("SELECT"), q
        assert "UPDATE" not in q.upper() and "FOR UPDATE" not in q.upper(), q


def test_probe_command_passes_and_saves_a_run(run_cli, tmp_path, capsys):
    code, conn, seen = run_cli(scores())
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True and out["index_version"] == "v-active"
    assert out["threshold"] == 0.5
    assert len(out["rows"]) == 20 and {"id", "expected", "score", "got", "ok"} <= set(
        out["rows"][0]
    )
    assert seen["index_version"] == "v-active" and seen["reranker"] == "qwen"
    assert any("INSERT INTO eval_runs" in q for q, _ in conn.sql)
    assert list(tmp_path.glob("probe-*.json"))
    _no_threshold_writes(conn)


def test_probe_command_failure_exits_one_and_still_writes_no_threshold(run_cli, capsys):
    code, conn, _ = run_cli(scores(wrong=6), extra=["--index-version", "v-new"])
    assert code == 1
    captured = capsys.readouterr()
    out = json.loads(captured.out)
    assert out["passed"] is False and out["index_version"] == "v-new"
    assert "probe failed: wrong refusals 0.60" in captured.err
    # read the named version's threshold, not the active one
    assert ("SELECT threshold_qwen FROM index_versions WHERE id = %s", ("v-new",)) in conn.sql
    _no_threshold_writes(conn)


def test_probe_command_on_an_unknown_version_is_a_setup_error(run_cli, capsys):
    code, _conn, _ = run_cli(scores(), extra=["--index-version", "missing"])
    assert code == 2
    assert "not found" in capsys.readouterr().err


# --- the activation gate --------------------------------------------------------------


@pytest.fixture
def gate(monkeypatch):
    state = SimpleNamespace(failures=[], calls=[])

    def fake_probe(settings, version):
        state.calls.append(("probe", version))
        return list(state.failures)

    def fake_activate(settings, version):
        state.calls.append(("activate", version))
        return {"active": version, "retired": [], "deleted": []}

    monkeypatch.setattr(build, "probe_check", fake_probe)
    monkeypatch.setattr(build, "_activate_row", fake_activate)
    monkeypatch.setattr(build, "load_settings", lambda: load_settings(env_file=None))
    return state


def test_activate_runs_the_probe_check_first(gate):
    assert build.main(["activate", "--version", "v2"]) == 0
    assert gate.calls == [("probe", "v2"), ("activate", "v2")]


def test_failed_probe_check_blocks_activation(gate):
    gate.failures = ["wrong refusals 1.00 > 0.30 at threshold 0.35"]
    with pytest.raises(SystemExit) as exc:
        build.main(["activate", "--version", "v2"])
    assert exc.value.code == build.PROBE_EXIT_CODE
    assert gate.calls == [("probe", "v2")]


def test_skip_probes_activates_without_the_check(gate):
    gate.failures = ["would fail"]
    assert build.main(["activate", "--version", "v2", "--skip-probes"]) == 0
    assert gate.calls == [("activate", "v2")]


def test_run_accepts_skip_probes():
    args = build.build_parser().parse_args(
        ["run", "--years", "2025", "--version", "v1", "--skip-probes"]
    )
    assert args.skip_probes is True
