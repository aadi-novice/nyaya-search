"""`nyaya-eval probe`: does an index version's stored threshold still work?

Design: Future Improvements, "A set of probe questions that checks the
threshold on every new index version" (built 2026-12-13).

A rebuild (a new chunker, embedder or reranker, or Era B data) can shift the
reranker's score scale, so a threshold tuned on the old version may refuse
every question or none. The probe set (`probe.dataset`, 10 answerable and 10
unanswerable questions) is run through `hybrid_rerank` with the Qwen reranker,
as `tune-threshold` runs it, and each top score is compared with the version's
stored `threshold_qwen`. The check fails when the share of `refuse` probes
refused is below `probe.min_correct_refusal_share`, or the share of `answer`
probes refused is above `probe.max_wrong_refusal_share` (both inclusive).

The probe only reads `index_versions`; it never writes a threshold or changes
a version's status. A stored threshold that is NULL is read as 1.0, as the
pipeline reads it.

Probe selection (`select_probes`, re-checked by tests/test_eval_probe.py):
each source file sorted by id, then every `len // 10`-th question from the
first, 10 per file. probes_v1 takes the answerable side from
`dev_draft_v0.jsonl` (44 questions: every 4th) and the unanswerable side from
`unanswerable_v1.jsonl` (40 questions: every 4th).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from nyaya.config import REPO_ROOT, ProbeCfg, Settings
from nyaya.eval.datasets import DevItem, ProbeItem, read_jsonl
from nyaya.eval.retrieval import Retriever
from nyaya.eval.threshold import _refused

PER_SIDE = 10
NULL_THRESHOLD = 1.0  # the pipeline's reading of a NULL threshold_qwen
_EPS = 1e-12


def _spread(items: Sequence[DevItem], n: int) -> list[DevItem]:
    ordered = sorted(items, key=lambda i: i.id)
    if len(ordered) < n:
        raise ValueError(f"need at least {n} questions, got {len(ordered)}")
    return ordered[:: len(ordered) // n][:n]


def select_probes(
    answerable: Sequence[DevItem],
    unanswerable: Sequence[DevItem],
    *,
    answerable_source: str,
    unanswerable_source: str,
    per_side: int = PER_SIDE,
) -> list[ProbeItem]:
    """`per_side` of each type, spread evenly over the id order (see the module doc)."""
    if any(i.type != "answerable" for i in answerable):
        raise ValueError("the answerable side has unanswerable questions")
    if any(i.type != "unanswerable" for i in unanswerable):
        raise ValueError("the unanswerable side has answerable questions")
    out = []
    for items, expected, source in (
        (answerable, "answer", answerable_source),
        (unanswerable, "refuse", unanswerable_source),
    ):
        for i in _spread(items, per_side):
            out.append(
                ProbeItem(
                    id=i.id,
                    question=i.question,
                    expected=expected,
                    source=source,
                    filters=i.filters,
                )
            )
    return out


@dataclass(frozen=True)
class ProbeRow:
    id: str
    expected: str  # answer | refuse
    score: float | None  # top rerank score; None when nothing was retrieved
    got: str  # answer | refuse
    ok: bool


@dataclass(frozen=True)
class ProbeResult:
    threshold: float
    threshold_stored: float | None
    correct_refusal_share: float  # `refuse` probes refused
    wrong_refusal_share: float  # `answer` probes refused
    n_answer: int
    n_refuse: int
    rows: list[ProbeRow] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_probes(
    items: Sequence[ProbeItem], retriever: Retriever, threshold: float | None
) -> ProbeResult:
    """Score each probe and apply the gate as the pipeline does (refuse below `threshold`)."""
    t = NULL_THRESHOLD if threshold is None else float(threshold)
    rows = []
    for item in items:
        score = retriever.run("hybrid_rerank", item.question, item.filters).top_score
        got = "refuse" if _refused(score, t) else "answer"
        rows.append(ProbeRow(item.id, item.expected, score, got, got == item.expected))
    answers = [r for r in rows if r.expected == "answer"]
    refuses = [r for r in rows if r.expected == "refuse"]

    def refused_share(rs: list[ProbeRow]) -> float:
        return sum(r.got == "refuse" for r in rs) / len(rs) if rs else 0.0

    return ProbeResult(
        threshold=t,
        threshold_stored=threshold,
        correct_refusal_share=refused_share(refuses),
        wrong_refusal_share=refused_share(answers),
        n_answer=len(answers),
        n_refuse=len(refuses),
        rows=rows,
    )


def check(result: ProbeResult, cfg: ProbeCfg) -> list[str]:
    """The failed bounds, as messages; empty when the threshold passes."""
    failures = []
    if not result.n_answer or not result.n_refuse:
        failures.append("probe set needs both answer and refuse probes")
    if result.correct_refusal_share < cfg.min_correct_refusal_share - _EPS:
        failures.append(
            f"correct refusals {result.correct_refusal_share:.2f} <"
            f" {cfg.min_correct_refusal_share:.2f} at threshold {result.threshold:g}"
        )
    if result.wrong_refusal_share > cfg.max_wrong_refusal_share + _EPS:
        failures.append(
            f"wrong refusals {result.wrong_refusal_share:.2f} >"
            f" {cfg.max_wrong_refusal_share:.2f} at threshold {result.threshold:g}"
        )
    return failures


def stored_threshold(conn: Any, version: str) -> float | None:
    """`threshold_qwen` of `version` (read only)."""
    row = conn.execute(
        "SELECT threshold_qwen FROM index_versions WHERE id = %s", (version,)
    ).fetchone()
    if row is None:
        raise RuntimeError(f"index version {version!r} not found")
    return None if row[0] is None else float(row[0])


def dataset_path(settings: Settings, override: Path | None = None) -> Path:
    if override is not None:
        return override
    p = Path(settings.probe.dataset)
    return p if p.is_absolute() else REPO_ROOT / p


def probe_version(
    settings: Settings, conn: Any, version: str, *, dataset: Path | None = None
) -> tuple[dict[str, Any], list[str]]:
    """Run the probes on `version` with the Qwen reranker and save an eval run.

    Loads the embedder and reranker (GPU). Returns the printed report and the
    failed bounds (empty: passed).
    """
    from nyaya.eval import runs, wiring

    path = dataset_path(settings, dataset)
    items = read_jsonl(path, ProbeItem)
    threshold = stored_threshold(conn, version)
    embedder, reranker = wiring.make_encoders(settings, "qwen")
    retriever, _ = wiring.make_engine_retriever(
        settings, index_version=version, embedder=embedder, reranker=reranker
    )
    result = run_probes(items, retriever, threshold)
    failures = check(result, settings.probe)
    metrics = {**result.as_dict(), "passed": not failures, "failures": failures}
    run_id, file = runs.save_run(
        "probe",
        metrics,
        config={
            "reranker": "qwen",
            "min_correct_refusal_share": settings.probe.min_correct_refusal_share,
            "max_wrong_refusal_share": settings.probe.max_wrong_refusal_share,
            "rerank_candidates": settings.retrieval.rerank_candidates,
        },
        dataset_version=path.stem,
        index_version=version,
        conn=conn,
    )
    return {"run_id": run_id, "file": str(file), "index_version": version, **metrics}, failures
