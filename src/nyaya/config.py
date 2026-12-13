"""Settings: config/settings.toml, build/bands.json, and secrets from the environment.

No code writes config/settings.toml. `nyaya-build calibrate` writes
build/bands.json; when it exists, load_settings() merges it over the [bands]
defaults and suffixes versions.config with the first 12 hex digits of its
SHA-256, so new bands mean a new config version.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_FILE = Path("config") / "settings.toml"
BANDS_FILE = Path("build") / "bands.json"


class ConfigError(ValueError):
    """A missing or invalid setting. The message names the key."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _empty_band_to_none(v: Any) -> Any:
    if v is None or (isinstance(v, list | tuple) and len(v) == 0):
        return None
    return v


Band = Annotated[tuple[float, float] | None, BeforeValidator(_empty_band_to_none)]


class Paths(_Section):
    tar_root: str
    metadata_root: str
    build: str


class VersionsCfg(_Section):
    clean_text: str
    chunker: str
    config: str
    prompt: str


class Calibrate(_Section):
    sample_size: int
    min_era_c: int
    seed: int


class EraCBands(_Section):
    left_x: Band = None
    right_x: Band = None


class Bands(_Section):
    era_c: EraCBands = EraCBands()
    top_y: Band = None
    bottom_y: Band = None


class EraMarkersD(_Section):
    labels: list[str]
    min_count: int


class EraMarkersC(_Section):
    margin_line_regex: str
    min_margin_lines: int
    held_regex: str
    year_from: int
    year_to: int


class EraMarkersB(_Section):
    margin_line_regex: str
    min_margin_lines: int
    year_from: int
    year_to: int


class EraMarkers(_Section):
    d: EraMarkersD
    c: EraMarkersC
    b: EraMarkersB


class EraB(_Section):
    """Era B layout tunables (pdf_layout, zoner, chunker); x and y are page fractions."""

    left_x: tuple[float, float]
    right_x: tuple[float, float]
    ocr_letters: list[str]
    column_gap: float
    max_skew: float
    min_column_lines: int
    top_y: tuple[float, float]
    bottom_y: tuple[float, float]
    title_head_regex: str
    min_head_upper_share: float
    paragraph_indent: float
    paragraph_indent_max: float
    min_numbered_paragraphs: int


class Chunk(_Section):
    target_words: int
    min_words: int
    max_words: int
    abbreviations: list[str]


class OpinionCfg(_Section):
    # insertion order is priority order (dissenting before concurring)
    phrases: dict[str, list[str]]
    phrase_window_chars: int


class Acts(_Section):
    alias_file: str
    no_year_allowlist: list[str]


class Quote(_Section):
    min_words: int
    max_words: int
    # Quote snapping (answer/quote_snap.py, design decision 2026-11-18).
    snap: bool = False
    snap_min_similarity: float = Field(default=0.90, gt=0.0, le=1.0)
    snap_max_edits: int = Field(default=6, ge=0)


class EmbedModel(_Section):
    """An embedder other than `embed.model`: a challenger for scripts/select_models.py."""

    revision: str
    dim: int = Field(ge=1)
    query_prefix: str


class Embed(_Section):
    model: str
    revision: str
    dim: int = Field(ge=1)
    query_prefix: str
    # model name -> its settings, for comparison and Kaggle runs; `model` above
    # is the one the build and the API use
    alternatives: dict[str, EmbedModel] = {}


class Rerank(_Section):
    model: str
    revision: str
    instruction: str
    fallback_model: str


class Encoders(_Section):
    rerank_batch_size: int = Field(ge=1)
    embed_batch_size: int = Field(ge=1)
    max_tokens: int = Field(ge=1)


class Retrieval(_Section):
    keyword_k: int
    vector_k: int
    rrf_k: int
    rerank_candidates: int
    final_k: int
    ef_search: int
    expand_rank_offset: float
    lookup_max_editorial: int
    # the keyword leg: "bm25" (bm25s, nyaya.search.bm25) or "postgres" (full-text search)
    keyword_engine: Literal["bm25", "postgres"] = "bm25"
    # "" (no stemming) or "english" (Snowball; needs PyStemmer installed)
    bm25_stemmer: Literal["english", ""] = ""


class Refusal(_Section):
    threshold_qwen: float
    threshold_cohere: float
    max_wrong_refusal_share: float


class Llm(_Section):
    max_input_tokens: int
    max_output_tokens: int
    # sent as `reasoning_effort` to reasoning models (gpt-oss); "" sends nothing
    reasoning_effort: str = ""
    repair_min_seconds_left: int
    # POST /ask/stream: stream draft sentences while the LLM writes, then the
    # checked answer replaces them. Off: the endpoint answers 404 and the page
    # uses POST /ask only.
    stream: bool = False


class Rewrite(_Section):
    """The plain-language rewrite (POST /rewrite), used only when the page asks."""

    prompt: str = "rewrite_v1"  # prompts/<prompt>.md
    timeout_s: float = Field(default=8.0, gt=0)
    max_chars: int = Field(default=300, ge=20)  # a longer reply is not one question
    # One rewrite before a refusal: when the top rerank score is below the
    # threshold, rewrite the question once with the same prompt and search
    # again. Off: no extra LLM call, and the refusal gate is as evaluated.
    before_refusal: bool = False
    # skip it unless this much of `timeouts.request_s` is left
    before_refusal_min_seconds_left: float = Field(default=15.0, gt=0)


class Timeouts(_Section):
    request_s: int
    llm_s: int
    answer_deadline_s: int


class Load(_Section):
    smoke_min_hits: int


class G6(_Section):
    min_paragraph_integrity: float
    min_size_compliance: float
    holdout_size: int
    holdout_seed: int


class G4(_Section):
    max_drop_points: float


class Devset(_Section):
    size: int
    handcheck_size: int
    unanswerable_size: int
    max_shared_words: int
    seed: int


class Judge(_Section):
    min_kappa: float
    # judge-validate needs at least this many hand labels (design G2: 30-50)
    min_hand_labels: int = Field(default=30, ge=1)
    prompt: str = "judge_v1"  # prompts/<prompt>.md
    max_output_tokens: int = Field(default=600, ge=1)
    # sent as `reasoning_effort` to reasoning models; "" sends nothing
    reasoning_effort: str = ""
    timeout_s: float = Field(default=30.0, gt=0)
    rpm: float = Field(default=20.0, ge=0)  # 0: no pacing


class Bm25Trigger(_Section):
    min_gap_points: float


class EvalCfg(_Section):
    bootstrap_samples: int
    seed: int


class Latency(_Section):
    p95_target_s: float
    query_count: int = Field(default=30, ge=1)  # the first N questions of the set, by id
    warmup: int = Field(default=2, ge=0)  # requests run first and not counted


class AnswersCfg(_Section):
    """`nyaya-eval answers` (Phase 3): targets and the free-tier pacing."""

    min_supported_share: float = 0.90  # G2
    min_unanswerable_refused_share: float = 0.80  # G5
    llm_rpm: float = Field(default=20.0, ge=0)  # 0: no pacing
    rate_limit_retries: int = Field(default=6, ge=0)
    backoff_base_s: float = Field(default=5.0, ge=0)
    backoff_max_s: float = Field(default=120.0, ge=0)


class RagasCfg(_Section):
    """`nyaya-eval ragas`: RAGAS metrics beside our own (never a gate).

    The LLM is the judge (`JUDGE_*`, paced to `judge.rpm`). Answer relevancy
    also needs an embedding model, run on the CPU.
    """

    # statement lists for a long answer outgrow the judge's 600 tokens
    max_output_tokens: int = Field(default=2048, ge=1)
    # at most this many retrieved passages (rank order) per question
    max_contexts: int = Field(default=8, ge=1)
    answer_relevancy: bool = True  # false: skip it (no embedding model is loaded)
    strictness: int = Field(default=3, ge=1)  # questions generated per answer
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_device: str = "cpu"


class ProbeCfg(_Section):
    """`nyaya-eval probe` and the activation gate: the stored threshold on a fixed set.

    Both bounds are inclusive. With 10 questions per side the shares move in
    steps of 0.1.
    """

    dataset: str = "eval/datasets/probes_v1.jsonl"  # relative to the repo root
    min_correct_refusal_share: float = Field(default=0.7, ge=0, le=1)  # refuse probes refused
    max_wrong_refusal_share: float = Field(default=0.3, ge=0, le=1)  # answer probes refused


class Lawyer(_Section):
    sample_size: int
    seed: int


class Build(_Section):
    max_error_share: float


class EncoderCheck(_Section):
    min_cosine: float


class OutcomeMap(_Section):
    default: str
    values: dict[str, list[str]]


class Secrets(BaseSettings):
    """Secrets (and the one deployment switch) from the environment and `.env`.
    Empty values count as unset."""

    model_config = SettingsConfigDict(
        extra="ignore", env_ignore_empty=True, case_sensitive=False, frozen=True
    )

    database_url: str | None = None
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str | None = None
    judge_base_url: str | None = None
    judge_api_key: SecretStr | None = None
    judge_model: str | None = None
    openrouter_api_key: SecretStr | None = None
    kaggle_username: str | None = None
    kaggle_key: SecretStr | None = None
    kaggle_api_token: SecretStr | None = None
    hf_home: str | None = None
    # where the API runs the embedder and reranker: the local GPU, or the CPU
    # (the Docker image; slower, for demos without a GPU)
    nyaya_device: Literal["cuda", "cpu"] = "cuda"


class Settings(_Section):
    snapshot_date: date
    paths: Paths
    versions: VersionsCfg
    calibrate: Calibrate
    bands: Bands = Bands()
    running_head_patterns: list[str]
    era_markers: EraMarkers
    era_b: EraB
    chunk: Chunk
    opinion: OpinionCfg
    acts: Acts
    quote: Quote
    embed: Embed
    rerank: Rerank
    encoders: Encoders
    retrieval: Retrieval
    refusal: Refusal
    llm: Llm
    rewrite: Rewrite = Rewrite()
    timeouts: Timeouts
    load: Load
    g6: G6
    g4: G4
    devset: Devset
    judge: Judge
    bm25_trigger: Bm25Trigger
    eval: EvalCfg
    latency: Latency
    answers: AnswersCfg = AnswersCfg()
    ragas: RagasCfg = RagasCfg()
    probe: ProbeCfg = ProbeCfg()
    lawyer: Lawyer
    build: Build
    encoder_check: EncoderCheck
    outcome_map: OutcomeMap
    notices: list[str] = Field(min_length=1)
    secrets: Secrets = Field(default_factory=Secrets)

    @field_validator("notices")
    @classmethod
    def _notices_not_blank(cls, v: list[str]) -> list[str]:
        if any(not n.strip() for n in v):
            raise ValueError("notices must not be blank")
        return v


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _format_errors(exc: ValidationError, prefix: str = "") -> str:
    lines = []
    for err in exc.errors():
        key = ".".join(str(p) for p in err["loc"])
        if err["type"] == "missing":
            lines.append(f"{prefix}{key}: missing")
        else:
            lines.append(f"{prefix}{key}: {err['msg']}")
    return "invalid settings:\n  " + "\n  ".join(lines)


_DEFAULT_ENV = object()


def load_settings(
    root: Path | str | None = None,
    env_file: Path | str | object | None = _DEFAULT_ENV,
) -> Settings:
    """Read, merge and validate all settings.

    `root` is the repository root (default: this checkout). `env_file` defaults
    to `<root>/.env`; pass None to read secrets from the process environment only.
    """
    root = Path(root) if root is not None else REPO_ROOT
    settings_path = root / SETTINGS_FILE
    try:
        raw: dict[str, Any] = tomllib.loads(settings_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"settings file not found: {settings_path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{settings_path}: {exc}") from exc

    bands_path = root / BANDS_FILE
    if bands_path.exists():
        blob = bands_path.read_bytes()
        try:
            bands = json.loads(blob)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{bands_path}: {exc}") from exc
        if not isinstance(bands, dict):
            raise ConfigError(f"{bands_path}: bands: expected a JSON object")
        raw["bands"] = _deep_merge(raw.get("bands", {}), bands)
        digest = hashlib.sha256(blob).hexdigest()[:12]
        versions = raw.get("versions")
        if isinstance(versions, dict) and isinstance(versions.get("config"), str):
            versions["config"] = f"{versions['config']}-{digest}"

    if env_file is _DEFAULT_ENV:
        env_file = root / ".env"
    try:
        secrets = Secrets(_env_file=env_file)  # type: ignore[call-arg]
        return Settings.model_validate({**raw, "secrets": secrets})
    except ValidationError as exc:
        raise ConfigError(_format_errors(exc)) from None
