"""Service layer between the dashboard and the existing RAG engine.

This module adds NO retrieval logic. BM25, dense retrieval, Reciprocal Rank Fusion, cross-encoder scoring, the bibliography filter,
prompt building, provider calls and citation checks are all done by the ``src`` modules. The service only
  * picks which existing retriever to call,
  * converts their results into one display type (``Evidence``) that also satisfies the ``src`` duck-typing contract,
  * times each stage separately, and
  * turns exceptions into short messages that never contain credentials or stack traces.

Nothing here calls a paid API unless ``RagService.generate`` is called, and the UI only calls it from an explicit button click.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from dashboard import config
from src import bm25_retrieval as br
from src import dense_retrieval as dr
from src import generator as gen
from src import hybrid_retrieval as hy
from src import llm_providers as lp
from src import rag_prompt as rp
from src import reranker as rk

log = logging.getLogger("ragforge")

SCORE_KIND_BY_STRATEGY = {"bm25": "bm25", "dense": "dense", "hybrid": "hybrid"}
MAX_QUERY_CHARS = rp.MAX_QUERY_CHARS


class DashboardError(Exception):
    """An error whose message is safe to show in the UI (no credentials, no stack trace)."""

    def __init__(self, message: str, *, kind: str = "error") -> None:
        super().__init__(message)
        self.kind = kind  # "config" | "input" | "data" | "provider" | "model" | "error"


# --------------------------------------------------------------------------------------------------------------------------- #
# Display type
# --------------------------------------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Evidence:
    """One retrieved chunk. The attribute names match ``RerankedResult``/``HybridResult``, so ``src.reranker``,
    ``src.context_quality`` and ``src.rag_prompt`` accept it unchanged."""

    rank: int  # final rank in this list
    chunk_id: str
    doc_id: str | None
    title: str | None
    category: str | None
    chunk_index: int | None
    page_start: int | None
    page_end: int | None
    chunk_text: str
    position: int
    method: str  # "BM25" | "Dense" | "Hybrid RRF" | "Hybrid RRF + reranker" ...
    score: float | None  # the score that produced ``rank`` (its kind is ``score_kind``)
    score_kind: str  # key of config.SCORE_KINDS
    rerank_score: float | None = None
    hybrid_rank: int | None = None  # rank in the candidate list the reranker received (None when not reranked)
    rrf_score: float | None = None
    retrieved_by: str | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rrf: float | None = None
    dense_rrf: float | None = None

    @property
    def pages(self) -> str | None:
        a, b = self.page_start, self.page_end
        if a is None and b is None:
            return None
        return str(a if a is not None else b) if (a is None or b is None or a == b) else f"{a}-{b}"

    @property
    def score_label(self) -> str:
        return config.SCORE_KINDS.get(self.score_kind, self.score_kind)

    @property
    def arxiv_url(self) -> str | None:
        return rp.arxiv_url(self.doc_id)

    @property
    def rank_change(self) -> int | None:
        """Positions gained by the reranker (positive = moved up). None if the list was not reranked."""
        return None if self.hybrid_rank is None else self.hybrid_rank - self.rank

    def to_row(self) -> dict[str, Any]:
        return {"Rank": self.rank, "Document": self.title or self.doc_id or "", "Chunk ID": self.chunk_id,
                "Score": self.score, "Score type": self.score_label, "Retrieval method": self.method}


def _common(r: Any) -> dict[str, Any]:
    return dict(chunk_id=r.chunk_id, doc_id=r.doc_id, title=r.title, category=r.category, chunk_index=r.chunk_index,
                page_start=r.page_start, page_end=r.page_end, chunk_text=r.chunk_text, position=r.position)


def from_bm25(r: Any) -> Evidence:
    return Evidence(rank=r.rank, method="BM25", score=r.score, score_kind="bm25", bm25_rank=r.rank, bm25_score=r.score, **_common(r))


def from_dense(r: Any) -> Evidence:
    return Evidence(rank=r.rank, method="Dense", score=r.score, score_kind="dense", dense_rank=r.rank, dense_score=r.score, **_common(r))


def from_hybrid(r: Any) -> Evidence:
    return Evidence(rank=r.rank, method="Hybrid RRF", score=r.rrf_score, score_kind="hybrid", rrf_score=r.rrf_score,
                    retrieved_by=r.retrieved_by, bm25_rank=r.bm25_rank, bm25_score=r.bm25_score, dense_rank=r.dense_rank,
                    dense_score=r.dense_score, bm25_rrf=r.bm25_rrf, dense_rrf=r.dense_rrf, **_common(r))


def from_reranked(r: Any, base: Evidence | None, method: str) -> Evidence:
    """The reranker returns its own result type; keep the first-stage fields of the candidate it came from."""
    src = base if base is not None else r
    return Evidence(
        rank=r.rank, chunk_id=r.chunk_id, doc_id=getattr(src, "doc_id", None), title=getattr(src, "title", None),
        category=getattr(src, "category", None), chunk_index=getattr(src, "chunk_index", None),
        page_start=getattr(src, "page_start", None), page_end=getattr(src, "page_end", None), chunk_text=r.chunk_text,
        position=r.position, method=method, score=r.rerank_score, score_kind="cross_encoder", rerank_score=r.rerank_score,
        hybrid_rank=r.hybrid_rank, rrf_score=getattr(src, "rrf_score", None), retrieved_by=getattr(src, "retrieved_by", None),
        bm25_rank=getattr(src, "bm25_rank", None), bm25_score=getattr(src, "bm25_score", None),
        dense_rank=getattr(src, "dense_rank", None), dense_score=getattr(src, "dense_score", None),
        bm25_rrf=getattr(src, "bm25_rrf", None), dense_rrf=getattr(src, "dense_rrf", None))


# --------------------------------------------------------------------------------------------------------------------------- #
# Outcomes
# --------------------------------------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SearchOutcome:
    query: str
    strategy: str
    reranked: bool
    top_k: int
    hits: tuple[Evidence, ...]  # final ranking
    candidates: tuple[Evidence, ...] = ()  # first-stage list the reranker received (empty if not reranked)
    timings_ms: Mapping[str, float] = field(default_factory=dict)  # retrieval_ms, rerank_ms
    notes: tuple[str, ...] = ()
    rerank_info: Mapping[str, Any] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return not self.hits


@dataclass(frozen=True)
class Comparison:
    query: str
    top_k: int
    results: Mapping[str, tuple[Evidence, ...]]  # strategy -> ranking
    latency_ms: Mapping[str, float]
    rrf_k: Any
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class RerankDemo:
    query: str
    candidates: tuple[Evidence, ...]  # hybrid order
    reranked: tuple[Evidence, ...]  # cross-encoder order (top_k)
    timings_ms: Mapping[str, float]
    info: Mapping[str, Any]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnswerOutcome:
    search: SearchOutcome
    result: gen.GenerationResult
    timings_ms: Mapping[str, float]  # retrieval_ms, rerank_ms, generation_ms (successful provider call), generation_total_ms
    provider: str
    model: str


@dataclass(frozen=True)
class ComponentStatus:
    key: str
    label: str
    available: bool
    detail: str


# --------------------------------------------------------------------------------------------------------------------------- #
# Pure helpers (unit tested)
# --------------------------------------------------------------------------------------------------------------------------- #
def validate_query(query: Any) -> str:
    if not isinstance(query, str) or not query.strip():
        raise DashboardError("Enter a research question first.", kind="input")
    cleaned = " ".join(query.split())
    if len(cleaned) > MAX_QUERY_CHARS:
        raise DashboardError(f"The question is {len(cleaned)} characters long; the limit is {MAX_QUERY_CHARS}.", kind="input")
    return cleaned


def validate_top_k(top_k: Any) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= config.MAX_TOP_K:
        raise DashboardError(f"Top-K must be a whole number between 1 and {config.MAX_TOP_K}.", kind="input")
    return top_k


def overlap(results: Mapping[str, Sequence[Evidence]], by: str = "chunk_id") -> dict[tuple[str, str], dict[str, float]]:
    """Pairwise overlap of the ranked lists: shared item count and Jaccard index. ``by`` is ``chunk_id`` or ``doc_id``."""
    sets = {k: {getattr(e, by) for e in v if getattr(e, by)} for k, v in results.items()}
    out: dict[tuple[str, str], dict[str, float]] = {}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter, union = len(sets[a] & sets[b]), len(sets[a] | sets[b])
            out[(a, b)] = {"shared": inter, "jaccard": (inter / union) if union else 0.0}
    return out


def friendly_provider_error(exc: BaseException) -> str:
    """One safe sentence per error class. The exception text is only logged, never shown."""
    if isinstance(exc, lp.ProviderAuthError):
        return "The provider rejected the API key. Check the key in your environment or .env file."
    if isinstance(exc, lp.ProviderRateLimitError):
        return "The provider rate limit or quota was reached. Wait a while, or try the other provider."
    if isinstance(exc, lp.ProviderTimeoutError):
        return "The provider did not answer before the timeout. Try again, or raise LLM_TIMEOUT_SECONDS."
    if isinstance(exc, lp.ProviderConnectionError):
        return "Could not reach the provider. Check your network connection."
    if isinstance(exc, lp.ProviderBlockedError):
        return "The provider blocked this request (safety filter). Rephrase the question."
    if isinstance(exc, lp.ProviderConfigError):
        return str(exc)  # configuration messages name environment variables, never values
    if isinstance(exc, lp.ProviderError):
        return "The provider returned an error. Details were written to logs/dashboard.log."
    return "Unexpected error while generating the answer. Details were written to logs/dashboard.log."


def redact(text: str, env: Mapping[str, str] | None = None) -> str:
    """Replace the value of every provider API key variable with ``***`` (defence in depth: provider errors are already scrubbed)."""
    env = os.environ if env is None else env
    for names in lp.API_KEY_ENV.values():
        for name in names:
            value = (env.get(name) or "").strip()
            if len(value) >= 8:
                text = text.replace(value, "***")
    return text


class _RedactingFormatter(logging.Formatter):
    """Log formatter that can never write an API key to logs/dashboard.log, whatever a library put in a message or traceback."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def _setup_logging() -> None:
    if log.handlers:
        return
    log.setLevel(logging.INFO)
    log.propagate = False
    try:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = logging.FileHandler(config.LOG_FILE, encoding="utf-8")
    except OSError:  # read-only disk: keep going without a file
        handler = logging.NullHandler()
    handler.setFormatter(_RedactingFormatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)


def _spec(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _model_cached(repo_id: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache(repo_id, "config.json"), str)
    except Exception:  # noqa: BLE001 - a status probe must never raise
        return False


# --------------------------------------------------------------------------------------------------------------------------- #
# The service
# --------------------------------------------------------------------------------------------------------------------------- #
class RagService:
    """Thin adapter over the existing pipeline. Every collaborator is injectable so tests never load a model or call an API."""

    def __init__(self, *, index_provider: Callable[[], Any] | None = None,
                 reranker_provider: Callable[[str], Any] | None = None,
                 provider_factory: Callable[..., Any] | None = None, env: Mapping[str, str] | None = None,
                 clock: Callable[[], float] = time.perf_counter, sleep: Callable[[float], None] = time.sleep) -> None:
        _setup_logging()
        if env is None:
            try:  # read .env (git-ignored) once, never overriding variables that are already set
                from dotenv import load_dotenv

                load_dotenv(override=False)
            except ImportError:  # pragma: no cover
                pass
        self._env = env
        self._index_provider = index_provider or (lambda: hy.get_default_hybrid_index())
        self._reranker_provider = reranker_provider or (lambda overlength: rk.get_reranker(overlength=overlength))
        self._provider_factory = provider_factory or lp.create_provider
        self._clock = clock
        self._sleep = sleep  # used by the generator's retry back-off; tests pass a no-op

    # -- infrastructure ----------------------------------------------------------------------------------------------------- #
    @property
    def env(self) -> Mapping[str, str]:
        return os.environ if self._env is None else self._env

    def index(self) -> Any:
        try:
            return self._index_provider()
        except DashboardError:
            raise
        except (FileNotFoundError, br.ChunkFileError, dr.DenseRetrievalError, hy.HybridRetrievalError) as exc:
            log.exception("index load failed")
            raise DashboardError(f"The search index could not be loaded ({type(exc).__name__}). Check that data/processed/chunks.jsonl "
                                 "and storage/embeddings/ exist and match each other; see docs/dashboard_guide.md.", kind="data") from exc
        except Exception as exc:  # noqa: BLE001
            log.exception("index load failed")
            raise DashboardError("The search index could not be loaded. Details were written to logs/dashboard.log.", kind="data") from exc

    def _ms(self, started: float) -> float:
        return round((self._clock() - started) * 1000, 1)

    # -- status ------------------------------------------------------------------------------------------------------------- #
    def provider_states(self) -> dict[str, ComponentStatus]:
        out = {}
        sdk = {"groq": "groq", "gemini": "google.genai"}
        for name in config.PROVIDERS:
            label = config.PROVIDER_LABELS[name]
            if not _spec(sdk[name]):
                out[name] = ComponentStatus(name, f"{label} generation", False, f"the '{sdk[name]}' package is not installed")
                continue
            try:
                lp.resolve_api_key(name, self.env)
            except lp.ProviderConfigError as exc:
                out[name] = ComponentStatus(name, f"{label} generation", False, str(exc))
            else:
                out[name] = ComponentStatus(name, f"{label} generation", True,
                                            f"API key found in the environment; model {lp.DEFAULT_MODELS[name]} "
                                            + ("(verified in earlier phases)" if name == "groq" else "(wired up, never verified against the live API)"))
        return out

    def component_status(self) -> list[ComponentStatus]:
        """What can actually run right now: data files, packages and (for LLMs) keys are checked. Models load on first use."""
        chunks_ok = config.CHUNKS_PATH.is_file() and _spec("rank_bm25")
        emb_files = all((config.EMBEDDINGS_DIR / n).is_file() for n in
                        ("chunk_embeddings.npy", "chunk_embedding_map.jsonl", "embedding_manifest.json"))
        dense_pkg = _spec("sentence_transformers")
        dense_model = _model_cached(dr.DEFAULT_MODEL)
        dense_ok = emb_files and dense_pkg and dense_model
        rerank_ok = dense_pkg and _model_cached(rk.DEFAULT_MODEL)
        rows = [
            # The dashboard searches through the shared hybrid index, which loads the embedding files too, so BM25 here needs them.
            ComponentStatus("bm25", "BM25", chunks_ok and emb_files,
                            "chunk file and rank-bm25 present" if chunks_ok and emb_files else
                            "missing: " + ", ".join(m for m, ok in (("chunk file or rank-bm25", chunks_ok),
                                                                   ("embedding files (the dashboard loads one shared index)", emb_files)) if not ok)),
            ComponentStatus("dense", "Dense retrieval", dense_ok,
                            f"{dr.DEFAULT_MODEL}: embeddings present, model cached locally" if dense_ok else
                            "missing: " + ", ".join(m for m, ok in (("embedding files", emb_files), ("sentence-transformers", dense_pkg),
                                                                   ("model in the local cache", dense_model)) if not ok)),
            ComponentStatus("hybrid", "Hybrid RRF", chunks_ok and dense_ok, "BM25 + dense fused with RRF" if chunks_ok and dense_ok
                            else "needs both BM25 and dense retrieval"),
            ComponentStatus("reranker", "Cross-encoder reranker", rerank_ok,
                            f"{rk.DEFAULT_MODEL}: model cached locally" if rerank_ok else "sentence-transformers or the model is not available locally"),
        ]
        rows.extend(self.provider_states().values())
        return rows

    # -- retrieval ---------------------------------------------------------------------------------------------------------- #
    def _first_stage(self, query: str, strategy: str, n: int) -> tuple[list[Evidence], list[str]]:
        idx = self.index()
        notes: list[str] = []
        try:
            if strategy == "bm25":
                raw = idx.bm25.search(query, n)
                hits = [from_bm25(r) for r in raw if r.score > 0]
                if len(hits) < len(raw):
                    notes.append("BM25 results with a score of 0 (no query term in the chunk) were dropped.")
            elif strategy == "dense":
                hits = [from_dense(r) for r in idx.dense.search(query, n)]
            elif strategy == "hybrid":
                hits = [from_hybrid(r) for r in idx.search(query, n)]
            else:
                raise DashboardError(f"Unknown retrieval strategy {strategy!r}.", kind="input")
        except DashboardError:
            raise
        except dr.QueryTooLongError as exc:
            raise DashboardError("The question is too long for the embedding model. Shorten it.", kind="input") from exc
        except dr.DenseRetrievalError as exc:
            log.exception("dense retrieval failed")
            raise DashboardError("Dense retrieval could not run (embedding model or files unavailable). Details are in logs/dashboard.log.",
                                 kind="model") from exc
        except hy.HybridRetrievalError as exc:
            log.exception("hybrid retrieval failed")
            raise DashboardError("Hybrid retrieval failed its alignment checks. Details are in logs/dashboard.log.", kind="data") from exc
        return hits, notes

    def _rerank(self, query: str, candidates: Sequence[Evidence], top_k: int, method: str) -> tuple[list[Evidence], dict[str, Any], list[str]]:
        notes: list[str] = []
        by_id = {c.chunk_id: c for c in candidates}
        try:
            try:
                run = self._reranker_provider("error").rerank_detailed(query, list(candidates), top_k)
            except rk.OverlengthError:
                notes.append("One or more (question, passage) pairs exceeded the reranker's 512-token limit, so passage tails were truncated for "
                             "scoring only (the same fallback the evaluation used).")
                run = self._reranker_provider("truncate").rerank_detailed(query, list(candidates), top_k)
        except rk.QueryTooLongError as exc:
            raise DashboardError("The question is too long for the reranker. Shorten it.", kind="input") from exc
        except (rk.RerankerModelError, rk.CandidateError) as exc:
            log.exception("reranking failed")
            raise DashboardError("The cross-encoder reranker could not run (model not available locally?). Turn reranking off or see "
                                 "docs/dashboard_guide.md.", kind="model") from exc
        return [from_reranked(r, by_id.get(r.chunk_id), method) for r in run.results], dict(run.info), notes

    def search(self, query: str, strategy: str = config.DEFAULT_STRATEGY, top_k: int = config.DEFAULT_TOP_K, *, rerank: bool = False,
               rerank_candidates: int = config.LOCKED_RERANK_CANDIDATES) -> SearchOutcome:
        """First-stage retrieval with the chosen strategy, then (optionally) the existing cross-encoder over the top candidates."""
        q = validate_query(query)
        top_k = validate_top_k(top_k)
        if strategy not in config.STRATEGIES:
            raise DashboardError(f"Unknown retrieval strategy {strategy!r}.", kind="input")
        if rerank and (isinstance(rerank_candidates, bool) or not isinstance(rerank_candidates, int) or rerank_candidates < 1):
            raise DashboardError("The number of rerank candidates must be a positive whole number.", kind="input")
        n_first = max(top_k, rerank_candidates) if rerank else top_k
        started = self._clock()
        hits, notes = self._first_stage(q, strategy, n_first)
        timings: dict[str, float] = {"retrieval_ms": self._ms(started), "rerank_ms": 0.0}
        base = config.STRATEGY_LABELS[strategy]
        if not hits:
            return SearchOutcome(q, strategy, False, top_k, (), (), timings, tuple(notes + ["No passages matched this question."]))
        if not rerank:
            return SearchOutcome(q, strategy, False, top_k, tuple(hits[:top_k]), (), timings, tuple(notes))
        pool = hits[:rerank_candidates]
        started = self._clock()
        reranked, info, rnotes = self._rerank(q, pool, top_k, f"{base} + reranker")
        timings["rerank_ms"] = self._ms(started)
        return SearchOutcome(q, strategy, True, top_k, tuple(reranked), tuple(pool), timings, tuple(notes + rnotes), info)

    def compare(self, query: str, top_k: int = config.DEFAULT_TOP_K) -> Comparison:
        """BM25, dense and hybrid for the same query, each timed on its own."""
        q = validate_query(query)
        top_k = validate_top_k(top_k)
        idx = self.index()
        results: dict[str, tuple[Evidence, ...]] = {}
        latency: dict[str, float] = {}
        notes: list[str] = []
        for strategy in config.STRATEGIES:
            started = self._clock()
            hits, n = self._first_stage(q, strategy, top_k)
            latency[strategy] = self._ms(started)
            results[strategy] = tuple(hits)
            notes.extend(n)
        notes.append("Hybrid latency includes its own BM25 and dense calls (it searches 100 candidates in each) plus fusion, so it is not the "
                     "sum of the two rows above.")
        return Comparison(q, top_k, results, latency, getattr(idx, "rrf_k", hy.DEFAULT_RRF_K), tuple(notes))

    def rerank_demo(self, query: str, candidates: int = config.LOCKED_RERANK_CANDIDATES, top_k: int = 10) -> RerankDemo:
        """Hybrid top-``candidates`` as the reranker receives them, and the cross-encoder order of the same chunks."""
        q = validate_query(query)
        top_k = validate_top_k(top_k)
        if isinstance(candidates, bool) or not isinstance(candidates, int) or candidates < top_k:
            raise DashboardError("The candidate pool must be a whole number at least as large as Top-K.", kind="input")
        started = self._clock()
        pool, notes = self._first_stage(q, "hybrid", candidates)
        timings = {"retrieval_ms": self._ms(started)}
        if not pool:
            return RerankDemo(q, (), (), timings, {}, tuple(notes + ["No passages matched this question."]))
        started = self._clock()
        reranked, info, rnotes = self._rerank(q, pool, top_k, "Hybrid RRF + reranker")
        timings["rerank_ms"] = self._ms(started)
        return RerankDemo(q, tuple(pool), tuple(reranked), timings, info, tuple(notes + rnotes))

    # -- generation --------------------------------------------------------------------------------------------------------- #
    def generate(self, query: str, strategy: str, top_k: int, *, rerank: bool, provider: str,
                 rerank_candidates: int = config.LOCKED_RERANK_CANDIDATES) -> AnswerOutcome:
        """Retrieve with the chosen strategy, then let the existing ``Generator`` filter, prompt and call the provider.

        The retrieval shown to the user and the retrieval used for the prompt are the SAME call: the generator receives the stored hits
        instead of searching again, so the evidence panel always matches what the model saw. Makes at most ONE provider request
        (plus the retries ``src.generator`` already performs for transient errors).
        """
        q = validate_query(query)
        top_k = validate_top_k(top_k)
        if provider not in config.PROVIDERS:
            raise DashboardError(f"Unknown provider {provider!r}.", kind="input")
        state = self.provider_states()[provider]
        if not state.available:  # before any retrieval or network call
            raise DashboardError(f"{config.PROVIDER_LABELS[provider]} is not configured: {state.detail}. Retrieval still works without it.",
                                 kind="config")
        try:
            cfg = gen.GeneratorConfig.from_env(self.env, provider=provider, context_chunks=top_k,
                                               rerank_candidates=max(rerank_candidates, top_k))
            provider_obj = self._provider_factory(provider, self.env)
        except lp.ProviderError as exc:
            raise DashboardError(friendly_provider_error(exc), kind="config") from exc
        # LLM_MODEL names a model for the provider in LLM_PROVIDER. If the user picks a different provider in the UI, sending that
        # name to it would fail (e.g. a Groq model id sent to Gemini -> HTTP 404), so that provider's own default model is used.
        env_provider = (self.env.get("LLM_PROVIDER") or lp.DEFAULT_PROVIDER).strip().lower()
        if cfg.model and env_provider != provider:
            log.info("LLM_MODEL is set for provider %s; using the default model for %s instead", env_provider, provider)
            cfg = replace(cfg, model=None)
        pool = max(top_k, cfg.effective_pool)
        outcome = self.search(q, strategy, pool, rerank=rerank, rerank_candidates=cfg.rerank_candidates)
        if outcome.empty:
            raise DashboardError("No passages were retrieved for this question, so no answer was requested from the model.", kind="input")
        stored = list(outcome.hits)
        generator = gen.Generator(cfg, provider=provider_obj, retriever=lambda _q, n, _c: stored[:n], env=self.env, sleep=self._sleep)
        try:
            result = generator.answer(q)
        except lp.ProviderError as exc:
            log.error("generation failed (%s): %s", type(exc).__name__, exc)
            raise DashboardError(friendly_provider_error(exc), kind="provider") from exc
        except ValueError as exc:
            log.error("generation request problem: %s", exc)
            raise DashboardError("The request could not be built. Details are in logs/dashboard.log.", kind="config") from exc
        except Exception as exc:  # noqa: BLE001
            log.exception("unexpected generation failure")
            raise DashboardError(friendly_provider_error(exc), kind="error") from exc
        t = result.timings
        timings = {"retrieval_ms": outcome.timings_ms.get("retrieval_ms", 0.0), "rerank_ms": outcome.timings_ms.get("rerank_ms", 0.0),
                   "generation_ms": round(float(t.get("llm_s", 0.0)) * 1000, 1),
                   "generation_total_ms": round(float(t.get("llm_total_s", 0.0)) * 1000, 1)}
        return AnswerOutcome(replace(outcome, top_k=top_k, hits=tuple(outcome.hits[:top_k]), candidates=outcome.candidates), result, timings,
                             result.provider or provider, result.model or cfg.resolved_model)
