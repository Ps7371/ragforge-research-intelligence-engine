"""Cross-encoder reranking of hybrid-retrieval candidates (Phase 9A).

Model : ``cross-encoder/ms-marco-MiniLM-L-6-v2`` through Sentence Transformers, entirely on this machine.
        6-layer BERT (uncased WordPiece, 512-token limit), one output logit per (query, passage) pair.
Input : the ranked candidates of ``src.hybrid_retrieval`` (or any objects with ``chunk_id``, ``chunk_text`` and
        ``position``). Nothing on disk is read or written by the reranker itself.

Usage
-----
    from src.reranker import rerank_search
    for hit in rerank_search("What is retrieval augmented generation?", top_k=5, candidates=50):
        print(hit.rank, hit.rerank_score, hit.hybrid_rank, hit.chunk_id)

    from src.reranker import rerank                     # if you already have hybrid candidates
    reranked = rerank(query, hybrid_hits, top_k=5)

    uv run python -m src.reranker --compare             # hybrid top-5 vs reranked top-5 for three sample queries

Scoring and ranking
-------------------
Every (query, chunk text) pair is scored by the cross-encoder, which reads both texts together. The score is the
model's raw relevance LOGIT (not a probability, not bounded, negative values are normal); a sigmoid would saturate
at the top and lose resolution, and ranking only needs the order. Candidates are sorted by descending score.
Identical chunk texts are scored once, so they tie exactly. Scores that agree to ``SCORE_DECIMALS`` (4) decimals
are treated as tied (batch composition changes real scores by about 1e-6, far below that) and tied candidates are
ordered by ascending canonical ``position``. The result is a pure function of (candidates, query, model).

No silent truncation
--------------------
A pair is ``[CLS] query [SEP] chunk [SEP]``: 3 special tokens + query tokens + chunk tokens must fit the model's
``max_seq_length`` (512). Every pair is measured with the model's own tokenizer BEFORE scoring, and again at the
exact moment of scoring.
* The QUERY is never truncated. If it leaves less than ``MIN_DOCUMENT_TOKENS`` of room it is refused
  (``QueryTooLongError``). With the canonical chunks (at most 450 tokens) any query up to 59 tokens fits every chunk.
* A CHUNK that does not fit is handled by an explicit ``overlength`` policy:
  ``"error"`` (default) refuses the whole call and names the offenders (``OverlengthError``);
  ``"truncate"`` cuts the chunk's tail at a token boundary and marks every affected result with
  ``rerank_truncated=True`` and ``rerank_dropped_tokens``, and the run info counts them.

Edge cases
----------
Empty or whitespace-only query -> ``[]``; empty candidate list -> ``[]`` (the model is not loaded in either case).
Non-string query -> ``TypeError``. Invalid ``top_k`` / ``n_candidates`` / ``batch_size`` / ``overlength`` ->
``ValueError``. Malformed candidates (missing id/text/position, duplicate ``chunk_id``) -> ``CandidateError``.
Model cannot be loaded, inference fails or returns non-finite / mis-shaped scores -> ``RerankerModelError``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from src import bm25_retrieval as br
from src import dense_retrieval as dr
from src import hybrid_retrieval as hy
from src.bm25_retrieval import validate_top_k
from src.chunk_documents import CHUNKS_JSONL
from src.embed_chunks import EMBEDDINGS_DIR, ChunkFileError, EmbeddingError, resolve_cached_revision

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_TOP_K = 10
DEFAULT_CANDIDATES = 50
DEFAULT_BATCH_SIZE = 16
SCORE_DECIMALS = 4
MIN_DOCUMENT_TOKENS = 32  # a query must leave at least this much room for the chunk
OVERLENGTH_POLICIES = ("error", "truncate")

log = logging.getLogger("reranker")


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class RerankerModelError(Exception):
    """The cross-encoder could not be loaded, failed during inference, or returned unusable scores."""


class CandidateError(ValueError):
    """A candidate is malformed (missing fields, wrong types, duplicate chunk_id)."""


class QueryTooLongError(ValueError):
    """The query leaves too little room for a chunk within the model's sequence limit."""


class OverlengthError(ValueError):
    """At least one (query, chunk) pair exceeds the model's sequence limit and the policy forbids truncation."""


# --------------------------------------------------------------------------- #
# Backend
# --------------------------------------------------------------------------- #
class CrossEncoderBackend(Protocol):
    model_name: str
    revision: str | None
    max_length: int  # the model's real limit, special tokens included
    pair_special_tokens: int  # [CLS] + [SEP] + [SEP]

    def token_count(self, text: str) -> int:
        """Tokens of ``text`` alone, no special tokens, no truncation."""

    def truncate_text(self, text: str, max_tokens: int) -> str:
        """The longest prefix of ``text``, cut at a token boundary, of at most ``max_tokens`` tokens."""

    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Raw relevance logits, one per pair, float64. Must refuse (never truncate) pairs over ``max_length``."""

    def describe(self) -> dict[str, Any]:
        """Model details for reports."""


class SentenceTransformersCrossEncoder:
    """``sentence_transformers.CrossEncoder`` run locally; loads from the cache unless downloading is allowed."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None, allow_download: bool = False) -> None:
        from sentence_transformers import CrossEncoder

        try:
            model = CrossEncoder(model_name, device=device, local_files_only=True)
        except Exception as exc:
            if not allow_download:
                raise RerankerModelError(
                    f"cannot load {model_name!r} from the local cache ({type(exc).__name__}: {exc}); run once with "
                    "--download to fetch it") from exc
            log.warning("%s is not cached locally; downloading it once", model_name)
            model = CrossEncoder(model_name, device=device)
        self._model, self._tok = model, model.tokenizer
        self.model_name = model_name
        self.revision = resolve_cached_revision(model_name)
        self.max_length = int(getattr(model, "max_seq_length", None) or model.max_length)
        probe = self._tok("a", "b", add_special_tokens=True)["input_ids"]
        self.pair_special_tokens = len(probe) - 2
        if int(model.model.config.num_labels) != 1:
            raise RerankerModelError(f"{model_name!r} has {model.model.config.num_labels} outputs; this reranker "
                                     "needs a single-logit relevance model")

    def token_count(self, text: str) -> int:
        return len(self._tok(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"])

    def truncate_text(self, text: str, max_tokens: int) -> str:
        enc = self._tok(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True, verbose=False)
        offsets = enc["offset_mapping"]
        keep = min(max_tokens, len(offsets))
        while keep > 0:
            cut = text[:offsets[keep - 1][1]]
            if self.token_count(cut) <= max_tokens:
                return cut
            keep -= 1  # re-tokenising a cut text can differ by a token at the seam: back off
        return ""

    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        import torch

        enc = self._tok([q for q, _ in pairs], [d for _, d in pairs], add_special_tokens=True, truncation=False,
                        padding=False, verbose=False)
        longest = max(len(ids) for ids in enc["input_ids"])
        if longest > self.max_length:  # last line of defence: the model must never see a truncated pair
            raise OverlengthError(f"a pair of {longest} tokens reached the scorer (limit {self.max_length})")
        out = self._model.predict(pairs, batch_size=len(pairs), show_progress_bar=False,
                                  activation_fn=torch.nn.Identity(), convert_to_numpy=True)
        return np.asarray(out, dtype=np.float64).reshape(-1)

    def describe(self) -> dict[str, Any]:
        import sentence_transformers
        import torch
        import transformers

        cfg = self._model.model.config
        return {
            "model": self.model_name, "revision": self.revision, "max_seq_length": self.max_length,
            "pair_special_tokens": self.pair_special_tokens, "architecture": cfg.model_type,
            "layers": cfg.num_hidden_layers, "hidden_size": cfg.hidden_size, "outputs": cfg.num_labels,
            "parameters": sum(p.numel() for p in self._model.model.parameters()),
            "tokenizer": type(self._tok).__name__, "device": str(self._model.model.device),
            "score": "raw relevance logit (activation: identity)",
            "library_versions": {"sentence_transformers": sentence_transformers.__version__,
                                 "transformers": transformers.__version__, "torch": torch.__version__},
        }


_BACKENDS: dict[tuple[str, str | None], CrossEncoderBackend] = {}
_BACKEND_LOCK = threading.Lock()


def get_cross_encoder_backend(model_name: str = DEFAULT_MODEL, device: str | None = None,
                              allow_download: bool = False) -> CrossEncoderBackend:
    """The process-wide model for ``(model_name, device)``: loaded once, then reused by every call."""
    key = (model_name, device)
    with _BACKEND_LOCK:
        if key not in _BACKENDS:
            _BACKENDS[key] = SentenceTransformersCrossEncoder(model_name, device, allow_download)
        return _BACKENDS[key]


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RerankedResult:
    """A hybrid candidate with its cross-encoder score. ``rank`` is the NEW rank; the old one is ``hybrid_rank``."""

    rank: int  # 1-based, after reranking
    chunk_id: str
    doc_id: str | None
    chunk_text: str  # always the ORIGINAL chunk text, even if the scorer saw a truncated copy
    category: str | None
    title: str | None
    chunk_index: int | None
    page_start: int | None
    page_end: int | None
    position: int  # canonical position
    rerank_score: float  # raw cross-encoder logit, rounded to SCORE_DECIMALS
    hybrid_rank: int | None  # rank in the candidate list given to the reranker
    rrf_score: float | None = None
    retrieved_by: str | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rrf: float | None = None
    dense_rrf: float | None = None
    rerank_pair_tokens: int = 0  # tokens the model actually read for this pair
    rerank_truncated: bool = False
    rerank_dropped_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RerankRun:
    results: list[RerankedResult]
    info: dict[str, Any]


_OPTIONAL = ("doc_id", "category", "title", "chunk_index", "page_start", "page_end", "rrf_score", "retrieved_by",
             "bm25_rank", "bm25_score", "dense_rank", "dense_score", "bm25_rrf", "dense_rrf")


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _check_candidates(candidates: Sequence[Any]) -> None:
    seen: set[str] = set()
    for i, c in enumerate(candidates):
        cid, text, pos = getattr(c, "chunk_id", None), getattr(c, "chunk_text", None), getattr(c, "position", None)
        if not isinstance(cid, str) or not cid:
            raise CandidateError(f"candidate {i} has no chunk_id")
        if not isinstance(text, str) or not text.strip():
            raise CandidateError(f"candidate {cid} has no chunk_text to score")
        if isinstance(pos, bool) or not isinstance(pos, (int, np.integer)) or pos < 0:
            raise CandidateError(f"candidate {cid} has an invalid canonical position {pos!r}")
        if cid in seen:
            raise CandidateError(f"chunk {cid} appears more than once in the candidates")
        seen.add(cid)


# --------------------------------------------------------------------------- #
# The reranker
# --------------------------------------------------------------------------- #
class Reranker:
    """Scores (query, chunk) pairs with a local cross-encoder; the model is loaded once, on first use."""

    def __init__(self, backend_factory: Callable[[], CrossEncoderBackend] | None = None, *,
                 model_name: str = DEFAULT_MODEL, device: str | None = None, batch_size: int = DEFAULT_BATCH_SIZE,
                 overlength: str = "error", allow_download: bool = False) -> None:
        self.batch_size = _positive_int("batch_size", batch_size)
        if overlength not in OVERLENGTH_POLICIES:
            raise ValueError(f"overlength must be one of {OVERLENGTH_POLICIES}, got {overlength!r}")
        self.overlength, self.model_name = overlength, model_name
        self._factory = backend_factory or (lambda: get_cross_encoder_backend(model_name, device, allow_download))
        self._backend: CrossEncoderBackend | None = None
        self._lock = threading.Lock()

    @property
    def backend(self) -> CrossEncoderBackend:
        with self._lock:
            if self._backend is None:
                try:
                    self._backend = self._factory()
                except RerankerModelError:
                    raise
                except Exception as exc:
                    raise RerankerModelError(f"cannot load the cross-encoder: {type(exc).__name__}: {exc}") from exc
            return self._backend

    def describe(self) -> dict[str, Any]:
        d = {"overlength_policy": self.overlength, "batch_size": self.batch_size, "model_loaded": self._backend is not None,
             "score_decimals": SCORE_DECIMALS, "tie_rule": "equal rounded scores ordered by ascending canonical position"}
        return {**self.backend.describe(), **d} if self._backend is not None else {"model": self.model_name, **d}

    # -- main entry ----------------------------------------------------------- #
    def rerank(self, query: str, candidates: Sequence[Any], top_k: int = DEFAULT_TOP_K, *,
               n_candidates: int | None = None) -> list[RerankedResult]:
        return self.rerank_detailed(query, candidates, top_k, n_candidates=n_candidates).results

    def rerank_detailed(self, query: str, candidates: Sequence[Any], top_k: int = DEFAULT_TOP_K, *,
                        n_candidates: int | None = None) -> RerankRun:
        top_k = validate_top_k(top_k)
        n_candidates = None if n_candidates is None else _positive_int("n_candidates", n_candidates)
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}")
        if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
            raise TypeError(f"candidates must be a list of hybrid results, got {type(candidates).__name__}")
        info: dict[str, Any] = {"candidates_given": len(candidates), "candidates_scored": 0, "unique_pairs_scored": 0,
                                "truncated": 0, "batches": 0, "seconds": 0.0, "model": self.model_name}
        query = query.strip()
        pool = list(candidates[:n_candidates] if n_candidates else candidates)
        if not query or not pool:
            return RerankRun([], info)  # nothing to score: the model is not loaded
        _check_candidates(pool)

        started = time.perf_counter()
        backend = self.backend
        q_tokens = backend.token_count(query)
        room = backend.max_length - backend.pair_special_tokens - q_tokens
        if room < MIN_DOCUMENT_TOKENS:
            raise QueryTooLongError(
                f"query is {q_tokens} tokens; with {backend.pair_special_tokens} special tokens that leaves {room} of "
                f"the model's {backend.max_length} for the chunk (need at least {MIN_DOCUMENT_TOKENS}). "
                "The query is never truncated; shorten it")

        texts, dropped, doc_tokens, over = [], [], [], []
        for c in pool:
            d = backend.token_count(c.chunk_text)
            if d <= room:
                texts.append(c.chunk_text)
                dropped.append(0)
                doc_tokens.append(d)
            elif self.overlength == "truncate":
                cut = backend.truncate_text(c.chunk_text, room)
                kept = backend.token_count(cut)
                texts.append(cut)
                dropped.append(d - kept)
                doc_tokens.append(kept)
                log.warning("chunk %s truncated by %d tokens to fit the %d-token limit", c.chunk_id, d - kept,
                            backend.max_length)
            else:
                over.append((c.chunk_id, backend.pair_special_tokens + q_tokens + d))
                texts.append(c.chunk_text)
                dropped.append(0)
                doc_tokens.append(d)
        if over:
            shown = ", ".join(f"{cid} ({n} tokens)" for cid, n in over[:5])
            raise OverlengthError(f"{len(over)} of {len(pool)} (query, chunk) pairs exceed the model limit of "
                                  f"{backend.max_length} tokens and would be silently truncated: {shown}"
                                  f"{' ...' if len(over) > 5 else ''}. Shorten the query, or pass overlength='truncate' "
                                  "to cut chunk tails explicitly")

        unique = list(dict.fromkeys(texts))  # identical chunk texts are scored once
        scores_by_text: dict[str, float] = {}
        for start in range(0, len(unique), self.batch_size):
            batch = unique[start:start + self.batch_size]
            try:
                out = np.asarray(backend.score([(query, t) for t in batch]), dtype=np.float64)
            except (OverlengthError, RerankerModelError):
                raise
            except Exception as exc:
                raise RerankerModelError(f"cross-encoder scoring failed: {type(exc).__name__}: {exc}") from exc
            if out.shape != (len(batch),) or not np.isfinite(out).all():
                raise RerankerModelError(f"cross-encoder returned unusable scores (shape {out.shape}, "
                                         f"{int((~np.isfinite(out)).sum())} non-finite) for {len(batch)} pairs")
            scores_by_text.update(zip(batch, out.tolist()))
            info["batches"] += 1

        scored = [(round(scores_by_text[t], SCORE_DECIMALS), c) for t, c in zip(texts, pool)]
        order = sorted(range(len(pool)), key=lambda i: (-scored[i][0], int(pool[i].position)))
        results = []
        for new_rank, i in enumerate(order[:top_k], start=1):
            score, c = scored[i]
            results.append(RerankedResult(
                rank=new_rank, chunk_id=c.chunk_id, chunk_text=c.chunk_text, position=int(c.position),
                rerank_score=score, hybrid_rank=getattr(c, "rank", None),
                rerank_pair_tokens=backend.pair_special_tokens + q_tokens + doc_tokens[i],
                rerank_truncated=dropped[i] > 0, rerank_dropped_tokens=dropped[i],
                **{name: getattr(c, name, None) for name in _OPTIONAL}))
        info.update(candidates_scored=len(pool), unique_pairs_scored=len(unique),
                    truncated=sum(1 for d in dropped if d), seconds=round(time.perf_counter() - started, 3),
                    query_tokens=q_tokens, max_pair_tokens=backend.pair_special_tokens + q_tokens + max(doc_tokens))
        return RerankRun(results, info)


# --------------------------------------------------------------------------- #
# Reusable functions
# --------------------------------------------------------------------------- #
_RERANKERS: dict[tuple, Reranker] = {}


def get_reranker(model_name: str = DEFAULT_MODEL, device: str | None = None, batch_size: int = DEFAULT_BATCH_SIZE,
                 overlength: str = "error", allow_download: bool = False) -> Reranker:
    """Process-wide cached ``Reranker`` per configuration (the model itself is cached per name/device)."""
    key = (model_name, device, batch_size, overlength, allow_download)
    if key not in _RERANKERS:
        _RERANKERS[key] = Reranker(model_name=model_name, device=device, batch_size=batch_size,
                                   overlength=overlength, allow_download=allow_download)
    return _RERANKERS[key]


def rerank(query: str, candidates: Sequence[Any], top_k: int = DEFAULT_TOP_K, *, n_candidates: int | None = None,
           reranker: Reranker | None = None) -> list[RerankedResult]:
    """Rerank hybrid ``candidates`` for ``query``; keep the best ``top_k``. Scores the first ``n_candidates`` if given."""
    top_k = validate_top_k(top_k)  # validate before any (possibly slow) model load
    return (reranker if reranker is not None else get_reranker()).rerank(query, candidates, top_k,
                                                                         n_candidates=n_candidates)


def rerank_search(query: str, top_k: int = 5, candidates: int = DEFAULT_CANDIDATES, *,
                  hybrid_index: hy.HybridIndex | None = None, reranker: Reranker | None = None) -> list[RerankedResult]:
    """Hybrid search for ``candidates`` chunks, then cross-encoder rerank them down to ``top_k``."""
    top_k, candidates = validate_top_k(top_k), _positive_int("candidates", candidates)
    if not isinstance(query, str):
        raise TypeError(f"query must be a str, got {type(query).__name__}")
    if not query.strip():
        return []
    pool = hy.hybrid_search(query, candidates, index=hybrid_index)
    return rerank(query, pool, top_k, reranker=reranker)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def print_comparison(query: str, hybrid: Sequence[Any], run: RerankRun, top_k: int) -> None:
    print(f"\n{'=' * 100}\nQuery: {query!r}   ({run.info['candidates_scored']} candidates reranked in "
          f"{run.info['seconds']}s)\n{'=' * 100}")
    print("\n  -- Hybrid (RRF) top", top_k)
    for h in hybrid[:top_k]:
        print(f"   {h.rank}. rrf {h.rrf_score:.4f}  {h.chunk_id}  [{h.category}]\n        {(h.title or '')[:60]} | "
              f"{' '.join(h.chunk_text.split())[:72]}…")
    print("\n  -- Reranked top", top_k)
    for r in run.results[:top_k]:
        move = "new" if r.hybrid_rank is None else f"hybrid #{r.hybrid_rank}"
        print(f"   {r.rank}. score {r.rerank_score:7.3f}  {r.chunk_id}  [{r.category}]  ({move}"
              f"{', truncated' if r.rerank_truncated else ''})\n        {(r.title or '')[:60]} | "
              f"{' '.join(r.chunk_text.split())[:72]}…")
    before, after = {h.chunk_id for h in hybrid[:top_k]}, {r.chunk_id for r in run.results[:top_k]}
    print(f"\n  top-{top_k} overlap hybrid∩reranked: {len(before & after)}/{top_k}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Hybrid search + cross-encoder reranking over the canonical chunks.")
    parser.add_argument("queries", nargs="*", help="queries (default: the three sample queries)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES, help="hybrid candidates to rerank")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--overlength", choices=OVERLENGTH_POLICIES, default="error")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default=None)
    parser.add_argument("--download", action="store_true", help="allow a one-time download of the cross-encoder")
    parser.add_argument("--chunks", type=Path, default=CHUNKS_JSONL)
    parser.add_argument("--embeddings-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--compare", action="store_true", help="show hybrid top-k next to reranked top-k")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        validate_top_k(args.top_k)
        _positive_int("candidates", args.candidates)
        reranker = Reranker(model_name=args.model, device=args.device, batch_size=args.batch_size,
                            overlength=args.overlength, allow_download=args.download)
        index = hy.HybridIndex(br.load_index(args.chunks), dr.load_dense_index(args.chunks, args.embeddings_dir))
        runs = {}
        for q in args.queries or hy.SAMPLE_QUERIES:
            pool = index.search(q, args.candidates)
            runs[q] = (pool, reranker.rerank_detailed(q, pool, args.top_k))
    except (hy.HybridAlignmentError, dr.AlignmentError) as exc:
        print(f"ALIGNMENT FAILURE: {exc}", file=sys.stderr)
        return 3
    except (RerankerModelError, CandidateError, hy.HybridRetrievalError, EmbeddingError, ChunkFileError, ValueError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({q: {"info": run.info, "results": [r.to_dict() for r in run.results]}
                          for q, (_, run) in runs.items()}, ensure_ascii=False, indent=2))
        return 0
    print(json.dumps(reranker.describe(), indent=2))
    for q, (pool, run) in runs.items():
        print_comparison(q, pool, run, args.top_k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
