"""Hybrid retrieval: BM25 + dense, fused with Reciprocal Rank Fusion (Phase 8).

Reads (never writes) through the existing retriever APIs:
    src.bm25_retrieval   BM25 index over data/processed/chunks.jsonl
    src.dense_retrieval  BGE embeddings in storage/embeddings/ (verified on load)

Usage
-----
    from src.hybrid_retrieval import hybrid_search
    for hit in hybrid_search("What is retrieval augmented generation?", top_k=5):
        print(hit.rank, hit.rrf_score, hit.chunk_id, hit.retrieved_by, hit.bm25_rank, hit.dense_rank)

    uv run python -m src.hybrid_retrieval "how do agents use tools" --top-k 5
    uv run python -m src.hybrid_retrieval --compare        # BM25-only vs dense-only vs hybrid

Fusion
------
Standard (unweighted) Reciprocal Rank Fusion:  RRF(d) = sum over retrievers r that returned d of
1 / (k + rank_r(d)),  rank_r(d) = 1-based position of d in retriever r's candidate list, k = 60 by default.

* The two retrievers are called independently for the same query, each asked for its own number of
  candidates (``bm25_candidates``, ``dense_candidates``; default 100 each).
* Candidates are matched by canonical ``chunk_id`` only, never by title or text.
* A chunk found by one retriever only stays eligible and gets that retriever's term alone.
* Scores are computed in EXACT rational arithmetic (``fractions.Fraction``), so ordering never depends
  on floating-point rounding. ``rrf_score`` in results is the float of the exact value.

Ranking and ties
----------------
Descending exact RRF score; equal scores are ordered by ascending *canonical position* (line in
``chunks.jsonl`` == row in the embedding matrix). Ties are common (e.g. a chunk ranked #3 by BM25 only and
a chunk ranked #3 by dense only have identical scores) and are resolved only by that rule, so the output is
a pure function of (chunk file, embeddings, query, parameters).

Alignment (checked when a ``HybridIndex`` is built)
---------------------------------------------------
Both retrievers must have been built from the SAME chunk file: equal SHA-256 fingerprints, identical
chunk-id lists in identical order, and identical chunk records (text and metadata) at every position.
Otherwise ``HybridAlignmentError`` is raised and nothing is searched. Every query's retriever output is
also validated (sequential ranks, unique ids, id <-> position consistent with the canonical list).

Edge cases
----------
Empty / whitespace-only query -> ``[]`` (neither retriever is called). Non-string query -> ``TypeError``.
Invalid ``top_k``, candidate counts or ``rrf_k`` -> ``ValueError``. If a retriever finds nothing (e.g. BM25
for a stopword-only query) the other retriever's candidates are fused alone. If a retriever RAISES (e.g. the
query model cannot load) the error propagates: hybrid never silently degrades to a single retriever.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src import bm25_retrieval as br
from src import dense_retrieval as dr
from src.bm25_retrieval import validate_top_k
from src.chunk_documents import CHUNKS_JSONL
from src.embed_chunks import EMBEDDINGS_DIR, ChunkFileError, EmbeddingError

DEFAULT_RRF_K = 60
DEFAULT_CANDIDATES = 100
DEFAULT_TOP_K = 10
SAMPLE_QUERIES = dr.SAMPLE_QUERIES


# --------------------------------------------------------------------------- #
# Errors and parameter validation
# --------------------------------------------------------------------------- #
class HybridRetrievalError(Exception):
    """A retriever returned something that cannot be fused safely."""


class HybridAlignmentError(HybridRetrievalError):
    """The two retrievers do not describe the same canonical chunks."""


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def validate_rrf_k(k: Any) -> Fraction:
    """RRF constant as an exact number: a finite int/float >= 0 (``k + rank`` is then always positive)."""
    if isinstance(k, bool) or not isinstance(k, (int, float, np.integer, np.floating)) or not math.isfinite(k) or k < 0:
        raise ValueError(f"rrf_k must be a finite number >= 0, got {k!r}")
    return Fraction(int(k)) if isinstance(k, (int, np.integer)) else Fraction(float(k))


# --------------------------------------------------------------------------- #
# Pure fusion
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RankedHit:
    """One retriever's view of one chunk."""

    chunk_id: str
    position: int  # canonical position
    rank: int  # 1-based rank within that retriever's candidates
    score: float  # that retriever's own score (BM25 / cosine)


@dataclass(frozen=True)
class FusedHit:
    chunk_id: str
    position: int
    rrf_exact: Fraction  # sum of 1 / (k + rank), exact
    ranks: dict[str, int]  # retriever name -> rank, only retrievers that returned the chunk
    scores: dict[str, float]
    contributions: dict[str, float]  # retriever name -> its 1 / (k + rank) term

    @property
    def rrf_score(self) -> float:
        return float(self.rrf_exact)


def rrf_fuse(rankings: Mapping[str, Sequence[RankedHit]], k: Any = DEFAULT_RRF_K) -> list[FusedHit]:
    """Fuse named rankings with RRF. Match by ``chunk_id``; sort by exact score desc, then position asc.

    Pure function: it only needs ids, positions and ranks. It rejects ranks < 1, a chunk listed twice by one
    retriever, and one chunk id reported at two different positions (that would mean misaligned indexes).
    """
    k_exact = validate_rrf_k(k)
    table: dict[str, dict[str, Any]] = {}
    for name, hits in rankings.items():
        for hit in hits:
            if not isinstance(hit.chunk_id, str) or not hit.chunk_id:
                raise HybridRetrievalError(f"{name}: result without a chunk_id")
            if isinstance(hit.rank, bool) or not isinstance(hit.rank, (int, np.integer)) or hit.rank < 1:
                raise HybridRetrievalError(f"{name}: invalid rank {hit.rank!r} for {hit.chunk_id}")
            if isinstance(hit.position, bool) or not isinstance(hit.position, (int, np.integer)) or hit.position < 0:
                raise HybridRetrievalError(f"{name}: invalid position {hit.position!r} for {hit.chunk_id}")
            entry = table.setdefault(hit.chunk_id, {"position": int(hit.position), "exact": Fraction(0),
                                                    "ranks": {}, "scores": {}, "parts": {}})
            if entry["position"] != int(hit.position):
                raise HybridAlignmentError(f"chunk {hit.chunk_id} is at position {entry['position']} in one retriever "
                                           f"and {hit.position} in {name}")
            if name in entry["ranks"]:
                raise HybridRetrievalError(f"{name} returned chunk {hit.chunk_id} more than once")
            part = Fraction(1) / (k_exact + int(hit.rank))
            entry["exact"] += part
            entry["ranks"][name], entry["scores"][name], entry["parts"][name] = int(hit.rank), hit.score, float(part)
    fused = [FusedHit(cid, e["position"], e["exact"], e["ranks"], e["scores"], e["parts"]) for cid, e in table.items()]
    fused.sort(key=lambda f: (-f.rrf_exact, f.position))
    return fused


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HybridResult:
    rank: int  # 1-based, in the fused ranking
    chunk_id: str
    doc_id: str
    chunk_text: str
    category: str | None
    title: str | None
    chunk_index: int | None
    page_start: int | None
    page_end: int | None
    position: int  # canonical position
    rrf_score: float
    retrieved_by: str  # "both" | "bm25" | "dense"
    bm25_rank: int | None = None  # rank within BM25's candidates; None if BM25 did not return it
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None  # cosine similarity
    bm25_rrf: float = 0.0  # this retriever's share of rrf_score
    dense_rrf: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# The hybrid index
# --------------------------------------------------------------------------- #
class HybridIndex:
    """BM25 index + dense index over the same canonical chunks, searched independently and fused with RRF."""

    def __init__(self, bm25: Any, dense: Any, *, rrf_k: Any = DEFAULT_RRF_K,
                 bm25_candidates: int = DEFAULT_CANDIDATES, dense_candidates: int = DEFAULT_CANDIDATES,
                 allow_unfingerprinted: bool = False) -> None:
        validate_rrf_k(rrf_k)
        self.rrf_k, self.bm25_candidates = rrf_k, _positive_int("bm25_candidates", bm25_candidates)
        self.dense_candidates = _positive_int("dense_candidates", dense_candidates)
        self.bm25, self.dense = bm25, dense
        self.alignment = self._verify_alignment(allow_unfingerprinted)
        self.records = bm25.records  # verified identical to dense.records
        self.chunk_ids: list[str] = list(bm25.chunk_ids)

    # -- alignment ----------------------------------------------------------- #
    def _verify_alignment(self, allow_unfingerprinted: bool) -> dict[str, Any]:
        b_sha, d_sha = self.bm25.source_sha256, self.dense.chunks_sha256
        if b_sha is None or d_sha is None:
            if not (allow_unfingerprinted and b_sha is None and d_sha is None):
                raise HybridAlignmentError("cannot prove both retrievers use the same chunk file: missing fingerprint "
                                           f"(BM25 {b_sha!r}, dense {d_sha!r})")
        elif b_sha != d_sha:
            raise HybridAlignmentError("BM25 and dense indexes were built from different chunk files "
                                       f"(BM25 {b_sha[:12]}…, dense {d_sha[:12]}…)")
        if len(self.bm25.chunk_ids) != len(self.dense.chunk_ids):
            raise HybridAlignmentError(f"BM25 has {len(self.bm25.chunk_ids)} chunks, dense has {len(self.dense.chunk_ids)}")
        if list(self.bm25.chunk_ids) != list(self.dense.chunk_ids):
            first = next(i for i, (a, b) in enumerate(zip(self.bm25.chunk_ids, self.dense.chunk_ids)) if a != b)
            raise HybridAlignmentError(f"chunk-id order differs between BM25 and dense (first mismatch at position {first})")
        if list(self.bm25.records) != list(self.dense.records):
            raise HybridAlignmentError("BM25 and dense hold different chunk text or metadata for the same chunk ids")
        return {"chunk_file_sha256": b_sha, "fingerprints_equal": b_sha is not None,
                "chunk_count": len(self.bm25.chunk_ids), "chunk_id_order_identical": True,
                "records_identical": True}

    def __len__(self) -> int:
        return len(self.chunk_ids)

    # -- search ---------------------------------------------------------------- #
    def _ranked(self, name: str, results: Sequence[Any], limit: int) -> list[RankedHit]:
        """Validate one retriever's output against the canonical id list and convert it."""
        if len(results) > limit:
            raise HybridRetrievalError(f"{name} returned {len(results)} results for {limit} candidates")
        hits, seen = [], set()
        for i, r in enumerate(results, start=1):
            cid, pos = getattr(r, "chunk_id", None), getattr(r, "position", None)
            if not isinstance(cid, str) or not cid:
                raise HybridRetrievalError(f"{name} result {i} has no chunk_id")
            if cid in seen:
                raise HybridRetrievalError(f"{name} returned chunk {cid} more than once")
            seen.add(cid)
            if r.rank != i:
                raise HybridRetrievalError(f"{name} ranks are not sequential (result {i} has rank {r.rank})")
            if isinstance(pos, bool) or not isinstance(pos, (int, np.integer)) or not 0 <= pos < len(self.chunk_ids):
                raise HybridRetrievalError(f"{name} returned an out-of-range position {pos!r} for {cid}")
            if self.chunk_ids[pos] != cid:
                raise HybridAlignmentError(f"{name} reports {cid} at position {pos}, but the canonical chunk there is "
                                           f"{self.chunk_ids[pos]}")
            hits.append(RankedHit(cid, int(pos), i, float(r.score)))
        return hits

    def search(self, query: str, top_k: int = DEFAULT_TOP_K, *, rrf_k: Any = None, bm25_candidates: int | None = None,
               dense_candidates: int | None = None) -> list[HybridResult]:
        top_k = validate_top_k(top_k)
        k = self.rrf_k if rrf_k is None else rrf_k
        validate_rrf_k(k)
        n_bm25 = self.bm25_candidates if bm25_candidates is None else _positive_int("bm25_candidates", bm25_candidates)
        n_dense = self.dense_candidates if dense_candidates is None else _positive_int("dense_candidates", dense_candidates)
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}")
        if not query.strip() or not len(self):
            return []  # nothing to search; neither retriever is called

        sparse = self._ranked("bm25", self.bm25.search(query, n_bm25), n_bm25)
        dense = self._ranked("dense", self.dense.search(query, n_dense), n_dense)
        out = []
        for rank, f in enumerate(rrf_fuse({"bm25": sparse, "dense": dense}, k)[:top_k], start=1):
            r = self.records[f.position]
            out.append(HybridResult(
                rank=rank, chunk_id=f.chunk_id, doc_id=r.doc_id, chunk_text=r.text, category=r.category, title=r.title,
                chunk_index=r.chunk_index, page_start=r.page_start, page_end=r.page_end, position=f.position,
                rrf_score=f.rrf_score, retrieved_by="both" if len(f.ranks) == 2 else next(iter(f.ranks)),
                bm25_rank=f.ranks.get("bm25"), bm25_score=f.scores.get("bm25"),
                dense_rank=f.ranks.get("dense"), dense_score=f.scores.get("dense"),
                bm25_rrf=f.contributions.get("bm25", 0.0), dense_rrf=f.contributions.get("dense", 0.0)))
        return out

    def compare(self, query: str, top_k: int = 5) -> dict[str, list[Any]]:
        """BM25-only, dense-only and hybrid top-``top_k`` for one query (each from the same retrievers)."""
        top_k = validate_top_k(top_k)
        return {"bm25": self.bm25.search(query, top_k), "dense": self.dense.search(query, top_k),
                "hybrid": self.search(query, top_k)}

    def describe(self) -> dict[str, Any]:
        return {"method": "Reciprocal Rank Fusion, unweighted: RRF(d) = sum 1 / (k + rank)",
                "rrf_k": self.rrf_k, "bm25_candidates": self.bm25_candidates, "dense_candidates": self.dense_candidates,
                "arithmetic": "exact rationals (fractions.Fraction)",
                "tie_rule": "equal RRF scores ordered by ascending canonical position",
                "chunks": len(self), "alignment": self.alignment}


# --------------------------------------------------------------------------- #
# Loading, caching and the reusable search function
# --------------------------------------------------------------------------- #
_HYBRID_CACHE: dict[str, Any] = {}


def get_default_hybrid_index(chunks_path: Path = CHUNKS_JSONL, embeddings_dir: Path = EMBEDDINGS_DIR,
                             **dense_kwargs: Any) -> HybridIndex:
    """Cached hybrid index built on the retrievers' own cached indexes (``get_default_index`` and
    ``get_default_dense_index``). It is rebuilt, and alignment re-verified, whenever either underlying index
    is rebuilt because its files changed."""
    bm25 = br.get_default_index(chunks_path)
    dense = dr.get_default_dense_index(chunks_path, embeddings_dir, **dense_kwargs)
    cached = _HYBRID_CACHE.get("entry")
    if cached is None or cached[0] is not bm25 or cached[1] is not dense:
        _HYBRID_CACHE["entry"] = (bm25, dense, HybridIndex(bm25, dense))
    return _HYBRID_CACHE["entry"][2]


def hybrid_search(query: str, top_k: int = DEFAULT_TOP_K, index: HybridIndex | None = None, *, rrf_k: Any = None,
                  bm25_candidates: int | None = None, dense_candidates: int | None = None) -> list[HybridResult]:
    """Top-``top_k`` hybrid (BM25 + dense, RRF) matches. Uses the cached canonical index unless ``index`` is given."""
    top_k = validate_top_k(top_k)  # validate before any (possibly slow) index build
    # `is None`, not truthiness: an EMPTY index has len 0 and must not be replaced by the default one
    idx = index if index is not None else get_default_hybrid_index()
    return idx.search(query, top_k, rrf_k=rrf_k, bm25_candidates=bm25_candidates, dense_candidates=dense_candidates)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def print_hybrid(query: str, results: list[HybridResult], width: int = 110) -> None:
    print(f"\nQuery: {query!r}  ->  {len(results)} result(s)")
    for r in results:
        snippet = " ".join(r.chunk_text.split())[:width]
        b = f"bm25 #{r.bm25_rank}" if r.bm25_rank else "bm25 -"
        d = f"dense #{r.dense_rank}" if r.dense_rank else "dense -"
        print(f"  {r.rank:>2}. rrf {r.rrf_score:.5f}  {r.chunk_id}  [{r.doc_id} | {r.category} | pp.{r.page_start}-{r.page_end}]"
              f"  ({r.retrieved_by}: {b}, {d})\n      {r.title}\n      {snippet}…")


def print_comparison(query: str, parts: dict[str, list[Any]]) -> None:
    print(f"\n{'=' * 100}\nQuery: {query!r}\n{'=' * 100}")
    for name, label in (("bm25", "BM25 only"), ("dense", "Dense only"), ("hybrid", "Hybrid (RRF)")):
        print(f"\n  -- {label}")
        for r in parts[name]:
            score = r.rrf_score if name == "hybrid" else r.score
            extra = f"  ({r.retrieved_by}: bm25 #{r.bm25_rank}, dense #{r.dense_rank})" if name == "hybrid" else ""
            snippet = " ".join(r.chunk_text.split())[:70]
            print(f"   {r.rank}. {score:8.4f}  {r.chunk_id}  [{r.category}]{extra}\n        {r.title[:60] if r.title else ''} | {snippet}…")
    ids = {n: {r.chunk_id for r in parts[n]} for n in parts}
    print(f"\n  overlap: BM25∩dense {len(ids['bm25'] & ids['dense'])}/{len(parts['bm25'])}, "
          f"hybrid∩BM25 {len(ids['hybrid'] & ids['bm25'])}, hybrid∩dense {len(ids['hybrid'] & ids['dense'])}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Hybrid (BM25 + dense, RRF) search over the canonical chunks.")
    parser.add_argument("queries", nargs="*", help="queries to run (default: the three sample queries)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rrf-k", type=float, default=DEFAULT_RRF_K)
    parser.add_argument("--bm25-candidates", type=int, default=DEFAULT_CANDIDATES)
    parser.add_argument("--dense-candidates", type=int, default=DEFAULT_CANDIDATES)
    parser.add_argument("--chunks", type=Path, default=CHUNKS_JSONL)
    parser.add_argument("--embeddings-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--compare", action="store_true", help="show BM25-only, dense-only and hybrid side by side")
    parser.add_argument("--json", action="store_true", help="print hybrid results as JSON")
    args = parser.parse_args(argv)
    try:
        validate_top_k(args.top_k)
        rrf_k = int(args.rrf_k) if float(args.rrf_k).is_integer() else args.rrf_k
        validate_rrf_k(rrf_k)
        index = HybridIndex(br.load_index(args.chunks), dr.load_dense_index(args.chunks, args.embeddings_dir),
                            rrf_k=rrf_k, bm25_candidates=args.bm25_candidates, dense_candidates=args.dense_candidates)
        queries = args.queries or SAMPLE_QUERIES
        if args.compare:
            outputs = {q: index.compare(q, args.top_k) for q in queries}
        else:
            outputs = {q: index.search(q, args.top_k) for q in queries}
    except (HybridAlignmentError, dr.AlignmentError) as exc:
        print(f"ALIGNMENT FAILURE: {exc}", file=sys.stderr)
        return 3
    except (HybridRetrievalError, EmbeddingError, ChunkFileError, ValueError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.json:
        if args.compare:
            print(json.dumps({q: {n: [r.to_dict() for r in rs] for n, rs in p.items()} for q, p in outputs.items()},
                             ensure_ascii=False, indent=2))
        else:
            print(json.dumps({q: [r.to_dict() for r in rs] for q, rs in outputs.items()}, ensure_ascii=False, indent=2))
        return 0
    print(json.dumps(index.describe(), indent=2))
    for q, out in outputs.items():
        print_comparison(q, out) if args.compare else print_hybrid(q, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
