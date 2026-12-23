"""Sparse (BM25) retrieval over the canonical chunks (Phase 6).

Input : ``data/processed/chunks.jsonl``   (canonical chunks; read-only, never written)
Output: none on disk. The index is built in memory (a few seconds) so it can never go stale
        relative to the chunk file. Nothing in ``storage/embeddings`` is modified; it is only
        *read* by the optional alignment check.

Usage
-----
    from src.bm25_retrieval import bm25_search
    for hit in bm25_search("retrieval-augmented generation", top_k=5):
        print(hit.rank, hit.score, hit.chunk_id, hit.doc_id, hit.category)

    uv run python -m src.bm25_retrieval "how do agents use tools" --top-k 5

Scoring
-------
Okapi BM25 from the ``rank-bm25`` library (``BM25Okapi``: k1=1.5, b=0.75) with ONE change: the
IDF. The library floors the IDF of any term found in more than half of the documents at
``epsilon * average_idf``; on a corpus of thousands of chunks that average is large, so very
common words would weigh MORE than moderately common ones. ``LuceneIdfBM25`` overrides only
``_calc_idf`` with the standard, always-positive form ``ln(1 + (N - n + 0.5) / (n + 0.5))``
(Lucene / Elasticsearch). Tf saturation and length normalisation are the library's.

Tokenisation (one ``Tokenizer`` object, used for chunks AND queries, so they always agree)
    1. Unicode NFKD, accents/combining marks dropped, case-folded; in-word apostrophes removed.
    2. Tokens are runs of letters/digits (``bm25``, ``gpt``), or dotted numbers (``3.5``).
       Hyphens, underscores, slashes and other punctuation separate tokens, so
       "retrieval-augmented" matches "retrieval augmented".
    3. A small fixed list of English function words is dropped (see ``STOPWORDS``).
    4. Plural folding only: models->model, studies->study, indexes->index, matches->match;
       ``ss``/``us``/``is`` endings (class, bonus, analysis) are left alone. No other stemming.

Ranking and ties
----------------
* Only chunks sharing at least one query term can match; chunks with score 0 are never returned,
  so fewer than ``top_k`` results is normal.
* Order: score descending. Scores are rounded to 10 decimals first, so floating-point noise
  cannot reorder chunks. Chunks with equal (rounded) scores are ordered by *canonical position*
  (their line number in ``chunks.jsonl``), lowest first. The result is therefore a pure
  function of (chunk file, query, parameters).
* The canonical position equals the row of the same chunk in the embedding matrix, so
  BM25 and dense results can later be joined by position or by ``chunk_id``.

Edge cases
----------
* Empty, whitespace-only, punctuation-only or stopword-only query  -> ``[]``.
* Non-string query -> ``TypeError``. ``top_k`` that is not a positive ``int`` -> ``ValueError``.
* Empty index (or one whose chunks contain no searchable terms)  -> ``[]`` from every query.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from src.chunk_documents import CHUNKS_JSONL
from src.embed_chunks import EMBEDDINGS_DIR, MANIFEST_NAME, MAPPING_NAME, ChunkFileError, sha256_file

DEFAULT_TOP_K = 10
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75
TIE_DECIMALS = 10  # scores equal after rounding to this many decimals are ties

# Closed-class English words only. Deliberately NOT included: "not"/"no" (negation) and any
# content word, however frequent in this corpus (model, learning, language ...).
STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having
he her here hers herself him himself his how i if in into is it its itself just me more most my myself of
off on once only or other our ours ourselves out over own same she should so some such than that the their
theirs them themselves then there these they this those through to too under until up very was we were what
when where which while who whom why will with would you your yours yourself yourselves
""".split())

_TOKEN_RE = re.compile(r"\d+(?:\.\d+)+|[^\W_]+")
_INWORD_APOSTROPHE_RE = re.compile(r"(?<=\w)['\u2019](?=\w)")


# --------------------------------------------------------------------------- #
# Tokenisation
# --------------------------------------------------------------------------- #
def fold_plural(token: str) -> str:
    """Collapse simple English plurals; leaves everything else untouched."""
    if len(token) <= 3 or not (token.isascii() and token.isalpha()):
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith(("sses", "xes", "ches", "shes")):
        return token[:-2]
    if token.endswith(("ss", "us", "is")) or not token.endswith("s"):
        return token
    return token[:-1]


@dataclass(frozen=True)
class Tokenizer:
    """Callable text -> list of index terms. The same instance serves chunks and queries."""

    remove_stopwords: bool = True
    fold_plurals: bool = True

    def __call__(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}")
        text = unicodedata.normalize("NFKD", text)
        text = "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()
        text = _INWORD_APOSTROPHE_RE.sub("", text)
        tokens = _TOKEN_RE.findall(text)
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in STOPWORDS]
        if self.fold_plurals:
            tokens = [fold_plural(t) for t in tokens]
        return tokens

    def describe(self) -> dict[str, Any]:
        return {"normalisation": "NFKD, accents dropped, casefold, in-word apostrophes removed",
                "token_pattern": _TOKEN_RE.pattern, "remove_stopwords": self.remove_stopwords,
                "stopword_count": len(STOPWORDS) if self.remove_stopwords else 0,
                "fold_plurals": self.fold_plurals}


# --------------------------------------------------------------------------- #
# Scoring (rank-bm25 with a corpus-size-safe IDF) and ranking
# --------------------------------------------------------------------------- #
class LuceneIdfBM25(BM25Okapi):
    """``rank_bm25.BM25Okapi`` with the standard always-positive IDF (see module docstring)."""

    def _calc_idf(self, nd: dict[str, int]) -> None:
        n = self.corpus_size
        self.idf = {word: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5)) for word, freq in nd.items()}
        self.average_idf = sum(self.idf.values()) / len(self.idf)


def rank_scores(scores: Any, top_k: int, decimals: int = TIE_DECIMALS) -> list[tuple[int, float]]:
    """Top ``top_k`` (position, score) pairs: score desc, ties by lowest position, zero scores dropped."""
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    rounded = np.round(s, decimals)
    positions = np.flatnonzero(rounded > 0)
    if positions.size == 0:
        return []
    order = np.lexsort((positions, -rounded[positions]))  # primary key is the LAST one given
    return [(int(positions[i]), float(rounded[positions[i]])) for i in order[:top_k]]


def validate_top_k(top_k: Any) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k < 1:
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
    return int(top_k)


# --------------------------------------------------------------------------- #
# Records and results
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    doc_id: str
    text: str
    category: str | None = None
    title: str | None = None
    chunk_index: int | None = None
    page_start: int | None = None
    page_end: int | None = None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "ChunkRecord":
        chunk_id, text = row.get("chunk_id"), row.get("chunk_text")
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError("chunk record without a chunk_id")
        if not isinstance(text, str):
            raise ValueError(f"chunk {chunk_id}: chunk_text must be a string")
        return cls(chunk_id=chunk_id, doc_id=str(row.get("arxiv_id") or ""), text=text,
                   category=row.get("category"), title=row.get("title"), chunk_index=row.get("chunk_index"),
                   page_start=row.get("page_start"), page_end=row.get("page_end"))


@dataclass(frozen=True)
class SearchResult:
    rank: int  # 1-based
    chunk_id: str
    doc_id: str  # arXiv id of the paper
    chunk_text: str
    category: str | None
    score: float  # BM25, rounded to TIE_DECIMALS
    position: int  # canonical position: line in chunks.jsonl == row in the embedding matrix
    title: str | None = None
    chunk_index: int | None = None
    page_start: int | None = None
    page_end: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# The index
# --------------------------------------------------------------------------- #
class BM25Index:
    """In-memory BM25 index. Position ``i`` of every internal list is canonical chunk ``i``."""

    def __init__(self, records: Sequence[ChunkRecord | Mapping[str, Any]], *, tokenizer: Callable[[str], list[str]]
                 | None = None, k1: float = DEFAULT_K1, b: float = DEFAULT_B, source_sha256: str | None = None) -> None:
        if not (isinstance(k1, (int, float)) and k1 >= 0 and math.isfinite(k1)):
            raise ValueError(f"k1 must be a finite number >= 0, got {k1!r}")
        if not (isinstance(b, (int, float)) and 0 <= b <= 1):
            raise ValueError(f"b must be between 0 and 1, got {b!r}")
        self.records: list[ChunkRecord] = [r if isinstance(r, ChunkRecord) else ChunkRecord.from_row(r)
                                           for r in records]
        self.chunk_ids: list[str] = [r.chunk_id for r in self.records]
        self._position = {cid: i for i, cid in enumerate(self.chunk_ids)}
        if len(self._position) != len(self.chunk_ids):
            raise ValueError(f"{len(self.chunk_ids) - len(self._position)} duplicated chunk_id value(s)")
        self.tokenizer = tokenizer or Tokenizer()
        self.k1, self.b, self.source_sha256 = float(k1), float(b), source_sha256

        started = time.perf_counter()
        corpus = [self.tokenizer(r.text) for r in self.records]  # same tokenizer as queries, see search()
        self.doc_lengths = [len(doc) for doc in corpus]
        # rank-bm25 cannot represent an empty corpus (division by zero), so such an index has no scorer.
        self._bm25 = LuceneIdfBM25(corpus, k1=self.k1, b=self.b) if sum(self.doc_lengths) > 0 else None
        self.vocabulary_size = len(self._bm25.idf) if self._bm25 else 0
        self.build_seconds = round(time.perf_counter() - started, 2)

    # -- mapping ------------------------------------------------------------- #
    def __len__(self) -> int:
        return len(self.records)

    def position_of(self, chunk_id: str) -> int:
        try:
            return self._position[chunk_id]
        except KeyError:
            raise KeyError(f"unknown chunk_id {chunk_id!r}") from None

    def record(self, chunk_id: str) -> ChunkRecord:
        return self.records[self.position_of(chunk_id)]

    # -- scoring and search -------------------------------------------------- #
    def scores(self, query: str) -> np.ndarray:
        """Raw BM25 score of every chunk, aligned with canonical positions (zeros if nothing matches)."""
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}")
        terms = self.tokenizer(query)
        if not terms or self._bm25 is None:
            return np.zeros(len(self.records), dtype=np.float64)
        return np.asarray(self._bm25.get_scores(terms), dtype=np.float64)

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        top_k = validate_top_k(top_k)
        ranked = rank_scores(self.scores(query), top_k)
        out = []
        for rank, (pos, score) in enumerate(ranked, start=1):
            r = self.records[pos]
            out.append(SearchResult(rank=rank, chunk_id=r.chunk_id, doc_id=r.doc_id, chunk_text=r.text,
                                    category=r.category, score=score, position=pos, title=r.title,
                                    chunk_index=r.chunk_index, page_start=r.page_start, page_end=r.page_end))
        return out

    # -- introspection ------------------------------------------------------- #
    def describe(self) -> dict[str, Any]:
        lengths = self.doc_lengths
        return {
            "algorithm": "BM25 (rank-bm25 BM25Okapi tf/length model, Lucene idf)",
            "rank_bm25_version": metadata.version("rank-bm25"),
            "k1": self.k1, "b": self.b,
            "idf": "ln(1 + (N - n + 0.5) / (n + 0.5))",
            "tokenizer": self.tokenizer.describe() if hasattr(self.tokenizer, "describe") else repr(self.tokenizer),
            "documents": len(self.records),
            "vocabulary_size": self.vocabulary_size,
            "total_tokens": sum(lengths),
            "avg_doc_tokens": round(sum(lengths) / len(lengths), 1) if lengths else 0,
            "min_doc_tokens": min(lengths) if lengths else 0,
            "max_doc_tokens": max(lengths) if lengths else 0,
            "documents_without_terms": sum(1 for n in lengths if n == 0),
            "tie_rule": f"scores rounded to {TIE_DECIMALS} decimals; ties by lowest canonical position",
            "build_seconds": self.build_seconds,
            "source_chunks_sha256": self.source_sha256,
        }


# --------------------------------------------------------------------------- #
# Loading and the reusable search function
# --------------------------------------------------------------------------- #
def load_index(chunks_path: Path = CHUNKS_JSONL, *, k1: float = DEFAULT_K1, b: float = DEFAULT_B,
               tokenizer: Callable[[str], list[str]] | None = None) -> BM25Index:
    """Build the index from the canonical chunk file (opened read-only)."""
    chunks_path = Path(chunks_path)
    if not chunks_path.exists():
        raise ChunkFileError(f"chunk file not found: {chunks_path}")
    records = []
    for line_no, line in enumerate(chunks_path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            records.append(ChunkRecord.from_row(json.loads(line)))
        except ValueError as exc:  # json errors are ValueErrors too
            raise ChunkFileError(f"{chunks_path.name} line {line_no}: {exc}") from exc
    try:
        return BM25Index(records, tokenizer=tokenizer, k1=k1, b=b, source_sha256=sha256_file(chunks_path))
    except ValueError as exc:
        raise ChunkFileError(f"{chunks_path.name}: {exc}") from exc


_INDEX_CACHE: dict[tuple, BM25Index] = {}


def get_default_index(chunks_path: Path = CHUNKS_JSONL, k1: float = DEFAULT_K1, b: float = DEFAULT_B) -> BM25Index:
    """Process-wide cached index; rebuilt automatically if the chunk file changes."""
    p = Path(chunks_path)
    stat = p.stat() if p.exists() else None
    key = (str(p.resolve()), stat.st_mtime_ns if stat else None, stat.st_size if stat else None, k1, b)
    if key not in _INDEX_CACHE:
        _INDEX_CACHE.clear()
        _INDEX_CACHE[key] = load_index(p, k1=k1, b=b)
    return _INDEX_CACHE[key]


def bm25_search(query: str, top_k: int = DEFAULT_TOP_K, index: BM25Index | None = None) -> list[SearchResult]:
    """Top-``top_k`` BM25 matches for ``query``. Uses the cached canonical index unless ``index`` is given."""
    top_k = validate_top_k(top_k)  # validate before any (possibly slow) index build
    # `is None`, not truthiness: an EMPTY index has len 0 and must not be replaced by the default one
    return (index if index is not None else get_default_index()).search(query, top_k)


def check_embedding_alignment(index: BM25Index, embeddings_dir: Path = EMBEDDINGS_DIR) -> dict[str, Any]:
    """Read-only: confirm BM25 positions are the embedding matrix rows (same chunk file, same order)."""
    manifest_path, map_path = Path(embeddings_dir) / MANIFEST_NAME, Path(embeddings_dir) / MAPPING_NAME
    if not (manifest_path.exists() and map_path.exists()):
        return {"checked": False, "reason": "no embedding manifest/mapping found"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mapped = [json.loads(line)["chunk_id"] for line in map_path.read_text(encoding="utf-8").splitlines()]
    return {"checked": True,
            "chunk_file_sha256_matches_embedding_manifest": manifest.get("chunks", {}).get("sha256") == index.source_sha256,
            "chunk_ids_and_order_match_embedding_map": mapped == index.chunk_ids,
            "embedding_rows": len(mapped)}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
SAMPLE_QUERIES = ["retrieval-augmented generation", "how do LLM agents use tools",
                  "self-attention transformer architecture", "BM25 dense retrieval hybrid search"]


def print_results(query: str, results: list[SearchResult], width: int = 150) -> None:
    print(f"\nQuery: {query!r}  ->  {len(results)} result(s)")
    for r in results:
        snippet = " ".join(r.chunk_text.split())[:width]
        print(f"  {r.rank:>2}. {r.score:8.4f}  {r.chunk_id}  [{r.doc_id} | {r.category} | pp.{r.page_start}-{r.page_end}]")
        print(f"      {r.title}\n      {snippet}…")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="BM25 search over the canonical chunks.")
    parser.add_argument("queries", nargs="*", help="queries to run (default: a few samples)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--k1", type=float, default=DEFAULT_K1)
    parser.add_argument("--b", type=float, default=DEFAULT_B)
    parser.add_argument("--chunks", type=Path, default=CHUNKS_JSONL)
    parser.add_argument("--json", action="store_true", help="print results as JSON")
    args = parser.parse_args(argv)
    try:
        validate_top_k(args.top_k)
        index = load_index(args.chunks, k1=args.k1, b=args.b)
    except (ValueError, ChunkFileError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    queries = args.queries or SAMPLE_QUERIES
    if args.json:
        print(json.dumps({q: [r.to_dict() for r in index.search(q, args.top_k)] for q in queries},
                         ensure_ascii=False, indent=2))
        return 0
    print(json.dumps(index.describe(), indent=2))
    print("embedding alignment:", json.dumps(check_embedding_alignment(index)))
    for q in queries:
        print_results(q, index.search(q, args.top_k))
    return 0


if __name__ == "__main__":
    sys.exit(main())
