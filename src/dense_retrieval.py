"""Dense retrieval with BGE embeddings and NumPy cosine similarity (Phase 7).

Reads (never writes):
    data/processed/chunks.jsonl                      canonical chunks
    storage/embeddings/chunk_embeddings.npy          (N, 384) float32, L2-normalised
    storage/embeddings/chunk_embedding_map.jsonl     row i  <->  chunk_id
    storage/embeddings/embedding_manifest.json       model, fingerprints, hashes

Usage
-----
    from src.dense_retrieval import dense_search
    for hit in dense_search("What is retrieval augmented generation?", top_k=5):
        print(hit.rank, hit.score, hit.chunk_id, hit.doc_id, hit.category)

    uv run python -m src.dense_retrieval "how do agents use tools" --top-k 5

Verification (every time an index is loaded, before any query is answered)
    1. All three embedding files exist, and the matrix and mapping match the SHA-256 in the manifest
       (detects truncation, edits and corruption)  -> ``EmbeddingFilesError`` otherwise.
    2. The manifest names the expected model and dimension, and documents were embedded without an
       instruction and normalised -> ``AlignmentError`` otherwise.
    3. The canonical chunk file's SHA-256, chunk count and id list equal what the embeddings were
       generated from (otherwise the vectors describe different text) -> ``AlignmentError``.
    4. The matrix has the shape the manifest states, one finite unit-norm float32 vector per chunk,
       and mapping row i is exactly chunk i of the chunk file -> ``EmbeddingFilesError`` /
       ``AlignmentError``.
    5. The locally cached model revision is the one that produced the stored vectors; this is
       checked again on the model that is actually loaded for queries (a different model version
       would put queries in a different vector space).

Query encoding
    "Represent this sentence for searching relevant passages: " + query, encoded locally with
    the same model, L2-normalised (again in float64). Documents were embedded WITHOUT any
    instruction in Phase 5, so the instruction is applied to queries only. A query too long for the
    model (instruction included) is refused rather than silently truncated.

Scoring and ranking
    score = dot(unit query vector, unit chunk vector) = cosine similarity, in [-1, 1], computed in
    float64 from the stored float32 values and rounded to 10 decimals. Order: score descending;
    equal (rounded) scores are ordered by lowest *canonical position* (row == line in chunks.jsonl),
    so the result is a pure function of (files, model, query, top_k). Unlike BM25, every chunk has a
    score, so exactly ``min(top_k, N)`` results are returned.

Edge cases: empty or whitespace-only query -> ``[]`` (the model is not even loaded); non-string
query -> ``TypeError``; ``top_k`` not a positive int -> ``ValueError``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.bm25_retrieval import DEFAULT_TOP_K, TIE_DECIMALS, ChunkRecord, validate_top_k
from src.chunk_documents import CHUNKS_JSONL
from src.embed_chunks import (BGE_QUERY_INSTRUCTION, DEFAULT_MODEL, EMBEDDINGS_DIR, EMBEDDINGS_NAME, EXPECTED_DIM,
                              MANIFEST_NAME, MAPPING_NAME, SCHEMA_VERSION, ChunkFileError, ChunkSet, EmbeddingBackend,
                              EmbeddingError, SentenceTransformerBackend, ValidationError, read_mapping,
                              resolve_cached_revision, sha256_file, validate_embeddings, validate_mapping)

SAMPLE_QUERIES = ["What is retrieval augmented generation?",
                  "How do transformer models use self-attention?",
                  "How do AI agents interact with external tools?"]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class DenseRetrievalError(EmbeddingError):
    """Base class for dense-retrieval failures."""


class EmbeddingFilesError(DenseRetrievalError):
    """An embedding artefact is missing, unreadable, corrupted or internally inconsistent."""


class AlignmentError(DenseRetrievalError):
    """The artefacts are intact but do not belong to the current chunks / model: regenerate them."""


class QueryTooLongError(ValueError):
    """The query (with the BGE instruction) exceeds the model's maximum sequence length."""


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DenseResult:
    rank: int  # 1-based
    chunk_id: str
    doc_id: str  # arXiv id of the paper
    chunk_text: str
    category: str | None
    score: float  # cosine similarity, rounded to TIE_DECIMALS
    position: int  # canonical position: line in chunks.jsonl == row in the embedding matrix
    title: str | None = None
    chunk_index: int | None = None
    page_start: int | None = None
    page_end: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def rank_dense(scores: Any, top_k: int, decimals: int = TIE_DECIMALS) -> list[tuple[int, float]]:
    """Top ``top_k`` (position, score): score descending, ties by lowest position. No score is dropped."""
    s = np.asarray(scores, dtype=np.float64)
    rounded = np.round(s, decimals)
    order = np.lexsort((np.arange(len(rounded)), -rounded))  # primary key is the LAST one given
    return [(int(i), float(rounded[i])) for i in order[:top_k]]


# --------------------------------------------------------------------------- #
# Loading and verification
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class VerifiedArtifacts:
    records: list[ChunkRecord]
    matrix: np.ndarray
    manifest: dict[str, Any]
    chunks_sha256: str
    checks: dict[str, Any]


def _read_chunks(path: Path) -> tuple[ChunkSet, list[ChunkRecord]]:
    """Read the canonical chunk file once: fingerprint, ids and the metadata needed for results."""
    path = Path(path)
    if not path.exists():
        raise ChunkFileError(f"chunk file not found: {path}")
    raw = path.read_bytes()
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ChunkFileError(f"{path.name} is not valid UTF-8: {exc}") from exc
    records: list[ChunkRecord] = []
    texts, arxiv_ids, indexes = [], [], []
    for line_no, line in enumerate(lines, start=1):
        try:
            row = json.loads(line)
            record = ChunkRecord.from_row(row)
        except (ValueError, AttributeError, TypeError) as exc:
            raise ChunkFileError(f"{path.name} line {line_no}: {exc}") from exc
        if not record.text.strip():
            raise ChunkFileError(f"{path.name} line {line_no}: empty chunk_text for {record.chunk_id}")
        records.append(record)
        texts.append(record.text)
        arxiv_ids.append(record.doc_id)
        indexes.append(int(record.chunk_index if record.chunk_index is not None else -1))
    if not records:
        raise ChunkFileError(f"{path.name} contains no chunks")
    ids = [r.chunk_id for r in records]
    if len(ids) != len(set(ids)):
        raise ChunkFileError(f"{path.name}: {len(ids) - len(set(ids))} duplicated chunk_id value(s)")
    return ChunkSet(path, hashlib.sha256(raw).hexdigest(), len(raw), ids, texts, arxiv_ids, indexes), records


def _section(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    value = manifest.get(name)
    if not isinstance(value, dict):
        raise EmbeddingFilesError(f"manifest has no valid {name!r} section")
    return value


def verify_artifacts(chunks_path: Path = CHUNKS_JSONL, embeddings_dir: Path = EMBEDDINGS_DIR, *,
                     model_name: str = DEFAULT_MODEL, expected_dim: int = EXPECTED_DIM,
                     revision_resolver: Callable[[str], str | None] | None = None) -> VerifiedArtifacts:
    """Load and fully verify chunks + embeddings + mapping + manifest. Raises a typed error on any problem."""
    emb_dir = Path(embeddings_dir)
    manifest_path, emb_path, map_path = emb_dir / MANIFEST_NAME, emb_dir / EMBEDDINGS_NAME, emb_dir / MAPPING_NAME
    chunk_set, records = _read_chunks(chunks_path)

    # -- manifest ------------------------------------------------------------ #
    if not manifest_path.exists():
        raise EmbeddingFilesError(f"embedding manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EmbeddingFilesError(f"embedding manifest is unreadable: {exc}") from exc
    if not isinstance(manifest, dict):
        raise EmbeddingFilesError("embedding manifest is not a JSON object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise EmbeddingFilesError(f"unsupported manifest schema_version {manifest.get('schema_version')!r} "
                                  f"(expected {SCHEMA_VERSION})")
    m_model, m_enc = _section(manifest, "model"), _section(manifest, "document_encoding")
    m_chunks, m_emb, m_map = _section(manifest, "chunks"), _section(manifest, "embeddings"), _section(manifest, "mapping")

    # -- 1. file integrity ---------------------------------------------------- #
    for label, path, recorded in (("embedding matrix", emb_path, m_emb), ("embedding mapping", map_path, m_map)):
        if not path.exists():
            raise EmbeddingFilesError(f"{label} not found: {path}")
        if sha256_file(path) != recorded.get("sha256"):
            raise EmbeddingFilesError(f"{label} {path.name} does not match the sha256 in the manifest "
                                      "(modified, truncated or corrupted)")

    # -- 2. model and encoding settings -------------------------------------- #
    if m_model.get("name") != model_name:
        raise AlignmentError(f"embeddings were made with {m_model.get('name')!r}, not {model_name!r}")
    if m_model.get("dimension") != expected_dim:
        raise AlignmentError(f"manifest dimension is {m_model.get('dimension')!r}, expected {expected_dim}")
    if m_enc.get("instruction_applied") is not None or m_enc.get("normalize_embeddings") is not True:
        raise AlignmentError("documents were not embedded as 'no instruction, normalised'; queries would not match")

    # -- 3. chunk-file fingerprint ------------------------------------------- #
    if m_chunks.get("sha256") != chunk_set.sha256:
        raise AlignmentError("the canonical chunk file has changed since the embeddings were generated "
                             f"(manifest {str(m_chunks.get('sha256'))[:12]}…, file {chunk_set.sha256[:12]}…); "
                             "regenerate them with: uv run python -m src.embed_chunks --regenerate")
    if m_chunks.get("count") != len(records) or m_chunks.get("ids_sha256") != chunk_set.ids_sha256:
        raise AlignmentError("the chunk count or chunk-id list differs from the one the embeddings were made from")

    # -- 4. matrix and mapping ------------------------------------------------ #
    try:
        matrix = np.load(emb_path, allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise EmbeddingFilesError(f"embedding matrix cannot be read: {exc}") from exc
    if list(matrix.shape) != m_emb.get("shape"):
        raise EmbeddingFilesError(f"matrix shape {list(matrix.shape)} differs from the manifest {m_emb.get('shape')}")
    try:
        validation = validate_embeddings(matrix, chunk_set.ids, expected_dim)
    except ValidationError as exc:
        raise EmbeddingFilesError(f"stored embeddings failed validation: {exc}") from exc
    try:
        mapping = read_mapping(map_path)
    except (OSError, ValueError) as exc:
        raise EmbeddingFilesError(f"embedding mapping cannot be read: {exc}") from exc
    try:
        validate_mapping(mapping, chunk_set)
    except (ValidationError, AttributeError, TypeError) as exc:
        raise AlignmentError(f"mapping does not match the canonical chunks: {exc}") from exc

    # -- 5. cached model revision -------------------------------------------- #
    revision = (revision_resolver or resolve_cached_revision)(model_name)
    if revision is None or revision != m_model.get("revision"):
        raise AlignmentError(f"local model revision {revision!r} is not the revision that produced the embeddings "
                             f"({m_model.get('revision')!r})")

    matrix.setflags(write=False)
    return VerifiedArtifacts(records, matrix, manifest, chunk_set.sha256, {
        "files_match_manifest_sha256": True, "model_and_dimension_match": True,
        "chunk_file_sha256_matches": True, "chunk_count_and_id_list_match": True,
        "matrix_valid": {k: validation[k] for k in ("vectors", "dimensions", "all_values_finite", "norm_min",
                                                    "norm_max", "max_abs_norm_error")},
        "mapping_row_i_is_canonical_chunk_i": True, "model_revision_matches": True})


# --------------------------------------------------------------------------- #
# Model reuse
# --------------------------------------------------------------------------- #
_BACKENDS: dict[tuple[str, str | None], EmbeddingBackend] = {}
_BACKEND_LOCK = threading.Lock()


def get_backend(model_name: str = DEFAULT_MODEL, device: str | None = None) -> EmbeddingBackend:
    """The process-wide local model for ``model_name`` (loaded once, cache only: no downloads at query time)."""
    key = (model_name, device)
    with _BACKEND_LOCK:
        if key not in _BACKENDS:
            try:
                _BACKENDS[key] = SentenceTransformerBackend(model_name, device, allow_download=False)
            except Exception as exc:
                raise DenseRetrievalError(f"cannot load {model_name!r} from the local cache ({type(exc).__name__}: "
                                          f"{exc}). Generate embeddings first: uv run python -m src.embed_chunks") from exc
        return _BACKENDS[key]


# --------------------------------------------------------------------------- #
# The index
# --------------------------------------------------------------------------- #
class DenseIndex:
    """Verified embedding matrix + lazily loaded query encoder. Row ``i`` is canonical chunk ``i``."""

    def __init__(self, records: list[ChunkRecord], matrix: np.ndarray, *,
                 backend_factory: Callable[[], EmbeddingBackend],
                 model_info: dict[str, Any] | None = None, manifest: dict[str, Any] | None = None,
                 checks: dict[str, Any] | None = None, chunks_sha256: str | None = None,
                 query_instruction: str = BGE_QUERY_INSTRUCTION) -> None:
        matrix = np.asarray(matrix)
        if matrix.ndim != 2 or matrix.shape[0] != len(records):
            raise ValueError(f"matrix shape {matrix.shape} does not match {len(records)} records")
        self.records = list(records)
        self.chunk_ids = [r.chunk_id for r in self.records]
        self._position = {cid: i for i, cid in enumerate(self.chunk_ids)}
        if len(self._position) != len(self.chunk_ids):
            raise ValueError("duplicated chunk_id value(s)")
        if len(matrix):
            validate_embeddings(matrix, self.chunk_ids, matrix.shape[1])
        self.matrix = matrix
        self._matrix64 = matrix.astype(np.float64)  # float64 working copy: noise-free dot products
        self.dimension = matrix.shape[1]
        self.manifest, self.checks, self.chunks_sha256 = manifest, checks or {}, chunks_sha256
        self.query_instruction = query_instruction
        self._backend_factory, self._model_info = backend_factory, model_info
        self._backend: EmbeddingBackend | None = None
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.records)

    def position_of(self, chunk_id: str) -> int:
        try:
            return self._position[chunk_id]
        except KeyError:
            raise KeyError(f"unknown chunk_id {chunk_id!r}") from None

    # -- the query encoder (loaded once, identity checked once) -------------- #
    @property
    def backend(self) -> EmbeddingBackend:
        with self._lock:
            if self._backend is None:
                backend = self._backend_factory()
                self._check_backend(backend)
                self._backend = backend
            return self._backend

    def _check_backend(self, backend: EmbeddingBackend) -> None:
        if backend.dimension != self.dimension:
            raise AlignmentError(f"query model produces {backend.dimension}-d vectors, the index has {self.dimension}-d")
        info = self._model_info
        if info is None:
            return
        if backend.model_name != info["name"]:
            raise AlignmentError(f"loaded model {backend.model_name!r} is not the embedding model {info['name']!r}")
        if backend.revision is None or backend.revision != info["revision"]:
            raise AlignmentError(f"loaded model revision {backend.revision!r} differs from the revision that "
                                 f"produced the embeddings ({info['revision']!r}); queries would be in another vector space")
        if info.get("max_seq_length") not in (None, backend.max_seq_length):
            raise AlignmentError(f"model max_seq_length is {backend.max_seq_length}, embeddings were made with "
                                 f"{info['max_seq_length']}")

    def encode_query(self, query: str) -> np.ndarray:
        """Unit-norm float64 query vector: instruction + query, encoded locally, then normalised."""
        text = self.query_instruction + query
        backend = self.backend
        tokens = backend.token_counts([text])[0]
        if tokens > backend.max_seq_length:
            raise QueryTooLongError(f"query is {tokens} tokens including the BGE instruction; the model reads at most "
                                    f"{backend.max_seq_length} and would silently truncate it")
        vec = np.asarray(backend.encode([text]), dtype=np.float64)
        if vec.shape != (1, self.dimension):
            raise DenseRetrievalError(f"query encoder returned shape {vec.shape}, expected {(1, self.dimension)}")
        vec = vec[0]
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(vec).all() or not np.isfinite(norm) or norm < 1e-12:
            raise DenseRetrievalError("query encoder returned a non-finite or all-zero vector")
        return vec / norm

    # -- scoring and search --------------------------------------------------- #
    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity of the query to every chunk, aligned with canonical positions (empty query: zeros)."""
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}")
        query = query.strip()
        if not query or not len(self):
            return np.zeros(len(self), dtype=np.float64)
        return np.clip(self._matrix64 @ self.encode_query(query), -1.0, 1.0)

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[DenseResult]:
        top_k = validate_top_k(top_k)
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}")
        if not query.strip() or not len(self):
            return []  # nothing to embed; the model is not loaded
        out = []
        for rank, (pos, score) in enumerate(rank_dense(self.scores(query), top_k), start=1):
            r = self.records[pos]
            out.append(DenseResult(rank=rank, chunk_id=r.chunk_id, doc_id=r.doc_id, chunk_text=r.text,
                                   category=r.category, score=score, position=pos, title=r.title,
                                   chunk_index=r.chunk_index, page_start=r.page_start, page_end=r.page_end))
        return out

    def describe(self) -> dict[str, Any]:
        m = (self.manifest or {}).get("model", {})
        return {
            "model": m.get("name"), "revision": m.get("revision"), "dimension": self.dimension,
            "max_seq_length": m.get("max_seq_length"), "vectors": len(self),
            "embeddings_created_at": (self.manifest or {}).get("created_at"),
            "chunk_file_sha256": self.chunks_sha256,
            "query_instruction": self.query_instruction,
            "similarity": "cosine = dot product of unit vectors (float64, rounded to "
                          f"{TIE_DECIMALS} decimals)",
            "tie_rule": "equal rounded scores ordered by lowest canonical position",
            "model_loaded": self._backend is not None,
            "verification": self.checks,
        }


# --------------------------------------------------------------------------- #
# Loading and the reusable search function
# --------------------------------------------------------------------------- #
def load_dense_index(chunks_path: Path = CHUNKS_JSONL, embeddings_dir: Path = EMBEDDINGS_DIR, *,
                     model_name: str = DEFAULT_MODEL, expected_dim: int = EXPECTED_DIM, device: str | None = None,
                     backend_factory: Callable[[], EmbeddingBackend] | None = None,
                     revision_resolver: Callable[[str], str | None] | None = None) -> DenseIndex:
    """Verify everything (see module docstring) and return a ready ``DenseIndex``. The model loads on first query."""
    v = verify_artifacts(chunks_path, embeddings_dir, model_name=model_name, expected_dim=expected_dim,
                         revision_resolver=revision_resolver)
    m = v.manifest["model"]
    return DenseIndex(v.records, v.matrix, backend_factory=backend_factory or (lambda: get_backend(model_name, device)),
                      model_info={"name": m["name"], "revision": m["revision"], "max_seq_length": m.get("max_seq_length")},
                      manifest=v.manifest, checks=v.checks, chunks_sha256=v.chunks_sha256)


_INDEX_CACHE: dict[tuple, DenseIndex] = {}


def _stat_key(path: Path) -> tuple:
    try:
        st = path.stat()
        return (str(path.resolve()), st.st_mtime_ns, st.st_size)
    except OSError:
        return (str(path), None, None)


def get_default_dense_index(chunks_path: Path = CHUNKS_JSONL, embeddings_dir: Path = EMBEDDINGS_DIR,
                            **kwargs: Any) -> DenseIndex:
    """Process-wide cached, verified index; re-verified and rebuilt if any underlying file changes.
    The query model itself is cached separately (``get_backend``) and survives such rebuilds."""
    emb_dir = Path(embeddings_dir)
    key = (_stat_key(Path(chunks_path)), *(_stat_key(emb_dir / n) for n in (EMBEDDINGS_NAME, MAPPING_NAME, MANIFEST_NAME)),
           tuple(sorted((k, repr(v)) for k, v in kwargs.items())))
    if key not in _INDEX_CACHE:
        _INDEX_CACHE.clear()
        _INDEX_CACHE[key] = load_dense_index(chunks_path, emb_dir, **kwargs)
    return _INDEX_CACHE[key]


def dense_search(query: str, top_k: int = DEFAULT_TOP_K, index: DenseIndex | None = None) -> list[DenseResult]:
    """Top-``top_k`` dense matches for ``query``. Uses the cached verified index unless ``index`` is given."""
    top_k = validate_top_k(top_k)  # validate before any (possibly slow) load
    # `is None`, not truthiness: an EMPTY index has len 0 and must not be replaced by the default one
    return (index if index is not None else get_default_dense_index()).search(query, top_k)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def print_results(query: str, results: list[DenseResult], width: int = 150) -> None:
    print(f"\nQuery: {query!r}  ->  {len(results)} result(s)")
    for r in results:
        snippet = " ".join(r.chunk_text.split())[:width]
        print(f"  {r.rank:>2}. {r.score:.4f}  {r.chunk_id}  [{r.doc_id} | {r.category} | pp.{r.page_start}-{r.page_end}]")
        print(f"      {r.title}\n      {snippet}…")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Dense (BGE + cosine) search over the canonical chunks.")
    parser.add_argument("queries", nargs="*", help="queries to run (default: three sample queries)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunks", type=Path, default=CHUNKS_JSONL)
    parser.add_argument("--embeddings-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--device", default=None)
    parser.add_argument("--json", action="store_true", help="print results as JSON")
    args = parser.parse_args(argv)
    try:
        validate_top_k(args.top_k)
        index = load_dense_index(args.chunks, args.embeddings_dir, device=args.device)
        queries = args.queries or SAMPLE_QUERIES
        results = {q: index.search(q, args.top_k) for q in queries}
    except AlignmentError as exc:
        print(f"ALIGNMENT FAILURE: {exc}", file=sys.stderr)
        return 3
    except (DenseRetrievalError, EmbeddingError, ValueError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({q: [r.to_dict() for r in rs] for q, rs in results.items()}, ensure_ascii=False, indent=2))
        return 0
    print(json.dumps(index.describe(), indent=2))
    for q, rs in results.items():
        print_results(q, rs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
