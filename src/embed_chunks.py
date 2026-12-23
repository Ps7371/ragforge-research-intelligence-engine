"""Generate local dense embeddings for the canonical chunks (Phase 5).

Input : ``data/processed/chunks.jsonl``            (canonical chunks; read-only)
Output: ``storage/embeddings/chunk_embeddings.npy``      float32 matrix, shape (n_chunks, 384)
        ``storage/embeddings/chunk_embedding_map.jsonl`` row i  <->  exact ``chunk_id``
        ``storage/embeddings/embedding_manifest.json``   model, fingerprints, validation, details

Model and encoding
------------------
``BAAI/bge-small-en-v1.5`` through Sentence Transformers, entirely on this machine (no API
calls). BGE's recommended recipe is asymmetric: *queries* get the instruction
"Represent this sentence for searching relevant passages: ", *documents/passages get no
instruction*. This module embeds passages only, so it applies no instruction (the string
is recorded in the manifest for the retrieval phase). Vectors are L2-normalised, so inner
product equals cosine similarity.

Safety properties
-----------------
* No silent truncation: before encoding, every chunk is tokenised exactly as the model will
  (with [CLS]/[SEP], no truncation) and the run aborts if any chunk exceeds the model's
  ``max_seq_length``.
* Validation before anything is written: one finite, unit-norm, 384-d vector per chunk, in
  canonical order, with no missing or duplicated chunk ids; plus a re-encoding spot check.
* Files are written atomically and the manifest last, so a manifest only ever describes
  complete files. Their SHA-256 are in the manifest and re-checked on every reuse.
* Reruns reuse existing embeddings only if the model (name + revision), the chunk-file
  SHA-256 and the encoding settings all match. Otherwise the run stops and asks for
  ``--regenerate``; it never silently reuses or silently overwrites.
* The canonical chunks are only read, never written.

Run:  uv run python -m src.embed_chunks [--batch-size 32] [--device cpu] [--regenerate]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from src.chunk_documents import CHUNKS_JSONL, REPORT_JSON, write_jsonl
from src.extract_text import LOG_DIR, PROJECT_ROOT, atomic_write_json

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
EXPECTED_DIM = 384
DEFAULT_BATCH_SIZE = 32
# BGE: only *queries* get this prefix. Passages are embedded as-is. Kept here for the retrieval phase.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
NORM_TOLERANCE = 1e-4  # |‖v‖ - 1| allowed for float32 vectors
SPOT_CHECK_SAMPLES = 16
SPOT_CHECK_MIN_COSINE = 0.9999
SCHEMA_VERSION = 1

EMBEDDINGS_DIR = PROJECT_ROOT / "storage" / "embeddings"
EMBEDDINGS_NAME = "chunk_embeddings.npy"
MAPPING_NAME = "chunk_embedding_map.jsonl"
MANIFEST_NAME = "embedding_manifest.json"
LOG_FILE = LOG_DIR / "embed_chunks.log"

log = logging.getLogger("embed_chunks")


class EmbeddingError(Exception):
    """Base class for all embedding-phase failures."""


class ChunkFileError(EmbeddingError):
    """The canonical chunk file is missing or malformed."""


class TruncationError(EmbeddingError):
    """At least one chunk would be silently truncated by the model."""


class ValidationError(EmbeddingError):
    """The generated (or stored) embeddings failed a validation check."""


class StaleEmbeddingsError(EmbeddingError):
    """Embeddings exist but do not match the current model / chunks; regeneration is required."""


# --------------------------------------------------------------------------- #
# Canonical chunks
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ChunkSet:
    path: Path
    sha256: str
    size_bytes: int
    ids: list[str]
    texts: list[str]
    arxiv_ids: list[str]
    chunk_indexes: list[int]

    @property
    def ids_sha256(self) -> str:
        return hashlib.sha256("\n".join(self.ids).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_chunks(path: Path = CHUNKS_JSONL) -> ChunkSet:
    """Read the canonical chunk file (never modified). Fingerprint = SHA-256 of its bytes."""
    if not path.exists():
        raise ChunkFileError(f"chunk file not found: {path}")
    raw = path.read_bytes()
    ids: list[str] = []
    texts: list[str] = []
    arxiv_ids: list[str] = []
    indexes: list[int] = []
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            raise ChunkFileError(f"{path.name} line {line_no}: blank line")
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ChunkFileError(f"{path.name} line {line_no}: invalid JSON ({exc})") from exc
        chunk_id, text = row.get("chunk_id"), row.get("chunk_text")
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ChunkFileError(f"{path.name} line {line_no}: missing chunk_id")
        if not isinstance(text, str) or not text.strip():
            raise ChunkFileError(f"{path.name} line {line_no}: empty chunk_text for {chunk_id}")
        ids.append(chunk_id)
        texts.append(text)
        arxiv_ids.append(str(row.get("arxiv_id", "")))
        indexes.append(int(row.get("chunk_index", -1)))
    if not ids:
        raise ChunkFileError(f"{path.name} contains no chunks")
    duplicates = len(ids) - len(set(ids))
    if duplicates:
        raise ChunkFileError(f"{path.name}: {duplicates} duplicated chunk_id value(s)")
    return ChunkSet(path, hashlib.sha256(raw).hexdigest(), len(raw), ids, texts, arxiv_ids, indexes)


# --------------------------------------------------------------------------- #
# Embedding backends
# --------------------------------------------------------------------------- #
class EmbeddingBackend(Protocol):
    model_name: str
    revision: str | None
    dimension: int
    max_seq_length: int

    def token_counts(self, texts: list[str]) -> list[int]:
        """Tokens per text exactly as the model would see them: special tokens, NO truncation."""

    def encode(self, texts: list[str]) -> np.ndarray:
        """L2-normalised float32 embeddings, shape (len(texts), dimension). Passage mode: no instruction."""

    def describe(self) -> dict[str, Any]:
        """Model configuration and library versions for the manifest."""


def resolve_cached_revision(model_name: str) -> str | None:
    """Commit hash of the locally cached snapshot of ``model_name`` (no network), if any."""
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(model_name, local_files_only=True)).name
    except Exception:
        return None


class SentenceTransformerBackend:
    """Sentence Transformers model run locally. Documents are encoded without any instruction."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None,
                 allow_download: bool = True) -> None:
        from sentence_transformers import SentenceTransformer

        try:
            model = SentenceTransformer(model_name, device=device, local_files_only=True)
        except Exception:  # not cached yet: one-time download of the model files from the Hugging Face Hub
            if not allow_download:
                raise
            log.warning("%s is not fully cached locally; downloading the model files once", model_name)
            model = SentenceTransformer(model_name, device=device)
        self._model = model
        self.model_name = model_name
        self.revision = resolve_cached_revision(model_name)
        dim_getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        self.dimension = int(dim_getter())
        self.max_seq_length = int(model.max_seq_length)
        self.device = str(model.device)
        if getattr(model, "default_prompt_name", None):
            raise EmbeddingError(f"model has a default prompt ({model.default_prompt_name!r}); "
                                 "documents must be embedded without any instruction")

    def token_counts(self, texts: list[str]) -> list[int]:
        enc = self._model.tokenizer(texts, add_special_tokens=True, truncation=False, padding=False)
        return [len(ids) for ids in enc["input_ids"]]

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, batch_size=len(texts), normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    def describe(self) -> dict[str, Any]:
        import sentence_transformers
        import torch
        import transformers

        pooling = None
        for module in self._model:  # attribute name differs between sentence-transformers versions
            if getattr(module, "pooling_mode", None):
                pooling = module.pooling_mode
            elif hasattr(module, "get_pooling_mode_str"):
                pooling = module.get_pooling_mode_str()
        return {
            "architecture": [type(m).__name__ for m in self._model],
            "pooling": pooling,
            "device": self.device,
            "prompts_configured_in_model": dict(getattr(self._model, "prompts", {}) or {}),
            "default_prompt_name": getattr(self._model, "default_prompt_name", None),
            "library_versions": {"sentence_transformers": sentence_transformers.__version__,
                                 "transformers": transformers.__version__, "torch": torch.__version__,
                                 "numpy": np.__version__},
        }


# --------------------------------------------------------------------------- #
# Truncation guard, batched generation, validation
# --------------------------------------------------------------------------- #
def check_no_truncation(backend: EmbeddingBackend, chunks: ChunkSet, batch_size: int) -> dict[str, Any]:
    """Abort if any chunk is longer than the model's max_seq_length (special tokens included)."""
    limit = backend.max_seq_length
    counts: list[int] = []
    for start in range(0, len(chunks.texts), batch_size):
        counts.extend(backend.token_counts(chunks.texts[start:start + batch_size]))
    over = [(chunks.ids[i], c) for i, c in enumerate(counts) if c > limit]
    if over:
        shown = ", ".join(f"{cid} ({c} tokens)" for cid, c in over[:5])
        raise TruncationError(f"{len(over)} chunk(s) exceed the model limit of {limit} tokens "
                              f"(special tokens included) and would be silently truncated: {shown}")
    return {"model_max_seq_length": limit, "counted_with_special_tokens": True,
            "max_tokens_with_special_tokens": max(counts), "mean_tokens_with_special_tokens":
            round(float(np.mean(counts)), 1), "chunks_exceeding_limit": 0,
            "chunks_within_16_tokens_of_limit": sum(1 for c in counts if c >= limit - 16)}


def generate_embeddings(backend: EmbeddingBackend, texts: list[str], batch_size: int,
                        progress: Callable[[int, int], None] | None = None) -> np.ndarray:
    """Encode ``texts`` in canonical order, ``batch_size`` at a time, into one float32 matrix."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    out = np.empty((len(texts), backend.dimension), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        vectors = backend.encode(batch)
        if vectors.shape != (len(batch), backend.dimension):
            raise ValidationError(f"batch starting at {start}: expected shape {(len(batch), backend.dimension)}, "
                                  f"got {vectors.shape}")
        out[start:start + len(batch)] = vectors
        if progress:
            progress(start + len(batch), len(texts))
    return out


def validate_embeddings(emb: Any, chunk_ids: list[str], expected_dim: int = EXPECTED_DIM,
                        tolerance: float = NORM_TOLERANCE) -> dict[str, Any]:
    """Raise ``ValidationError`` unless there is exactly one finite, unit-norm, correctly-sized vector per chunk."""
    problems: list[str] = []
    if len(chunk_ids) != len(set(chunk_ids)):
        problems.append(f"{len(chunk_ids) - len(set(chunk_ids))} duplicated chunk_id(s)")
    if not isinstance(emb, np.ndarray) or emb.ndim != 2:
        raise ValidationError("embeddings must be a 2-D numpy array; " + "; ".join(problems))
    if emb.dtype != np.float32:
        problems.append(f"dtype is {emb.dtype}, expected float32")
    if emb.shape[0] != len(chunk_ids):
        problems.append(f"{emb.shape[0]} vectors for {len(chunk_ids)} chunks "
                        f"({abs(emb.shape[0] - len(chunk_ids))} {'extra' if emb.shape[0] > len(chunk_ids) else 'missing'})")
    if emb.shape[1] != expected_dim:
        problems.append(f"dimension is {emb.shape[1]}, expected {expected_dim}")
    finite_rows = np.isfinite(emb).all(axis=1)
    if not finite_rows.all():
        problems.append(f"{int((~finite_rows).sum())} vector(s) contain NaN or infinity")
    norms = np.linalg.norm(np.where(finite_rows[:, None], emb, 0.0).astype(np.float64), axis=1)
    zero = int((norms == 0).sum())
    if zero:
        problems.append(f"{zero} all-zero vector(s)")
    max_err = float(np.max(np.abs(norms[finite_rows] - 1.0))) if finite_rows.any() else float("nan")
    if finite_rows.any() and max_err > tolerance:
        problems.append(f"vectors are not unit-norm: max | ‖v‖ - 1 | = {max_err:.2e} (> {tolerance:g})")
    if problems:
        raise ValidationError("; ".join(problems))
    unique_vectors = len({row.tobytes() for row in emb})
    return {
        "vectors": int(emb.shape[0]), "dimensions": int(emb.shape[1]), "dtype": str(emb.dtype),
        "one_vector_per_chunk": True, "missing_chunks": 0, "duplicate_chunk_ids": 0,
        "all_values_finite": True, "zero_vectors": 0,
        "norm_min": float(norms.min()), "norm_max": float(norms.max()), "max_abs_norm_error": max_err,
        "norm_tolerance": tolerance, "duplicate_vectors": int(emb.shape[0] - unique_vectors),  # informational: rows equal to an earlier row
    }


def spot_check(backend: EmbeddingBackend, texts: list[str], emb: np.ndarray, samples: int = SPOT_CHECK_SAMPLES,
               min_cosine: float = SPOT_CHECK_MIN_COSINE) -> dict[str, Any]:
    """Re-encode evenly spaced chunks one by one (different padding/batching) and compare."""
    picks = sorted({int(i) for i in np.linspace(0, len(texts) - 1, num=min(samples, len(texts)))})
    cosines = [float(np.dot(emb[i], backend.encode([texts[i]])[0])) for i in picks]
    worst = min(cosines)
    if worst < min_cosine:
        raise ValidationError(f"spot check failed: re-encoding changes a vector (cosine {worst:.6f} < {min_cosine})")
    return {"samples": len(picks), "indexes": picks, "min_cosine_to_stored": round(worst, 7),
            "threshold": min_cosine}


# --------------------------------------------------------------------------- #
# Files, manifest and reuse
# --------------------------------------------------------------------------- #
def write_npy_atomic(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, array, allow_pickle=False)
    os.replace(tmp, path)


def mapping_rows(chunks: ChunkSet) -> list[dict[str, Any]]:
    return [{"vector_index": i, "chunk_id": cid, "arxiv_id": chunks.arxiv_ids[i],
             "chunk_index": chunks.chunk_indexes[i],
             "chunk_text_sha256": hashlib.sha256(chunks.texts[i].encode("utf-8")).hexdigest()}
            for i, cid in enumerate(chunks.ids)]


def read_mapping(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def validate_mapping(rows: list[dict[str, Any]], chunks: ChunkSet) -> None:
    """Row i of the matrix must be chunk i of the canonical file: nothing missing, duplicated or reordered."""
    got = [r.get("chunk_id") for r in rows]
    problems = []
    if [r.get("vector_index") for r in rows] != list(range(len(rows))):
        problems.append("vector_index is not 0..n-1 in order")
    if len(got) != len(set(got)):
        problems.append(f"{len(got) - len(set(got))} duplicated chunk_id(s) in the mapping")
    missing, extra = set(chunks.ids) - set(got), set(got) - set(chunks.ids)
    if missing:
        problems.append(f"{len(missing)} canonical chunk(s) missing from the mapping")
    if extra:
        problems.append(f"{len(extra)} unknown chunk_id(s) in the mapping")
    if not (missing or extra) and got != chunks.ids:
        problems.append("mapping order differs from the canonical chunk order")
    if problems:
        raise ValidationError("; ".join(problems))


def chunking_context() -> dict[str, Any] | None:
    """How the canonical chunks were made (from the read-only chunking report), for the manifest."""
    try:
        rep = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
        return {"tokenizer": rep["tokenizer"]["name"], **{k: rep["parameters"][k]
                                                          for k in ("target_tokens", "overlap_tokens")}}
    except (OSError, ValueError, KeyError):
        return None


def inspect_existing(out_dir: Path, chunks: ChunkSet, model_name: str, revision: str | None,
                     expected_dim: int) -> tuple[str, list[str]]:
    """Return ("absent" | "reusable" | "stale", reasons). Reuse needs model + chunk fingerprint + settings to match."""
    manifest_path = out_dir / MANIFEST_NAME
    emb_path, map_path = out_dir / EMBEDDINGS_NAME, out_dir / MAPPING_NAME
    if not manifest_path.exists():
        return ("stale", ["embedding files exist without a manifest"]) if emb_path.exists() or map_path.exists() \
            else ("absent", [])
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return "stale", [f"manifest unreadable: {exc}"]
    reasons: list[str] = []

    def differs(label: str, stored: Any, current: Any) -> None:
        if stored != current:
            reasons.append(f"{label} changed: manifest has {stored!r}, now {current!r}")

    differs("manifest schema_version", m.get("schema_version"), SCHEMA_VERSION)
    model = m.get("model", {})
    differs("model name", model.get("name"), model_name)
    if revision is None:
        reasons.append("the local model revision cannot be determined, so the model identity cannot be confirmed")
    else:
        differs("model revision", model.get("revision"), revision)
    differs("embedding dimension", model.get("dimension"), expected_dim)
    enc = m.get("document_encoding", {})
    differs("document instruction", enc.get("instruction_applied"), None)
    differs("normalisation", enc.get("normalize_embeddings"), True)
    ch = m.get("chunks", {})
    differs("chunk file sha256", ch.get("sha256"), chunks.sha256)
    differs("chunk count", ch.get("count"), len(chunks.ids))
    differs("chunk id list sha256", ch.get("ids_sha256"), chunks.ids_sha256)
    for label, path, key in (("embeddings", emb_path, "embeddings"), ("mapping", map_path, "mapping")):
        if not path.exists():
            reasons.append(f"{label} file is missing")
        elif sha256_file(path) != m.get(key, {}).get("sha256"):
            reasons.append(f"{label} file does not match its recorded sha256 (modified or incomplete)")
    if not reasons:  # fingerprints agree: still re-validate the stored data itself
        try:
            validate_mapping(read_mapping(map_path), chunks)
            validate_embeddings(np.load(emb_path, allow_pickle=False), chunks.ids, expected_dim)
        except (EmbeddingError, ValueError, OSError) as exc:
            reasons.append(f"stored embeddings failed validation: {exc}")
    return ("stale", reasons) if reasons else ("reusable", [])


def build_manifest(*, backend: EmbeddingBackend, chunks: ChunkSet, emb: np.ndarray, out_dir: Path,
                   batch_size: int, seconds: float, truncation: dict[str, Any], validation: dict[str, Any],
                   spot: dict[str, Any]) -> dict[str, Any]:
    desc = backend.describe()
    emb_path, map_path = out_dir / EMBEDDINGS_NAME, out_dir / MAPPING_NAME

    def rel(p: Path) -> str:
        return str(p.relative_to(PROJECT_ROOT)) if p.is_relative_to(PROJECT_ROOT) else str(p)

    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {
            "name": backend.model_name, "revision": backend.revision, "dimension": backend.dimension,
            "max_seq_length": backend.max_seq_length, "pooling": desc.get("pooling"),
            "architecture": desc.get("architecture"),
            "prompts_configured_in_model": desc.get("prompts_configured_in_model"),
            "default_prompt_name": desc.get("default_prompt_name"),
        },
        "document_encoding": {
            "instruction_applied": None,
            "note": "BGE recommends no instruction for passages; the query instruction is for queries only.",
            "query_instruction_for_retrieval_phase": BGE_QUERY_INSTRUCTION,
            "normalize_embeddings": True,
            "similarity": "cosine (inner product of unit vectors)",
        },
        "chunks": {
            "path": rel(chunks.path), "sha256": chunks.sha256, "bytes": chunks.size_bytes,
            "count": len(chunks.ids), "ids_sha256": chunks.ids_sha256, "chunking": chunking_context(),
        },
        "embeddings": {"file": rel(emb_path), "dtype": str(emb.dtype), "shape": list(emb.shape),
                       "sha256": sha256_file(emb_path), "bytes": emb_path.stat().st_size},
        "mapping": {"file": rel(map_path), "rows": len(chunks.ids), "sha256": sha256_file(map_path),
                    "row_format": "vector_index, chunk_id, arxiv_id, chunk_index, chunk_text_sha256"},
        "generation": {
            "batch_size": batch_size, "device": desc.get("device"), "seconds": round(seconds, 1),
            "chunks_per_second": round(len(chunks.ids) / seconds, 2) if seconds > 0 else None,
            "library_versions": desc.get("library_versions"), "python": platform.python_version(),
            "platform": platform.platform(),
            "determinism_note": "bit-exact for the same batch size, hardware and library versions; other batch "
                                "sizes differ only at float32 rounding level (see validation.spot_check)",
        },
        "truncation_check": truncation,
        "validation": {**validation, "mapping_matches_canonical_order": True, "spot_check": spot},
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_embedding(backend_factory: Callable[[], EmbeddingBackend], *, chunks_path: Path = CHUNKS_JSONL,
                  out_dir: Path = EMBEDDINGS_DIR, model_name: str = DEFAULT_MODEL,
                  batch_size: int = DEFAULT_BATCH_SIZE, expected_dim: int = EXPECTED_DIM, regenerate: bool = False,
                  revision_resolver: Callable[[str], str | None] | None = None,
                  progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    """Embed the canonical chunks (or reuse matching embeddings). Returns {"action", "manifest"}."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    chunks = load_chunks(chunks_path)
    resolver = revision_resolver or resolve_cached_revision
    status, reasons = inspect_existing(out_dir, chunks, model_name, resolver(model_name), expected_dim)
    if status == "reusable" and not regenerate:
        log.info("Existing embeddings match the model and chunk fingerprint; reusing them")
        return {"action": "reused", "manifest": json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))}
    if status == "stale" and not regenerate:
        raise StaleEmbeddingsError("existing embeddings cannot be reused: " + "; ".join(reasons)
                                   + ". Re-run with --regenerate to rebuild them.")

    backend = backend_factory()
    if backend.model_name != model_name:
        raise EmbeddingError(f"backend loaded {backend.model_name!r}, expected {model_name!r}")
    if backend.dimension != expected_dim:
        raise ValidationError(f"model dimension is {backend.dimension}, expected {expected_dim}")
    started = time.perf_counter()
    truncation = check_no_truncation(backend, chunks, batch_size)
    emb = generate_embeddings(backend, chunks.texts, batch_size, progress)
    validation = validate_embeddings(emb, chunks.ids, expected_dim)
    spot = spot_check(backend, chunks.texts, emb)
    seconds = time.perf_counter() - started

    # Everything validated: write data files, then the manifest last (it is the commit marker).
    out_dir.mkdir(parents=True, exist_ok=True)
    write_npy_atomic(out_dir / EMBEDDINGS_NAME, emb)
    write_jsonl(out_dir / MAPPING_NAME, mapping_rows(chunks))
    manifest = build_manifest(backend=backend, chunks=chunks, emb=emb, out_dir=out_dir, batch_size=batch_size,
                              seconds=seconds, truncation=truncation, validation=validation, spot=spot)
    # Prove the files on disk are what we validated (read back, not the in-memory copy).
    validate_mapping(read_mapping(out_dir / MAPPING_NAME), chunks)
    validate_embeddings(np.load(out_dir / EMBEDDINGS_NAME, allow_pickle=False), chunks.ids, expected_dim)
    atomic_write_json(out_dir / MANIFEST_NAME, manifest)
    if sha256_file(chunks.path) != chunks.sha256:
        raise EmbeddingError("the canonical chunk file changed while embeddings were being generated")
    return {"action": "generated", "manifest": manifest}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def print_summary(result: dict[str, Any]) -> None:
    m = result["manifest"]
    v, t, g = m["validation"], m["truncation_check"], m["generation"]
    bar = "=" * 72
    print(f"\n{bar}\nEMBEDDING REPORT ({'reused existing' if result['action'] == 'reused' else 'generated'})\n{bar}")
    print(f"Model                 : {m['model']['name']} @ {str(m['model']['revision'])[:10]}  "
          f"(pooling {m['model']['pooling']}, max_seq_length {m['model']['max_seq_length']})")
    print(f"Document instruction  : {m['document_encoding']['instruction_applied']}   normalised: "
          f"{m['document_encoding']['normalize_embeddings']}")
    print(f"Chunk file sha256     : {m['chunks']['sha256'][:16]}…  ({m['chunks']['count']} chunks)")
    print(f"Embeddings            : {m['embeddings']['file']}  shape {tuple(m['embeddings']['shape'])} {m['embeddings']['dtype']}")
    print(f"Mapping               : {m['mapping']['file']}  ({m['mapping']['rows']} rows)")
    print(f"Max tokens (+special) : {t['max_tokens_with_special_tokens']} / {t['model_max_seq_length']}  "
          f"-> chunks truncated: {t['chunks_exceeding_limit']}")
    print(f"Validation            : finite={v['all_values_finite']}  zero vectors={v['zero_vectors']}  "
          f"norm min/max={v['norm_min']:.6f}/{v['norm_max']:.6f}  max |norm-1|={v['max_abs_norm_error']:.2e}")
    print(f"                        missing={v['missing_chunks']}  duplicate ids={v['duplicate_chunk_ids']}  "
          f"mapping order ok={v['mapping_matches_canonical_order']}")
    print(f"Spot check            : {v['spot_check']['samples']} chunks re-encoded alone, "
          f"min cosine to stored {v['spot_check']['min_cosine_to_stored']}")
    print(f"Generation            : batch {g['batch_size']}, device {g['device']}, {g['seconds']} s, "
          f"{g['chunks_per_second']} chunks/s")


def setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    console.setLevel(logging.WARNING)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers[:] = [file_handler, console]


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Generate local BGE embeddings for the canonical chunks.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="chunks per forward pass (memory control)")
    parser.add_argument("--device", default=None, help="cpu, cuda, ... (default: automatic)")
    parser.add_argument("--chunks", type=Path, default=CHUNKS_JSONL)
    parser.add_argument("--out-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--expected-dim", type=int, default=EXPECTED_DIM)
    parser.add_argument("--regenerate", action="store_true",
                        help="rebuild even if matching embeddings exist, or if existing ones are stale")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    setup_logging()

    last_pct = [-1]

    def progress(done: int, total: int) -> None:
        pct = done * 100 // total
        if pct // 10 != last_pct[0] // 10 or done == total:
            print(f"  embedded {done}/{total} chunks ({pct}%)", flush=True)
        last_pct[0] = pct

    try:
        result = run_embedding(lambda: SentenceTransformerBackend(args.model, args.device), chunks_path=args.chunks,
                               out_dir=args.out_dir, model_name=args.model, batch_size=args.batch_size,
                               expected_dim=args.expected_dim, regenerate=args.regenerate, progress=progress)
    except StaleEmbeddingsError as exc:
        print(f"STALE: {exc}", file=sys.stderr)
        return 3
    except (ValidationError, TruncationError) as exc:
        log.error("%s: %s", type(exc).__name__, exc)
        print(f"FAILED ({type(exc).__name__}): {exc}\nNo manifest was written.", file=sys.stderr)
        return 1
    except (EmbeddingError, OSError, ImportError) as exc:
        log.exception("embedding run failed")
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print_summary(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
