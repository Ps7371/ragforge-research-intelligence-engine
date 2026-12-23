"""Tests for src/dense_retrieval.py.

Artefacts are produced by the real Phase-5 pipeline (src.embed_chunks) with a fake bag-of-words encoder, so
the files are realistic, similarity is controllable, and nothing needs the real model. One optional test at
the end uses the real corpus and model (read-only, skipped if they are not cached).
"""

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from src import bm25_retrieval as br
from src import dense_retrieval as dr
from src import embed_chunks as ec
from src.embed_chunks import ChunkFileError, ValidationError

DIM = ec.EXPECTED_DIM
REV = "rev-aaa"
INSTRUCTION = ec.BGE_QUERY_INSTRUCTION


class BowBackend:
    """Hashed bag-of-words unit vectors: texts that share words are close. Records every encode() input.

    The BGE instruction (if present) is stripped before featurising, so it cannot influence similarity;
    the recorded raw inputs let the tests assert exactly what the model would have received.
    """

    def __init__(self, model_name=ec.DEFAULT_MODEL, revision=REV, dimension=DIM, max_seq_length=512, scale=1.0):
        self.model_name, self.revision, self.dimension = model_name, revision, dimension
        self.max_seq_length, self.scale = max_seq_length, scale
        self.calls: list[list[str]] = []

    def token_counts(self, texts):
        return [len(t.split()) + 2 for t in texts]

    def encode(self, texts):
        self.calls.append(list(texts))
        out = np.zeros((len(texts), self.dimension), dtype=np.float64)
        for i, t in enumerate(texts):
            t = t[len(INSTRUCTION):] if t.startswith(INSTRUCTION) else t
            for w in re.findall(r"[a-z0-9]+", t.lower()) or ["<empty>"]:
                out[i, int.from_bytes(hashlib.sha1(w.encode()).digest()[:4], "little") % self.dimension] += 1.0
            out[i] /= np.linalg.norm(out[i])
        return (out * self.scale).astype(np.float32)

    def describe(self):
        return {"architecture": ["Fake"], "pooling": "cls", "device": "cpu", "prompts_configured_in_model": {},
                "default_prompt_name": None, "library_versions": {"fake": "1"}}


TEXTS = [
    "retrieval augmented generation grounds language models in retrieved documents",   # 0 rag
    "self attention lets transformer models weigh the tokens of a sequence",             # 1 attention
    "agents call external tools and apis to act in the world",                           # 2 agents
    "agents call external tools and apis to act in the world",                           # 3 exact duplicate of 2
    "dense vectors with cosine similarity find nearest neighbours",                      # 4 dense
    "bm25 is a sparse lexical ranking function using term frequency",                    # 5 sparse
]
CATEGORIES = ["RAG", "DL", "Agents", "Agents", "IR", "IR"]


def chunk_rows(texts=TEXTS):
    return [{"chunk_id": f"2401.0000{i % 3}v1-c{i:04d}-abcd{i:04d}", "arxiv_id": f"2401.0000{i % 3}", "version": "v1",
             "title": f"Paper {i % 3}", "category": CATEGORIES[i % len(CATEGORIES)], "chunk_index": i, "page_start": i + 1,
             "page_end": i + 2, "chunk_text": t} for i, t in enumerate(texts)]


def write_chunks(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def art(tmp_path):
    chunks, emb = tmp_path / "chunks.jsonl", tmp_path / "emb"
    write_chunks(chunks, chunk_rows())
    ec.run_embedding(lambda: BowBackend(), chunks_path=chunks, out_dir=emb, batch_size=4,
                     revision_resolver=lambda _m: REV)
    return chunks, emb


def load(art, backend=None, **kw):
    chunks, emb = art
    kw.setdefault("revision_resolver", lambda _m: REV)
    return dr.load_dense_index(chunks, emb, backend_factory=lambda: backend or BowBackend(), **kw)


def edit_manifest(emb: Path, fn):
    p = emb / ec.MANIFEST_NAME
    m = json.loads(p.read_text(encoding="utf-8"))
    fn(m)
    p.write_text(json.dumps(m), encoding="utf-8")


def forge_hash(emb: Path, key: str, filename: str):
    """Make the manifest agree with a deliberately damaged file, so the NEXT check has to catch the damage."""
    edit_manifest(emb, lambda m: m[key].__setitem__("sha256", ec.sha256_file(emb / filename)))


# --------------------------------------------------------------------------- #
# Loading and verification
# --------------------------------------------------------------------------- #
def test_verified_load_describes_the_index_and_defers_the_model(art):
    made = []
    chunks, emb = art
    idx = dr.load_dense_index(chunks, emb, backend_factory=lambda: made.append(1) or BowBackend(),
                              revision_resolver=lambda _m: REV)
    assert len(idx) == 6 and idx.dimension == DIM and idx.chunk_ids == [r["chunk_id"] for r in chunk_rows()]
    assert not idx.matrix.flags.writeable and idx.matrix.dtype == np.float32 and made == []  # model not loaded yet
    d = idx.describe()
    assert d["model"] == ec.DEFAULT_MODEL and d["revision"] == REV and d["vectors"] == 6 and d["model_loaded"] is False
    assert d["query_instruction"] == INSTRUCTION and d["chunk_file_sha256"] == hashlib.sha256(chunks.read_bytes()).hexdigest()
    assert all(d["verification"][k] is True for k in ("files_match_manifest_sha256", "chunk_file_sha256_matches",
                                                      "mapping_row_i_is_canonical_chunk_i", "model_revision_matches"))
    assert idx.position_of(idx.chunk_ids[3]) == 3
    with pytest.raises(KeyError):
        idx.position_of("nope")


def test_loading_and_searching_never_modify_any_file(art):
    chunks, emb = art
    snap = lambda: {p: p.read_bytes() for p in [chunks, *emb.iterdir()]}  # noqa: E731
    before = snap()
    idx = load(art)
    idx.search("agents tools", 3)
    dr.dense_search("attention", 2, index=idx)
    assert snap() == before


@pytest.mark.parametrize("damage, error, match", [
    ("no_manifest", dr.EmbeddingFilesError, "manifest not found"),
    ("bad_json", dr.EmbeddingFilesError, "unreadable"),
    ("not_object", dr.EmbeddingFilesError, "not a JSON object"),
    ("schema", dr.EmbeddingFilesError, "schema_version"),
    ("no_model_section", dr.EmbeddingFilesError, "'model' section"),
    ("no_chunks_section", dr.EmbeddingFilesError, "'chunks' section"),
    ("no_matrix", dr.EmbeddingFilesError, "matrix not found"),
    ("no_mapping", dr.EmbeddingFilesError, "mapping not found"),
    ("matrix_bitflip", dr.EmbeddingFilesError, "sha256"),
    ("matrix_truncated", dr.EmbeddingFilesError, "sha256"),
    ("mapping_edited", dr.EmbeddingFilesError, "sha256"),
])
def test_damaged_or_missing_embedding_files_are_rejected(art, damage, error, match):
    _, emb = art
    npy, mp, man = emb / ec.EMBEDDINGS_NAME, emb / ec.MAPPING_NAME, emb / ec.MANIFEST_NAME
    if damage == "no_manifest":
        man.unlink()
    elif damage == "bad_json":
        man.write_text("{not json", encoding="utf-8")
    elif damage == "not_object":
        man.write_text("[1, 2]", encoding="utf-8")
    elif damage == "schema":
        edit_manifest(emb, lambda m: m.__setitem__("schema_version", 99))
    elif damage == "no_model_section":
        edit_manifest(emb, lambda m: m.pop("model"))
    elif damage == "no_chunks_section":
        edit_manifest(emb, lambda m: m.__setitem__("chunks", "oops"))
    elif damage == "no_matrix":
        npy.unlink()
    elif damage == "no_mapping":
        mp.unlink()
    elif damage == "matrix_bitflip":
        data = bytearray(npy.read_bytes())
        data[-1] ^= 0xFF
        npy.write_bytes(bytes(data))
    elif damage == "matrix_truncated":
        npy.write_bytes(npy.read_bytes()[:-100])
    elif damage == "mapping_edited":
        mp.write_text(mp.read_text(encoding="utf-8").replace("vector_index", "vector_idx", 1), encoding="utf-8")
    with pytest.raises(error, match=match):
        load(art)


def test_unreadable_matrix_is_caught_even_when_its_hash_is_forged(art):
    _, emb = art
    (emb / ec.EMBEDDINGS_NAME).write_bytes(b"this is not a numpy file")
    forge_hash(emb, "embeddings", ec.EMBEDDINGS_NAME)
    with pytest.raises(dr.EmbeddingFilesError, match="cannot be read"):
        load(art)


@pytest.mark.parametrize("damage, match", [
    ("scaled", "failed validation"),     # vectors no longer unit length
    ("nan", "failed validation"),
    ("wrong_dim", "shape|dimension"),
    ("missing_row", "shape"),
    ("wrong_dtype", "failed validation"),
])
def test_stored_matrix_content_is_validated_even_with_forged_hashes(art, damage, match):
    _, emb = art
    npy = emb / ec.EMBEDDINGS_NAME
    m = np.load(npy)
    bad = {"scaled": m * 2, "nan": np.where(np.arange(DIM) == 3, np.nan, m).astype(np.float32),
           "wrong_dim": m[:, :100], "missing_row": m[:-1], "wrong_dtype": m.astype(np.float64)}[damage]
    np.save(npy, bad)
    forge_hash(emb, "embeddings", ec.EMBEDDINGS_NAME)
    with pytest.raises(dr.EmbeddingFilesError, match=match):
        load(art)


def test_changed_chunk_file_is_an_alignment_failure_with_a_regeneration_hint(art):
    chunks, _ = art
    chunks.write_bytes(chunks.read_bytes().replace(b"grounds", b"anchors"))
    with pytest.raises(dr.AlignmentError, match="changed since the embeddings.*--regenerate"):
        load(art)


def test_chunk_file_problems(art, tmp_path):
    chunks, emb = art
    chunks.unlink()
    with pytest.raises(ChunkFileError, match="not found"):
        load(art)
    chunks.write_text('{"chunk_id": "a", "chunk_text": "x"}\n{broken\n', encoding="utf-8")
    with pytest.raises(ChunkFileError, match="line 2"):
        load(art)
    chunks.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(ChunkFileError, match="UTF-8"):
        load(art)
    chunks.write_text("", encoding="utf-8")
    with pytest.raises(ChunkFileError, match="no chunks"):
        load(art)
    rows = chunk_rows()
    write_chunks(chunks, rows + [dict(rows[0])])
    with pytest.raises(ChunkFileError, match="duplicated"):
        load(art)
    write_chunks(chunks, [dict(rows[0], chunk_text="   ")])
    with pytest.raises(ChunkFileError, match="empty chunk_text"):
        load(art)


def test_reordered_chunks_are_caught_by_the_mapping_even_if_the_manifest_is_forged(art):
    chunks, emb = art
    rows = chunk_rows()
    write_chunks(chunks, [rows[1], rows[0], *rows[2:]])  # same chunks, swapped order
    new = ec.load_chunks(chunks)
    def forge(m):
        m["chunks"]["sha256"], m["chunks"]["ids_sha256"] = new.sha256, new.ids_sha256
    edit_manifest(emb, forge)
    with pytest.raises(dr.AlignmentError, match="mapping does not match.*order"):
        load(art)


def test_mapping_rows_that_do_not_match_the_chunks_are_rejected(art):
    _, emb = art
    mp = emb / ec.MAPPING_NAME
    rows = [json.loads(line) for line in mp.read_text(encoding="utf-8").splitlines()]
    rows[2]["chunk_id"] = "ghost"
    mp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    forge_hash(emb, "mapping", ec.MAPPING_NAME)
    with pytest.raises(dr.AlignmentError, match="mapping does not match"):
        load(art)


def test_wrong_model_dimension_or_encoding_settings_are_alignment_failures(art):
    _, emb = art
    with pytest.raises(dr.AlignmentError, match="not 'other/model'"):
        load(art, model_name="other/model")
    with pytest.raises(dr.AlignmentError, match="expected 256"):
        load(art, expected_dim=256)
    edit_manifest(emb, lambda m: m["document_encoding"].__setitem__("instruction_applied", INSTRUCTION))
    with pytest.raises(dr.AlignmentError, match="no instruction, normalised"):
        load(art)


@pytest.mark.parametrize("resolver_value", ["rev-bbb", None])
def test_local_model_revision_must_match_the_one_that_made_the_embeddings(art, resolver_value):
    with pytest.raises(dr.AlignmentError, match="revision"):
        load(art, revision_resolver=lambda _m: resolver_value)


# --------------------------------------------------------------------------- #
# Query encoding and similarity
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("query, expected_position", [
    ("What is retrieval augmented generation?", 0),
    ("How do transformer models use self attention?", 1),
    ("How do AI agents use external tools?", 2),
    ("cosine similarity of dense vectors", 4),
    ("bm25 term frequency", 5),
])
def test_most_similar_chunk_ranks_first(art, query, expected_position):
    hits = load(art).search(query, 3)
    assert hits[0].position == expected_position


def test_result_fields_and_ordering(art):
    hits = load(art).search("agents tools apis", 4)
    assert [h.rank for h in hits] == [1, 2, 3, 4]
    assert all(a.score >= b.score for a, b in zip(hits, hits[1:])) and all(-1 <= h.score <= 1 for h in hits)
    h = hits[0]
    rows = chunk_rows()
    assert (h.chunk_id, h.doc_id, h.chunk_text, h.category) == (rows[2]["chunk_id"], rows[2]["arxiv_id"],
                                                                rows[2]["chunk_text"], "Agents")
    assert (h.title, h.chunk_index, h.page_start, h.page_end, h.position) == ("Paper 2", 2, 3, 4, 2)
    assert set(h.to_dict()) == {"rank", "chunk_id", "doc_id", "chunk_text", "category", "score", "position",
                                "title", "chunk_index", "page_start", "page_end"}


def test_score_is_the_cosine_of_the_stored_vector_and_the_normalised_query(art):
    idx = load(art)
    q = "attention in transformer models"
    q_vec = BowBackend().encode([INSTRUCTION + q])[0].astype(np.float64)
    q_vec /= np.linalg.norm(q_vec)
    for h in idx.search(q, 6):
        manual = float(np.dot(idx.matrix[h.position].astype(np.float64), q_vec))
        assert h.score == pytest.approx(manual, abs=1e-9)
    assert np.allclose(idx.scores(q), idx.matrix.astype(np.float64) @ q_vec, atol=1e-9)


def test_instruction_is_prepended_to_queries_only_and_documents_are_not_re_encoded(art):
    backend = BowBackend()
    idx = load(art, backend)
    idx.search("  what is rag?  ", 3)
    assert backend.calls == [[INSTRUCTION + "what is rag?"]]  # exactly one string: instruction + stripped query
    idx.search("another query")
    assert len(backend.calls) == 2 and all(len(c) == 1 for c in backend.calls)  # never any document text


def test_query_vector_is_normalised_whatever_the_model_returns(art):
    normal = load(art).search("agents tools", 6)
    scaled = load(art, BowBackend(scale=7.0)).search("agents tools", 6)  # encoder forgot to normalise
    assert [(h.chunk_id, h.score) for h in scaled] == [(h.chunk_id, h.score) for h in normal]
    assert max(h.score for h in scaled) <= 1.0


@pytest.mark.parametrize("bad", ["nan", "zero", "shape", "inf"])
def test_unusable_query_vectors_are_rejected(art, bad):
    class Bad(BowBackend):
        def encode(self, texts):
            out = super().encode(texts)
            if bad == "nan":
                out[:, 0] = np.nan
            elif bad == "inf":
                out[:, 0] = np.inf
            elif bad == "zero":
                out[:] = 0
            else:
                out = out[:, :10]
            return out

    with pytest.raises(dr.DenseRetrievalError):
        load(art, Bad()).search("agents")


def test_query_longer_than_the_model_limit_is_refused_not_truncated(art):
    backend = BowBackend()
    idx = load(art, backend)
    with pytest.raises(dr.QueryTooLongError, match="silently truncate"):
        idx.search("word " * 600)
    assert issubclass(dr.QueryTooLongError, ValueError)
    assert idx.search("short query", 1)  # a normal query still works afterwards


# --------------------------------------------------------------------------- #
# top_k, empty and invalid queries
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("top_k", [0, -1, 1.5, 2.0, "3", None, True, False, [3]])
def test_invalid_top_k(art, top_k):
    idx = load(art)
    with pytest.raises(ValueError, match="top_k"):
        idx.search("agents", top_k)
    with pytest.raises(ValueError, match="top_k"):
        dr.dense_search("agents", top_k, index=idx)


def test_top_k_semantics(art):
    idx = load(art)
    assert len(idx.search("agents", 1)) == 1 and len(idx.search("agents", np.int64(2))) == 2
    assert len(idx.search("agents", 10**6)) == 6  # every chunk has a score: all of them, never more
    assert idx.search("agents", 3) == idx.search("agents", 6)[:3]  # top_k only truncates


@pytest.mark.parametrize("query", ["", "   ", "\n\t "])
def test_empty_queries_return_nothing_without_loading_the_model(art, query):
    made = []
    chunks, emb = art
    idx = dr.load_dense_index(chunks, emb, backend_factory=lambda: made.append(1) or BowBackend(),
                              revision_resolver=lambda _m: REV)
    assert idx.search(query) == [] and idx.scores(query).tolist() == [0.0] * 6
    assert made == []


@pytest.mark.parametrize("query", [None, 5, ["agents"], b"agents"])
def test_non_string_queries_raise_type_error(art, query):
    idx = load(art)
    with pytest.raises(TypeError):
        idx.search(query)
    with pytest.raises(TypeError):
        idx.scores(query)


# --------------------------------------------------------------------------- #
# Ties and determinism
# --------------------------------------------------------------------------- #
def test_rank_dense_ties_use_lowest_position_and_ignore_float_noise():
    scores = np.array([0.5, 0.9, 0.9 + 1e-13, -0.2, 0.9 - 1e-13, 0.5, -0.2])
    assert [p for p, _ in dr.rank_dense(scores, 10)] == [1, 2, 4, 0, 5, 3, 6]
    assert [p for p, _ in dr.rank_dense(scores, 2)] == [1, 2]
    assert dr.rank_dense(np.array([]), 5) == []
    assert [p for p, _ in dr.rank_dense(np.zeros(4), 10)] == [0, 1, 2, 3]  # all tied -> canonical order
    assert dr.rank_dense(np.array([-0.5, -0.1]), 5) == [(1, -0.1), (0, -0.5)]  # negatives are kept, not dropped


def test_identical_chunks_tie_and_are_ordered_by_canonical_position(art):
    hits = load(art).search("agents call external tools", 3)
    assert [h.position for h in hits[:2]] == [2, 3] and hits[0].score == hits[1].score
    # the order follows position, not chunk_id text: rebuild with ids that sort in the opposite order
    chunks, emb = art
    rows = [dict(r, chunk_id=f"z{9 - i}") for i, r in enumerate(chunk_rows())]
    write_chunks(chunks, rows)
    ec.run_embedding(lambda: BowBackend(), chunks_path=chunks, out_dir=emb, batch_size=4, regenerate=True,
                     revision_resolver=lambda _m: REV)
    renamed = load(art).search("agents call external tools", 3)
    assert [h.chunk_id for h in renamed[:2]] == ["z7", "z6"] and [h.position for h in renamed[:2]] == [2, 3]


def test_results_are_deterministic(art):
    qs = ["agents tools", "attention", "dense cosine", "retrieval documents"]
    first = [[h.to_dict() for h in load(art).search(q, 6)] for q in qs]
    assert first == [[h.to_dict() for h in load(art).search(q, 6)] for q in qs]
    idx = load(art)
    assert [idx.search(q, 6) for q in qs] == [idx.search(q, 6) for q in qs]


# --------------------------------------------------------------------------- #
# Model and index reuse, backend identity
# --------------------------------------------------------------------------- #
def test_the_model_is_loaded_once_and_reused(art):
    made = []
    chunks, emb = art
    idx = dr.load_dense_index(chunks, emb, backend_factory=lambda: made.append(1) or BowBackend(),
                              revision_resolver=lambda _m: REV)
    for q in ("agents", "attention", "dense", "sparse"):
        idx.search(q)
    assert made == [1] and idx.describe()["model_loaded"] is True


def test_get_backend_caches_one_model_per_name_and_device(monkeypatch):
    built = []

    class Fake(BowBackend):
        def __init__(self, model_name, device=None, allow_download=True):
            super().__init__(model_name)
            built.append((model_name, device, allow_download))

    monkeypatch.setattr(dr, "SentenceTransformerBackend", Fake)
    monkeypatch.setattr(dr, "_BACKENDS", {})
    a = dr.get_backend("m/x")
    assert dr.get_backend("m/x") is a and dr.get_backend("m/x", "cpu") is not a
    assert built == [("m/x", None, False), ("m/x", "cpu", False)]  # cache only: queries never download

    def boom(*args, **kwargs):
        raise OSError("not cached")

    monkeypatch.setattr(dr, "SentenceTransformerBackend", boom)
    with pytest.raises(dr.DenseRetrievalError, match="local cache"):
        dr.get_backend("m/never")


def test_default_index_is_cached_and_re_verified_when_a_file_changes(art):
    chunks, emb = art
    kw = dict(backend_factory=lambda: BowBackend(), revision_resolver=lambda _m: REV)
    dr._INDEX_CACHE.clear()
    try:
        first = dr.get_default_dense_index(chunks, emb, **kw)
        assert dr.get_default_dense_index(chunks, emb, **kw) is first
        later = os.stat(chunks).st_mtime + 10
        os.utime(chunks, (later, later))  # same bytes, new mtime -> a fresh, re-verified index
        second = dr.get_default_dense_index(chunks, emb, **kw)
        assert second is not first and second.chunk_ids == first.chunk_ids
        chunks.write_bytes(chunks.read_bytes().replace(b"grounds", b"anchors"))  # real change -> must be refused
        with pytest.raises(dr.AlignmentError):
            dr.get_default_dense_index(chunks, emb, **kw)
    finally:
        dr._INDEX_CACHE.clear()


@pytest.mark.parametrize("backend, match", [
    (BowBackend(revision="rev-zzz"), "revision"),
    (BowBackend(revision=None), "revision"),
    (BowBackend(model_name="other/model"), "not the embedding model"),
    (BowBackend(dimension=256), "256-d"),
    (BowBackend(max_seq_length=256), "max_seq_length"),
])
def test_loaded_query_model_must_be_the_model_that_made_the_embeddings(art, backend, match):
    idx = load(art, backend)
    with pytest.raises(dr.AlignmentError, match=match):
        idx.search("agents")
    assert backend.calls == []  # refused before encoding anything
    with pytest.raises(dr.AlignmentError):  # and it is not cached as good: the next query is refused too
        idx.search("agents")


def test_empty_index_is_safe_and_not_mistaken_for_the_default():
    def boom():
        raise AssertionError("model must not load for an empty index")

    idx = dr.DenseIndex([], np.zeros((0, DIM), dtype=np.float32), backend_factory=boom)
    assert len(idx) == 0 and idx.search("anything") == [] and idx.scores("anything").shape == (0,)
    assert dr.dense_search("anything", 3, index=idx) == []  # regression: len 0 is falsy, must not fall through


def test_constructor_validates_its_inputs():
    recs = [br.ChunkRecord.from_row(r) for r in chunk_rows()[:2]]
    good = np.eye(2, DIM, dtype=np.float32)
    with pytest.raises(ValueError, match="does not match"):
        dr.DenseIndex(recs, good[:1], backend_factory=BowBackend)
    with pytest.raises(ValueError, match="duplicated"):
        dr.DenseIndex([recs[0], recs[0]], good, backend_factory=BowBackend)
    with pytest.raises(ValidationError):
        dr.DenseIndex(recs, good * 3, backend_factory=BowBackend)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli(art, monkeypatch, capsys):
    chunks, emb = art
    monkeypatch.setattr(dr, "get_backend", lambda model_name=ec.DEFAULT_MODEL, device=None: BowBackend())
    monkeypatch.setattr(dr, "resolve_cached_revision", lambda _m: REV)
    argv = ["--chunks", str(chunks), "--embeddings-dir", str(emb)]
    assert dr.main(["agents and tools", *argv, "--top-k", "2"]) == 0
    out = capsys.readouterr().out
    assert "agents and tools" in out and "2401.00002" in out and f'"vectors": 6' in out
    assert dr.main(["attention", *argv, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["attention"][0]["position"] == 1 and data["attention"][0]["score"] > 0
    assert dr.main(["attention", *argv, "--top-k", "0"]) == 2
    assert dr.main(["word " * 600, *argv]) == 2  # query too long
    (emb / ec.MANIFEST_NAME).rename(emb / "moved.json")
    assert dr.main(["attention", *argv]) == 2  # corrupted/missing files
    (emb / "moved.json").rename(emb / ec.MANIFEST_NAME)
    chunks.write_bytes(chunks.read_bytes().replace(b"grounds", b"anchors"))
    capsys.readouterr()
    assert dr.main(["attention", *argv]) == 3 and "ALIGNMENT FAILURE" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# The real corpus and model (read-only; skipped when absent)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def real_index():
    if not (dr.CHUNKS_JSONL.exists() and (dr.EMBEDDINGS_DIR / ec.MANIFEST_NAME).exists()):
        pytest.skip("canonical chunks / embeddings not present")
    idx = dr.load_dense_index()
    try:
        idx.backend
    except dr.DenseRetrievalError:
        pytest.skip("BGE model is not cached locally")
    return idx


def test_real_corpus_alignment_and_retrieval(real_index):
    idx = real_index
    assert len(idx) == 4161 and idx.dimension == 384
    bm25_ids = br.load_index().chunk_ids
    assert idx.chunk_ids == bm25_ids  # BM25 position == dense position == embedding row
    for pos in (0, 1234, 4160):  # embedding a chunk's own text (no instruction) must find that exact row
        v = idx.backend.encode([idx.records[pos].text])[0].astype(np.float64)
        s = idx.matrix.astype(np.float64) @ (v / np.linalg.norm(v))
        assert s[pos] > 0.999  # (two chunk texts occur twice in the corpus, so argmax alone could pick the twin)
    hits = idx.search("What is retrieval augmented generation?", 10)
    assert len(hits) == 10 and sum(h.category == "Retrieval-Augmented Generation" for h in hits) >= 5
    assert hits == idx.search("What is retrieval augmented generation?", 10)
    assert all(a.score >= b.score for a, b in zip(hits, hits[1:])) and hits[0].score < 1.0
