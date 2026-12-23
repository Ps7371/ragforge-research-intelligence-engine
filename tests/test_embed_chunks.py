"""Tests for src/embed_chunks.py. A fake backend stands in for the model: no download, no inference."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src import embed_chunks as ec

DIM = ec.EXPECTED_DIM


class FakeBackend:
    """Deterministic unit vectors seeded from the text; one 'token' per word plus [CLS]/[SEP]."""

    def __init__(self, model_name=ec.DEFAULT_MODEL, revision="rev-aaa", max_seq_length=512, dimension=DIM):
        self.model_name, self.revision = model_name, revision
        self.max_seq_length, self.dimension = max_seq_length, dimension
        self.encode_calls: list[list[str]] = []

    def token_counts(self, texts):
        return [len(t.split()) + 2 for t in texts]

    def encode(self, texts):
        self.encode_calls.append(list(texts))
        out = np.empty((len(texts), self.dimension), dtype=np.float32)
        for i, t in enumerate(texts):
            seed = int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "little")
            v = np.random.default_rng(seed).normal(size=self.dimension)
            out[i] = (v / np.linalg.norm(v)).astype(np.float32)
        return out

    def describe(self):
        return {"architecture": ["Fake"], "pooling": "cls", "device": "cpu",
                "prompts_configured_in_model": {}, "default_prompt_name": None,
                "library_versions": {"fake": "1"}}


def write_chunks(path: Path, n=10, extra=None):
    rows = [{"chunk_id": f"2401.0000{i % 3}v1-c{i:04d}-abcd{i:04d}", "arxiv_id": f"2401.0000{i % 3}",
             "chunk_index": i, "chunk_text": f"chunk number {i} " + "word " * (i + 3)} for i in range(n)]
    rows += extra or []
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


@pytest.fixture
def env(tmp_path):
    chunks = tmp_path / "chunks.jsonl"
    rows = write_chunks(chunks)
    return chunks, tmp_path / "emb", rows


def run(env, backend=None, **kw):
    chunks, out, _ = env
    backend = backend or FakeBackend()
    args = dict(chunks_path=chunks, out_dir=out, batch_size=4, revision_resolver=lambda _m: backend.revision)
    args.update(kw)
    return ec.run_embedding(lambda: backend, **args), backend


# --------------------------------------------------------------------------- #
# Loading the canonical chunks
# --------------------------------------------------------------------------- #
def test_load_chunks_fingerprint_and_order(env):
    chunks, _, rows = env
    cs = ec.load_chunks(chunks)
    assert cs.ids == [r["chunk_id"] for r in rows] and cs.texts[3] == rows[3]["chunk_text"]
    assert cs.sha256 == hashlib.sha256(chunks.read_bytes()).hexdigest() and cs.size_bytes == chunks.stat().st_size
    assert len(cs.ids_sha256) == 64


@pytest.mark.parametrize("bad_row, message", [
    ({"chunk_id": "x", "chunk_text": "   "}, "empty chunk_text"),
    ({"chunk_id": "", "chunk_text": "t"}, "missing chunk_id"),
    ({"chunk_id": "2401.00000v1-c0000-abcd0000", "chunk_text": "duplicate id"}, "duplicated"),
])
def test_load_chunks_rejects_bad_rows(tmp_path, bad_row, message):
    p = tmp_path / "chunks.jsonl"
    write_chunks(p, 3, extra=[bad_row])
    with pytest.raises(ec.ChunkFileError, match=message):
        ec.load_chunks(p)


def test_load_chunks_rejects_missing_empty_and_malformed_files(tmp_path):
    with pytest.raises(ec.ChunkFileError, match="not found"):
        ec.load_chunks(tmp_path / "nope.jsonl")
    (tmp_path / "empty.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ec.ChunkFileError, match="no chunks"):
        ec.load_chunks(tmp_path / "empty.jsonl")
    (tmp_path / "bad.jsonl").write_text("{broken\n", encoding="utf-8")
    with pytest.raises(ec.ChunkFileError, match="invalid JSON"):
        ec.load_chunks(tmp_path / "bad.jsonl")


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def good(n=5, dim=DIM, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


IDS = [f"id{i}" for i in range(5)]


def test_valid_embeddings_pass_and_report_statistics():
    rep = ec.validate_embeddings(good(), IDS)
    assert rep["vectors"] == 5 and rep["dimensions"] == DIM and rep["all_values_finite"] and rep["zero_vectors"] == 0
    assert abs(rep["norm_min"] - 1) < 1e-4 and rep["max_abs_norm_error"] < 1e-4


@pytest.mark.parametrize("mutate, message", [
    (lambda e: e[:4], "missing"),                                   # one chunk without a vector
    (lambda e: np.vstack([e, e[:1]]), "extra"),                     # one vector too many
    (lambda e: e[:, :383], "dimension is 383"),
    (lambda e: e.astype(np.float64), "float32"),
    (lambda e: e * 1.01, "not unit-norm"),
    (lambda e: np.where(np.arange(DIM) == 0, np.nan, e).astype(np.float32), "NaN or infinity"),
    (lambda e: np.where(np.arange(DIM) == 0, np.inf, e).astype(np.float32), "NaN or infinity"),
    (lambda e: np.vstack([np.zeros((1, DIM), np.float32), e[1:]]), "all-zero"),
])
def test_invalid_embeddings_are_rejected(mutate, message):
    with pytest.raises(ec.ValidationError, match=message):
        ec.validate_embeddings(mutate(good()), IDS)


def test_duplicate_ids_and_non_arrays_are_rejected():
    with pytest.raises(ec.ValidationError, match="duplicated chunk_id"):
        ec.validate_embeddings(good(), ["a", "a", "b", "c", "d"])
    with pytest.raises(ec.ValidationError):
        ec.validate_embeddings([[1.0] * DIM], ["a"])
    with pytest.raises(ec.ValidationError):
        ec.validate_embeddings(good()[0], IDS)  # 1-D


def test_mapping_must_match_canonical_order(env):
    cs = ec.load_chunks(env[0])
    rows = ec.mapping_rows(cs)
    ec.validate_mapping(rows, cs)
    assert rows[2]["vector_index"] == 2 and rows[2]["chunk_id"] == cs.ids[2]
    assert rows[2]["chunk_text_sha256"] == hashlib.sha256(cs.texts[2].encode()).hexdigest()
    for broken, message in (
        (rows[:-1], "missing"),
        (rows + [dict(rows[0], vector_index=len(rows))], "duplicated"),
        ([rows[1], rows[0]] + rows[2:], "vector_index"),
        ([dict(rows[0], chunk_id="ghost")] + rows[1:], "unknown"),
    ):
        with pytest.raises(ec.ValidationError, match=message):
            ec.validate_mapping(broken, cs)
    swapped = [dict(rows[0], chunk_id=rows[1]["chunk_id"]), dict(rows[1], chunk_id=rows[0]["chunk_id"])] + rows[2:]
    with pytest.raises(ec.ValidationError, match="order"):
        ec.validate_mapping(swapped, cs)


# --------------------------------------------------------------------------- #
# Truncation guard and batching
# --------------------------------------------------------------------------- #
def test_chunk_over_the_model_limit_is_refused_not_truncated(env):
    chunks, out, _ = env
    backend = FakeBackend(max_seq_length=12)  # chunk 9 has 12+ words -> over the limit
    with pytest.raises(ec.TruncationError, match="silently truncated"):
        run(env, backend)
    assert backend.encode_calls == [] and not out.exists()  # refused before any encoding or writing


def test_limit_includes_special_tokens(env):
    cs = ec.load_chunks(env[0])
    longest = max(len(t.split()) + 2 for t in cs.texts)
    stats = ec.check_no_truncation(FakeBackend(max_seq_length=longest), cs, 4)  # exactly fits
    assert stats["max_tokens_with_special_tokens"] == longest and stats["chunks_within_16_tokens_of_limit"] >= 1
    with pytest.raises(ec.TruncationError):
        ec.check_no_truncation(FakeBackend(max_seq_length=longest - 1), cs, 4)  # one token short


def test_batches_have_the_configured_size_and_keep_order():
    texts = [f"text {i}" for i in range(10)]
    backend = FakeBackend()
    seen = []
    emb = ec.generate_embeddings(backend, texts, 4, progress=lambda d, t: seen.append((d, t)))
    assert [len(b) for b in backend.encode_calls] == [4, 4, 2]
    assert seen == [(4, 10), (8, 10), (10, 10)]
    assert np.array_equal(emb, FakeBackend().encode(texts))  # same vectors, same order
    one = ec.generate_embeddings(FakeBackend(), texts, 1)
    assert np.array_equal(one, emb)  # batch size never changes which vector belongs to which text
    with pytest.raises(ValueError):
        ec.generate_embeddings(backend, texts, 0)


def test_wrong_shaped_batch_from_backend_is_caught():
    class Broken(FakeBackend):
        def encode(self, texts):
            return super().encode(texts)[:-1]

    with pytest.raises(ec.ValidationError, match="expected shape"):
        ec.generate_embeddings(Broken(), ["a", "b", "c"], 3)


def test_spot_check_detects_unstable_encoding():
    texts = [f"text {i}" for i in range(20)]
    emb = ec.generate_embeddings(FakeBackend(), texts, 8)
    assert ec.spot_check(FakeBackend(), texts, emb)["min_cosine_to_stored"] > 0.99999

    class Flaky(FakeBackend):  # a different vector whenever a text is encoded alone
        def encode(self, texts):
            out = super().encode(texts)
            return out if len(texts) > 1 else np.roll(out, 1, axis=1)

    with pytest.raises(ec.ValidationError, match="spot check"):
        ec.spot_check(Flaky(), texts, emb)


# --------------------------------------------------------------------------- #
# End to end with the fake backend
# --------------------------------------------------------------------------- #
def test_generates_files_manifest_and_exact_mapping(env):
    chunks, out, rows = env
    result, backend = run(env)
    assert result["action"] == "generated"
    emb = np.load(out / ec.EMBEDDINGS_NAME)
    assert emb.shape == (len(rows), DIM) and emb.dtype == np.float32
    mapping = ec.read_mapping(out / ec.MAPPING_NAME)
    assert [m["chunk_id"] for m in mapping] == [r["chunk_id"] for r in rows]
    # vector i really is the embedding of chunk i's exact text
    assert np.array_equal(emb[7], FakeBackend().encode([rows[7]["chunk_text"]])[0])

    m = json.loads((out / ec.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert m["model"]["name"] == ec.DEFAULT_MODEL and m["model"]["revision"] == "rev-aaa"
    assert m["model"]["dimension"] == DIM and m["model"]["max_seq_length"] == 512
    assert m["chunks"]["sha256"] == hashlib.sha256(chunks.read_bytes()).hexdigest()
    assert m["chunks"]["count"] == len(rows) and m["embeddings"]["shape"] == [len(rows), DIM]
    assert m["embeddings"]["sha256"] == ec.sha256_file(out / ec.EMBEDDINGS_NAME)
    assert m["mapping"]["sha256"] == ec.sha256_file(out / ec.MAPPING_NAME)
    assert m["generation"]["batch_size"] == 4
    assert m["truncation_check"]["chunks_exceeding_limit"] == 0
    assert m["validation"]["all_values_finite"] and m["validation"]["missing_chunks"] == 0
    assert m["document_encoding"]["instruction_applied"] is None and m["document_encoding"]["normalize_embeddings"]
    assert m["document_encoding"]["query_instruction_for_retrieval_phase"].startswith("Represent this sentence")
    assert not list(out.glob("*.tmp"))


def test_documents_are_embedded_without_any_query_instruction(env):
    _, _, rows = env
    _, backend = run(env)
    sent = [t for batch in backend.encode_calls for t in batch]
    batched = sent[:len(rows)]  # the spot check re-encodes afterwards
    assert batched == [r["chunk_text"] for r in rows]  # exactly the chunk text: nothing prepended or appended
    assert not any(ec.BGE_QUERY_INSTRUCTION in t for t in sent)


def test_canonical_chunks_and_unrelated_files_are_never_modified(env):
    chunks, out, _ = env
    before = chunks.read_bytes()
    run(env)
    run(env, regenerate=True)
    assert chunks.read_bytes() == before
    assert sorted(p.name for p in out.iterdir()) == sorted([ec.EMBEDDINGS_NAME, ec.MAPPING_NAME, ec.MANIFEST_NAME])


def test_rerun_reuses_matching_embeddings_without_encoding(env):
    _, out, _ = env
    run(env)
    snapshot = {p.name: p.read_bytes() for p in out.iterdir()}
    result, backend = run(env, backend=FakeBackend())
    assert result["action"] == "reused" and backend.encode_calls == []
    assert {p.name: p.read_bytes() for p in out.iterdir()} == snapshot


def test_reuse_does_not_depend_on_batch_size_or_device(env):
    run(env, batch_size=4)
    result, backend = run(env, batch_size=7)
    assert result["action"] == "reused" and backend.encode_calls == []


def test_changed_chunks_require_regeneration(env):
    chunks, out, rows = env
    run(env)
    old_manifest = (out / ec.MANIFEST_NAME).read_bytes()
    write_chunks(chunks, 11)  # canonical chunks were regenerated
    with pytest.raises(ec.StaleEmbeddingsError, match="chunk file sha256 changed"):
        run(env)
    assert (out / ec.MANIFEST_NAME).read_bytes() == old_manifest  # refusing must not touch anything
    result, _ = run(env, regenerate=True)
    assert result["action"] == "generated" and result["manifest"]["chunks"]["count"] == 11
    assert np.load(out / ec.EMBEDDINGS_NAME).shape == (11, DIM)
    assert run(env)[0]["action"] == "reused"


def test_same_size_edit_of_one_chunk_is_detected(env):
    chunks, _, _ = env
    run(env)
    chunks.write_bytes(chunks.read_bytes().replace(b"chunk number 3", b"chunk number X"))
    with pytest.raises(ec.StaleEmbeddingsError, match="sha256"):
        run(env)


def test_model_or_revision_change_requires_regeneration(env):
    run(env)
    with pytest.raises(ec.StaleEmbeddingsError, match="model revision changed"):
        run(env, backend=FakeBackend(revision="rev-bbb"))
    with pytest.raises(ec.StaleEmbeddingsError, match="model name changed"):
        run(env, backend=FakeBackend(model_name="other/model"), model_name="other/model")
    with pytest.raises(ec.StaleEmbeddingsError, match="cannot be determined"):
        ec.run_embedding(lambda: FakeBackend(), chunks_path=env[0], out_dir=env[1], batch_size=4,
                         revision_resolver=lambda _m: None)  # cannot prove which model made the vectors
    assert run(env, backend=FakeBackend(revision="rev-bbb"), regenerate=True)[0]["manifest"]["model"]["revision"] == "rev-bbb"


@pytest.mark.parametrize("damage", ["npy", "mapping", "manifest", "delete_npy", "orphan_files"])
def test_damaged_outputs_are_never_reused(env, damage):
    _, out, _ = env
    run(env)
    if damage == "npy":
        data = bytearray((out / ec.EMBEDDINGS_NAME).read_bytes())
        data[-1] ^= 0xFF
        (out / ec.EMBEDDINGS_NAME).write_bytes(bytes(data))
    elif damage == "mapping":
        (out / ec.MAPPING_NAME).write_text("", encoding="utf-8")
    elif damage == "manifest":
        (out / ec.MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    elif damage == "delete_npy":
        (out / ec.EMBEDDINGS_NAME).unlink()
    else:
        (out / ec.MANIFEST_NAME).unlink()  # data files without the commit marker
    with pytest.raises(ec.StaleEmbeddingsError):
        run(env)
    assert run(env, regenerate=True)[0]["action"] == "generated"


def test_stored_vectors_that_fail_validation_are_not_reused_even_if_hashes_match(env):
    _, out, _ = env
    run(env)
    bad = np.load(out / ec.EMBEDDINGS_NAME) * 2  # not unit-norm
    np.save(out / ec.EMBEDDINGS_NAME, bad)
    m = json.loads((out / ec.MANIFEST_NAME).read_text(encoding="utf-8"))
    m["embeddings"]["sha256"] = ec.sha256_file(out / ec.EMBEDDINGS_NAME)  # a forged-consistent manifest
    (out / ec.MANIFEST_NAME).write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ec.StaleEmbeddingsError, match="failed validation"):
        run(env)


def test_failed_generation_leaves_previous_valid_outputs_untouched(env):
    chunks, out, _ = env
    run(env)
    before = {p.name: p.read_bytes() for p in out.iterdir()}

    class Exploding(FakeBackend):
        def encode(self, texts):
            if len(self.encode_calls) >= 1:
                raise RuntimeError("out of memory")
            return super().encode(texts)

    with pytest.raises(RuntimeError):
        run(env, backend=Exploding(), regenerate=True)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert run(env)[0]["action"] == "reused"  # old outputs are still valid and usable


def test_failed_first_run_writes_nothing(env):
    _, out, _ = env

    class NaNBackend(FakeBackend):
        def encode(self, texts):
            return np.full((len(texts), self.dimension), np.nan, dtype=np.float32)

    with pytest.raises(ec.ValidationError, match="NaN"):
        run(env, backend=NaNBackend())
    assert not out.exists() or list(out.iterdir()) == []


def test_wrong_model_dimension_is_refused(env):
    with pytest.raises(ec.ValidationError, match="dimension is 256"):
        run(env, backend=FakeBackend(dimension=256))


def test_invalid_batch_size(env):
    with pytest.raises(ValueError):
        run(env, batch_size=0)


def test_cli_exit_codes(env, monkeypatch, capsys):
    chunks, out, _ = env
    backends = {"max_seq_length": 512}
    monkeypatch.setattr(ec, "SentenceTransformerBackend",
                        lambda model, device=None: FakeBackend(max_seq_length=backends["max_seq_length"]))
    monkeypatch.setattr(ec, "resolve_cached_revision", lambda _m: "rev-aaa")
    monkeypatch.setattr(ec, "setup_logging", lambda: None)
    argv = ["--chunks", str(chunks), "--out-dir", str(out), "--batch-size", "4"]

    assert ec.main(argv) == 0
    assert "EMBEDDING REPORT (generated)" in capsys.readouterr().out
    assert ec.main(argv) == 0
    assert "EMBEDDING REPORT (reused existing)" in capsys.readouterr().out

    write_chunks(chunks, 12)  # canonical chunks changed
    assert ec.main(argv) == 3
    assert "--regenerate" in capsys.readouterr().err
    assert ec.main(argv + ["--regenerate"]) == 0
    capsys.readouterr()

    backends["max_seq_length"] = 5  # model too small for the chunks -> truncation refused
    assert ec.main(argv + ["--regenerate"]) == 1
    assert "silently truncated" in capsys.readouterr().err
    assert ec.main(["--chunks", str(chunks.with_name("missing.jsonl")), "--out-dir", str(out)]) == 2
    with pytest.raises(SystemExit):
        ec.main(argv + ["--batch-size", "0"])


# --------------------------------------------------------------------------- #
# Real model: tiny, skipped unless the weights are already cached
# --------------------------------------------------------------------------- #
def test_real_model_if_cached():
    try:
        backend = ec.SentenceTransformerBackend(ec.DEFAULT_MODEL, device="cpu", allow_download=False)
    except Exception:
        pytest.skip("BGE model is not cached locally")
    assert backend.dimension == 384 and backend.max_seq_length == 512
    desc = backend.describe()
    assert desc["pooling"] == "cls" and desc["default_prompt_name"] is None  # BGE uses CLS pooling, no default prompt
    assert backend.revision  # resolved from the local cache
    texts = ["Retrieval-augmented generation grounds answers in documents.", "Transformers use self-attention."]
    vecs = backend.encode(texts)
    assert vecs.shape == (2, 384) and vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-4)
    counts = backend.token_counts(texts)
    assert all(c > 2 for c in counts) and counts[0] > counts[1] - 5  # includes [CLS] and [SEP]
    assert backend.token_counts(["word " * 600])[0] > 512  # counted WITHOUT truncation
