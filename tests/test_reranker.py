"""Tests for src/reranker.py. A mocked cross-encoder stands in for the model; two small optional tests at the end
use the real model and corpus (read-only, skipped when they are not cached / present)."""

import dataclasses
import hashlib
import json
import random
import re
from types import SimpleNamespace

import numpy as np
import pytest

from src import bm25_retrieval as br
from src import dense_retrieval as dr
from src import embed_chunks as ec
from src import hybrid_retrieval as hy
from src import reranker as rr


# --------------------------------------------------------------------------- #
# Mocked cross-encoder: one "token" per word, score = how many query words the chunk contains
# --------------------------------------------------------------------------- #
def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class FakeCE:
    model_name, revision, pair_special_tokens = "fake/cross-encoder", "rev-1", 3

    def __init__(self, max_length=64, scorer=None):
        self.max_length = max_length
        self.scorer = scorer or (lambda q, d: float(len(set(words(q)) & set(words(d)))))
        self.batches: list[list[tuple[str, str]]] = []

    def token_count(self, text):
        return len(text.split())

    def truncate_text(self, text, max_tokens):
        return " ".join(text.split()[:max_tokens])

    def score(self, pairs):
        self.batches.append(list(pairs))
        for q, d in pairs:
            if self.pair_special_tokens + len(q.split()) + len(d.split()) > self.max_length:
                raise rr.OverlengthError("pair reached the scorer over the limit")
        return np.array([self.scorer(q, d) for q, d in pairs], dtype=np.float64)

    def describe(self):
        return {"model": self.model_name, "max_seq_length": self.max_length}

    @property
    def scored_pairs(self):
        return [p for b in self.batches for p in b]


def make(ce=None, **kw):
    ce = ce or FakeCE()
    return rr.Reranker(lambda: ce, **kw), ce


def cand(i, text, *, rank=None, position=None):
    return hy.HybridResult(
        rank=rank or i + 1, chunk_id=f"c{i:03d}", doc_id=f"d{i % 3}", chunk_text=text, category=f"cat{i % 2}",
        title=f"Title {i}", chunk_index=i, page_start=i + 1, page_end=i + 2, position=i if position is None else position,
        rrf_score=1 / (61 + i), retrieved_by="both", bm25_rank=i + 1, bm25_score=10.0 - i, dense_rank=i + 2,
        dense_score=0.9 - 0.01 * i, bm25_rrf=1 / (61 + i), dense_rrf=1 / (62 + i))


Q = "retrieval augmented generation"
POOL = [
    cand(0, "bananas are yellow fruit"),                                   # 0 matches
    cand(1, "retrieval augmented generation grounds language models"),    # 3 matches
    cand(2, "generation of text with models"),                             # 1 match
    cand(3, "retrieval of documents for augmented answers"),               # 2 matches
    cand(4, "nothing relevant here at all"),                               # 0 matches
]


# --------------------------------------------------------------------------- #
# Ranking
# --------------------------------------------------------------------------- #
def test_candidates_are_ranked_by_descending_cross_encoder_score():
    r, _ = make()
    out = r.rerank(Q, POOL, top_k=5)
    assert [x.chunk_id for x in out[:3]] == ["c001", "c003", "c002"]
    assert [x.rerank_score for x in out[:3]] == [3.0, 2.0, 1.0] and [x.rank for x in out] == [1, 2, 3, 4, 5]
    assert all(a.rerank_score >= b.rerank_score for a, b in zip(out, out[1:]))
    assert {x.chunk_id: x.hybrid_rank for x in out} == {c.chunk_id: c.rank for c in POOL}  # original rank is kept


def test_ties_are_broken_by_ascending_canonical_position_regardless_of_input_order():
    r, _ = make()
    # c000 and c004 both score 0; give them positions that contradict their order in the list
    pool = [cand(0, "bananas", position=40), cand(4, "nothing", position=7), cand(1, "retrieval", position=99)]
    out = r.rerank(Q, pool, 3)
    assert [x.chunk_id for x in out] == ["c001", "c004", "c000"] and [x.position for x in out] == [99, 7, 40][:1] + [7, 40]
    shuffled = random.Random(0).sample(pool, len(pool))
    assert [x.chunk_id for x in r.rerank(Q, shuffled, 3)] == [x.chunk_id for x in out]


def test_scores_equal_to_four_decimals_tie_but_larger_differences_do_not():
    scores = {"alpha": 1.00001, "beta": 1.00004, "gamma": 1.0003, "delta": 0.5}
    ce = FakeCE(scorer=lambda q, d: scores[d])
    r, _ = make(ce)
    pool = [cand(0, "gamma", position=3), cand(1, "beta", position=2), cand(2, "alpha", position=1), cand(3, "delta", position=0)]
    out = r.rerank("q", pool, 4)
    # alpha/beta agree to 4 decimals -> tie -> position order (alpha pos 1 < beta pos 2); gamma is genuinely higher
    assert [x.chunk_id for x in out] == ["c000", "c002", "c001", "c003"]
    assert out[1].rerank_score == out[2].rerank_score == 1.0


def test_identical_chunk_texts_are_scored_once_and_tie_exactly():
    ce = FakeCE()
    r, _ = make(ce)
    dup = "retrieval augmented generation"
    out = r.rerank(Q, [cand(0, dup, position=9), cand(1, dup, position=2), cand(2, "other text")], 3)
    assert len(ce.scored_pairs) == 2  # the duplicate text went to the model once
    assert out[0].rerank_score == out[1].rerank_score and [x.position for x in out[:2]] == [2, 9]


def test_batching_is_configurable_and_never_changes_results():
    texts = [f"retrieval w{i} " + "augmented " * (i % 3) for i in range(7)]
    pool = [cand(i, t) for i, t in enumerate(texts)]
    runs = {}
    for bs in (1, 2, 3, 100):
        ce = FakeCE()
        r, _ = make(ce, batch_size=bs)
        runs[bs] = [x.to_dict() for x in r.rerank(Q, pool, 7)]
        assert [len(b) for b in ce.batches] == [min(bs, 7 - i) for i in range(0, 7, bs)]
    assert runs[1] == runs[2] == runs[3] == runs[100]


def test_results_are_deterministic():
    pool = [cand(i, f"retrieval {i % 3} generation text {i}") for i in range(12)]
    first = [x.to_dict() for x in make()[0].rerank(Q, pool, 12)]
    assert first == [x.to_dict() for x in make()[0].rerank(Q, pool, 12)]
    r, _ = make()
    assert r.rerank(Q, pool, 12) == r.rerank(Q, pool, 12)


# --------------------------------------------------------------------------- #
# Metadata preservation and candidate handling
# --------------------------------------------------------------------------- #
def test_all_original_candidate_metadata_is_preserved():
    r, _ = make()
    out = {x.chunk_id: x for x in r.rerank(Q, POOL, 5)}
    result_fields = {f.name for f in dataclasses.fields(rr.RerankedResult)}
    original_fields = {f.name for f in dataclasses.fields(hy.HybridResult)}
    assert original_fields - {"rank"} <= result_fields  # a field added to HybridResult must not be silently dropped
    for c in POOL:
        x = out[c.chunk_id]
        for name in original_fields - {"rank"}:
            assert getattr(x, name) == getattr(c, name), name
        assert x.hybrid_rank == c.rank
    assert {"rank", "rerank_score", "hybrid_rank"} <= set(out["c001"].to_dict())


def test_minimal_duck_typed_candidates_work():
    cands = [SimpleNamespace(chunk_id="a", chunk_text="retrieval augmented", position=5),
             SimpleNamespace(chunk_id="b", chunk_text="generation", position=1)]
    out = make()[0].rerank(Q, cands, 2)
    assert [x.chunk_id for x in out] == ["a", "b"]
    assert out[0].hybrid_rank is None and out[0].rrf_score is None and out[0].bm25_rank is None and out[0].title is None


def test_n_candidates_limits_how_many_are_scored_and_top_k_how_many_returned():
    ce = FakeCE()
    r, _ = make(ce)
    out = r.rerank(Q, POOL, top_k=2, n_candidates=3)
    assert len(ce.scored_pairs) == 3 and [x.chunk_id for x in out] == ["c001", "c002"]  # c003/c004 never scored
    assert len(r.rerank(Q, POOL, top_k=99, n_candidates=3)) == 3  # top_k beyond what was scored
    assert len(r.rerank(Q, POOL, top_k=99, n_candidates=99)) == 5
    run = r.rerank_detailed(Q, POOL, 2, n_candidates=4)
    assert run.info["candidates_given"] == 5 and run.info["candidates_scored"] == 4 and run.info["seconds"] >= 0


@pytest.mark.parametrize("bad, match", [
    (SimpleNamespace(chunk_id="", chunk_text="x", position=0), "chunk_id"),
    (SimpleNamespace(chunk_text="x", position=0), "chunk_id"),
    (SimpleNamespace(chunk_id="a", chunk_text="   ", position=0), "chunk_text"),
    (SimpleNamespace(chunk_id="a", chunk_text=None, position=0), "chunk_text"),
    (SimpleNamespace(chunk_id="a", chunk_text="x"), "position"),
    (SimpleNamespace(chunk_id="a", chunk_text="x", position=-1), "position"),
    (SimpleNamespace(chunk_id="a", chunk_text="x", position=True), "position"),
])
def test_malformed_candidates_are_rejected_before_any_scoring(bad, match):
    r, ce = make()
    with pytest.raises(rr.CandidateError, match=match):
        r.rerank(Q, [POOL[0], bad])
    assert ce.batches == []


def test_duplicate_chunk_ids_are_rejected():
    r, ce = make()
    with pytest.raises(rr.CandidateError, match="more than once"):
        r.rerank(Q, [POOL[1], POOL[1]])
    assert ce.batches == []


# --------------------------------------------------------------------------- #
# Empty inputs and invalid parameters
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("query", ["", "   ", "\n\t "])
def test_blank_query_returns_nothing_without_loading_the_model(query):
    made = []
    r = rr.Reranker(lambda: made.append(1) or FakeCE())
    assert r.rerank(query, POOL) == [] and made == []


def test_empty_candidate_list_returns_nothing_without_loading_the_model():
    made = []
    r = rr.Reranker(lambda: made.append(1) or FakeCE())
    assert r.rerank(Q, []) == [] and r.rerank(Q, ()) == [] and made == []


@pytest.mark.parametrize("query", [None, 5, ["retrieval"], b"retrieval"])
def test_non_string_query_raises_type_error(query):
    with pytest.raises(TypeError):
        make()[0].rerank(query, POOL)


@pytest.mark.parametrize("candidates", [None, "abc", 5, {"a": 1}])
def test_non_sequence_candidates_raise_type_error(candidates):
    with pytest.raises(TypeError, match="candidates"):
        make()[0].rerank(Q, candidates)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, "3", None, True, [3]])
def test_invalid_top_k(top_k):
    r, ce = make()
    with pytest.raises(ValueError, match="top_k"):
        r.rerank(Q, POOL, top_k)
    assert ce.batches == []


@pytest.mark.parametrize("value", [0, -2, 2.5, "10", True, [1]])
def test_invalid_n_candidates_and_batch_size(value):
    with pytest.raises(ValueError, match="n_candidates"):
        make()[0].rerank(Q, POOL, 3, n_candidates=value)
    with pytest.raises(ValueError, match="batch_size"):
        rr.Reranker(lambda: FakeCE(), batch_size=value)


@pytest.mark.parametrize("policy", ["", "truncate_query", "TRUNCATE", None, True])
def test_invalid_overlength_policy(policy):
    with pytest.raises(ValueError, match="overlength"):
        rr.Reranker(lambda: FakeCE(), overlength=policy)


def test_module_function_validates_top_k_before_touching_the_model():
    made = []
    r = rr.Reranker(lambda: made.append(1) or FakeCE())
    with pytest.raises(ValueError, match="top_k"):
        rr.rerank(Q, POOL, 0, reranker=r)
    assert made == [] and len(rr.rerank(Q, POOL, 2, reranker=r)) == 2


# --------------------------------------------------------------------------- #
# Model reuse and model errors
# --------------------------------------------------------------------------- #
def test_the_model_is_loaded_once_and_reused():
    made = []
    r = rr.Reranker(lambda: made.append(1) or FakeCE())
    for _ in range(4):
        r.rerank(Q, POOL, 2)
    assert made == [1] and r.describe()["model_loaded"] is True and r.describe()["model"] == "fake/cross-encoder"


def test_get_cross_encoder_backend_caches_one_model_per_name_and_device(monkeypatch):
    built = []

    class Fake(FakeCE):
        def __init__(self, model_name, device=None, allow_download=False):
            super().__init__()
            built.append((model_name, device, allow_download))

    monkeypatch.setattr(rr, "SentenceTransformersCrossEncoder", Fake)
    monkeypatch.setattr(rr, "_BACKENDS", {})
    a = rr.get_cross_encoder_backend("m/x")
    assert rr.get_cross_encoder_backend("m/x") is a and rr.get_cross_encoder_backend("m/x", "cpu") is not a
    assert built == [("m/x", None, False), ("m/x", "cpu", False)]  # never downloads unless asked
    monkeypatch.setattr(rr, "_RERANKERS", {})
    assert rr.get_reranker("m/x") is rr.get_reranker("m/x") and rr.get_reranker("m/x", batch_size=4) is not rr.get_reranker("m/x")


def test_model_that_cannot_be_loaded_gives_a_clear_error_and_is_retried_next_time():
    attempts = []

    def factory():
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("weights missing")
        return FakeCE()

    r = rr.Reranker(factory)
    with pytest.raises(rr.RerankerModelError, match="cannot load.*weights missing"):
        r.rerank(Q, POOL)
    assert r.describe()["model_loaded"] is False
    assert len(r.rerank(Q, POOL, 2)) == 2 and len(attempts) == 2


@pytest.mark.parametrize("bad", ["boom", "nan", "inf", "short", "matrix"])
def test_inference_failures_and_unusable_scores_are_reported_not_ranked(bad):
    class Bad(FakeCE):
        def score(self, pairs):
            if bad == "boom":
                raise RuntimeError("CUDA out of memory")
            n = len(pairs)
            return {"nan": np.full(n, np.nan), "inf": np.full(n, np.inf), "short": np.zeros(n - 1),
                    "matrix": np.zeros((n, 2))}[bad]

    with pytest.raises(rr.RerankerModelError):
        make(Bad())[0].rerank(Q, POOL)


# --------------------------------------------------------------------------- #
# Sequence limit: no silent truncation
# --------------------------------------------------------------------------- #
def long_doc(n):
    return " ".join(f"w{i}" for i in range(n))


def test_a_pair_exactly_at_the_limit_is_scored_untouched_and_one_token_over_is_refused():
    ce = FakeCE(max_length=64)
    r, _ = make(ce)
    q = "alpha beta"  # 2 tokens; room = 64 - 3 - 2 = 59
    fits = r.rerank_detailed(q, [cand(0, long_doc(59))], 1)
    assert fits.results[0].rerank_pair_tokens == 64 and not fits.results[0].rerank_truncated
    assert ce.scored_pairs[0][1] == long_doc(59)  # the scorer saw the chunk exactly as stored
    with pytest.raises(rr.OverlengthError, match="silently truncated"):
        r.rerank(q, [cand(0, long_doc(60))], 1)


def test_overlength_error_names_the_offending_chunks_and_nothing_is_scored():
    ce = FakeCE(max_length=64)
    r, _ = make(ce)
    pool = [cand(0, long_doc(10)), cand(1, long_doc(70)), cand(2, long_doc(80))]
    with pytest.raises(rr.OverlengthError) as err:
        r.rerank("alpha beta", pool, 3)
    assert "c001" in str(err.value) and "c002" in str(err.value) and "c000" not in str(err.value)
    assert "2 of 3" in str(err.value) and "overlength='truncate'" in str(err.value)
    assert ce.batches == []  # refused before the model saw anything


def test_truncate_policy_cuts_only_the_chunk_tail_and_flags_every_affected_result():
    ce = FakeCE(max_length=64)
    r, _ = make(ce, overlength="truncate")
    q = "alpha beta"
    pool = [cand(0, long_doc(10)), cand(1, long_doc(70)), cand(2, long_doc(59))]
    run = r.rerank_detailed(q, pool, 3)
    out = {x.chunk_id: x for x in run.results}
    assert out["c001"].rerank_truncated and out["c001"].rerank_dropped_tokens == 11  # 70 -> 59
    assert out["c001"].rerank_pair_tokens == 64 and out["c001"].chunk_text == long_doc(70)  # original text returned
    assert not out["c000"].rerank_truncated and out["c000"].rerank_dropped_tokens == 0
    assert not out["c002"].rerank_truncated  # exactly fitting chunk is untouched
    assert run.info["truncated"] == 1 and run.info["max_pair_tokens"] <= 64
    seen = {d for _, d in ce.scored_pairs}
    assert long_doc(59) in seen and long_doc(70) not in seen  # the scorer got the truncated copy ...
    assert all(qq == q for qq, _ in ce.scored_pairs)  # ... and the query is never altered


def test_the_query_is_never_truncated_even_when_chunks_are():
    ce = FakeCE(max_length=64)
    r, _ = make(ce, overlength="truncate")
    q = " ".join(f"q{i}" for i in range(20))  # 20 tokens -> room 41
    r.rerank(q, [cand(0, long_doc(100))], 1)
    assert ce.scored_pairs[0][0] == q and len(ce.scored_pairs[0][1].split()) == 41


@pytest.mark.parametrize("policy", ["error", "truncate"])
def test_a_query_that_leaves_too_little_room_is_refused_under_both_policies(policy):
    ce = FakeCE(max_length=64)
    r, _ = make(ce, overlength=policy)
    ok = " ".join(f"q{i}" for i in range(rr.MIN_DOCUMENT_TOKENS - 3 + 0))  # room = 61 - 29 = 32 == MIN -> allowed
    assert 64 - 3 - len(ok.split()) == rr.MIN_DOCUMENT_TOKENS
    r.rerank(ok, [cand(0, "short chunk")], 1)
    too_long = ok + " extra"  # room 31 < MIN
    with pytest.raises(rr.QueryTooLongError, match="never truncated"):
        r.rerank(too_long, [cand(0, "short chunk")], 1)
    assert issubclass(rr.QueryTooLongError, ValueError)


def test_the_scorers_own_last_line_of_defence_is_not_swallowed():
    class Lying(FakeCE):
        def token_count(self, text):  # under-reports, so the pre-check lets an overlength pair through
            return 1

    with pytest.raises(rr.OverlengthError, match="reached the scorer"):
        make(Lying(max_length=64))[0].rerank("alpha", [cand(0, long_doc(100))], 1)


# --------------------------------------------------------------------------- #
# rerank_search (hybrid -> rerank)
# --------------------------------------------------------------------------- #
class StubHybrid:
    def __init__(self, pool):
        self.pool, self.calls = pool, []

    def search(self, query, top_k, **kw):
        self.calls.append((query, top_k, kw))
        return self.pool[:top_k]


def test_rerank_search_asks_hybrid_for_the_candidate_count_and_returns_top_k():
    hybrid = StubHybrid(POOL)
    r, _ = make()
    out = rr.rerank_search(Q, top_k=2, candidates=4, hybrid_index=hybrid, reranker=r)
    assert hybrid.calls[0][:2] == (Q, 4) and [x.chunk_id for x in out] == ["c001", "c003"]
    assert all(x.hybrid_rank is not None for x in out)


def test_rerank_search_edge_cases():
    hybrid, (r, ce) = StubHybrid(POOL), make()
    assert rr.rerank_search("   ", hybrid_index=hybrid, reranker=r) == [] and hybrid.calls == []
    assert rr.rerank_search(Q, hybrid_index=StubHybrid([]), reranker=r) == []
    with pytest.raises(TypeError):
        rr.rerank_search(None, hybrid_index=hybrid, reranker=r)
    for kw in ({"top_k": 0}, {"candidates": 0}, {"candidates": 2.5}, {"top_k": True}):
        with pytest.raises(ValueError):
            rr.rerank_search(Q, hybrid_index=hybrid, reranker=r, **kw)
    assert hybrid.calls == [] or all(c[1] > 0 for c in hybrid.calls)


# --------------------------------------------------------------------------- #
# CLI (tiny real BM25 + dense indexes over a temp corpus; mocked cross-encoder)
# --------------------------------------------------------------------------- #
INSTRUCTION = ec.BGE_QUERY_INSTRUCTION


class BowBackend:
    model_name, revision, dimension, max_seq_length = ec.DEFAULT_MODEL, "rev-aaa", ec.EXPECTED_DIM, 512

    def token_counts(self, texts):
        return [len(t.split()) + 2 for t in texts]

    def encode(self, texts):
        out = np.zeros((len(texts), self.dimension))
        for i, t in enumerate(texts):
            t = t[len(INSTRUCTION):] if t.startswith(INSTRUCTION) else t
            for w in words(t) or ["<empty>"]:
                out[i, int.from_bytes(hashlib.sha1(w.encode()).digest()[:4], "little") % self.dimension] += 1.0
            out[i] /= np.linalg.norm(out[i])
        return out.astype(np.float32)

    def describe(self):
        return {"architecture": ["Fake"], "pooling": "cls", "device": "cpu", "prompts_configured_in_model": {},
                "default_prompt_name": None, "library_versions": {"fake": "1"}}


def test_cli(tmp_path, monkeypatch, capsys):
    texts = ["retrieval augmented generation grounds language models", "self attention in transformer models",
             "agents call external tools", "dense vectors and cosine similarity", "bm25 sparse lexical ranking",
             "evaluating retrieval systems with benchmarks"]
    chunks, emb = tmp_path / "chunks.jsonl", tmp_path / "emb"
    chunks.write_text("".join(json.dumps({"chunk_id": f"2401.0000{i % 3}v1-c{i:04d}-abcd{i:04d}", "arxiv_id": f"2401.0000{i % 3}",
                                          "version": "v1", "title": f"Paper {i % 3}", "category": "Cat", "chunk_index": i,
                                          "page_start": 1, "page_end": 2, "chunk_text": t}) + "\n" for i, t in enumerate(texts)),
                      encoding="utf-8")
    ec.run_embedding(lambda: BowBackend(), chunks_path=chunks, out_dir=emb, batch_size=4,
                     revision_resolver=lambda _m: "rev-aaa")
    monkeypatch.setattr(dr, "get_backend", lambda model_name=ec.DEFAULT_MODEL, device=None: BowBackend())
    monkeypatch.setattr(dr, "resolve_cached_revision", lambda _m: "rev-aaa")
    monkeypatch.setattr(rr, "get_cross_encoder_backend", lambda name, device=None, allow_download=False: FakeCE(max_length=512))
    argv = ["--chunks", str(chunks), "--embeddings-dir", str(emb)]

    assert rr.main(["retrieval augmented generation", *argv, "--top-k", "2", "--candidates", "5", "--compare"]) == 0
    out = capsys.readouterr().out
    assert "Hybrid (RRF) top 2" in out and "Reranked top 2" in out and "overlap hybrid∩reranked" in out
    assert rr.main(["retrieval augmented generation", *argv, "--json", "--top-k", "3"]) == 0
    data = json.loads(capsys.readouterr().out)["retrieval augmented generation"]
    assert data["info"]["candidates_scored"] == 6 and data["results"][0]["rerank_score"] >= data["results"][1]["rerank_score"]
    assert data["results"][0]["position"] == 0 and data["results"][0]["hybrid_rank"] is not None
    assert rr.main(["x", *argv, "--top-k", "0"]) == 2
    assert rr.main(["x", *argv, "--candidates", "0"]) == 2

    def broken(name, device=None, allow_download=False):
        raise rr.RerankerModelError("model not cached; run once with --download")

    monkeypatch.setattr(rr, "get_cross_encoder_backend", broken)
    assert rr.main(["retrieval", *argv]) == 2 and "--download" in capsys.readouterr().err
    chunks.write_bytes(chunks.read_bytes().replace(b"grounds", b"anchors"))
    assert rr.main(["retrieval", *argv]) == 3 and "ALIGNMENT FAILURE" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# The real model / corpus (read-only; skipped when absent)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def real_backend():
    try:
        return rr.SentenceTransformersCrossEncoder(allow_download=False)
    except Exception:
        pytest.skip("cross-encoder model is not cached locally")


def test_real_model_scores_sensibly_and_enforces_its_limit(real_backend):
    b = real_backend
    assert b.max_length == 512 and b.pair_special_tokens == 3 and b.describe()["outputs"] == 1
    q = "How many people live in Berlin?"
    s = b.score([(q, "Berlin has a population of about 3.7 million people."), (q, "The mitochondria produce ATP.")])
    assert s[0] > s[1] + 5 and np.isfinite(s).all()
    pair = b._tok(q, "x " * 10, add_special_tokens=True)["input_ids"]
    assert len(pair) == 3 + b.token_count(q) + b.token_count("x " * 10)  # lengths add up exactly
    long_text = "retrieval augmented generation " * 200
    r = rr.Reranker(lambda: b)
    c = [SimpleNamespace(chunk_id="long", chunk_text=long_text, position=0)]
    with pytest.raises(rr.OverlengthError):
        r.rerank(q, c)
    out = rr.Reranker(lambda: b, overlength="truncate").rerank_detailed(q, c)
    res = out.results[0]
    assert res.rerank_truncated and res.rerank_dropped_tokens > 0 and res.rerank_pair_tokens <= 512 and res.chunk_text == long_text
    kept = b.truncate_text(long_text, 512 - 3 - b.token_count(q))
    assert long_text.startswith(kept) and len(b._tok(q, kept, add_special_tokens=True)["input_ids"]) <= 512


def test_real_corpus_rerank_matches_direct_scoring(real_backend):
    if not (hy.CHUNKS_JSONL.exists() and (hy.EMBEDDINGS_DIR / ec.MANIFEST_NAME).exists()):
        pytest.skip("canonical chunks / embeddings not present")
    try:
        index = hy.HybridIndex(br.load_index(), dr.load_dense_index())
        index.dense.backend
    except dr.DenseRetrievalError:
        pytest.skip("BGE model is not cached locally")
    q = "What is retrieval augmented generation?"
    pool = index.search(q, 12)
    run = rr.Reranker(lambda: real_backend).rerank_detailed(q, pool, 5)
    assert len(run.results) == 5 and run.info["truncated"] == 0 and run.info["candidates_scored"] == 12
    direct = real_backend.score([(q, c.chunk_text) for c in pool])
    by_id = {c.chunk_id: direct[i] for i, c in enumerate(pool)}
    for x in run.results:
        assert x.rerank_score == pytest.approx(by_id[x.chunk_id], abs=1e-3)
    assert [x.rerank_score for x in run.results] == sorted((x.rerank_score for x in run.results), reverse=True)
    assert {x.chunk_id for x in run.results} <= {c.chunk_id for c in pool}
