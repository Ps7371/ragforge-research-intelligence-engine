"""Tests for src/hybrid_retrieval.py (Reciprocal Rank Fusion of BM25 and dense retrieval).

Pure-fusion tests use hand-built rankings. Index tests use REAL BM25 and dense indexes built over a small temp
corpus (the dense side with a fake bag-of-words encoder through the real Phase-5 pipeline), plus thin stubs to
simulate misbehaving retrievers. One optional test at the end uses the real corpus and model (read-only).
"""

import hashlib
import json
import os
import re
from fractions import Fraction

import numpy as np
import pytest

from src import bm25_retrieval as br
from src import dense_retrieval as dr
from src import embed_chunks as ec
from src import hybrid_retrieval as hy
from src.hybrid_retrieval import RankedHit

DIM, REV, INSTRUCTION = ec.EXPECTED_DIM, "rev-aaa", ec.BGE_QUERY_INSTRUCTION


class BowBackend:
    """Hashed bag-of-words unit vectors; shares words => similar. (Same idea as in test_dense_retrieval.)"""

    def __init__(self):
        self.model_name, self.revision, self.dimension, self.max_seq_length = ec.DEFAULT_MODEL, REV, DIM, 512

    def token_counts(self, texts):
        return [len(t.split()) + 2 for t in texts]

    def encode(self, texts):
        out = np.zeros((len(texts), DIM))
        for i, t in enumerate(texts):
            t = t[len(INSTRUCTION):] if t.startswith(INSTRUCTION) else t
            for w in re.findall(r"[a-z0-9]+", t.lower()) or ["<empty>"]:
                out[i, int.from_bytes(hashlib.sha1(w.encode()).digest()[:4], "little") % DIM] += 1.0
            out[i] /= np.linalg.norm(out[i])
        return out.astype(np.float32)

    def describe(self):
        return {"architecture": ["Fake"], "pooling": "cls", "device": "cpu", "prompts_configured_in_model": {},
                "default_prompt_name": None, "library_versions": {"fake": "1"}}


TEXTS = [
    "retrieval augmented generation grounds language models in retrieved documents",   # 0
    "self attention lets transformer models weigh the tokens of a sequence",             # 1
    "agents call external tools and apis to act in the world",                           # 2
    "agents call external tools and apis to act in the world",                           # 3 duplicate of 2
    "dense vectors with cosine similarity find nearest neighbours",                      # 4
    "bm25 is a sparse lexical ranking function using term frequency",                    # 5
    "transformer models scale with data and compute",                                    # 6
    "tools for evaluating retrieval systems with benchmarks",                            # 7
]


def rows(texts=TEXTS):
    return [{"chunk_id": f"2401.0000{i % 3}v1-c{i:04d}-abcd{i:04d}", "arxiv_id": f"2401.0000{i % 3}", "version": "v1",
             "title": f"Paper {i % 3}", "category": f"Cat{i % 2}", "chunk_index": i, "page_start": i + 1,
             "page_end": i + 2, "chunk_text": t} for i, t in enumerate(texts)]


def write_chunks(path, rs):
    path.write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")


@pytest.fixture
def env(tmp_path):
    chunks, emb = tmp_path / "chunks.jsonl", tmp_path / "emb"
    write_chunks(chunks, rows())
    ec.run_embedding(lambda: BowBackend(), chunks_path=chunks, out_dir=emb, batch_size=4,
                     revision_resolver=lambda _m: REV)
    return chunks, emb


def build(env, **kw):
    chunks, emb = env
    bm25 = br.load_index(chunks)
    dense = dr.load_dense_index(chunks, emb, backend_factory=BowBackend, revision_resolver=lambda _m: REV)
    return hy.HybridIndex(bm25, dense, **kw)


@pytest.fixture
def idx(env):
    return build(env)


class Stub:
    """Delegates to a real retriever but records calls and can return crafted results or raise."""

    def __init__(self, real, results=None, raises=None):
        self._real, self._results, self._raises, self.calls = real, results, raises, []

    def __getattr__(self, name):
        return getattr(self._real, name)

    def search(self, query, top_k=10):
        self.calls.append((query, top_k))
        if self._raises:
            raise self._raises
        return self._results if self._results is not None else self._real.search(query, top_k)


def sr(rank, cid, pos, score=1.0):
    return br.SearchResult(rank=rank, chunk_id=cid, doc_id="d", chunk_text="t", category=None, score=score, position=pos)


def hit(cid, pos, rank, score=0.0):
    return RankedHit(cid, pos, rank, score)


# --------------------------------------------------------------------------- #
# The RRF formula and pure fusion
# --------------------------------------------------------------------------- #
def test_rrf_formula_is_exact_and_matches_the_definition():
    bm25 = [hit("A", 0, 1), hit("B", 1, 2), hit("C", 2, 3)]
    dense = [hit("B", 1, 1), hit("D", 3, 2), hit("A", 0, 3)]
    fused = {f.chunk_id: f for f in hy.rrf_fuse({"bm25": bm25, "dense": dense}, 60)}
    assert fused["A"].rrf_exact == Fraction(1, 61) + Fraction(1, 63)   # bm25 rank 1, dense rank 3
    assert fused["B"].rrf_exact == Fraction(1, 62) + Fraction(1, 61)   # bm25 rank 2, dense rank 1
    assert fused["C"].rrf_exact == Fraction(1, 63) and fused["D"].rrf_exact == Fraction(1, 62)
    assert fused["A"].rrf_score == pytest.approx(1 / 61 + 1 / 63, abs=1e-15)
    assert [f.chunk_id for f in hy.rrf_fuse({"bm25": bm25, "dense": dense}, 60)] == ["B", "A", "D", "C"]
    assert fused["A"].ranks == {"bm25": 1, "dense": 3} and fused["C"].ranks == {"bm25": 3}
    assert fused["A"].contributions == {"bm25": 1 / 61, "dense": 1 / 63}
    assert sum(fused["A"].contributions.values()) == pytest.approx(fused["A"].rrf_score)


def test_default_constants():
    assert hy.DEFAULT_RRF_K == 60
    a = hy.rrf_fuse({"x": [hit("A", 0, 1)]})  # default k
    assert a[0].rrf_exact == Fraction(1, 61)


@pytest.mark.parametrize("k, expected", [(0, Fraction(1, 1)), (1, Fraction(1, 2)), (60, Fraction(1, 61)),
                                         (60.0, Fraction(1, 61)), (0.5, Fraction(2, 3)), (np.int64(9), Fraction(1, 10))])
def test_k_is_configurable(k, expected):
    assert hy.rrf_fuse({"x": [hit("A", 0, 1)]}, k)[0].rrf_exact == expected


def test_k_trades_off_a_single_top_rank_against_agreement_between_retrievers():
    # X: found by both retrievers at rank 30.  Y: found by BM25 only, at rank 1.
    r = {"bm25": [hit("Y", 0, 1), hit("X", 1, 30)], "dense": [hit("X", 1, 30)]}
    small = {f.chunk_id: f.rrf_exact for f in hy.rrf_fuse(r, 0)}
    assert small["Y"] == 1 and small["X"] == Fraction(2, 30) and hy.rrf_fuse(r, 0)[0].chunk_id == "Y"
    large = hy.rrf_fuse(r, 1000)  # a flat curve rewards agreement: 2/1030 > 1/1001
    assert [f.chunk_id for f in large] == ["X", "Y"]
    assert large[0].rrf_exact == Fraction(2, 1030) and large[1].rrf_exact == Fraction(1, 1001)


@pytest.mark.parametrize("k", [-1, -0.001, float("nan"), float("inf"), "60", None, True, [60]])
def test_invalid_rrf_k(k):
    with pytest.raises(ValueError, match="rrf_k"):
        hy.validate_rrf_k(k)
    with pytest.raises(ValueError, match="rrf_k"):
        hy.rrf_fuse({"x": [hit("A", 0, 1)]}, k)


def test_ties_are_broken_by_ascending_canonical_position_not_by_retriever_or_id():
    # same rank, different retriever -> exactly equal scores
    fused = hy.rrf_fuse({"bm25": [hit("zzz", 7, 3)], "dense": [hit("aaa", 2, 3)]}, 60)
    assert fused[0].rrf_exact == fused[1].rrf_exact and [f.position for f in fused] == [2, 7]
    # swapped rank pairs sum to the same exact value
    swapped = hy.rrf_fuse({"bm25": [hit("X", 9, 2), hit("Y", 3, 5)], "dense": [hit("X", 9, 5), hit("Y", 3, 2)]}, 60)
    assert swapped[0].rrf_exact == swapped[1].rrf_exact and [f.chunk_id for f in swapped] == ["Y", "X"]
    # three-way tie keeps canonical order
    three = hy.rrf_fuse({"bm25": [hit("c", 5, 1)], "dense": [hit("a", 1, 1)], "other": [hit("b", 3, 1)]}, 60)
    assert [f.position for f in three] == [1, 3, 5]


def test_ordering_uses_exact_arithmetic_not_a_rounding_tolerance():
    # k=0, ranks 1e6 and 1e6+1 differ by ~1e-12: any 10-decimal rounding would call them tied and let the
    # lower position (Y) win. Exact arithmetic ranks the strictly higher score (X) first.
    fused = hy.rrf_fuse({"bm25": [hit("X", 9, 10**6), hit("Y", 0, 10**6 + 1)]}, 0)
    assert [f.chunk_id for f in fused] == ["X", "Y"] and fused[0].rrf_exact > fused[1].rrf_exact
    assert round(fused[0].rrf_score, 10) == round(fused[1].rrf_score, 10)  # the float values do look tied


def test_one_sided_candidates_stay_eligible():
    fused = hy.rrf_fuse({"bm25": [hit("only_bm25", 4, 1)], "dense": [hit("only_dense", 6, 2)]}, 60)
    assert {f.chunk_id: set(f.ranks) for f in fused} == {"only_bm25": {"bm25"}, "only_dense": {"dense"}}
    assert fused[0].chunk_id == "only_bm25" and fused[0].rrf_exact == Fraction(1, 61)
    assert hy.rrf_fuse({"bm25": [], "dense": [hit("D", 1, 1)]}, 60)[0].chunk_id == "D"


def test_empty_inputs():
    assert hy.rrf_fuse({}, 60) == [] and hy.rrf_fuse({"bm25": [], "dense": []}, 60) == []


def test_fusion_matches_chunks_by_id_only():
    # identical text/titles would not matter: only chunk_id joins entries
    fused = hy.rrf_fuse({"bm25": [hit("id-1", 0, 1), hit("id-2", 1, 2)], "dense": [hit("id-2", 1, 1)]}, 60)
    assert {f.chunk_id: len(f.ranks) for f in fused} == {"id-1": 1, "id-2": 2}


@pytest.mark.parametrize("bad, error, match", [
    (hit("A", 0, 0), hy.HybridRetrievalError, "invalid rank"),
    (hit("A", 0, -3), hy.HybridRetrievalError, "invalid rank"),
    (hit("A", 0, 1.0), hy.HybridRetrievalError, "invalid rank"),
    (hit("A", 0, True), hy.HybridRetrievalError, "invalid rank"),
    (hit("", 0, 1), hy.HybridRetrievalError, "chunk_id"),
    (hit(None, 0, 1), hy.HybridRetrievalError, "chunk_id"),
    (hit("A", -1, 1), hy.HybridRetrievalError, "invalid position"),
])
def test_malformed_hits_are_rejected(bad, error, match):
    with pytest.raises(error, match=match):
        hy.rrf_fuse({"bm25": [bad]}, 60)


def test_duplicate_ids_and_inconsistent_positions_are_rejected():
    with pytest.raises(hy.HybridRetrievalError, match="more than once"):
        hy.rrf_fuse({"bm25": [hit("A", 0, 1), hit("A", 0, 2)]}, 60)
    with pytest.raises(hy.HybridAlignmentError, match="position"):
        hy.rrf_fuse({"bm25": [hit("A", 0, 1)], "dense": [hit("A", 5, 1)]}, 60)


# --------------------------------------------------------------------------- #
# The hybrid index: fusion of real retrievers
# --------------------------------------------------------------------------- #
def test_results_carry_every_required_field_and_the_canonical_record(idx):
    hits = idx.search("agents tools apis", 5)
    assert hits and [h.rank for h in hits] == list(range(1, len(hits) + 1))
    canonical = {r.chunk_id: r for r in idx.records}
    for h in hits:
        r = canonical[h.chunk_id]
        assert (h.doc_id, h.chunk_text, h.category, h.title, h.chunk_index, h.page_start, h.page_end) == (
            r.doc_id, r.text, r.category, r.title, r.chunk_index, r.page_start, r.page_end)
        assert idx.chunk_ids[h.position] == h.chunk_id
        assert h.retrieved_by in ("both", "bm25", "dense") and h.rrf_score > 0
    assert set(hits[0].to_dict()) >= {"rank", "chunk_id", "doc_id", "chunk_text", "category", "title", "chunk_index",
                                      "page_start", "page_end", "bm25_rank", "bm25_score", "dense_rank", "dense_score",
                                      "rrf_score", "retrieved_by", "position"}


def test_ranks_and_scores_equal_the_independent_retrievers_and_rrf_is_recomputable(idx):
    q = "agents tools apis"
    sparse, dense = idx.bm25.search(q, 100), idx.dense.search(q, 100)
    b_rank = {h.chunk_id: (h.rank, h.score) for h in sparse}
    d_rank = {h.chunk_id: (h.rank, h.score) for h in dense}
    out = idx.search(q, 100)
    assert {h.chunk_id for h in out} == set(b_rank) | set(d_rank)  # union: nothing lost, nothing invented
    for h in out:
        assert (h.bm25_rank, h.bm25_score) == b_rank.get(h.chunk_id, (None, None))
        assert (h.dense_rank, h.dense_score) == d_rank.get(h.chunk_id, (None, None))
        expected = sum((Fraction(1, 60 + r[h.chunk_id][0]) for r in (b_rank, d_rank) if h.chunk_id in r), Fraction(0))
        assert h.rrf_score == float(expected)
        assert h.retrieved_by == ("both" if h.chunk_id in b_rank and h.chunk_id in d_rank
                                  else "bm25" if h.chunk_id in b_rank else "dense")
    order = sorted(out, key=lambda h: (-Fraction(h.rrf_score), h.position))
    assert [h.chunk_id for h in out] == [h.chunk_id for h in order]
    assert all(a.rrf_score >= b.rrf_score for a, b in zip(out, out[1:]))


def test_chunks_found_by_only_one_retriever_remain_eligible(idx):
    # BM25 only matches chunks containing the query terms; dense scores every chunk
    out = idx.search("agents tools", 8)
    kinds = {h.retrieved_by for h in out}
    assert "dense" in kinds and "both" in kinds  # dense-only chunks are present alongside shared ones
    dense_only = [h for h in out if h.retrieved_by == "dense"]
    assert all(h.bm25_rank is None and h.bm25_score is None and h.dense_rank for h in dense_only)
    assert all(h.bm25_rrf == 0.0 and h.dense_rrf > 0 for h in dense_only)
    # and a BM25-only candidate stays eligible when the dense candidate list is too short to contain it
    narrow = idx.search("agents tools", 8, dense_candidates=1, bm25_candidates=3)
    assert any(h.retrieved_by == "bm25" for h in narrow)


def test_both_retrievers_are_called_independently_with_their_own_candidate_counts(env):
    bm25, dense = Stub(br.load_index(env[0])), None
    dense = Stub(dr.load_dense_index(env[0], env[1], backend_factory=BowBackend, revision_resolver=lambda _m: REV))
    h = hy.HybridIndex(bm25, dense, bm25_candidates=7, dense_candidates=5)
    h.search("agents tools", 3)
    assert bm25.calls == [("agents tools", 7)] and dense.calls == [("agents tools", 5)]
    h.search("agents tools", 3, bm25_candidates=2, dense_candidates=4)  # per-call override
    assert bm25.calls[-1] == ("agents tools", 2) and dense.calls[-1] == ("agents tools", 4)


def test_top_k_semantics(idx):
    all_hits = idx.search("agents tools", 1000)
    assert len(all_hits) <= 16 and len({h.chunk_id for h in all_hits}) == len(all_hits)
    assert idx.search("agents tools", 3) == all_hits[:3]
    assert len(idx.search("agents tools", np.int64(2))) == 2
    assert len(hy.hybrid_search("agents tools", 4, index=idx)) == 4


@pytest.mark.parametrize("top_k", [0, -1, 1.5, "3", None, True, False, [3]])
def test_invalid_top_k(idx, top_k):
    with pytest.raises(ValueError, match="top_k"):
        idx.search("agents", top_k)
    with pytest.raises(ValueError, match="top_k"):
        hy.hybrid_search("agents", top_k, index=idx)


@pytest.mark.parametrize("name", ["bm25_candidates", "dense_candidates"])
@pytest.mark.parametrize("value", [0, -5, 2.5, "10", [3], True])
def test_invalid_candidate_counts(idx, env, name, value):
    with pytest.raises(ValueError, match=name):
        idx.search("agents", 3, **{name: value})
    with pytest.raises(ValueError, match=name):
        build(env, **{name: value})


def test_per_call_none_means_use_the_index_defaults(idx):
    assert idx.search("agents tools", 5, bm25_candidates=None, dense_candidates=None, rrf_k=None) == \
        idx.search("agents tools", 5)


@pytest.mark.parametrize("k", [-1, float("nan"), "60", True])
def test_invalid_rrf_k_at_construction_and_per_call(idx, env, k):
    with pytest.raises(ValueError, match="rrf_k"):
        idx.search("agents", 3, rrf_k=k)
    with pytest.raises(ValueError, match="rrf_k"):
        build(env, rrf_k=k)


def test_rrf_k_changes_scores_but_not_membership(idx):
    a, b = idx.search("agents tools", 16, rrf_k=60), idx.search("agents tools", 16, rrf_k=1)
    assert {h.chunk_id for h in a} == {h.chunk_id for h in b}  # same candidates, different weighting
    for h in b:  # every score follows the formula with the k that was asked for
        expected = sum(Fraction(1, 1 + r) for r in (h.bm25_rank, h.dense_rank) if r)
        assert h.rrf_score == float(expected)
    assert b[0].rrf_score != a[0].rrf_score


# --------------------------------------------------------------------------- #
# Empty and invalid queries, empty retriever results, retriever misbehaviour
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("query", ["", "   ", "\n\t "])
def test_empty_queries_return_nothing_and_call_neither_retriever(env, query):
    bm25 = Stub(br.load_index(env[0]))
    dense = Stub(dr.load_dense_index(env[0], env[1], backend_factory=BowBackend, revision_resolver=lambda _m: REV))
    h = hy.HybridIndex(bm25, dense)
    assert h.search(query) == [] and bm25.calls == [] and dense.calls == []


@pytest.mark.parametrize("query", [None, 5, ["agents"], b"agents"])
def test_non_string_queries_raise_type_error(idx, query):
    with pytest.raises(TypeError):
        idx.search(query)


def test_stopword_only_query_falls_back_to_the_dense_candidates_alone(idx):
    assert idx.bm25.search("the of and") == []  # BM25 finds nothing...
    out = idx.search("the of and", 4)
    dense = idx.dense.search("the of and", 4)
    assert [h.chunk_id for h in out] == [h.chunk_id for h in dense]  # ...so the dense ranking stands alone
    assert all(h.retrieved_by == "dense" and h.bm25_rank is None for h in out)


def test_both_retrievers_empty_gives_empty(env):
    real_b, real_d = br.load_index(env[0]), dr.load_dense_index(env[0], env[1], backend_factory=BowBackend,
                                                                  revision_resolver=lambda _m: REV)
    assert hy.HybridIndex(Stub(real_b, results=[]), Stub(real_d, results=[])).search("agents") == []


def test_a_failing_retriever_is_never_silently_dropped(env):
    real_b = br.load_index(env[0])
    real_d = dr.load_dense_index(env[0], env[1], backend_factory=BowBackend, revision_resolver=lambda _m: REV)
    with pytest.raises(dr.DenseRetrievalError, match="model"):
        hy.HybridIndex(real_b, Stub(real_d, raises=dr.DenseRetrievalError("model cannot load"))).search("agents")
    with pytest.raises(RuntimeError):
        hy.HybridIndex(Stub(real_b, raises=RuntimeError("boom")), real_d).search("agents")


def _pair(env):
    return (br.load_index(env[0]),
            dr.load_dense_index(env[0], env[1], backend_factory=BowBackend, revision_resolver=lambda _m: REV))


def test_malformed_retriever_output_is_rejected(env):
    real_b, real_d = _pair(env)
    cid = real_b.chunk_ids
    cases = {
        "more than once": [sr(1, cid[0], 0), sr(2, cid[0], 0)],
        "no chunk_id": [sr(1, "", 0)],
        "not sequential": [sr(1, cid[0], 0), sr(3, cid[1], 1)],
        "out-of-range": [sr(1, cid[0], 99)],
        "out-of-range ": [sr(1, cid[0], -1)],
        "candidates": [sr(i + 1, cid[i], i) for i in range(5)],  # 5 results for 3 candidates
    }
    for match, bad in cases.items():
        with pytest.raises(hy.HybridRetrievalError, match=match.strip()):
            hy.HybridIndex(Stub(real_b, results=bad), real_d, bm25_candidates=3).search("agents")


def test_id_that_does_not_belong_at_its_reported_position_is_an_alignment_error(env):
    real_b, real_d = _pair(env)
    wrong = [sr(1, real_b.chunk_ids[0], 3)]  # canonical chunk at position 3 is a different id
    with pytest.raises(hy.HybridAlignmentError, match="canonical chunk there"):
        hy.HybridIndex(Stub(real_b, results=wrong), real_d).search("agents")
    unknown = [sr(1, "not-a-canonical-id", 2)]
    with pytest.raises(hy.HybridAlignmentError):
        hy.HybridIndex(Stub(real_b, results=unknown), real_d).search("agents")


def test_stub_ties_between_retrievers_resolve_by_position(env):
    real_b, real_d = _pair(env)
    cid = real_b.chunk_ids
    only_b = [sr(1, cid[6], 6)]  # BM25's #1 is position 6
    only_d = [dr.DenseResult(rank=1, chunk_id=cid[2], doc_id="d", chunk_text="t", category=None, score=0.5, position=2)]
    out = hy.HybridIndex(Stub(real_b, results=only_b), Stub(real_d, results=only_d)).search("agents")
    assert out[0].rrf_score == out[1].rrf_score and [h.position for h in out] == [2, 6]  # not bm25-first
    out = hy.HybridIndex(Stub(real_b, results=[sr(1, cid[1], 1)]),
                         Stub(real_d, results=[dr.DenseResult(rank=1, chunk_id=cid[5], doc_id="d", chunk_text="t",
                                                              category=None, score=0.5, position=5)])).search("agents")
    assert [h.position for h in out] == [1, 5]


# --------------------------------------------------------------------------- #
# Alignment between the two retrievers
# --------------------------------------------------------------------------- #
def test_alignment_is_reported_when_consistent(idx):
    a = idx.describe()["alignment"]
    assert a["fingerprints_equal"] and a["chunk_id_order_identical"] and a["records_identical"] and a["chunk_count"] == 8
    assert a["chunk_file_sha256"] == idx.bm25.source_sha256 == idx.dense.chunks_sha256


def test_different_chunk_file_fingerprints_are_refused(env, tmp_path):
    chunks, emb = env
    dense = dr.load_dense_index(chunks, emb, backend_factory=BowBackend, revision_resolver=lambda _m: REV)
    other = tmp_path / "other.jsonl"
    write_chunks(other, rows(TEXTS[:7] + ["something else entirely"]))
    with pytest.raises(hy.HybridAlignmentError, match="different chunk files"):
        hy.HybridIndex(br.load_index(other), dense)


def test_missing_fingerprint_is_refused_unless_explicitly_allowed(env):
    chunks, emb = env
    dense = dr.load_dense_index(chunks, emb, backend_factory=BowBackend, revision_resolver=lambda _m: REV)
    no_sha = br.BM25Index([br.ChunkRecord.from_row(r) for r in rows()])  # built from records: no fingerprint
    with pytest.raises(hy.HybridAlignmentError, match="missing fingerprint"):
        hy.HybridIndex(no_sha, dense)
    with pytest.raises(hy.HybridAlignmentError, match="missing fingerprint"):
        hy.HybridIndex(no_sha, dense, allow_unfingerprinted=True)  # allowed only if BOTH lack one


def test_same_fingerprint_but_different_order_text_or_count_is_still_refused(env):
    chunks, emb = env
    dense = dr.load_dense_index(chunks, emb, backend_factory=BowBackend, revision_resolver=lambda _m: REV)
    recs = [br.ChunkRecord.from_row(r) for r in rows()]
    sha = dense.chunks_sha256
    reordered = br.BM25Index([recs[1], recs[0], *recs[2:]], source_sha256=sha)
    with pytest.raises(hy.HybridAlignmentError, match="order differs"):
        hy.HybridIndex(reordered, dense)
    edited = [br.ChunkRecord.from_row(dict(rows()[0], chunk_text="completely different text"))] + recs[1:]
    with pytest.raises(hy.HybridAlignmentError, match="different chunk text or metadata"):
        hy.HybridIndex(br.BM25Index(edited, source_sha256=sha), dense)
    retitled = [br.ChunkRecord.from_row(dict(rows()[0], title="Another title"))] + recs[1:]
    with pytest.raises(hy.HybridAlignmentError, match="different chunk text or metadata"):
        hy.HybridIndex(br.BM25Index(retitled, source_sha256=sha), dense)
    with pytest.raises(hy.HybridAlignmentError, match="8 chunks|has 7 chunks"):
        hy.HybridIndex(br.BM25Index(recs[:7], source_sha256=sha), dense)


def test_dense_alignment_failures_surface_before_any_hybrid_search(env):
    chunks, emb = env
    chunks.write_bytes(chunks.read_bytes().replace(b"grounds", b"anchors"))
    with pytest.raises(dr.AlignmentError):
        dr.load_dense_index(chunks, emb, backend_factory=BowBackend, revision_resolver=lambda _m: REV)


# --------------------------------------------------------------------------- #
# Determinism, read-only behaviour, caching
# --------------------------------------------------------------------------- #
def test_results_are_deterministic(env):
    qs = ["agents tools", "attention transformer", "retrieval documents", "dense cosine", "the of and"]
    first = [[h.to_dict() for h in build(env).search(q, 8)] for q in qs]
    assert first == [[h.to_dict() for h in build(env).search(q, 8)] for q in qs]
    idx = build(env)
    assert [idx.search(q, 8) for q in qs] == [idx.search(q, 8) for q in qs]


def test_nothing_on_disk_is_modified(env):
    chunks, emb = env
    snap = lambda: {p: p.read_bytes() for p in [chunks, *emb.iterdir()]}  # noqa: E731
    before = snap()
    idx = build(env)
    idx.search("agents tools", 5)
    idx.compare("attention", 3)
    hy.hybrid_search("dense", 2, index=idx)
    assert snap() == before


def test_compare_returns_the_three_rankings(idx):
    c = idx.compare("agents tools", 3)
    assert set(c) == {"bm25", "dense", "hybrid"} and all(len(v) <= 3 for v in c.values())
    assert [h.chunk_id for h in c["bm25"]] == [h.chunk_id for h in idx.bm25.search("agents tools", 3)]
    assert [h.chunk_id for h in c["dense"]] == [h.chunk_id for h in idx.dense.search("agents tools", 3)]
    assert c["hybrid"] == idx.search("agents tools", 3)
    with pytest.raises(ValueError):
        idx.compare("agents", 0)


def test_empty_index_is_safe_and_not_mistaken_for_the_default():
    empty_b = br.BM25Index([])
    empty_d = dr.DenseIndex([], np.zeros((0, DIM), dtype=np.float32), backend_factory=lambda: 1 / 0)
    idx = hy.HybridIndex(empty_b, empty_d, allow_unfingerprinted=True)
    assert len(idx) == 0 and idx.search("anything") == []
    assert hy.hybrid_search("anything", 3, index=idx) == []  # len 0 is falsy: must not fall through to the default


def test_default_index_reuses_the_retrievers_cached_indexes_and_re_verifies_on_change(env):
    chunks, emb = env
    kw = dict(backend_factory=BowBackend, revision_resolver=lambda _m: REV)
    for cache in (br._INDEX_CACHE, dr._INDEX_CACHE, hy._HYBRID_CACHE):
        cache.clear()
    try:
        first = hy.get_default_hybrid_index(chunks, emb, **kw)
        assert hy.get_default_hybrid_index(chunks, emb, **kw) is first  # cached
        assert first.bm25 is br.get_default_index(chunks) and first.dense is dr.get_default_dense_index(chunks, emb, **kw)
        later = os.stat(chunks).st_mtime + 10
        os.utime(chunks, (later, later))  # same bytes, new mtime -> retrievers rebuild -> hybrid rebuilds + re-verifies
        second = hy.get_default_hybrid_index(chunks, emb, **kw)
        assert second is not first and second.chunk_ids == first.chunk_ids
        chunks.write_bytes(chunks.read_bytes().replace(b"grounds", b"anchors"))  # real change: embeddings now stale
        with pytest.raises(dr.AlignmentError):
            hy.get_default_hybrid_index(chunks, emb, **kw)
    finally:
        for cache in (br._INDEX_CACHE, dr._INDEX_CACHE, hy._HYBRID_CACHE):
            cache.clear()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli(env, monkeypatch, capsys):
    chunks, emb = env
    monkeypatch.setattr(dr, "get_backend", lambda model_name=ec.DEFAULT_MODEL, device=None: BowBackend())
    monkeypatch.setattr(dr, "resolve_cached_revision", lambda _m: REV)
    argv = ["--chunks", str(chunks), "--embeddings-dir", str(emb)]
    assert hy.main(["agents tools", *argv, "--top-k", "3"]) == 0
    out = capsys.readouterr().out
    assert "agents tools" in out and "rrf" in out and '"rrf_k": 60' in out
    assert hy.main(["agents tools", *argv, "--compare", "--top-k", "3"]) == 0
    out = capsys.readouterr().out
    assert "BM25 only" in out and "Dense only" in out and "Hybrid (RRF)" in out and "overlap" in out
    assert hy.main(["agents tools", *argv, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["agents tools"][0]["rrf_score"] > 0
    assert hy.main(["agents tools", *argv, "--rrf-k", "10", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["agents tools"][0]["bm25_rrf"] in (0.0, 1 / 11, 1 / 12, 1 / 13)
    assert hy.main(["x", *argv, "--top-k", "0"]) == 2
    assert hy.main(["x", *argv, "--rrf-k", "-3"]) == 2
    assert hy.main(["x", *argv, "--bm25-candidates", "0"]) == 2
    (emb / ec.MANIFEST_NAME).rename(emb / "moved.json")
    assert hy.main(["x", *argv]) == 2  # missing embedding manifest
    (emb / "moved.json").rename(emb / ec.MANIFEST_NAME)
    chunks.write_bytes(chunks.read_bytes().replace(b"grounds", b"anchors"))
    capsys.readouterr()
    assert hy.main(["x", *argv]) == 3 and "ALIGNMENT FAILURE" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# The real corpus and model (read-only; skipped when absent)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def real_index():
    if not (hy.CHUNKS_JSONL.exists() and (hy.EMBEDDINGS_DIR / ec.MANIFEST_NAME).exists()):
        pytest.skip("canonical chunks / embeddings not present")
    index = hy.HybridIndex(br.load_index(), dr.load_dense_index())
    try:
        index.dense.backend
    except dr.DenseRetrievalError:
        pytest.skip("BGE model is not cached locally")
    return index


def test_real_corpus_hybrid(real_index):
    assert len(real_index) == 4161 and real_index.describe()["alignment"]["fingerprints_equal"]
    for q in hy.SAMPLE_QUERIES:
        out = real_index.search(q, 10)
        assert len(out) == 10 and len({h.chunk_id for h in out}) == 10
        assert out == real_index.search(q, 10)  # deterministic
        sparse = {h.chunk_id: h.rank for h in real_index.bm25.search(q, 100)}
        dense = {h.chunk_id: h.rank for h in real_index.dense.search(q, 100)}
        for h in out:
            assert h.bm25_rank == sparse.get(h.chunk_id) and h.dense_rank == dense.get(h.chunk_id)
            assert h.rrf_score == float(sum((Fraction(1, 60 + r[h.chunk_id]) for r in (sparse, dense) if h.chunk_id in r),
                                            Fraction(0)))
        assert all(a.rrf_score >= b.rrf_score for a, b in zip(out, out[1:]))
        assert out[0].bm25_rank is not None or out[0].dense_rank is not None
