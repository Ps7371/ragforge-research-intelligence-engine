"""Tests for src/evaluation/evaluate_retrieval.py with fake backends (no models, no index files, no API)."""

from types import SimpleNamespace

import pytest

from src.evaluation import evaluate_retrieval as er
from src.evaluation.dataset import EvalQuery, Judgment

DOC = "2401.00001"


def cid(n):
    return f"{DOC}v1-c{n:04d}-{n:08x}"


def make_query(qid, grades, question=None, answerable=True):
    js = tuple(Judgment(cid(n), DOC, g, "r", "pooled_review", "0" * 64) for n, g in grades.items())
    rel = tuple(cid(n) for n, g in grades.items() if g >= 2)
    return EvalQuery(qid, question or f"question {qid}?", "Retrieval-Augmented Generation", "factual" if answerable else "unanswerable",
                     "easy", answerable, None if answerable else "not in corpus", "ref" if answerable else None,
                     ("kp",) if answerable else (), js, rel, (DOC,) if rel else ())


Q1 = make_query("q1", {1: 3, 2: 2, 3: 1, 4: 0})
Q2 = make_query("q2", {5: 3, 6: 0})
QU = make_query("q3", {7: 0}, answerable=False)
QUERIES = (Q1, Q2, QU)


def res(n, **kw):
    base = dict(chunk_id=cid(n), doc_id=DOC, chunk_text=f"text {n}", score=1.0 / n)
    base.update(kw)
    return SimpleNamespace(**base)


class FakeBackends:
    """Rankings by question text. `calls` records every backend call so tests can see what ran."""

    def __init__(self, tables=None, vary=False):
        self.tables = tables or {}
        self.calls, self.vary, self.n = [], vary, 0

    def ranking(self, name, q):
        self.calls.append((name, q))
        ids = list(self.tables.get((name, q), self.tables.get(("*", q), [1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15])))
        if self.vary:
            self.n += 1
            if self.n % 2 == 0:
                ids = ids[::-1]
        return ids

    def make(self, with_filter=None):
        def mk(name, attr):
            return lambda q, k, *a: [res(n, **{attr: 100.0 - i}) for i, n in enumerate(self.ranking(name, q)[:k])]

        def select(chunks, n, detector=None, enabled=True, query=None):
            chunks = list(chunks)
            bad = with_filter or set()
            removed = [c for c in chunks if c.chunk_id in bad]
            kept = [c for c in chunks if c.chunk_id not in bad][:n]
            return SimpleNamespace(kept=kept, removed=[SimpleNamespace(chunk_id=c.chunk_id) for c in removed],
                                   filter_applied=bool(removed))

        return er.Backends(bm25=mk("bm25", "score"), dense=mk("dense", "score"), hybrid=mk("hybrid", "rrf_score"),
                           rerank=lambda q, k, c: mk("rerank", "rerank_score")(q, k),
                           select=select, detector=lambda: None,
                           rerank_only=lambda q, pool, k: list(pool)[:k])


SETTINGS = er.RetrievalSettings(top_k=10, rerank_candidates=20, repeats=2, ks=(1, 3, 5))


# --------------------------------------------------------------------------- #
def test_settings_validation():
    assert er.RetrievalSettings().filter_pool == 30  # min(50, 3 * 10), what the generator uses
    assert er.RetrievalSettings(top_k=5, rerank_candidates=50, ks=(1, 5)).filter_pool == 15
    assert er.RetrievalSettings(top_k=40, rerank_candidates=50).filter_pool == 50
    for bad in ({"top_k": 0}, {"repeats": 0}, {"top_k": 3, "ks": (5,)}, {"rerank_candidates": True}, {"ks": ()}):
        with pytest.raises(ValueError):
            er.RetrievalSettings(**bad)


def test_check_configs():
    assert er.check_configs(None) == er.CONFIGS
    assert er.check_configs(["dense", "bm25", "dense"]) == ("dense", "bm25")
    with pytest.raises(ValueError, match="unknown"):
        er.check_configs(["bm25", "magic"])
    with pytest.raises(ValueError, match="no configurations"):
        er.check_configs([])


def test_retrieve_returns_top_k_with_ranks_ids_and_scores():
    fb = FakeBackends()
    r = er.retrieve("hybrid", Q1.question, fb.make(), er.RetrievalSettings(top_k=4, ks=(1, 3)))
    assert r.chunk_ids == tuple(cid(n) for n in (1, 2, 3, 4)) and r.ranks == (1, 2, 3, 4) and r.doc_ids == (DOC,) * 4
    assert r.scores == (100.0, 99.0, 98.0, 97.0)
    with pytest.raises(ValueError, match="unknown configuration"):
        er.retrieve("nope", "q", fb.make(), SETTINGS)


def test_each_configuration_uses_its_own_production_entry_point():
    fb = FakeBackends()
    for cfg in er.CONFIGS:
        er.retrieve(cfg, "q", fb.make(), SETTINGS)
    assert [c[0] for c in fb.calls] == ["bm25", "dense", "hybrid", "rerank", "rerank"]


def test_filter_configuration_reranks_a_pool_filters_then_keeps_top_k():
    fb = FakeBackends({("rerank", "q"): list(range(1, 21))})
    bad = {cid(2), cid(3)}
    r = er.retrieve("hybrid_rerank_filter", "q", fb.make(bad), er.RetrievalSettings(top_k=5, rerank_candidates=20, ks=(5,)))
    assert r.chunk_ids == tuple(cid(n) for n in (1, 4, 5, 6, 7))
    assert set(r.removed_by_filter) == bad and r.filter_applied is True


def test_score_types_are_recorded_because_scores_are_not_comparable():
    assert er.SCORE_TYPES["bm25"] != er.SCORE_TYPES["dense"] != er.SCORE_TYPES["hybrid"]
    assert er.SCORE_TYPES["hybrid_rerank"] == "cross_encoder_logit"


def test_run_retrieval_separates_cold_start_from_warm_latency_and_repeats():
    fb = FakeBackends()
    raw = er.run_retrieval(QUERIES, fb.make(), SETTINGS, ["bm25", "hybrid"])
    assert set(raw["cold_start_s"]) == {"bm25", "hybrid"} and set(raw["runs"]) == {"bm25", "hybrid"}
    rec = raw["runs"]["bm25"]["q1"]
    assert len(rec["latency_s"]) == 2 and rec["stable"] is True
    # 1 cold call + 2 timed repeats for each of the 3 queries, per configuration
    assert sum(1 for c in fb.calls if c[0] == "bm25") == 1 + 3 * 2


def test_run_retrieval_flags_unstable_rankings_instead_of_hiding_them():
    raw = er.run_retrieval((Q1,), FakeBackends(vary=True).make(), SETTINGS, ["bm25"])
    assert raw["runs"]["bm25"]["q1"]["stable"] is False
    assert er.score_run(raw, (Q1,))["bm25"]["unstable_queries"] == ["q1"]


def test_run_retrieval_needs_queries():
    with pytest.raises(ValueError, match="no queries"):
        er.run_retrieval((), FakeBackends().make(), SETTINGS)


def test_score_run_perfect_irrelevant_and_exclusions():
    tables = {("*", Q1.question): [1, 2, 3, 4], ("*", Q2.question): [20, 21, 22, 23, 24]}
    raw = er.run_retrieval(QUERIES, FakeBackends(tables).make(), SETTINGS, ["bm25"])
    s = er.score_run(raw, QUERIES)["bm25"]
    pq = s["metrics"]["per_query"]
    assert pq["q1"]["ndcg@3"] == pytest.approx(1.0) and pq["q1"]["hit_rate@1"] == 1.0
    assert pq["q2"]["hit_rate@5"] == 0.0 and pq["q2"]["mrr"] == 0.0
    assert s["metrics"]["queries_included"] == 2
    assert [e["query_id"] for e in s["metrics"]["excluded"]] == ["q3"]  # the unanswerable query is excluded, not averaged as 0
    assert s["metrics"]["aggregate"]["hit_rate@5"] == 0.5
    assert s["judged_coverage"]["judged@1"] == pytest.approx(0.5)  # q1 top-1 judged, q2 top-1 unjudged
    assert s["latency_all_runs_s"]["n"] == 6  # 3 queries x 2 repeats


def test_serialise_runs_has_every_field_the_spec_requires():
    raw = er.run_retrieval((Q1,), FakeBackends().make(), SETTINGS, ["dense"])
    rec = er.serialise_runs(raw, (Q1,))["dense"][0]
    for key in ("query_id", "query", "configuration", "chunk_ids", "document_ids", "ranks", "scores", "relevance_labels",
                "latency_s", "score_type"):
        assert key in rec
    assert rec["relevance_labels"][:4] == [3, 2, 1, 0] and rec["relevance_labels"][4] is None  # None = unjudged
    assert rec["configuration"] == "dense" and rec["score_type"] == "cosine"


def test_compare_configs_and_hybrid_vs_components():
    tables = {("bm25", Q1.question): [4, 3, 2, 1], ("dense", Q1.question): [3, 4, 1, 2], ("hybrid", Q1.question): [1, 2, 3, 4],
              ("*", Q2.question): [5, 6]}
    raw = er.run_retrieval((Q1, Q2), FakeBackends(tables).make(), SETTINGS, ["bm25", "dense", "hybrid"])
    scored = er.score_run(raw, (Q1, Q2))
    cmp = er.compare_configs(scored, "bm25", "hybrid", "ndcg@3")
    assert [r["query_id"] for r in cmp["b_better"]] == ["q1"] and cmp["b_worse"] == [] and cmp["tied"] == 1
    hv = er.hybrid_vs_components(scored, "ndcg@3")
    assert [r["query_id"] for r in hv["hybrid_beats_both"]] == ["q1"] and hv["hybrid_below_best_single"] == []


def test_filter_effects_reports_what_left_and_entered_the_context():
    tables = {("rerank", Q1.question): [4, 1, 2, 3, 8, 9, 10, 11]}
    fb = FakeBackends(tables)
    raw = er.run_retrieval((Q1,), fb.make({cid(4)}), er.RetrievalSettings(top_k=4, rerank_candidates=20, repeats=1, ks=(3,)),
                           ["hybrid_rerank", "hybrid_rerank_filter"])
    fx = er.filter_effects(raw, (Q1,), k=3)
    assert len(fx) == 1 and fx[0]["removed"] == [cid(4)] and fx[0]["added"] == [cid(3)]
    assert fx[0]["removed_grades"] == {cid(4): 0} and fx[0]["added_grades"] == {cid(3): 1}


def test_filter_effects_is_empty_when_nothing_changes():
    raw = er.run_retrieval((Q1,), FakeBackends().make(), SETTINGS, ["hybrid_rerank", "hybrid_rerank_filter"])
    assert er.filter_effects(raw, (Q1,), 5) == []


def test_error_examples_lists_false_positives_and_negatives():
    tables = {("bm25", Q1.question): [4, 1, 9, 8, 7, 6, 2]}  # grade-0 chunk first, relevant chunk 2 outside the top 5
    raw = er.run_retrieval((Q1,), FakeBackends(tables).make(), SETTINGS, ["bm25"])
    ex = er.error_examples(raw, (Q1,), "bm25", k=5)
    assert ex["false_positives_judged_0"] == [{"query_id": "q1", "chunk_id": cid(4), "rank": 1}]
    assert ex["false_negatives"] == [{"query_id": "q1", "chunk_id": cid(2), "rank_in_top_k_list": 7}]
    assert (ex["n_false_positives"], ex["n_false_negatives"]) == (1, 1)


def test_paired_bootstrap_is_deterministic_and_honest_about_noise():
    a = {f"q{i}": 0.5 for i in range(10)}
    b = {f"q{i}": 0.5 + (0.1 if i % 2 else -0.1) for i in range(10)}
    r1, r2 = er.paired_bootstrap(a, b), er.paired_bootstrap(a, b)
    assert r1 == r2 and r1["mean_diff"] == pytest.approx(0.0) and r1["excludes_zero"] is False
    assert er.paired_bootstrap(a, b, seed=1)["resamples"] == 2000
    clear = er.paired_bootstrap(a, {k: v + 0.2 for k, v in a.items()})
    assert clear["excludes_zero"] is True and clear["ci_low"] == pytest.approx(0.2)
    assert er.paired_bootstrap({}, {})["n"] == 0


def test_pairwise_significance_skips_missing_configurations():
    raw = er.run_retrieval((Q1, Q2), FakeBackends().make(), SETTINGS, ["bm25", "hybrid"])
    out = er.pairwise_significance(er.score_run(raw, (Q1, Q2)), [("bm25", "hybrid"), ("bm25", "dense")])
    assert {(r["a"], r["b"]) for r in out} == {("bm25", "hybrid")} and len(out) == 2  # ndcg@5 and mrr


def test_unanswerable_analysis_reports_score_ranges_without_inventing_a_threshold():
    raw = er.run_retrieval(QUERIES, FakeBackends().make(), SETTINGS, ["hybrid_rerank"])
    a = er.unanswerable_analysis(raw, QUERIES)
    assert a["available"] and a["answerable_top1"]["n"] == 2 and a["unanswerable_top1"]["n"] == 1
    assert a["ranges_overlap"] is True and "threshold" in a["note"]
    assert er.unanswerable_analysis(raw, QUERIES, config="bm25") == {"config": "bm25", "available": False}
