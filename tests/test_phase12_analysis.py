"""Pooling, provenance-separated evaluation, paired comparisons, regression and unanswerable reports, profiling helpers.

Pure functions over fake runs: no models, no network, no API.
"""

import json
from types import SimpleNamespace

import pytest

from src.evaluation import evaluate_retrieval as er
from src.evaluation import human_eval as he
from src.evaluation import pooling as pl
from src.evaluation import profile_reranker as pr
from src.evaluation import regression as rg
from src.evaluation import unanswerable as un
from src.evaluation.dataset import EvalQuery, Judgment

DOC = "2401.00001"


def cid(n):
    return f"{DOC}v1-c{n:04d}-{n:08x}"


def make_query(qid, grades, answerable=True, category="Machine Learning"):
    js = tuple(Judgment(cid(n), DOC, g, f"r{n}", "pooled_review", "0" * 64) for n, g in grades.items())
    rel = tuple(cid(n) for n, g in grades.items() if g >= 2)
    return EvalQuery(qid, f"question {qid}?", category, "factual" if answerable else "unanswerable", "easy", answerable,
                     None if answerable else "not in corpus", "ref" if answerable else None, ("kp",) if answerable else (), js, rel,
                     (DOC,) if rel else ())


def retrieved(ids, scores=None):
    n = len(ids)
    return er.Retrieved(tuple(cid(i) for i in ids), (DOC,) * n, tuple(range(1, n + 1)),
                        tuple(scores) if scores else tuple(100.0 - i for i in range(n)))


def make_raw(tables):
    """tables: {config: {qid: ids}} -> run_retrieval-shaped dict."""
    runs = {cfg: {qid: {"retrieved": retrieved(ids), "latency_s": [0.01], "stable": True} for qid, ids in per.items()}
            for cfg, per in tables.items()}
    return {"settings": {"top_k": 10, "ks": [1, 3, 5, 10]}, "cold_start_s": {}, "runs": runs}


Q1 = make_query("q1", {1: 3, 2: 2, 3: 1, 4: 0})
Q2 = make_query("q2", {5: 3, 6: 2})
QU = make_query("q3", {7: 0}, answerable=False)
QUERIES = (Q1, Q2, QU)
TABLES = {
    "bm25": {"q1": [1, 3, 4, 8, 9, 10, 11, 12, 13, 14], "q2": [20, 5, 21, 22, 23, 24, 25, 26, 27, 28], "q3": [7, 30, 31, 32, 33, 34, 35, 36, 37, 38]},
    "dense": {"q1": [1, 2, 8, 9, 15, 16, 17, 18, 19, 20], "q2": [5, 6, 21, 22, 23, 24, 25, 26, 27, 28], "q3": [30, 7, 31, 32, 33, 34, 35, 36, 37, 38]},
    "hybrid": {"q1": [1, 2, 3, 8, 9, 10, 11, 12, 13, 14], "q2": [5, 6, 20, 21, 22, 23, 24, 25, 26, 27], "q3": [7, 30, 31, 32, 33, 34, 35, 36, 37, 38]},
    "hybrid_rerank": {"q1": [3, 1, 2, 8, 9, 10, 11, 12, 13, 14], "q2": [20, 21, 5, 6, 22, 23, 24, 25, 26, 27], "q3": [30, 7, 31, 32, 33, 34, 35, 36, 37, 38]},
    "hybrid_rerank_filter": {"q1": [3, 1, 2, 8, 9, 10, 11, 12, 13, 14], "q2": [20, 21, 5, 6, 22, 23, 24, 25, 26, 27], "q3": [30, 7, 31, 32, 33, 34, 35, 36, 37, 38]},
}
RAW = make_raw(TABLES)


# --------------------------------------------------------------------------- #
# Pooling
# --------------------------------------------------------------------------- #
def test_pool_is_deduplicated_with_source_attribution():
    cands = pl.pool_query("q1", RAW, depth=5)
    ids = [c["chunk_id"] for c in cands]
    assert len(ids) == len(set(ids))
    by = {c["chunk_id"]: c for c in cands}
    assert by[cid(1)]["sources"] == {"bm25": 1, "dense": 1, "hybrid": 1, "hybrid_rerank": 2, "hybrid_rerank_filter": 2}
    assert by[cid(1)]["best_rank"] == 1
    assert by[cid(2)]["sources"]["hybrid"] == 2 and by[cid(2)]["sources"]["dense"] == 2
    assert cid(16) not in by and cid(15) in by  # rank-5 of dense is in; anything below the depth is out
    assert by[cid(9)]["sources"]["bm25"] == 5 and "hybrid" in by[cid(9)]["sources"]


def test_pool_depth_limits_every_configuration():
    small, big = pl.pool_query("q1", RAW, depth=3), pl.pool_query("q1", RAW, depth=10)
    assert {c["chunk_id"] for c in small} < {c["chunk_id"] for c in big}
    assert all(rank <= 3 for c in small for rank in c["sources"].values())
    with pytest.raises(ValueError):
        pl.pool_query("q1", RAW, depth=0)
    with pytest.raises(ValueError):
        pl.pool_query("q1", RAW, depth=True)


def test_pool_order_is_deterministic_and_independent_of_rank():
    a, b = pl.pool_query("q1", RAW, 10), pl.pool_query("q1", RAW, 10)
    assert [c["chunk_id"] for c in a] == [c["chunk_id"] for c in b]
    assert [c["chunk_id"] for c in a] != [c["chunk_id"] for c in sorted(a, key=lambda c: c["best_rank"])]
    other_seed = pl.pool_query("q1", RAW, 10, seed=99)
    assert [c["chunk_id"] for c in a] != [c["chunk_id"] for c in other_seed]


def test_pool_marks_judged_and_unjudged_candidates():
    pool = pl.build_pool(RAW, QUERIES, 10)
    by = {c["chunk_id"]: c for c in pool["queries"]["q1"]["candidates"]}
    assert by[cid(1)]["ai_grade"] == 3 and by[cid(4)]["ai_grade"] == 0
    assert by[cid(8)]["ai_grade"] is None  # retrieved but never judged: unjudged, not grade 0
    assert by[cid(1)]["in_top5"] and not by[cid(14)]["in_top5"]
    assert pool["configs"] == list(RAW["runs"]) and pool["depth"] == 10


def test_coverage_counts_unjudged_and_never_treats_them_as_judged():
    pool = pl.build_pool(RAW, QUERIES, 10)
    cov = pl.coverage(RAW, QUERIES, pool)
    q1 = cov["per_query"]["q1"]
    assert q1["pool_size"] == q1["pool_judged"] + q1["pool_unjudged"] and q1["pool_unjudged"] > 0
    assert q1["bm25_judged@5"] == 3 and q1["bm25_n@5"] == 5  # chunks 1, 3, 4 judged; 8, 9 not
    assert q1["bm25_judged@10"] == 3 and q1["hybrid_judged@5"] == 3
    s = cov["summary"]
    assert s["pool_candidates"] == s["pool_judged"] + s["pool_unjudged"]
    assert 0 < s["pool_judged_fraction"] < 1 and s["by_config"]["bm25"]["judged@5"] < 1.0


def test_run_cache_round_trip(tmp_path):
    import copy
    raw = {**copy.deepcopy(RAW), "cold_start_s": {"bm25": 0.5}}
    raw["runs"]["hybrid_rerank_filter"]["q1"]["retrieved"] = er.Retrieved(
        (cid(1),), (DOC,), (1,), (2.5,), (cid(9),), True)
    p = tmp_path / "runs.json"
    p.write_text(json.dumps(pl.dump_runs(raw)), encoding="utf-8")
    back = pl.load_runs(p)
    assert back["runs"]["bm25"]["q1"]["retrieved"] == RAW["runs"]["bm25"]["q1"]["retrieved"]
    f = back["runs"]["hybrid_rerank_filter"]["q1"]["retrieved"]
    assert f.removed_by_filter == (cid(9),) and f.filter_applied is True and f.scores == (2.5,)
    assert back["cold_start_s"] == {"bm25": 0.5} and back["runs"]["bm25"]["q1"]["stable"] is True


# --------------------------------------------------------------------------- #
# Provenance-separated evaluation
# --------------------------------------------------------------------------- #
def test_split_queries_by_review_status_and_answerability():
    g = he.split_queries(QUERIES, ["q2"])
    assert g["human_reviewed"] == ["q2"] and g["unreviewed_ai_labels"] == ["q1", "q3"]
    assert g["human_answerable"] == ["q2"] and g["ai_answerable"] == ["q1"] and g["ai_unanswerable"] == ["q3"]
    assert g["human_category:Machine Learning"] == ["q2"] and g["human_category:Large Language Models"] == []


def test_no_human_review_means_pending_validation_and_no_human_metrics():
    doc = he.evaluate_by_provenance(RAW, QUERIES, {}, [])
    assert doc["headline"]["status"] == "pending_human_validation" and "results" not in doc["headline"]
    assert doc["counts"]["human_reviewed_queries"] == 0 and doc["counts"]["human_graded_judgments"] == 0
    assert doc["groups"]["human_reviewed"]["status"] == "pending_human_validation" and doc["groups"]["human_reviewed"]["queries"] == 0
    assert doc["ai_label_all_queries"]["label_source"].startswith("ai")
    assert doc["groups"]["unreviewed_ai_labels"]["label_source"] == "ai"


def test_human_headline_uses_human_grades_only():
    # the human grades q2: chunk 5 -> 0 and chunk 6 -> 0, chunk 20 -> 3 (AI said 5 and 6 are relevant, 20 unjudged)
    human = {"q2": {cid(5): 0, cid(6): 0, cid(20): 3, cid(21): 0}}
    doc = he.evaluate_by_provenance(RAW, QUERIES, human, ["q2"])
    h = doc["headline"]
    assert h["status"] == "human_reviewed_subset" and h["queries"] == 1 and h["label_source"] == "human"
    # BM25 puts chunk 20 first: with human grades its P@1 is 1; with AI grades q2 would score 0 at rank 1
    assert h["results"]["bm25"]["aggregate"]["precision@1"] == 1.0
    assert "per_query" not in doc["ai_label_all_queries"]["results"]["bm25"]  # summaries only; no AI rows beside human ones
    assert doc["counts"]["human_graded_judgments"] == 4 and doc["groups"]["unreviewed_ai_labels"]["queries"] == 2
    assert doc["groups"]["unreviewed_ai_labels"]["label_source"] == "ai"
    assert "not a random sample" in h["caveat"]


def test_human_and_ai_labels_are_never_mixed_in_one_query():
    human = {"q2": {cid(5): 0, cid(20): 3}}
    scored_h = he.score_group(RAW, human, ["q2"])
    scored_ai = he.score_group(RAW, {q.query_id: q.grades for q in QUERIES}, ["q2"])
    assert scored_h["hybrid"]["aggregate"] != scored_ai["hybrid"]["aggregate"]
    # chunk 6 has no human grade: it is unjudged in the human view even though the AI graded it 2
    assert cid(6) not in human["q2"]
    assert scored_h["hybrid"]["per_query"]["q2"]["recall@5"] == 1.0  # the only human-relevant chunk (20) is at hybrid rank 3


def test_unanswerable_queries_are_excluded_from_metrics_but_reported():
    scored = he.score_group(RAW, {q.query_id: q.grades for q in QUERIES}, ["q1", "q2", "q3"])
    assert scored["bm25"]["queries_included"] == 2
    assert {"query_id": "q3", "reason": "no_relevant_chunks"} in scored["bm25"]["excluded"]


def test_paired_comparison_counts_and_interval():
    grades = {q.query_id: q.grades for q in QUERIES}
    scored = he.score_group(RAW, grades, ["q1", "q2"])
    rows = he.paired_comparisons(scored, metrics=("ndcg@5",))
    assert [r["comparison"] for r in rows] == ["Hybrid vs BM25", "Hybrid vs Dense", "Reranker vs Hybrid", "Filter vs Reranker"]
    rr = rows[2]
    assert rr["n_queries"] == 2 and rr["improved"] + rr["worsened"] + rr["unchanged"] == 2
    assert rr["worsened"] == 2  # both queries drop after reranking in the fixture
    assert rr["mean_diff"] < 0
    assert rows[3]["unchanged"] == 2 and rows[3]["mean_diff"] == 0.0
    assert rows[3]["excludes_zero"] is False and "no significance claim" in rows[3]["verdict"]


def test_interval_that_includes_zero_is_not_called_significant():
    a = {f"q{i}": 0.5 for i in range(6)}
    b = {f"q{i}": 0.5 + (0.2 if i % 2 else -0.2) for i in range(6)}
    bs = er.paired_bootstrap(a, b)
    assert bs["ci_low"] < 0 < bs["ci_high"] and bs["excludes_zero"] is False


def test_single_query_gets_no_interval():
    scored = he.score_group(RAW, {"q1": Q1.grades}, ["q1"])
    rows = he.paired_comparisons(scored, metrics=("mrr",))
    assert all(r["ci_low"] is None and "not enough queries" in r["verdict"] for r in rows)


def test_bootstrap_is_deterministic_and_seeded():
    a = {f"q{i}": i / 10 for i in range(8)}
    b = {f"q{i}": i / 10 + 0.05 * (i % 3) for i in range(8)}
    assert er.paired_bootstrap(a, b) == er.paired_bootstrap(a, b)
    assert er.paired_bootstrap(a, b, seed=1) != er.paired_bootstrap(a, b, seed=2)
    assert er.paired_bootstrap({}, {})["n"] == 0


# --------------------------------------------------------------------------- #
# Regression report
# --------------------------------------------------------------------------- #
CHUNKS = {cid(n): {"chunk_text": f"text of chunk {n} " * 30} for n in range(1, 40)}


def test_regression_deltas_and_ordering():
    grades = {q.query_id: q.grades for q in QUERIES}
    rows = rg.deltas(RAW, grades)
    assert [r["query_id"] for r in rows][0] in {"q1", "q2"} and len(rows) == 2  # q3 has no relevant chunk
    assert all(r["delta_ndcg@5"] <= 0 for r in rows)
    assert [r["delta_ndcg@5"] for r in rows] == sorted(r["delta_ndcg@5"] for r in rows)
    assert len(rg.regressions(rows)) == 2


def test_regression_case_contains_every_comparison_field():
    live = {"hybrid_top": [cid(n) for n in (5, 6, 20, 21, 22)], "rerank_all": {cid(5): [3, -1.5], cid(6): [4, -2.0], cid(20): [1, 4.0]}}
    case = rg.build_case("q2", Q2.question, RAW, Q2.grades, CHUNKS, live, {cid(5): "why 5"})
    for key in ("query", "relevant_chunks", "bm25_top10", "dense_top10", "hybrid_top10", "reranked_top10", "metrics", "signals"):
        assert key in case
    rel = {r["chunk_id"]: r for r in case["relevant_chunks"]}
    assert rel[cid(5)]["hybrid_rank"] == 1 and rel[cid(5)]["cross_encoder_rank"] == 3 and rel[cid(5)]["cross_encoder_score"] == -1.5
    assert rel[cid(5)]["rationale"] == "why 5"
    top = case["reranked_top10"][0]
    assert top["chunk_id"] == cid(20) and top["hybrid_rank"] == 3 and top["grade"] is None and top["score"] == 100.0
    assert case["metrics"]["delta"]["ndcg@5"] < 0 and len(case["reranked_top10"]) == 10
    s = case["signals"]
    assert s["entered_top5"] == []  # chunk 20 and 21 were already in the hybrid top 5
    assert s["relevant_in_hybrid_top5"] == [cid(5), cid(6)] and s["relevant_demoted_out_of_top5"] == []


def test_regression_signals_detect_a_demoted_relevant_chunk_and_markdown_renders():
    raw = make_raw({"bm25": {"q2": [20, 5]}, "dense": {"q2": [5, 6]}, "hybrid": {"q2": [5, 6, 20, 21, 22, 23]},
                    "hybrid_rerank": {"q2": [20, 21, 22, 23, 24, 5]}})
    case = rg.build_case("q2", Q2.question, raw, Q2.grades, CHUNKS)
    assert case["signals"]["relevant_demoted_out_of_top5"] == [cid(5), cid(6)] and case["signals"]["relevant_in_reranked_top5"] == []
    assert case["relevant_chunks"][0]["hybrid_rank"] is None  # no live data: rank unknown, not invented
    md = rg.to_markdown([case], {"q2": {"cause": "relevant_chunk_demoted", "label_or_retrieval": "retrieval", "explanation": "because"}})
    assert "## q2" in md and "relevant_chunk_demoted" in md and "not human-validated" in md and "parameters were not changed" in md


# --------------------------------------------------------------------------- #
# Unanswerable report
# --------------------------------------------------------------------------- #
def test_unanswerable_report_scores_and_missing_assessment():
    rep = un.report(RAW, QUERIES)
    assert rep["n_unanswerable"] == 1 and rep["n_assessed"] == 0
    row = rep["rows"][0]
    assert row["query_id"] == "q3" and row["top1_score"] == 100.0 and len(row["top5_scores"]) == 5 and row["assessment"] is None
    assert rep["questions_needing_relabel"] == [] and any("No rejection threshold" in c for c in rep["caveats"])
    assert any("not calibrated" in c for c in rep["caveats"])
    assert row["ai_judged_relevant_in_top5"] == 0


def test_unanswerable_assessment_flags_questions_that_have_an_answer():
    a = {"q3": {"answers_question": True, "partial_evidence": True, "genuinely_unanswerable": False, "notes": "chunk 30 answers it"}}
    rep = un.report(RAW, QUERIES, a)
    assert rep["questions_needing_relabel"] == ["q3"] and rep["partial_evidence"] == ["q3"] and rep["n_assessed"] == 1
    assert "chunk 30 answers it" in un.to_markdown(rep) and "uncalibrated" in un.to_markdown(rep)


def test_unanswerable_overlap_flag():
    scores_raw = make_raw({"hybrid_rerank": {"q1": [1, 2, 3, 4, 5], "q3": [7, 8, 9, 10, 11]}})
    scores_raw["runs"]["hybrid_rerank"]["q1"]["retrieved"] = retrieved([1, 2, 3, 4, 5], [2.0, 1, 0, -1, -2])
    scores_raw["runs"]["hybrid_rerank"]["q3"]["retrieved"] = retrieved([7, 8, 9, 10, 11], [3.0, 1, 0, -1, -2])
    assert un.report(scores_raw, (Q1, QU))["ranges_overlap"] is True
    scores_raw["runs"]["hybrid_rerank"]["q3"]["retrieved"] = retrieved([7, 8, 9, 10, 11], [-3.0, -4, -5, -6, -7])
    assert un.report(scores_raw, (Q1, QU))["ranges_overlap"] is False


# --------------------------------------------------------------------------- #
# Profiling helpers (fake backend; no model)
# --------------------------------------------------------------------------- #
class FakeInner:
    max_length, pair_special_tokens = 512, 3

    def __init__(self):
        self.t = 0.0

    def token_count(self, text):
        return len(text.split())

    def truncate_text(self, text, n):
        return " ".join(text.split()[:n])

    def score(self, pairs):
        return [float(len(d)) for _, d in pairs]

    def describe(self):
        return {"model": "fake"}


def test_timed_backend_accumulates_per_method_and_delegates():
    clock = iter(range(0, 1000, 1)).__next__
    tb = pr.TimedBackend(FakeInner(), clock=lambda: float(clock()))
    assert tb.token_count("a b c") == 3 and tb.truncate_text("a b c", 2) == "a b"
    assert list(tb.score([("q", "abcd"), ("q", "ab")])) == [4.0, 2.0]
    assert tb.calls["token_count"] == 1 and tb.calls["score"] == 1 and tb.pairs_scored == 2
    assert tb.t["token_count"] == 1.0 and tb.t["score"] == 1.0  # fake clock ticks once per read
    assert tb.max_length == 512 and tb.describe() == {"model": "fake"}
    tb.reset()
    assert tb.pairs_scored == 0 and tb.t["score"] == 0.0


def test_timed_backend_drives_the_real_reranker_unchanged():
    from src import reranker as rr
    cands = [SimpleNamespace(chunk_id=f"c{i}", chunk_text=f"word {i} " * 5, position=i, rank=i + 1) for i in range(6)]
    tb = pr.TimedBackend(FakeInner())
    run = rr.Reranker(backend_factory=lambda: tb, batch_size=4).rerank_detailed("question", cands, 3)
    assert len(run.results) == 3 and tb.calls["token_count"] == 7 and tb.calls["score"] == 2 and tb.pairs_scored == 6


def test_stage_breakdown_shares_and_other_remainder():
    rows = [{"total": 1.0, "token_count": 0.1, "truncate_text": 0.0, "score": 0.8, "score_precheck_tokenize": 0.05, "score_predict": 0.75},
            {"total": 2.0, "token_count": 0.2, "truncate_text": 0.0, "score": 1.6, "score_precheck_tokenize": 0.1, "score_predict": 1.5}]
    b = pr.stage_breakdown(rows)
    assert b["total"]["median_s"] == 1.5 and b["score"]["share_of_total"] == round(1.2 / 1.5, 4)
    assert b["other"]["median_s"] == pytest.approx(0.15) and b["score_predict"]["median_s"] == 1.125


def test_rank_agreement_duplicates_and_summaries():
    assert pr.rank_agreement(list("abcde"), list("abcde")) == {"top_k_overlap": 1.0, "identical_order": 1.0}
    assert pr.rank_agreement(list("abcde"), list("edcba")) == {"top_k_overlap": 1.0, "identical_order": 0.0}
    assert pr.rank_agreement(list("abcde"), list("vwxyz"))["top_k_overlap"] == 0.0
    d = pr.duplicate_stats([["a", "a", "b"], ["c", "d"]])
    assert d["candidates"] == 5 and d["unique_texts"] == 4 and d["duplicates"] == 1 and d["duplicate_share"] == 0.2
    assert pr.summarize([]) == {"n": 0} and pr.summarize([1.0, 3.0])["median_s"] == 2.0



def test_rerank_from_scores_matches_a_smaller_real_run_and_keeps_hybrid_order_on_ties():
    hybrid = ["a", "b", "c", "d", "e"]
    scores = {"a": [1, 0.5], "b": [2, 0.5], "c": [3, 2.0], "d": [4, 3.0], "e": [5, -1.0]}
    assert pr.rerank_from_scores(hybrid, scores, 5, 5) == ["d", "c", "a", "b", "e"]  # a before b: equal score, better hybrid rank
    assert pr.rerank_from_scores(hybrid, scores, 3, 5) == ["c", "a", "b"]  # d and e were never scored


def test_quality_by_candidate_count_reports_every_count_and_agreement():
    live = {"q1": {"hybrid_top": [cid(n) for n in (1, 2, 3, 4, 8, 9)],
                   "rerank_all": {cid(1): [4, 0.1], cid(2): [3, 0.2], cid(3): [2, 0.3], cid(4): [5, -1.0], cid(8): [6, -2.0], cid(9): [1, 5.0]}}}
    out = pr.quality_by_candidate_count(live, {"q1": Q1.grades}, counts=(6, 3))
    assert set(out) == {"6", "3"} and out["6"]["queries"] == 1
    assert out["6"]["mean_top5_overlap_with_6"] == 1.0 and out["3"]["mean_top5_overlap_with_6"] < 1.0
    assert out["3"]["ndcg@5"] > out["6"]["ndcg@5"]  # the unjudged chunk 9 only competes in the 6-candidate run
