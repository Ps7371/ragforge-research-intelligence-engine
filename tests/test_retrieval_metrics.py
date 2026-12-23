"""Tests for src/evaluation/retrieval_metrics.py. Pure functions: every expected value below is worked out by hand."""

import math

import pytest

from src.evaluation import dataset as ds
from src.evaluation import retrieval_metrics as rm

REL = frozenset({"a", "b"})  # two relevant chunks
GRADES = {"a": 3, "b": 2, "c": 1, "d": 0}


# --------------------------------------------------------------------------- #
# Precision / Recall / Hit rate / reciprocal rank
# --------------------------------------------------------------------------- #
def test_perfect_ranking():
    r = ["a", "b", "x", "y", "z"]
    assert rm.precision_at_k(r, REL, 2) == 1.0
    assert rm.recall_at_k(r, REL, 2) == 1.0
    assert rm.hit_rate_at_k(r, REL, 1) == 1.0
    assert rm.reciprocal_rank(r, REL) == 1.0
    assert rm.ndcg_at_k(r, {"a": 3, "b": 3}, 2) == pytest.approx(1.0)


def test_completely_irrelevant_ranking():
    r = ["x", "y", "z"]
    assert rm.precision_at_k(r, REL, 3) == 0.0
    assert rm.recall_at_k(r, REL, 3) == 0.0
    assert rm.hit_rate_at_k(r, REL, 3) == 0.0
    assert rm.reciprocal_rank(r, REL) == 0.0
    assert rm.ndcg_at_k(r, GRADES, 3) == 0.0


def test_partial_ranking():
    r = ["x", "a", "y", "b", "z"]
    assert rm.precision_at_k(r, REL, 2) == 0.5
    assert rm.precision_at_k(r, REL, 5) == 0.4
    assert rm.recall_at_k(r, REL, 2) == 0.5
    assert rm.recall_at_k(r, REL, 4) == 1.0
    assert rm.hit_rate_at_k(r, REL, 1) == 0.0
    assert rm.hit_rate_at_k(r, REL, 2) == 1.0
    assert rm.reciprocal_rank(r, REL) == 0.5
    assert rm.reciprocal_rank(r, REL, k=1) == 0.0  # the version cut at K


def test_precision_divides_by_k_even_for_a_short_list():
    assert rm.precision_at_k(["a"], REL, 5) == pytest.approx(0.2)  # a short list is not rewarded


def test_recall_is_against_all_relevant_chunks_not_the_top_k():
    assert rm.recall_at_k(["a"], REL, 1) == 0.5  # recall@1 cannot reach 1 with two relevant chunks


def test_k_larger_than_the_list_and_k_one():
    r = ["a", "x"]
    assert rm.recall_at_k(r, REL, 50) == 0.5
    assert rm.precision_at_k(r, REL, 1) == 1.0


def test_empty_results():
    assert rm.precision_at_k([], REL, 5) == 0.0
    assert rm.recall_at_k([], REL, 5) == 0.0
    assert rm.hit_rate_at_k([], REL, 5) == 0.0
    assert rm.reciprocal_rank([], REL) == 0.0
    assert rm.ndcg_at_k([], GRADES, 5) == 0.0
    assert rm.judged_fraction_at_k([], GRADES, 5) == 1.0


def test_no_relevant_chunks_gives_zero_not_a_crash():
    assert rm.recall_at_k(["a"], frozenset(), 3) == 0.0
    assert rm.ndcg_at_k(["a", "b"], {"a": 0, "b": 0}, 2) == 0.0


# --------------------------------------------------------------------------- #
# nDCG
# --------------------------------------------------------------------------- #
def test_ndcg_matches_the_hand_computed_value():
    ranked = ["b", "a", "x", "c"]
    dcg = (2 ** 2 - 1) / math.log2(2) + (2 ** 3 - 1) / math.log2(3) + 0 + (2 ** 1 - 1) / math.log2(5)
    idcg = (2 ** 3 - 1) / math.log2(2) + (2 ** 2 - 1) / math.log2(3) + (2 ** 1 - 1) / math.log2(4)
    assert rm.ndcg_at_k(ranked, GRADES, 4) == pytest.approx(dcg / idcg)
    assert 0 < rm.ndcg_at_k(ranked, GRADES, 4) < 1


def test_ndcg_gain_is_exponential_in_the_grade():
    assert rm.dcg([3]) == 7.0 and rm.dcg([2]) == 3.0 and rm.dcg([1]) == 1.0 and rm.dcg([0]) == 0.0
    assert rm.dcg([0, 3]) == pytest.approx(7 / math.log2(3))


def test_ndcg_ideal_order_is_one_and_swapping_lowers_it():
    assert rm.ndcg_at_k(["a", "b", "c", "d"], GRADES, 4) == pytest.approx(1.0)
    assert rm.ndcg_at_k(["b", "a", "c", "d"], GRADES, 4) < 1.0


def test_ndcg_idcg_uses_all_graded_chunks_so_it_never_exceeds_one():
    # the ideal list is built from every judged chunk, including ones the ranking never returned
    assert rm.ndcg_at_k(["b"], GRADES, 3) < 1.0
    for ranking in (["a", "b", "c"], ["c", "b", "a"], ["d", "x", "a"]):
        assert 0.0 <= rm.ndcg_at_k(ranking, GRADES, 3) <= 1.0 + 1e-12


def test_ndcg_unjudged_chunks_count_as_grade_zero():
    assert rm.ndcg_at_k(["u1", "a"], GRADES, 2) == rm.ndcg_at_k(["d", "a"], GRADES, 2)


def test_ties_in_grades_do_not_change_ideal_dcg():
    g = {"a": 2, "b": 2, "c": 2}
    assert rm.ndcg_at_k(["a", "b", "c"], g, 3) == rm.ndcg_at_k(["c", "b", "a"], g, 3) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("k", [0, -1, 1.5, "3", None, True])
def test_invalid_k_is_rejected(k):
    with pytest.raises(ValueError):
        rm.precision_at_k(["a"], REL, k)
    with pytest.raises(ValueError):
        rm.ndcg_at_k(["a"], GRADES, k)


def test_duplicate_ids_in_a_ranking_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        rm.precision_at_k(["a", "a"], REL, 2)
    with pytest.raises(ValueError, match="duplicate"):
        rm.evaluate_query(["a", "b", "a"], GRADES)


@pytest.mark.parametrize("ranking", ["abc", None, [1, 2], ["a", ""], 5])
def test_malformed_rankings_are_rejected(ranking):
    with pytest.raises(ValueError):
        rm.check_ranking(ranking)


@pytest.mark.parametrize("grade", [4, -1, 1.5, "2", None, True])
def test_invalid_labels_are_rejected(grade):
    with pytest.raises(ds.DatasetError):
        rm.check_grades({"a": grade})
    with pytest.raises(ds.DatasetError):
        rm.ndcg_at_k(["a"], {"a": grade}, 1)


def test_grades_must_be_a_mapping():
    with pytest.raises(ValueError):
        rm.check_grades([("a", 1)])


def test_check_ks_sorts_dedupes_and_rejects_bad_values():
    assert rm.check_ks([10, 3, 3, 1]) == (1, 3, 10)
    for bad in ([], [0], [1, "2"], "13", None):
        with pytest.raises(ValueError):
            rm.check_ks(bad)


# --------------------------------------------------------------------------- #
# judged coverage
# --------------------------------------------------------------------------- #
def test_judged_fraction_and_condense():
    r = ["a", "u1", "d", "u2"]
    assert rm.judged_fraction_at_k(r, GRADES, 4) == 0.5
    assert rm.judged_fraction_at_k(r, GRADES, 1) == 1.0
    assert rm.condense(r, GRADES) == ["a", "d"]


# --------------------------------------------------------------------------- #
# evaluate_query / evaluate_run
# --------------------------------------------------------------------------- #
def test_evaluate_query_keys_and_values():
    m = rm.evaluate_query(["x", "a", "b"], GRADES, ks=(1, 3))
    assert m["precision@1"] == 0.0 and m["precision@3"] == pytest.approx(2 / 3, abs=1e-6)
    assert m["recall@3"] == 1.0 and m["hit_rate@1"] == 0.0 and m["hit_rate@3"] == 1.0
    assert m["mrr"] == 0.5 and m["rr@1"] == 0.0 and m["rr@3"] == 0.5
    assert m["judged@3"] == pytest.approx(2 / 3, abs=1e-6)
    assert {"ndcg@1", "ndcg@3"} <= set(m)


def test_evaluate_run_macro_average_and_exclusions():
    judgments = {"q1": {"a": 3}, "q2": {"b": 2, "c": 0}, "q3": {"z": 0}, "q4": {"w": 3}}
    run = {"q1": ["a"], "q2": ["x", "b"], "q3": ["z"], "q5": ["a"]}
    out = rm.evaluate_run(run, judgments, ks=(1, 2))
    assert out["queries_included"] == 2
    reasons = {e["query_id"]: e["reason"] for e in out["excluded"]}
    assert reasons == {"q3": "no_relevant_chunks", "q4": "not_run", "q5": "no_judgments"}
    assert out["queries_excluded"] == 3
    # macro average: q1 has P@1 = 1.0, q2 has P@1 = 0.0
    assert out["aggregate"]["precision@1"] == 0.5
    assert out["aggregate"]["mrr"] == pytest.approx((1.0 + 0.5) / 2)
    assert set(out["per_query"]) == {"q1", "q2"}


def test_macro_average_weights_every_query_equally():
    m = rm.macro_average({"q1": {"p": 1.0}, "q2": {"p": 0.0}, "q3": {"p": 0.0}})
    assert m["p"] == pytest.approx(1 / 3, abs=1e-6)


def test_macro_average_of_nothing_is_empty_not_zero():
    assert rm.macro_average({}) == {}
    out = rm.evaluate_run({}, {})
    assert out["aggregate"] == {} and out["queries_included"] == 0


def test_evaluate_run_does_not_score_a_missing_run_as_zero():
    out = rm.evaluate_run({}, {"q1": {"a": 3}})
    assert out["queries_included"] == 0
    assert out["excluded"] == [{"query_id": "q1", "reason": "not_run"}]


def test_evaluate_condensed_removes_unjudged_chunks():
    judgments = {"q1": {"a": 3, "d": 0}}
    run = {"q1": ["u1", "u2", "a"]}
    plain = rm.evaluate_run(run, judgments, ks=(1,))
    cond = rm.evaluate_condensed(run, judgments, ks=(1,))
    assert plain["aggregate"]["precision@1"] == 0.0
    assert cond["aggregate"]["precision@1"] == 1.0


def test_metrics_are_deterministic():
    run = {"q1": ["x", "a", "b", "c"]}
    judgments = {"q1": GRADES}
    assert rm.evaluate_run(run, judgments) == rm.evaluate_run(run, judgments)
