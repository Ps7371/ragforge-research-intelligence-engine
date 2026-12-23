"""Tests for src/evaluation/context_metrics.py (manual-label context metrics; no LLM, no models)."""

from types import SimpleNamespace

import pytest

from src import context_quality as cq
from src.evaluation import context_metrics as xm
from src.evaluation.dataset import EvalQuery, Judgment

REL = frozenset({"a", "b"})


def make_query(grades, key_points=("retrieval improves factual accuracy",), answerable=True):
    js = tuple(Judgment(c, "2401.00001", g, "r", "pooled_review", "0" * 64) for c, g in grades.items())
    rel = tuple(c for c, g in grades.items() if g >= 2)
    return EvalQuery("q1", "What improves factual accuracy?", "Retrieval-Augmented Generation", "factual", "easy", answerable,
                     None if answerable else "not in corpus", "ref" if answerable else None, tuple(key_points), js, rel,
                     ("2401.00001",) if rel else ())


# --------------------------------------------------------------------------- #
# Contextual precision / recall
# --------------------------------------------------------------------------- #
def test_contextual_precision_is_average_precision_of_the_context_list():
    assert xm.contextual_precision(["a", "b", "x"], REL) == 1.0  # relevant chunks first
    assert xm.contextual_precision(["x", "a", "b"], REL) == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert xm.contextual_precision(["x", "y"], REL) == 0.0
    assert xm.contextual_precision(["a", "x", "x2", "x3"], REL) == 1.0  # only relevant hits are averaged


def test_contextual_precision_rewards_ranking_relevant_chunks_first():
    assert xm.contextual_precision(["a", "x", "b"], REL) > xm.contextual_precision(["x", "a", "b"], REL)


def test_contextual_recall():
    assert xm.contextual_recall(["a", "x"], REL) == 0.5
    assert xm.contextual_recall(["a", "b"], REL) == 1.0
    assert xm.contextual_recall([], REL) == 0.0
    assert xm.contextual_recall(["a"], frozenset()) == 0.0  # nothing to recall: defined as 0, queries are excluded upstream


def test_empty_context_is_all_zero_not_an_error():
    assert xm.contextual_precision([], REL) == 0.0
    assert xm.context_relevancy([], {"a": 3}) == {"relevancy": 0.0, "mean_grade": 0.0, "noise_share": 0.0, "unjudged_share": 0.0}


def test_duplicate_chunk_in_context_is_an_error():
    with pytest.raises(ValueError, match="duplicate"):
        xm.contextual_precision(["a", "a"], REL)


# --------------------------------------------------------------------------- #
# Context relevancy
# --------------------------------------------------------------------------- #
def test_context_relevancy_counts_grade_two_and_up_and_reports_noise_and_unjudged():
    grades = {"a": 3, "b": 2, "c": 1, "d": 0}
    r = xm.context_relevancy(["a", "c", "d", "unjudged"], grades)
    assert r["relevancy"] == 0.25  # only "a" is grade >= 2
    assert r["noise_share"] == 0.25  # only "d" is a judged grade-0 chunk
    assert r["unjudged_share"] == 0.25
    assert r["mean_grade"] == pytest.approx((3 + 1 + 0) / 3 / 3)  # mean over JUDGED chunks, scaled to 0..1


# --------------------------------------------------------------------------- #
# Key-point lexical proxy
# --------------------------------------------------------------------------- #
def test_keypoint_lexical_coverage_is_a_word_overlap_proxy():
    full = xm.keypoint_lexical_coverage(["retrieval improves factual accuracy"], ["Retrieval greatly improves the factual accuracy."])
    none = xm.keypoint_lexical_coverage(["retrieval improves factual accuracy"], ["Completely unrelated sentence about cooking."])
    assert full["coverage"] == 1.0 and none["coverage"] == 0.0
    assert full["per_key_point"][0]["covered"] is True


def test_keypoint_coverage_with_no_key_points_is_none():
    assert xm.keypoint_lexical_coverage([], ["text"])["coverage"] is None


# --------------------------------------------------------------------------- #
# evaluate_context / aggregate
# --------------------------------------------------------------------------- #
STORE = {"a": {"chunk_text": "Retrieval improves factual accuracy of generated answers."},
         "b": {"chunk_text": "Further evidence that retrieval improves factual accuracy."},
         "x": {"chunk_text": "References\n[1] Smith. A paper. 2020.\n[2] Jones. Another. 2021."}}


def test_evaluate_context_combines_labels_and_counts():
    q = make_query({"a": 3, "b": 2, "x": 0})
    m = xm.evaluate_context(q, ["a", "x"], STORE)
    assert m["contextual_recall"] == 0.5 and m["contextual_precision"] == 1.0 and m["context_hit"] == 1.0
    assert m["context_relevancy"] == 0.5 and m["context_noise_share"] == 0.5
    assert m["n_chunks"] == 2 and m["context_tokens_est"] > 0
    assert m["keypoint_lexical_coverage"] == 1.0
    assert "bibliography_chunks_in_context" not in m  # no detector given


def test_evaluate_context_counts_bibliography_chunks_with_a_detector():
    q = make_query({"a": 3, "x": 0})

    class Detector:
        def assess(self, obj):
            return SimpleNamespace(is_bibliography=obj.chunk_id == "x")

    m = xm.evaluate_context(q, ["a", "x"], STORE, Detector())
    assert m["bibliography_chunks_in_context"] == 1 and m["bibliography_chunk_ids"] == ["x"]


def test_evaluate_context_works_with_the_real_detector_on_a_reference_list():
    q = make_query({"a": 3, "x": 0})
    m = xm.evaluate_context(q, ["a", "x"], STORE, cq.BibliographyDetector())
    assert m["bibliography_chunks_in_context"] in (0, 1)  # an untrained empty detector must at least not crash


def test_evaluate_context_ignores_ids_missing_from_the_store_for_text_metrics():
    q = make_query({"a": 3})
    m = xm.evaluate_context(q, ["a", "ghost"], STORE)
    assert m["n_chunks"] == 2 and m["context_unjudged_share"] == 0.5


def test_aggregate_contexts_is_a_macro_average_and_skips_non_numeric():
    agg = xm.aggregate_contexts({"q1": {"contextual_recall": 1.0, "n_chunks": 5, "context_chunk_ids": ["a"]},
                                 "q2": {"contextual_recall": 0.0, "n_chunks": 5, "context_chunk_ids": ["b"]}})
    assert agg["contextual_recall"] == 0.5 and agg["queries"] == 2 and "n_chunks" not in agg
    assert xm.aggregate_contexts({}) == {}


def test_metric_kinds_mark_proxies_and_label_metrics_distinctly():
    assert xm.METRIC_KINDS["contextual_precision"] == "label_based"
    assert xm.METRIC_KINDS["keypoint_lexical_coverage"] == "lexical_proxy"
    assert "llm" not in " ".join(xm.METRIC_KINDS.values())
