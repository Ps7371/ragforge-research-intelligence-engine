"""Tests for src/evaluation/citation_metrics.py: claim-level Citation Precision and Coverage from REVIEWED verdicts."""

import json

import pytest

from src import rag_prompt as rp
from src.evaluation import citation_metrics as cm


def source(label, chunk_id, text="text"):
    return rp.Source(label=label, context_rank=int(label[1:]), chunk_id=chunk_id, doc_id=chunk_id.split("v")[0],
                     arxiv_version="v1", title="T", category="RAG", chunk_index=1, page_start=1, page_end=1,
                     url=None, chunk_text=text, rerank_rank=1, rerank_score=1.0, hybrid_rank=1, rrf_score=0.1,
                     estimated_tokens=10)


SOURCES = [source("S1", "2401.00001v1-c0001-aaaa1111"), source("S2", "2401.00002v1-c0002-bbbb2222"),
           source("S3", "2401.00003v1-c0003-cccc3333")]

C1 = "Retrieval augmentation improves the factual accuracy of large language models [S1]."
C2 = "The reranker rescoring step reorders candidate passages using a cross encoder [S2]."
C3 = "Chunk overlap preserves context across neighbouring passages in long documents."  # no citation
C4 = "Dense retrieval embeds queries and passages into the same vector space [S9]."  # invalid label


def claims_of(answer, sources=SOURCES):
    return cm.extract_claims("q1", answer, sources)


def reviews(*rows):
    return {(q, k, lab): {"verdict": v} for q, k, lab, v in rows}


# --------------------------------------------------------------------------- #
# Claim extraction
# --------------------------------------------------------------------------- #
def test_claims_carry_valid_labels_chunk_ids_and_stable_keys():
    cl = claims_of(f"{C1} {C2}")
    assert [c.labels for c in cl] == [("S1",), ("S2",)]
    assert cl[0].source_chunk_ids == ("2401.00001v1-c0001-aaaa1111",)
    assert cl[0].key == cm.claim_key(C1) and cl[0].claim_id == "q1:c1"


def test_claim_key_ignores_case_and_whitespace():
    assert cm.claim_key("A  B\nC") == cm.claim_key("a b c")
    assert cm.claim_key("a b c") != cm.claim_key("a b d")


def test_uncited_and_invalid_label_claims_are_found():
    cl = claims_of(f"{C1} {C3} {C4}")
    by_text = {c.text: c for c in cl}
    assert by_text[C3].labels == () and by_text[C3].invalid_labels == ()
    assert by_text[C4].labels == () and by_text[C4].invalid_labels == ("S9",)


def test_abstention_and_short_text_are_not_claims():
    assert claims_of(rp.NO_ANSWER_SENTENCE) == []
    assert claims_of("") == []
    assert claims_of("Yes [S1].") == []


def test_paragraph_citation_is_inherited_and_flagged():
    answer = "Retrieval augmentation improves factual accuracy of language models in many settings. Grounding generation in retrieved passages also reduces hallucination rates considerably [S1]."
    cl = claims_of(answer)
    assert len(cl) == 2
    assert cl[0].inherited is True and cl[0].labels == ("S1",)
    assert cl[1].inherited is False


def test_multi_source_claim():
    cl = claims_of("Retrieval augmentation improves factual accuracy and reranking reorders passages [S1][S2].")
    assert cl[0].labels == ("S1", "S2")


# --------------------------------------------------------------------------- #
# Review file
# --------------------------------------------------------------------------- #
def test_review_template_has_one_blank_row_per_claim_citation_pair():
    claims = {"q1": claims_of(f"{C1} {C3}")}
    rows = cm.review_template(claims)
    assert len(rows) == 2
    assert rows[0]["citation_label"] == "S1" and rows[0]["verdict"] is None and rows[0]["claim_key"] == cm.claim_key(C1)
    assert rows[1]["citation_label"] == ""  # the uncited claim still gets a row for the reviewer to see


def write_reviews(tmp_path, rows):
    p = tmp_path / "reviews.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


def row(verdict, q="q1", key="k1", label="S1"):
    return {"query_id": q, "claim_key": key, "citation_label": label, "verdict": verdict}


def test_load_reviews_skips_unreviewed_rows(tmp_path):
    out = cm.load_reviews(write_reviews(tmp_path, [row(None), row("supported", key="k2"), row("", key="k3")]))
    assert list(out) == [("q1", "k2", "S1")]


@pytest.mark.parametrize("bad, match", [
    ([row("maybe")], "verdict must be"),
    ([{"query_id": "q1", "claim_key": "k", "verdict": "supported"}], "missing"),
    ([row("supported"), row("unsupported")], "duplicate"),
])
def test_load_reviews_rejects_malformed_rows(tmp_path, bad, match):
    with pytest.raises(cm.ReviewError, match=match):
        cm.load_reviews(write_reviews(tmp_path, bad))


def test_load_reviews_rejects_invalid_json(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(cm.ReviewError, match="invalid JSON"):
        cm.load_reviews(p)


# --------------------------------------------------------------------------- #
# Per-claim status
# --------------------------------------------------------------------------- #
def test_judge_claim_statuses():
    c1, c3, c4 = claims_of(C1)[0], claims_of(C3)[0], claims_of(C4)[0]
    assert cm.judge_claim(c1, "q1", {})["status"] == "unreviewed"
    assert cm.judge_claim(c1, "q1", reviews(("q1", c1.key, "S1", "supported")))["status"] == "supported"
    assert cm.judge_claim(c1, "q1", reviews(("q1", c1.key, "S1", "partially_supported")))["status"] == "partially_supported"
    assert cm.judge_claim(c1, "q1", reviews(("q1", c1.key, "S1", "unsupported")))["status"] == "unsupported"
    assert cm.judge_claim(c3, "q1", {})["status"] == "uncited"
    assert cm.judge_claim(c4, "q1", {})["status"] == "invalid_citation"


def test_a_multi_source_claim_is_supported_when_any_cited_source_supports_it():
    c = claims_of("Retrieval augmentation improves factual accuracy and reranking reorders passages [S1][S2].")[0]
    r = reviews(("q1", c.key, "S1", "unsupported"), ("q1", c.key, "S2", "supported"))
    j = cm.judge_claim(c, "q1", r)
    assert j["status"] == "supported" and j["label_verdicts"] == {"S1": "unsupported", "S2": "supported"}


# --------------------------------------------------------------------------- #
# Whole-answer metrics
# --------------------------------------------------------------------------- #
def full_reviews(answer, verdicts):
    out = {}
    for c, v in zip(claims_of(answer), verdicts):
        for lab in c.labels:
            out[("q1", c.key, lab)] = {"verdict": v}
    return out


def test_all_reviewed_and_supported_gives_perfect_scores():
    answer = f"{C1} {C2}"
    r = cm.evaluate_citations("q1", answer, SOURCES, full_reviews(answer, ["supported", "supported"]))
    assert r["citation_precision"]["strict_reviewed_only"] == 1.0
    assert r["citation_coverage"]["strict"] == 1.0 and r["review_complete"] is True


def test_unsupported_cited_claims_lower_precision_and_coverage():
    answer = f"{C1} {C2}"
    r = cm.evaluate_citations("q1", answer, SOURCES, full_reviews(answer, ["supported", "unsupported"]))
    assert r["citation_precision"]["strict_reviewed_only"] == 0.5
    assert r["citation_coverage"]["strict"] == 0.5
    assert r["counts"]["unsupported"] == 1


def test_uncited_claims_lower_coverage_but_not_precision():
    answer = f"{C1} {C3}"
    r = cm.evaluate_citations("q1", answer, SOURCES, full_reviews(answer, ["supported", None]))
    assert r["citation_precision"]["strict_reviewed_only"] == 1.0  # only 1 cited claim, and it is supported
    assert r["citation_coverage"]["strict"] == 0.5  # 1 of 2 claims has a supporting citation
    assert r["counts"]["uncited"] == 1


def test_partial_support_counts_only_in_the_lenient_variant():
    answer = f"{C1} {C2}"
    r = cm.evaluate_citations("q1", answer, SOURCES, full_reviews(answer, ["supported", "partially_supported"]))
    assert r["citation_precision"]["strict_reviewed_only"] == 0.5
    assert r["citation_precision"]["lenient_reviewed_only"] == 1.0


def test_missing_reviews_are_unreviewed_and_bounded_never_assumed_supported():
    r = cm.evaluate_citations("q1", f"{C1} {C2}", SOURCES, {})
    assert r["counts"]["unreviewed"] == 2 and r["review_complete"] is False
    p, c = r["citation_precision"], r["citation_coverage"]
    assert p["strict_reviewed_only"] is None and p["lower_bound"] == 0.0 and p["upper_bound"] == 1.0
    assert c["strict"] is None and c["lower_bound"] == 0.0 and c["upper_bound"] == 1.0


def test_partially_reviewed_answer_reports_bounds_around_the_reviewed_part():
    answer = f"{C1} {C2}"
    claims = claims_of(answer)
    r = cm.evaluate_citations("q1", answer, SOURCES, reviews(("q1", claims[0].key, "S1", "supported")))
    assert r["citation_precision"]["strict_reviewed_only"] == 1.0
    assert r["citation_precision"]["lower_bound"] == 0.5 and r["citation_precision"]["upper_bound"] == 1.0


def test_answer_with_no_claims_has_no_ratios_not_a_perfect_score():
    r = cm.evaluate_citations("q1", "", SOURCES, {})
    assert r["counts"]["claims"] == 0
    assert r["citation_precision"]["strict_reviewed_only"] is None and r["citation_coverage"]["lower_bound"] is None


def test_invalid_labels_are_listed_and_never_count_as_support():
    answer = f"{C1} {C4}"
    r = cm.evaluate_citations("q1", answer, SOURCES, full_reviews(answer, ["supported", None]))
    assert r["counts"]["invalid_labels_in_answer"] == ["S9"] and r["counts"]["invalid_citation_only"] == 1
    assert r["citation_coverage"]["strict"] == 0.5


def test_citations_to_irrelevant_sources_are_counted_from_the_manual_grades():
    answer = f"{C1} {C2}"
    grades = {SOURCES[0].chunk_id: 3, SOURCES[1].chunk_id: 0}
    r = cm.evaluate_citations("q1", answer, SOURCES, full_reviews(answer, ["supported", "supported"]), grades)
    assert r["counts"]["cited_to_irrelevant_source_pairs"] == 1
    assert r["claims"][1]["source_relevance"] == {"S2": "irrelevant"}
    unjudged = cm.evaluate_citations("q1", answer, SOURCES, {}, {})
    assert unjudged["counts"]["cited_to_unjudged_source_pairs"] == 2
    assert cm.evaluate_citations("q1", answer, SOURCES, {})["counts"]["cited_to_irrelevant_source_pairs"] is None


def test_multi_source_and_inheritance_are_counted():
    answer = ("Retrieval augmentation improves factual accuracy and reranking reorders passages [S1][S2]. "
              "Chunk overlap preserves context across neighbouring passages in long documents. "
              "Dense retrieval embeds queries and passages into one shared vector space [S3].")
    r = cm.evaluate_citations("q1", answer, SOURCES, {})
    assert r["counts"]["multi_source"] == 1
    assert r["counts"]["claims"] == 3


def test_the_lexical_claim_checker_is_not_the_authority(monkeypatch):
    """A claim that the lexical checker would call 'supported' stays unreviewed until a review says otherwise."""
    s = [source("S1", "2401.00001v1-c0001-aaaa1111", text=C1)]
    r = cm.evaluate_citations("q1", C1, s, {})
    assert r["claims"][0]["status"] == "unreviewed"


def test_aggregate_pools_claims_across_answers():
    a1 = cm.evaluate_citations("q1", C1, SOURCES, full_reviews(C1, ["supported"]))
    a2 = cm.evaluate_citations("q2", f"{C2} {C3}", SOURCES, {})
    agg = cm.aggregate_citations([a1, a2])
    assert agg["answers"] == 2 and agg["counts"]["claims"] == 3 and agg["counts"]["uncited"] == 1
    assert agg["counts"]["supported"] == 1 and agg["counts"]["unreviewed"] == 1
    assert agg["review_complete"] is False
    assert cm.aggregate_citations([])["citation_precision"] is None


def test_aggregate_collects_invalid_labels_with_their_query_ids():
    a = cm.evaluate_citations("q7", C4, SOURCES, {})
    assert cm.aggregate_citations([a])["counts"]["invalid_labels_in_answers"] == ["q7:S9"]
