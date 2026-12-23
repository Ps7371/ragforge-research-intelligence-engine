"""Phase 13 Stage 3: error-analysis module (development data only)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.evaluation import dataset as ds
from src.evaluation import error_analysis as ea
from src.evaluation import versioning as ver

OUT = ds.EVAL_DIR / "results" / "v3_error_analysis"
HAVE_OUT = (OUT / "summary.json").is_file() and (OUT / "per_query_error_analysis.jsonl").is_file()


def _chunk(cid, doc, idx, text, page=5, tokens=100):
    return {"chunk_id": cid, "arxiv_id": doc, "chunk_index": idx, "chunk_text": text, "page_start": page, "token_count": tokens}


def test_content_tokens_drop_stopwords_and_plurals():
    toks = ea.content_tokens("What are the training epochs?")
    assert "epoch" in toks and "the" not in toks and "what" not in toks


def test_coverage_is_fraction_of_distinct_query_terms():
    qt = ea.content_tokens("KV cache memory")
    assert ea.coverage(qt, "the kv cache stores keys") == pytest.approx(2 / 3)
    assert ea.coverage([], "anything") == 0.0


def test_binomial_tail_matches_hand_computation():
    assert ea._binom_sf(0, 5, 0.3) == pytest.approx(1.0)
    assert ea._binom_sf(5, 5, 0.5) == pytest.approx(1 / 32)
    assert ea._binom_sf(1, 2, 0.5) == pytest.approx(0.75)


def test_chunk_features_adjacency_and_front_matter():
    chunks = {"a": _chunk("a", "d1", 5, "plain prose " * 40), "b": _chunk("b", "d1", 6, "more prose " * 40),
              "c": _chunk("c", "d2", 6, "other doc " * 40), "f": _chunk("f", "d1", 0, "title abstract " * 40, page=1)}
    f = ea.ChunkFeatures(chunks)
    assert f.adjacent("a", "b") and not f.adjacent("a", "c") and not f.adjacent("a", "f")
    assert f.get("f")["front_matter"] and not f.get("a")["front_matter"]
    assert f.get("missing") == {"known": False}


def test_primary_category_priority_order():
    chunks = {"r": _chunk("r", "d", 9, "x " * 50), "n": _chunk("n", "d", 0, "y " * 50, page=1)}
    feats = ea.ChunkFeatures(chunks)
    base = {"final_failure_locus": "right_document_wrong_passage", "final_stage": "incorrect_ranking", "partial_recall_failure": False,
            "evidence_tags": [], "features": {"compound_query": False},
            "distractors_final": [{"front_matter": True, "adjacent_to_relevant": False, "same_document_as_relevant": True}]}
    rel = frozenset({"r"})
    assert ea.primary_category(base, rel, feats) == "front_matter_overview_chunk_outranks_detail"
    assert ea.primary_category({**base, "final_failure_locus": "wrong_document"}, rel, feats) == "cross_document_confusion"
    missing = {**base, "final_stage": "missing_relevant_candidates"}
    assert ea.primary_category(missing, rel, feats) == "missing_relevant_candidates"
    assert ea.primary_category({**missing, "missing_detail": "relevant_in_hybrid_top10_lost_by_reranker"}, rel, feats) == "relevant_chunk_lost_by_reranker"
    nofront = {**base, "distractors_final": [{"front_matter": False, "adjacent_to_relevant": True, "same_document_as_relevant": True}]}
    assert ea.primary_category(nofront, rel, feats) == "chunk_boundary_adjacent_confusion"
    plain = {**base, "distractors_final": [{"front_matter": False, "adjacent_to_relevant": False, "same_document_as_relevant": True}]}
    assert ea.primary_category(plain, rel, feats) == "same_document_topical_distractor"
    assert ea.primary_category({**plain, "evidence_tags": ["numerical_formula"]}, rel, feats) == "numerical_formula"


def test_module_never_touches_the_final_test_split():
    src = Path(ea.__file__).read_text(encoding="utf-8")
    assert not re.search(r"sealed_test|load_sealed|SEALED_DATASET|from src\.evaluation import[^\n]*\bsealed\b|import sealed", src)
    assert "run_phase13" not in src


@pytest.mark.skipif(not HAVE_OUT, reason="Stage 3 outputs not generated")
def test_outputs_cover_only_development_queries_and_reproduce_phase12_regression_counts():
    dev = {q.query_id for q in ds.load_dataset(ver.dataset_path("v3")).queries}
    rows = [json.loads(line) for line in (OUT / "per_query_error_analysis.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows and {r["query_id"] for r in rows} <= dev
    s = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    assert s["label"].startswith("AI-annotated, seed-anchored evaluation")
    assert s["reranker"]["effect_counts"] == {"helps": 47, "hurts": 36, "unchanged": 5}
    assert s["reranker"]["phase12_hurt_ids_reproduced_exactly"] is True
    assert s["reranker"]["candidate_generation_failures"] == []
    assert sum(s["final_stage_counts"].values()) == s["n_queries"] == len(rows)
    assert s["bibliography_filter"]["removed_chunks_that_were_relevant"] == 0
    assert all(c["configs"] for c in rows)
