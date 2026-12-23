"""Evaluation data loading and Knowledge Explorer filters (real saved results are only READ; broken inputs use tmp_path)."""
from __future__ import annotations

import csv
import json
import shutil

import pytest

from dashboard import config
from dashboard.services import evaluation_service as ev
from dashboard.services import knowledge_service as ks


# ================================================================================================== evaluation service
@pytest.fixture(scope="module")
def bench():
    return ev.load_benchmark()


def test_real_results_load_without_errors(bench):
    assert bench.available and bench.errors == []
    assert bench.banner == config.EVAL_QUALIFIER
    assert bench.population == {"queries": 72, "answerable": 56, "unanswerable": 16}


def test_metrics_match_the_saved_csv_exactly(bench):
    rows = list(csv.DictReader(open(config.AGGREGATE_METRICS_PATH, encoding="utf-8")))
    sample = [r for r in rows if r["view"] == "primary" and r["config"] == "locked_pool20" and r["metric"] == "mrr"][0]
    v = bench.value("locked_pool20", "mrr")
    assert v.mean == pytest.approx(float(sample["mean"])) and v.ci_low == pytest.approx(float(sample["ci95_low"]))
    assert 0.78 < v.mean < 0.79  # the published held-out MRR (0.784)


def test_comparison_rows_cover_the_required_configurations(bench):
    rows = ev.comparison_rows(bench)
    assert [r["key"] for r in rows] == ["bm25", "dense", "hybrid", "hybrid_rerank_filter", "locked_pool20"]
    locked = rows[-1]
    assert locked["Hit@5"] == pytest.approx(0.9107, abs=1e-3) and locked["Latency mean (ms)"] == pytest.approx(1549.5, abs=1)
    assert ev.comparison_rows(bench, "no_seed")[-1]["nDCG@10"] != locked["nDCG@10"]  # the two judgment views are kept apart


def test_pool_latency_comparison_is_same_session_data(bench):
    rows = {r["Pool"]: r for r in ev.latency_pool_comparison(bench)}
    assert set(rows) == {"Pool 50", "Pool 30", "Pool 20 (locked)"}
    assert rows["Pool 20 (locked)"]["Mean (ms)"] < rows["Pool 30"]["Mean (ms)"] < rows["Pool 50"]["Mean (ms)"]
    assert rows["Pool 20 (locked)"]["Questions"] == 72


def test_findings_state_the_honest_conclusions(bench):
    tone_text = ev.findings(bench)
    text = " ".join(t for _, t in tone_text)
    assert "BM25 outperformed the locked reranked pipeline" in text
    assert "No statistically significant difference between Hybrid RRF" in text
    assert "not to improve accuracy" in text
    assert "AI-generated" in text and "not evaluated" in text


def test_findings_follow_the_data_not_fixed_wording():
    d = ev.BenchmarkData()
    d.paired = [{"view": "primary", "a": "bm25", "b": "locked_pool20", "metric": m, "mean_diff": 0.05, "ci_low": 0.01, "ci_high": 0.09, "excludes_zero": True}
                for m in ("mrr", "ndcg@10")]
    out = ev.findings(d)
    assert out[0][0] == "good" and "outperformed BM25" in out[0][1]
    d.paired = [{**r, "ci_low": -0.02, "excludes_zero": False} for r in d.paired]
    assert ev.findings(d)[0][0] == "warn"


def test_answerability_rows_and_t036_sensitivity(bench):
    rows = {r["Policy"]: r for r in ev.answerability_rows(bench)}
    assert rows["Never abstain"]["False answer"] == 1.0
    assert rows["Dev threshold: retain 90% of answerable"]["Answered questions"] == 45
    assert ev.auroc(bench) == pytest.approx(0.6105, abs=1e-3) and ev.auroc(bench, excluding_t036=True) > ev.auroc(bench)
    assert bench.answerability["t036"]["original_label_unchanged"] is True


def test_recorded_test_count_is_read_from_the_report():
    n = ev.project_test_count()
    assert n is not None and n >= 1223


def test_missing_directory_gives_errors_not_exceptions(tmp_path):
    d = ev.load_benchmark(tmp_path / "nope")
    assert not d.available and d.errors and ev.comparison_rows(d) == [] and ev.findings(d)  # still returns the static caveats


def test_corrupted_files_are_reported_and_not_fatal(tmp_path):
    (tmp_path / "aggregate_metrics.csv").write_text("config,view,metric,mean\nbm25,primary,mrr,not-a-number\n", encoding="utf-8")
    (tmp_path / "final_metrics.json").write_text("{ this is not json", encoding="utf-8")
    d = ev.load_benchmark(tmp_path)
    assert not d.available
    assert any("malformed" in e for e in d.errors) and any("final_metrics.json" in e for e in d.errors)


def test_partial_results_keep_missing_values_as_none(tmp_path):
    for name in ("aggregate_metrics.csv", "final_metrics.json"):
        shutil.copy(config.FINAL_RESULTS_DIR / name, tmp_path / name)
    rows = list(csv.DictReader(open(tmp_path / "aggregate_metrics.csv", encoding="utf-8")))
    kept = [r for r in rows if not (r["config"] == "dense" and r["metric"] == "mrr")]
    with open(tmp_path / "aggregate_metrics.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(kept)
    d = ev.load_benchmark(tmp_path)
    dense = [r for r in ev.comparison_rows(d) if r["key"] == "dense"][0]
    assert dense["MRR"] is None  # never silently zero


def test_loading_the_results_does_not_modify_them():
    before = {p.name: p.stat().st_mtime_ns for p in config.FINAL_RESULTS_DIR.glob("*") if p.is_file()}
    ev.load_benchmark()
    after = {p.name: p.stat().st_mtime_ns for p in config.FINAL_RESULTS_DIR.glob("*") if p.is_file()}
    assert before == after


# ================================================================================================== knowledge service
@pytest.fixture(scope="module")
def kb():
    return ks.load_knowledge()


def test_real_corpus_statistics(kb):
    assert len(kb.papers) == 50 and kb.total_chunks == 4161 and kb.errors == ()
    assert sum(p.chunk_count for p in kb.papers) == kb.total_chunks
    assert len(kb.categories) == 6 and sum(kb.category_counts.values()) == 50
    assert all(p.title and p.url.startswith("https://arxiv.org/abs/") for p in kb.papers)


def test_paper_filters(kb):
    assert len(ks.filter_papers(kb.papers)) == 50
    rag = ks.filter_papers(kb.papers, "", ["Retrieval-Augmented Generation"])
    assert rag and all(p.category == "Retrieval-Augmented Generation" for p in rag)
    hit = ks.filter_papers(kb.papers, "rerank")
    assert all("rerank" in (p.title + p.abstract + " ".join(p.authors)).lower() for p in hit)
    assert ks.filter_papers(kb.papers, "zzzz-not-a-word-qqq") == []
    both = ks.filter_papers(kb.papers, "retrieval", ["Machine Learning"])
    assert all(p.category == "Machine Learning" for p in both)


def test_chunks_of_a_paper_are_in_order_and_belong_to_it(kb):
    paper = max(kb.papers, key=lambda p: p.chunk_count)
    chunks = kb.chunks_of(paper.arxiv_id)
    assert len(chunks) == paper.chunk_count and [c.chunk_index for c in chunks] == sorted(c.chunk_index for c in chunks)
    assert all(c.arxiv_id == paper.arxiv_id for c in chunks)
    assert kb.chunks_of("0000.00000") == ()


def test_passage_search_requires_all_terms_and_respects_filters(kb):
    hits, total = ks.search_passages(kb, "reciprocal rank fusion", limit=5)
    assert total >= len(hits) > 0 and all("reciprocal" in c.text.lower() and "fusion" in c.text.lower() for c in hits)
    assert ks.search_passages(kb, "   ") == ([], 0)  # an empty search is not "everything"
    paper = kb.papers[0]
    some_word = kb.chunks_of(paper.arxiv_id)[0].text.split()[0]
    scoped, _ = ks.search_passages(kb, some_word, arxiv_id=paper.arxiv_id, limit=3)
    assert all(c.arxiv_id == paper.arxiv_id for c in scoped)
    assert ks.search_passages(kb, "the", categories=["Machine Learning"], limit=3)[0][0].category == "Machine Learning"


def test_malformed_chunk_lines_and_missing_metadata_are_tolerated(tmp_path):
    good = {"chunk_id": "2001.00001v1-c0000-aa", "arxiv_id": "2001.00001", "title": "T", "category": "Machine Learning", "chunk_index": 0,
            "page_start": 1, "page_end": 1, "token_count": 10, "chunk_text": "hello world"}
    (tmp_path / "chunks.jsonl").write_text(json.dumps(good) + "\n{broken\n" + json.dumps({"no_chunk_id": 1}) + "\n", encoding="utf-8")
    k = ks.load_knowledge(tmp_path / "chunks.jsonl", tmp_path / "missing.json")
    assert k.total_chunks == 1 and len(k.papers) == 1 and k.papers[0].title == "T"  # falls back to the chunk file
    assert any("malformed" in e for e in k.errors) and any("metadata" in e for e in k.errors)


def test_missing_chunk_file_gives_an_empty_corpus_with_errors(tmp_path):
    k = ks.load_knowledge(tmp_path / "none.jsonl", tmp_path / "none.json")
    assert k.total_chunks == 0 and k.papers == () and k.errors


@pytest.mark.skipif(not config.EMBEDDING_MANIFEST_PATH.is_file(),
                    reason="embeddings are not published; run `python -m src.embed_chunks` to create them")
def test_project_facts_come_from_the_manifests():
    f = ks.load_project_facts()
    assert (f["chunk_target_tokens"], f["chunk_overlap_tokens"], f["embedding_dimension"]) == (450, 50, 384)
    assert f["fusion"]["rrf_k"] == 60 and f["reranker"]["rerank_candidates"] == 20 and f["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert ks.load_project_facts(chunking_report=config.ROOT / "nope.json")["chunk_target_tokens"] is None
