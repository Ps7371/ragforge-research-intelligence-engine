"""Phase 13 Stage 2D/2E: layered labels, benchmark metrics, abstention, raw export, independent verifier, pooling guard.

No models, no network, no API. Synthetic data lives under tmp_path; tests of the real files only read them.
"""

import csv
import inspect
import json
import re
from pathlib import Path

import pytest

from src.evaluation import benchmark as bm
from src.evaluation import dataset as ds
from src.evaluation import evaluate_retrieval as er
from src.evaluation import pooling
from src.evaluation import run_phase13 as rp
from src.evaluation import verify_export_standalone as vx
from tests.test_evaluate_retrieval import FakeBackends
from tests.test_review import cid

DOC = "2401.00001"


def judg(n, grade, source, rationale=None):
    return {"chunk_id": cid(n), "document_id": DOC, "grade": grade, "rationale": rationale or f"r{n}", "judgment_source": source,
            "chunk_text_sha256": "0" * 64}


def query(qid, judgments, answerable=True):
    rel = [j["chunk_id"] for j in judgments if j["grade"] >= 2]
    raw = {"query_id": qid, "question": f"question {qid} about topic {qid}?", "category": "Machine Learning",
           "question_type": "factual" if answerable else "unanswerable", "difficulty": "easy", "answerable": answerable,
           "unanswerable_reason": None if answerable else "not in the corpus", "reference_answer": "ref" if answerable else None,
           "expected_key_points": ["kp"] if answerable else [], "relevant_chunk_ids": rel,
           "relevant_document_ids": [DOC] if rel else [], "relevance_judgments": judgments, "annotation": {"human_reviewed": False}}
    return ds.parse_query(raw, qid)


def dataset(*queries):
    return ds.Dataset(tuple(queries), Path("synthetic.jsonl"), "f" * 64)


def run_of(per_cfg):
    """per_cfg: {config: {qid: [chunk numbers best first]}} -> run_retrieval structure (scores descend from 100)."""
    runs = {}
    for cfg, per in per_cfg.items():
        runs[cfg] = {}
        for qid, ns in per.items():
            ids = tuple(cid(n) for n in ns)
            runs[cfg][qid] = {"retrieved": er.Retrieved(ids, tuple(DOC for _ in ids), tuple(range(1, len(ids) + 1)),
                                                        tuple(100.0 - i for i in range(len(ids)))), "latency_s": [0.0], "stable": True}
    return {"settings": {"top_k": 10, "ks": [1, 3, 5, 10]}, "cold_start_s": {}, "runs": runs}


def small_world():
    q1 = query("q1", [judg(1, 3, "seed_chunk_review"), judg(2, 2, "pooled_review"), judg(3, 1, "keyword_scan_review"),
                      judg(6, 2, "seed_chunk_review")])
    q2 = query("q2", [judg(7, 3, "seed_chunk_review"), judg(8, 0, "pooled_review")])
    qu = query("q3", [judg(9, 0, "pooled_review")], answerable=False)
    extra = {"q1": {cid(1): {"grade": 1, "rationale": "blind second opinion"}, cid(4): {"grade": 0, "rationale": "off topic"},
                    cid(5): {"grade": 3, "rationale": "answers it"}},
             "q2": {cid(7): {"grade": 3, "rationale": "agrees"}, cid(10): {"grade": 1, "rationale": "related"}},
             "q3": {cid(11): {"grade": 0, "rationale": "off topic"}}}
    return dataset(q1, q2, qu), extra


# --------------------------------------------------------------------------- #
# labels
# --------------------------------------------------------------------------- #
def test_label_layers_primary_and_no_seed_views():
    d, extra = small_world()
    book = bm.LabelBook(d, extra)
    p, n = book.grades("primary")["q1"], book.grades("no_seed")["q1"]
    assert p[cid(1)] == 3 and n[cid(1)] == 1               # seed stands in primary; the blind pooled grade is used in no_seed
    assert p[cid(2)] == n[cid(2)] == 2                      # dataset pooled grade
    assert p[cid(3)] == n[cid(3)] == 1                      # keyword grade
    assert p[cid(5)] == n[cid(5)] == 3 and p[cid(4)] == n[cid(4)] == 0   # extra grades for non-seed chunks are pooled grades
    assert p[cid(6)] == 2 and cid(6) not in n               # a seed-only chunk becomes UNJUDGED (absent), never 0, without seeds
    rec = book.rec["q1"]
    assert rec[cid(1)]["seed"] == 3 and rec[cid(1)]["pooled"] == 1 and rec[cid(1)]["conflict"] == "relevance_flip"
    assert rec[cid(6)]["conflict"] is None and rec[cid(2)]["source_primary"] == "pooled" and rec[cid(6)]["source_primary"] == "seed"
    assert book.rec["q2"][cid(7)]["conflict"] == "agree"


def test_conflict_summary_and_listing():
    d, extra = small_world()
    book = bm.LabelBook(d, extra)
    s = book.summary()
    assert s["labels_by_layer"] == {"seed": 3, "pooled": 9, "keyword": 1}   # 3 dataset pooled_review + 6 grades from the extra file
    assert s["seed_labels_with_blind_second_opinion"] == 2 and s["seed_labels_without_second_opinion"] == 1
    assert s["conflicts"] == {"agree": 1, "grade_differs": 0, "relevance_flip": 1}
    assert {c["chunk_id"] for c in book.conflicts()} == {cid(1), cid(7)}


def test_grade_differs_is_not_a_flip():
    q = query("q1", [judg(1, 3, "seed_chunk_review")])
    book = bm.LabelBook(dataset(q), {"q1": {cid(1): {"grade": 2, "rationale": "x"}}})
    assert book.rec["q1"][cid(1)]["conflict"] == "grade_differs"


def test_unanswerable_with_a_relevant_pooled_grade_is_flagged_not_flipped():
    d, extra = small_world()
    extra["q3"][cid(11)] = {"grade": 2, "rationale": "looks like an answer"}
    book = bm.LabelBook(d, extra)
    assert book.summary()["possibly_answerable_unanswerable"] == ["q3"]
    assert book.queries["q3"].answerable is False


def test_human_grades_and_unknown_inputs_are_rejected():
    q = query("q1", [judg(1, 3, "human_review")])
    with pytest.raises(bm.BenchmarkError, match="human"):
        bm.LabelBook(dataset(q))
    d, extra = small_world()
    with pytest.raises(bm.BenchmarkError, match="unknown query"):
        bm.LabelBook(d, {"nope": {cid(1): {"grade": 1, "rationale": "x"}}})
    with pytest.raises(bm.BenchmarkError, match="view"):
        bm.LabelBook(d, extra).grades("secret")


def test_load_extra_grades_validates(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps({"q1": {cid(1): {"grade": 5, "rationale": "x"}}}), encoding="utf-8")
    with pytest.raises(ds.DatasetError):
        bm.load_extra_grades(p)
    p.write_text(json.dumps({"q1": {cid(1): {"grade": 2, "rationale": " "}}}), encoding="utf-8")
    with pytest.raises(bm.BenchmarkError, match="rationale"):
        bm.load_extra_grades(p)
    assert bm.load_extra_grades(tmp_path / "missing.json") == {} and bm.load_extra_grades(None) == {}


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def test_average_precision_hand_computed():
    rel = {cid(1), cid(3), cid(99)}
    ranked = [cid(1), cid(2), cid(3), cid(4)]
    assert bm.average_precision_at_k(ranked, rel, 10) == pytest.approx((1 + 2 / 3) / 3)      # normalised by min(R=3, K=10)
    assert bm.average_precision_at_k(ranked, rel, 2) == pytest.approx(1 / 2)                 # normalised by min(3, 2) = 2
    assert bm.average_precision_at_k(ranked, set(), 10) == 0.0
    assert bm.average_precision_at_k([cid(2)], rel, 10) == 0.0


def test_query_metrics_contains_every_requested_metric():
    m = bm.query_metrics([cid(1), cid(2), cid(3)], {cid(1): 3, cid(2): 0, cid(3): 2, cid(9): 1})
    assert set(bm.metric_names()) <= set(m)
    assert m["precision@1"] == 1.0 and m["recall@3"] == 1.0 and m["hit_rate@1"] == 1.0 and m["mrr"] == 1.0
    assert m["judged@10"] == 1.0 and 0 < m["map@10"] <= 1 and 0 < m["ndcg@3"] <= 1


def test_per_query_table_answerable_only_and_flags_views_without_relevant_chunks():
    d, extra = small_world()
    del extra["q2"][cid(7)]                                   # q2's only relevant chunk is a seed label with no second opinion
    book = bm.LabelBook(d, extra)
    raw = run_of({"bm25": {"q1": [1, 2, 5, 4], "q2": [7, 8], "q3": [9, 11]}})
    prim = {r["query_id"]: r for r in bm.per_query_table(raw, book, "primary")}
    nos = {r["query_id"]: r for r in bm.per_query_table(raw, book, "no_seed")}
    assert set(prim) == {"q1", "q2"}                          # the unanswerable query is not in the retrieval metrics
    assert prim["q2"]["included"] is True and nos["q2"]["included"] is False and "ndcg@5" not in nos["q2"]
    assert prim["q1"]["precision@1"] == 1.0 and nos["q1"]["precision@1"] == 0.0   # q1's seed chunk drops to grade 1 without seeds


def test_unjudged_chunks_are_not_graded_zero_and_coverage_reports_them():
    d, extra = small_world()
    book = bm.LabelBook(d, extra)
    raw = run_of({"bm25": {"q1": [1, 40, 41, 42], "q2": [7, 8], "q3": [9, 11]}})
    cov = {(r["view"], r["k"]): r for r in bm.coverage_table(raw, book)}
    assert cov[("primary", 1)]["judged_coverage"] == 1.0
    assert cov[("primary", 5)]["judged_coverage"] == pytest.approx((1 / 4 + 1 + 1) / 3)
    assert cid(40) not in book.grades("primary")["q1"]        # never silently 0


def test_aggregate_has_cis_and_counts():
    d, extra = small_world()
    book = bm.LabelBook(d, extra)
    raw = run_of({"bm25": {"q1": [1, 2], "q2": [7, 8]}, "dense": {"q1": [4, 3], "q2": [8, 7]}})
    rows = bm.per_query_table(raw, book, "primary")
    agg = {(a["config"], a["metric"]): a for a in bm.aggregate(rows)}
    assert agg[("bm25", "mrr")]["mean"] == 1.0 and agg[("dense", "mrr")]["mean"] == pytest.approx((0 + 0.5) / 2)
    assert agg[("bm25", "mrr")]["n_queries"] == 2 and agg[("bm25", "mrr")]["ci95_low"] <= 1.0 <= agg[("bm25", "mrr")]["ci95_high"]
    assert bm.bootstrap_ci([]) != bm.bootstrap_ci([1.0]) and bm.bootstrap_ci([0.5, 0.5]) == (0.5, 0.5)


# --------------------------------------------------------------------------- #
# abstention
# --------------------------------------------------------------------------- #
def abstention_world():
    a1 = query("a1", [judg(1, 3, "seed_chunk_review")])
    a2 = query("a2", [judg(2, 3, "seed_chunk_review")])
    u1 = query("u1", [judg(3, 0, "pooled_review")], answerable=False)
    u2 = query("u2", [judg(4, 0, "pooled_review")], answerable=False)
    d = dataset(a1, a2, u1, u2)
    raw = run_of({"bm25": {"a1": [1, 9], "a2": [2, 9], "u1": [3, 9], "u2": [4, 9]}})
    # scores: a1 100, a2 100 by construction; overwrite the top-1 scores to the values the test reasons about
    for qid, s in {"a1": 10.0, "a2": 9.0, "u1": 3.0, "u2": 9.5}.items():
        r = raw["runs"]["bm25"][qid]["retrieved"]
        raw["runs"]["bm25"][qid]["retrieved"] = er.Retrieved(r.chunk_ids, r.doc_ids, r.ranks, (s, s - 1), r.removed_by_filter, r.filter_applied)
    return d, raw


def test_auroc_and_never_abstain_baseline():
    assert bm.auroc([10.0, 9.0], [3.0, 9.5]) == 0.75
    assert bm.auroc([1.0], [1.0]) == 0.5 and bm.auroc([], [1.0]) is None
    d, raw = abstention_world()
    rep = bm.abstention_report(raw, bm.LabelBook(d), ["bm25"])["per_config"]["bm25"]
    never = rep["never_abstain"]["primary"]
    assert never["correct_abstention_rate"] == 0.0 and never["false_answer_rate"] == 1.0 and never["false_abstention_rate"] == 0.0
    assert never["answered_questions"] == 4 and never["unsupported_answers"] == 2     # the two unanswerable answers have no relevant chunk


def test_operating_points_and_separate_rates():
    d, raw = abstention_world()
    e = bm.abstention_report(raw, bm.LabelBook(d), ["bm25"])["per_config"]["bm25"]
    r90 = e["retain90"]["primary"]
    assert r90["tau"] == 9.0 and r90["false_abstention_rate"] == 0.0                  # keeps every answerable question
    assert r90["correct_abstention_rate"] == 0.5 and r90["false_answer_rate"] == 0.5  # u1 abstains (3.0), u2 answers (9.5)
    assert r90["unsupported_answer_rate"] == pytest.approx(1 / 3)                      # 3 answered, only u2 is unsupported
    assert e["youden"]["primary"]["tau"] == 9.0
    assert e["never_abstain"]["primary"]["tau"] is None


def test_abstention_thresholds_can_be_applied_without_recalibrating():
    d, raw = abstention_world()
    book = bm.LabelBook(d)
    th = {"bm25": {"retain90": 9.9, "youden": 9.9}}
    rep = bm.abstention_report(raw, book, ["bm25"], thresholds=th)
    assert rep["calibrated_on_this_set"] is False
    p = rep["per_config"]["bm25"]["retain90"]["primary"]
    assert p["tau"] == 9.9 and p["false_abstention_rate"] == 0.5 and p["correct_abstention_rate"] == 1.0
    frozen = bm.frozen_thresholds(bm.abstention_report(raw, book, ["bm25"]), "abc")
    assert frozen["thresholds"]["bm25"] == {"retain90": 9.0, "youden": 9.0} and "development set only" in frozen["calibrated_on"]


# --------------------------------------------------------------------------- #
# export + independent verifier
# --------------------------------------------------------------------------- #
def export(tmp_path, with_metrics=True):
    d, extra = small_world()
    inputs = {"dataset": tmp_path / "in.txt"}
    inputs["dataset"].write_text("x", encoding="utf-8")
    raw = run_of({c: {"q1": order, "q2": [7, 8, 10], "q3": [9, 11]} for c, order in
                  (("bm25", [1, 2, 5, 4, 50]),     # chunk 50 has no label in any view: it must stay UNJUDGED in the export ("dense", [4, 3, 2, 1, 5]), ("hybrid", [5, 1, 2, 3, 4]),
                   ("hybrid_rerank", [1, 5, 2, 3, 4]), ("hybrid_rerank_filter", [1, 5, 2, 3, 4]))})
    out = tmp_path / "out"
    return out, bm.export_raw(out, raw, bm.LabelBook(d, extra), with_metrics=with_metrics, label="synthetic", inputs=inputs)


def test_export_writes_every_raw_file_with_provenance_and_banner(tmp_path):
    out, man = export(tmp_path)
    for name in ("labels_long.csv", "labels_rationales.jsonl", "conflicts.csv", "retrieval_ranked_long.csv", "judged_coverage.csv",
                 "judged_coverage_per_query.csv", "per_query_metrics.csv", "aggregate_metrics.csv", "paired_comparisons.json",
                 "abstention.json", "abstention_thresholds_dev.json", "export_manifest.json", "verify_export_standalone.py"):
        assert (out / name).is_file(), name
    assert man["banner"] == "AI-annotated, seed-anchored evaluation; no human validation." and man["human_reviewed_labels"] == 0
    ranked = list(csv.DictReader(open(out / "retrieval_ranked_long.csv", encoding="utf-8")))
    assert {"query_id", "config", "rank", "chunk_id", "score", "judged_primary", "grade_primary", "source_primary", "seed_grade",
            "pooled_grade", "keyword_grade", "grade_no_seed"} <= set(ranked[0])
    unjudged = [r for r in ranked if r["judged_primary"] == "False"]
    assert unjudged and all(r["grade_primary"] == "" and r["source_primary"] == "unjudged" for r in unjudged)   # blank, not 0
    labels = list(csv.DictReader(open(out / "labels_long.csv", encoding="utf-8")))
    assert all(r["human_reviewed"] == "False" for r in labels)
    assert any(r["source_primary"] == "seed" and r["seed_grade"] == "3" and r["pooled_grade"] == "1" for r in labels)


def test_independent_verifier_agrees_and_catches_tampering(tmp_path):
    out, _ = export(tmp_path)
    assert vx.main(str(out)) == 0
    p = out / "per_query_metrics.csv"
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    rows[0]["ndcg@5"] = "0.123456"
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    assert vx.main(str(out)) == 1


def test_export_without_metrics_withholds_them(tmp_path):
    out, man = export(tmp_path, with_metrics=False)
    assert man["metrics_included"] is False and "Stage 6" in man["note"]
    for name in ("per_query_metrics.csv", "aggregate_metrics.csv", "paired_comparisons.json", "abstention.json"):
        assert not (out / name).exists(), name
    assert (out / "retrieval_ranked_long.csv").is_file() and (out / "judged_coverage.csv").is_file()


def test_merged_runs_reject_overlap_and_mismatched_settings(tmp_path):
    a, b = run_of({"bm25": {"q1": [1]}}), run_of({"bm25": {"q2": [2]}})
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(pooling.dump_runs(a)), encoding="utf-8")
    pb.write_text(json.dumps(pooling.dump_runs(b)), encoding="utf-8")
    assert set(bm.load_merged_runs([pa, pb])["runs"]["bm25"]) == {"q1", "q2"}
    with pytest.raises(bm.BenchmarkError, match="already present"):
        bm.load_merged_runs([pa, pa])
    b["settings"] = {"top_k": 5}
    pb.write_text(json.dumps(pooling.dump_runs(b)), encoding="utf-8")
    with pytest.raises(bm.BenchmarkError, match="settings differ"):
        bm.load_merged_runs([pa, pb])


# --------------------------------------------------------------------------- #
# pooling guard and sealed-metric rule
# --------------------------------------------------------------------------- #
def test_pooling_refuses_to_overwrite_the_phase12_pool(tmp_path, monkeypatch):
    fake_dir = tmp_path / "pooling"
    fake_dir.mkdir()
    (fake_dir / "pooled_candidates.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(pooling, "POOL_DIR", fake_dir)
    monkeypatch.setattr(pooling, "POOL_PATH", fake_dir / "pooled_candidates.json")
    monkeypatch.setattr(pooling, "RUNS_PATH", fake_dir / "retrieval_runs_v2.json")
    d, _ = small_world()
    with pytest.raises(pooling.PoolOverwriteError, match="Phase 12"):
        pooling.run_and_write(d, fake_dir, backends=FakeBackends().make())
    assert (fake_dir / "pooled_candidates.json").read_text(encoding="utf-8") == "{}"


def test_run_and_write_into_a_separate_directory(tmp_path):
    d, _ = small_world()
    out = tmp_path / "elsewhere"
    summary = pooling.run_and_write(d, out, backends=FakeBackends().make())
    assert (out / "retrieval_runs_v2.json").is_file() and (out / "pooled_candidates.json").is_file() and summary["queries"] == 3
    pool = json.loads((out / "pooled_candidates.json").read_text(encoding="utf-8"))
    assert pool["depth"] == 10 and set(pool["queries"]) == {"q1", "q2", "q3"}


def test_pooling_cli_requires_explicit_out_dir_with_dataset_path():
    with pytest.raises(SystemExit):
        pooling.main(["--dataset-path", "x.jsonl"])


def test_only_the_development_export_computes_metrics():
    src = inspect.getsource(rp.export_benchmark)
    assert src.count("with_metrics=True") == 1 and src.count("with_metrics=False") == 1
    assert src.index("with_metrics=True") < src.index("sealed.load_sealed") < src.index("with_metrics=False")


def test_pool_sealed_requires_a_seal(tmp_path, monkeypatch):
    from src.evaluation import sealed
    monkeypatch.setattr(sealed, "SEAL_MANIFEST", tmp_path / "no_seal_manifest.json")
    with pytest.raises(sealed.SealError, match="seal the test set"):
        rp.pool_sealed()


def test_with_extra_grades_adds_display_grades_without_replacing_any_label(tmp_path, monkeypatch):
    d, extra = small_world()
    p = tmp_path / "g.json"
    p.write_text(json.dumps(extra), encoding="utf-8")
    store = {cid(n): {"arxiv_id": DOC, "chunk_index": n, "chunk_text": f"text {n}"} for n in range(1, 13)}
    monkeypatch.setattr(ds, "load_chunk_store", lambda *a, **k: store)
    out = rp.with_extra_grades(d, p)
    g = out.by_id()["q1"].grades
    assert g[cid(1)] == 3 and g[cid(5)] == 3 and g[cid(4)] == 0           # the seed label stands; new grades are added
    assert cid(5) not in d.by_id()["q1"].grades                            # the input dataset object is not modified
    srcs = {j.chunk_id: j.judgment_source for j in out.by_id()["q1"].judgments}
    assert srcs[cid(1)] == "seed_chunk_review" and srcs[cid(5)] == "pooled_review"
    assert rp.with_extra_grades(d, tmp_path / "missing.json") is d


# --------------------------------------------------------------------------- #
# real files (read-only)
# --------------------------------------------------------------------------- #
DEV_OUT = rp.DEV_RESULTS


@pytest.mark.skipif(not (DEV_OUT / "per_query_metrics.csv").is_file(), reason="dev benchmark not exported")
def test_real_dev_export_verifies_independently_and_is_fully_judged():
    assert vx.main(str(DEV_OUT)) == 0
    man = json.loads((DEV_OUT / "export_manifest.json").read_text(encoding="utf-8"))
    assert man["metrics_included"] is True and man["human_reviewed_labels"] == 0 and man["queries"] == 120
    cov = list(csv.DictReader(open(DEV_OUT / "judged_coverage.csv", encoding="utf-8")))
    assert all(float(r["judged_coverage"]) == 1.0 for r in cov if int(r["k"]) <= 10)
    assert re.search(r"no human validation", man["banner"])


@pytest.mark.skipif(not rp.SEALED_GRADES.is_file(), reason="sealed grades not written")
def test_real_sealed_labels_cover_the_whole_pool_seed_labels_preserved_and_no_metrics_exist():
    from src.evaluation import sealed
    assert sealed.verify_seal() == []                                   # grading and export left the sealed file untouched
    pool = json.loads(rp.SEALED_POOL.read_text(encoding="utf-8"))["queries"]
    grades = bm.load_extra_grades(rp.SEALED_GRADES)
    raw_rows = [json.loads(l) for l in sealed.SEALED_DATASET.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(raw_rows) == 72 and set(pool) == {r["query_id"] for r in raw_rows} == set(grades)
    for r in raw_rows:
        seeds = {j["chunk_id"]: j["grade"] for j in r["relevance_judgments"] if j["judgment_source"] == "seed_chunk_review"}
        cands = {c["chunk_id"] for c in pool[r["query_id"]]["candidates"]}
        assert (cands | set(seeds)) == set(grades[r["query_id"]]), r["query_id"]   # every candidate and every seed chunk graded
        assert len(seeds) == len(r["relevance_judgments"])                          # the sealed file still holds only the seed labels
    assert sum(len(r["relevance_judgments"]) for r in raw_rows) == 65
    res = rp.SEALED_RESULTS
    assert not any((res / n).exists() for n in ("per_query_metrics.csv", "aggregate_metrics.csv", "paired_comparisons.json", "abstention.json"))
    man = json.loads((res / "export_manifest.json").read_text(encoding="utf-8"))
    assert man["metrics_included"] is False and man["human_reviewed_labels"] == 0
    cov = list(csv.DictReader(open(res / "judged_coverage.csv", encoding="utf-8")))
    assert cov and all(float(r["judged_coverage"]) == 1.0 for r in cov)


@pytest.mark.skipif(not rp.sealed.SEAL_MANIFEST.is_file(), reason="not sealed")
def test_live_manifests_describe_the_sealed_state_honestly():
    from src.evaluation import versioning as ver
    m = ver.read_manifest()
    assert ver.verify_manifest(m) == [] and list(m["versions"]) == ["v1", "v2", "v3"]
    assert m["versions"]["v2"]["review_queue_items"] == 1793 and all(v["human_reviewed_judgments"] == 0 for v in m["versions"].values())
    sp = json.loads(ds.EVAL_DIR.joinpath("splits_manifest.json").read_text(encoding="utf-8"))
    seal = json.loads(rp.sealed.SEAL_MANIFEST.read_text(encoding="utf-8"))
    assert sp["sealed_test"]["sha256"] == seal["sha256"] and sp["sealed_test"]["sealed_at"] == seal["sealed_at"]
    pol = sp["sealed_test"]["label_policy"]
    assert pol["banner"] == bm.BANNER and pol["seed_labels"]["in_primary_metrics"] and pol["seed_labels"]["preserved_unchanged"]
    assert pol["human_reviewed_judgments"] == 0 and pol["pooled_grades"]["sha256"] == ds.sha256_file(rp.SEALED_GRADES)
    assert sp["development"]["queries"] == 120 and sp["development"]["sha256"] == ds.sha256_file(ver.dataset_path("v3"))


@pytest.mark.skipif(not (ds.EVAL_DIR / "sealed_test" / "sealed_access_log.jsonl").is_file(),
                    reason="the sealed held-out set and its access log are not published; this check needs the local copy")
def test_every_sealed_read_in_this_phase_is_logged_with_an_allowed_purpose():
    from src.evaluation import sealed
    log = sealed.read_access_log()
    assert log and all(e["purpose"] in sealed.ALLOWED_PURPOSES and len(e["reason"]) >= 10 for e in log)
    # The final (Stage 5) evaluation has been run: exactly its documented reads exist (final-run, one crashed final-eval attempt, final-eval).
    assert sum(e["purpose"] == "stage6_final_evaluation" for e in log) <= 3


@pytest.mark.skipif(not rp.DEV_GRADES.is_file(), reason="dev depth-10 grades not written")
def test_real_dev_grades_are_complete_for_the_depth10_pool_and_keep_seed_labels():
    dset = ds.load_dataset(rp.ver.dataset_path("v3"))
    book = bm.LabelBook(dset, bm.load_extra_grades(rp.DEV_GRADES))
    pool = {}
    for p in (rp.DEV_RUNS[0].parent / "pooled_candidates.json", rp.DEV_RUNS[1].parent / "pooled_candidates.json"):
        pool.update(json.loads(p.read_text(encoding="utf-8"))["queries"])
    for q in dset.queries:
        graded = book.grades("primary")[q.query_id]
        assert all(c["chunk_id"] in graded for c in pool[q.query_id]["candidates"]), q.query_id
        for j in q.judgments:                              # every dataset label is preserved untouched in the primary view
            if j.judgment_source == "seed_chunk_review":
                assert graded[j.chunk_id] == j.grade
    assert sum(j.judgment_source == "seed_chunk_review" for q in dset.queries for j in q.judgments) == 72
