"""Phase 13 Stage 4: ranking variants, grading merge, pre-registered rules (development data only, no models)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.evaluation import dataset as ds
from src.evaluation import stage4 as s4


def _rec(n=6):
    cands = [f"c{i}" for i in range(1, n + 1)]
    return {"hybrid": cands, "position": {c: 100 + i for i, c in enumerate(cands)}}


def test_pilot_ids_are_deterministic_unique_and_spread():
    ids = [f"q{i:03d}" for i in range(1, 100)]
    p = s4.pilot_ids(ids)
    assert len(p) == 12 and len(set(p)) == 12 and p == sorted(p) and p[0] == "q001" and p[-1] == "q099"
    assert p == s4.pilot_ids(list(reversed(ids)))


def test_latency_subset_is_every_fifth_sorted():
    ids = [f"q{i:03d}" for i in range(1, 21)]
    assert s4.latency_subset(ids) == ["q001", "q006", "q011", "q016"]


def test_order_by_score_ties_use_position_or_hybrid_rank():
    rec = _rec(3)
    rec["position"] = {"c1": 30, "c2": 10, "c3": 20}
    scores = {"c1": 1.0, "c2": 1.0, "c3": 1.00001}  # c3 ties with the others after rounding to 4 decimals
    assert s4.order_by_score(rec, scores, tie="position") == ["c2", "c3", "c1"]
    assert s4.order_by_score(rec, scores, tie="hybrid") == ["c1", "c2", "c3"]


def test_pool_depth_restricts_candidates_to_first_n_hybrid_ranks():
    rec = _rec(6)
    scores = {c: float(i) for i, c in enumerate(rec["hybrid"])}  # the LAST candidate scores best
    assert s4.order_by_score(rec, scores, 6)[0] == "c6"
    assert s4.order_by_score(rec, scores, 3)[0] == "c3" and len(s4.order_by_score(rec, scores, 3)) == 3


def test_rrf_blend_equal_weights_prefers_agreement_and_weight_two_leans_to_cross_encoder():
    rec = _rec(4)
    ce = {"c1": 0.0, "c2": 3.0, "c3": 2.0, "c4": 1.0}  # CE order: c2, c3, c4, c1
    b1 = s4.order_by_score(rec, s4.blend_scores("B1_rrf_1to1", rec, ce, 4), 4, tie="hybrid")
    b2 = s4.order_by_score(rec, s4.blend_scores("B2_rrf_1to2", rec, ce, 4), 4, tie="hybrid")
    assert b1[0] == "c2" and b2[0] == "c2"
    assert b1.index("c1") < b2.index("c1")  # more CE weight pushes the CE-worst candidate down
    x = s4.blend_scores("B1_rrf_1to1", rec, ce, 4)
    assert x["c1"] == pytest.approx(1 / 61 + 1 / 64) and x["c2"] == pytest.approx(1 / 62 + 1 / 61)


def test_minmax_blend_is_bounded_and_handles_constant_scores():
    rec = _rec(3)
    flat = s4.blend_scores("B3_minmax_0.5", rec, {"c1": 2.0, "c2": 2.0, "c3": 2.0}, 3)
    assert all(0.0 <= v <= 1.0 for v in flat.values())
    mixed = s4.blend_scores("B3_minmax_0.5", rec, {"c1": 0.0, "c2": 5.0, "c3": 1.0}, 3)
    assert max(mixed.values()) <= 1.0 and min(mixed.values()) >= 0.0


def test_front_matter_penalty_hits_only_front_matter_and_f2_skips_overview_questions():
    table = {"c1": {"page_start": 1, "chunk_index": 9}, "c2": {"page_start": 7, "chunk_index": 40},
             "c3": {"page_start": 5, "chunk_index": 1}, "c4": {"page_start": 5, "chunk_index": 30}}
    rec = {"hybrid": ["c1", "c2", "c3", "c4"], "position": {c: i for i, c in enumerate(["c1", "c2", "c3", "c4"])}}
    ce = {c: 2.0 for c in rec["hybrid"]}
    f1 = s4.front_matter_scores("F1_metadata_only", rec, ce, "What is the learning rate?", table)
    assert f1 == {"c1": 1.0, "c2": 2.0, "c3": 1.0, "c4": 2.0}
    assert s4.front_matter_scores("F2_metadata_unless_overview", rec, ce, "Give an overview of the method", table) == ce
    assert s4.front_matter_scores("F2_metadata_unless_overview", rec, ce, "What is the learning rate?", table) == f1
    with pytest.raises(ValueError):
        s4.front_matter_scores("F9", rec, ce, "q", table)


def test_resolve_grades_follows_the_preregistered_rule():
    def g(x):
        return {"grade": x, "rationale": f"r{x}"}
    a = {"q": {"agree": g(2), "near": g(3), "flip": g(1), "far": g(0), "low": g(0)}}
    b = {"q": {"agree": g(2), "near": g(2), "flip": g(2), "far": g(2), "low": g(1)}}
    out = s4.resolve_grades(a, b)["q"]
    assert out["agree"]["grade"] == 2 and out["agree"]["rule"] == "agree"
    assert out["near"]["grade"] == 2 and out["near"]["rule"] == "one_apart_same_side_lower"
    assert out["low"]["grade"] == 0
    assert out["flip"]["grade"] is None and out["flip"]["rule"] == "pending_third_opinion"
    assert out["far"]["grade"] is None
    c = {"q": {"flip": g(1), "far": g(1)}}
    done = s4.resolve_grades(a, b, c)["q"]
    assert done["flip"]["grade"] == 1 and done["flip"]["rule"] == "median_of_three"
    assert done["far"]["grade"] == 1


def test_check_grades_reports_missing_extra_and_bad_items():
    packet = [{"query_id": "q1", "candidates": [{"chunk_id": "a"}, {"chunk_id": "b"}]}]
    ok = {"q1": {"a": {"grade": 1, "rationale": "x"}, "b": {"grade": 3, "rationale": "y"}}}
    assert s4.check_grades(packet, ok) == []
    bad = {"q1": {"a": {"grade": 4, "rationale": "x"}, "z": {"grade": 1, "rationale": "x"}}}
    problems = " ".join(s4.check_grades(packet, bad))
    assert "missing q1/b" in problems and "extra q1/z" in problems and "bad q1/a" in problems


def test_layers_must_be_disjoint_and_frozen_rankings_are_never_overwritten(tmp_path):
    p = tmp_path / "r.json"
    s4.freeze_rankings({"cfg": {"q": {"top10": ["a"]}}}, p)
    with pytest.raises(FileExistsError):
        s4.freeze_rankings({}, p)


def _rep(**kw):
    base = {"compare": {"ndcg@10": {"ci_low": 0.01, "mean_diff": 0.02}, "mrr": {"ci_low": -0.01, "mean_diff": 0.01},
                        "ndcg@5": {"mean_diff": 0.02}},
            "top1": {"gains": 6, "losses": 2, "net": 4}, "by_category": {"c": {"n": 10, "delta": 0.0}},
            "means": {"judged@10": 1.0}, "half_delta_ndcg@5": [0.01, 0.03], "no_seed_delta_ndcg@5": 0.02,
            "seed_signs_ndcg@5": [0.02, 0.02, 0.02]}
    base.update(kw)
    return base


def test_adopt_rule_requires_every_preregistered_condition():
    assert s4.adopt_check("v", _rep(), latency_ok=True)["adopt_worthy"] is True
    assert s4.adopt_check("v", _rep(), latency_ok=None)["adopt_worthy"] is False          # latency not yet measured
    assert s4.adopt_check("v", _rep(top1={"gains": 4, "losses": 2, "net": 2}), True)["adopt_worthy"] is False
    assert s4.adopt_check("v", _rep(means={"judged@10": 0.98}), True)["adopt_worthy"] is False
    assert s4.adopt_check("v", _rep(by_category={"c": {"n": 8, "delta": -0.06}}), True)["adopt_worthy"] is False
    assert s4.adopt_check("v", _rep(by_category={"c": {"n": 3, "delta": -0.2}}), True)["adopt_worthy"] is True  # too few to count
    assert s4.adopt_check("v", _rep(half_delta_ndcg=None, **{"half_delta_ndcg@5": [0.05, -0.01]}), True)["adopt_worthy"] is False
    no_ci = _rep(compare={"ndcg@10": {"ci_low": -0.01, "mean_diff": 0.02}, "mrr": {"ci_low": -0.02, "mean_diff": 0.01},
                          "ndcg@5": {"mean_diff": 0.02}})
    assert s4.adopt_check("v", no_ci, True)["adopt_worthy"] is False


def test_module_has_no_reference_to_the_held_out_test_set():
    for name in ("stage4.py", "run_stage4.py"):
        text = (Path(__file__).resolve().parents[1] / "src" / "evaluation" / name).read_text(encoding="utf-8").lower()
        assert "sealed" not in text and "load_sealed" not in text


def test_preregistration_exists_and_names_every_variant():
    pre = json.loads(s4.PREREG.read_text(encoding="utf-8"))
    assert set(pre["experiments"]["E1_rank_blend"]["variants"]) == {"B1_rrf_1to1", "B2_rrf_1to2", "B3_minmax_0.5"}
    assert set(pre["experiments"]["E4_front_matter_adjustment"]["variants"]) == {"F1_metadata_only", "F2_metadata_unless_overview"}
    assert pre["experiments"]["E2_alternative_cross_encoder"]["model"] == s4.BGE
    assert tuple(pre["experiments"]["E4_front_matter_adjustment"]["overview_terms"]) == s4.OVERVIEW_TERMS


@pytest.mark.skipif(not s4.CACHE_PATH.is_file(), reason="stage-4 candidate cache not built")
def test_cached_scores_reproduce_the_stored_baseline_rankings_for_all_answerable_questions():
    from src import context_quality as cq

    dset, _, raw = s4.load_dev(False)
    rep = s4.verify_baseline(s4.load_cache(), raw, s4.chunk_table(), cq.get_default_detector(), dset)
    assert rep["queries"] == 99 and rep["reproduced"], rep


@pytest.mark.skipif(not s4.GRADES_LAYER.is_file(), reason="stage-4 grade layer not written")
def test_stage4_grade_layer_is_disjoint_valid_and_leaves_original_labels_alone():
    base = s4.bm.load_extra_grades(s4.DEV_GRADES)
    layer = s4.bm.load_extra_grades(s4.GRADES_LAYER)
    assert layer and all(g["grade"] in ds.GRADES for per in layer.values() for g in per.values())
    assert not any(c in base.get(q, {}) for q, per in layer.items() for c in per)
    dset, book, _ = s4.load_dev(True)
    seed_only = s4.bm.LabelBook(dset, base)
    for q, per in seed_only.rec.items():          # every earlier grade is unchanged by the extra layer
        for c, r in per.items():
            assert book.rec[q][c]["grade_primary"] == r["grade_primary"]


@pytest.mark.skipif(not (Path(s4.STAGE_DIR / "final_config_manifest.json")).is_file(), reason="final configuration not locked")
def test_locked_manifest_hash_matches_its_configuration_and_dataset():
    import hashlib

    from src.evaluation import versioning as ver

    m = json.loads((s4.STAGE_DIR / "final_config_manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(json.dumps(m["configuration"], sort_keys=True).encode()).hexdigest() == m["configuration_sha256"]
    assert m["dataset"]["sha256"] == hashlib.sha256(ver.dataset_path("v3").read_bytes()).hexdigest()
    assert m["configuration"]["reranker"]["rerank_candidates"] == 20 and m["configuration"]["rank_blending"] is None
