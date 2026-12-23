"""Phase 13 Stage 5: final held-out report helpers, pre-flight checks and the recorded final results (no models, no network)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation import dataset as ds
from src.evaluation import final_report as fr
from src.evaluation import run_phase13 as rp

FINAL = rp.FINAL_DIR
HAVE_FINAL = (FINAL / "final_metrics.json").is_file()


def test_classification_counts_and_ratios():
    scores = {"a1": 3.0, "a2": 1.0, "a3": 5.0, "u1": 4.0, "u2": 0.5}
    c = fr.classification(2.0, scores, ["a1", "a2", "a3"], ["u1", "u2"])
    assert (c["answered_answerable"], c["answered_unanswerable"], c["abstained_answerable"], c["abstained_unanswerable"]) == (2, 1, 1, 1)
    assert c["answer_precision"] == pytest.approx(2 / 3, abs=1e-4) and c["answer_recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert c["abstain_precision"] == 0.5 and c["abstain_recall"] == 0.5
    never = fr.classification(None, scores, ["a1", "a2"], ["u1"])
    assert never["answered_unanswerable"] == 1 and never["abstain_precision"] is None and never["answered_question_coverage"] == 1.0


def test_latency_stats_use_the_per_question_median_of_repeats():
    class R(dict):
        pass
    raw = {"runs": {"c": {f"q{i}": {"latency_s": [0.1 * i, 0.1 * i + 0.02]} for i in range(1, 21)}}, "cold_start_s": {"c": 1.5}}
    s = fr.latency_stats(raw, "c")
    assert s["n_questions"] == 20 and s["repeats_per_question"] == 2 and s["cold_start_s"] == 1.5
    assert s["median_ms"] == pytest.approx(1050 + 10, abs=1) and s["p95_ms"] <= s["max_ms"] and s["mean_ms"] == pytest.approx(1060, abs=1)


def test_slices_flag_small_samples_and_report_bootstrap_intervals():
    pq = {f"q{i}": {m: float(i % 2) for m in fr.SLICE_METRICS} for i in range(30)}
    rows = fr.slice_rows(pq, {"big": [f"q{i}" for i in range(20)], "tiny": ["q1", "q2", "q3"], "none": ["zzz"]})
    by = {r["slice"]: r for r in rows}
    assert "none" not in by and by["tiny"]["descriptive_only"] and not by["big"]["descriptive_only"]
    assert by["big"]["n"] == 20 and by["big"]["hit_rate@1"] == 0.5 and by["big"]["hit_rate@1_ci"][0] <= 0.5 <= by["big"]["hit_rate@1_ci"][1]


def test_table_has_the_requested_columns_and_marks_unmeasured_latency():
    m = {c: {k: 0.5 for k in fr.MAIN} for c in ("bm25", "locked_pool20")}
    md = fr.table_md(m, {"locked_pool20": {"mean_ms": 1500.0, "median_ms": 1490.0, "p95_ms": 1600.0}}, ["bm25", "locked_pool20"], 56)
    assert "| Hit@1 | Hit@5 | P@5 | R@5 | MRR | nDCG@5 | nDCG@10 | MAP@10 |" in md and "not measured here" in md and "1,500 / 1,490 / 1,600" in md


def test_only_the_sanctioned_modules_touch_the_held_out_machinery():
    src = Path(__file__).resolve().parents[1] / "src"
    bad = []
    for p in src.rglob("*.py"):
        if p.name in ("sealed.py", "run_phase13.py"):
            continue
        text = p.read_text(encoding="utf-8")
        if "sealed_test" in text or "load_sealed" in text or "SEALED_DATASET" in text or "import sealed" in text or "from src.evaluation import sealed" in text:
            bad.append(p.name)
    assert bad == []


@pytest.mark.skipif(not (ds.EVAL_DIR / "sealed_test" / "seal_manifest.json").is_file(),
                    reason="the sealed held-out set is not published; this check needs the local copy")
def test_preflight_passes_and_never_reads_question_text():
    pre = rp.final_preflight(allowed_final_entries=10)
    assert pre["ok"] and pre["locked_config"]["full_hash_matches"] and pre["locked_config"]["rerank_candidates"] == 20
    assert pre["sealed_dataset_sha256"] == json.loads(rp.sealed.SEAL_MANIFEST.read_text(encoding="utf-8"))["sha256"]
    assert "question" not in json.dumps(pre).lower()


def test_final_run_refuses_to_start_if_the_preflight_fails(monkeypatch):
    monkeypatch.setattr(rp, "final_preflight", lambda allowed_final_entries=0: {"ok": False, "why": "forced"})
    with pytest.raises(rp.sealed.SealError):
        rp.final_run(pools=(20,))


@pytest.mark.skipif(not HAVE_FINAL, reason="final evaluation not run")
def test_recorded_final_results_are_consistent():
    d = json.loads((FINAL / "final_metrics.json").read_text(encoding="utf-8"))
    assert d["population"] == {"queries": 72, "answerable": 56, "unanswerable": 16}
    assert d["reproducibility"]["rerank_candidates_passed"] == {"20": [20], "50": [50], "30": [30]}
    assert d["reproducibility"]["rerun_pool50_top10_equals_stage2_frozen"] == 72
    assert d["views"]["primary"]["n_queries"]["locked_pool20"] == 56 == d["views"]["no_seed"]["n_queries"]["locked_pool20"]
    assert d["labels"]["summary"]["labels_by_layer"]["seed"] == 65 and d["labels"]["human_reviewed_labels"] == 0
    assert d["answerability"]["t036"]["original_label_answerable"] is False and d["answerability"]["t036"]["original_label_unchanged"]
    assert d["banner"] == "AI-annotated, seed-anchored evaluation; no human validation."
    man = json.loads((FINAL / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["configuration_sha256"].startswith("e1f4664c") and man["configuration_sha256"].endswith("c0f7")
    assert len(man["inputs_sha256"]["sealed_dataset"]) == 64


@pytest.mark.skipif(not HAVE_FINAL, reason="final evaluation not run")
def test_final_results_do_not_contain_credentials():
    text = "".join((FINAL / n).read_text(encoding="utf-8") for n in ("final_metrics.json", "run_manifest.json", "rankings_per_query.csv"))
    for marker in ("gsk_", "AIza", "sk-ant", "sk-proj"):
        assert marker not in text
