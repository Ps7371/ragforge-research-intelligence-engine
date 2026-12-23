"""The Phase 12 orchestration on fake inputs: outputs are written, labelled by provenance, and carry the dataset identity.

No models, no network, no API; every output goes to tmp_path and the real review/progress files are not touched.
"""

import json
from pathlib import Path

import pytest

from src.evaluation import dataset as ds
from src.evaluation import pooling as pl
from src.evaluation import review as rv
from src.evaluation import run_phase12 as rp
from tests.test_phase12_analysis import DOC, QUERIES, RAW, cid


def make_inputs(human_items=None):
    dset = ds.Dataset(tuple(QUERIES), Path("evaluation_dataset_v2.jsonl"), "ab" * 32)
    chunks = {cid(n): {"arxiv_id": DOC, "chunk_index": n, "chunk_id": cid(n), "chunk_text": f"text {n} " * 20} for n in range(1, 60)}
    pool = pl.build_pool(RAW, dset.queries, 10)
    queue, _ = rv.build_queue_rows(dset.queries, pool, chunks)
    ledger = {}
    for iid, g in (human_items or {}).items():
        row = next(r for r in queue if r["item_id"] == iid)
        ledger[iid] = {**row, "human_grade": g, "review_status": "reviewed", "reviewer": "R"}
    return {"dataset": dset, "raw": RAW, "pool": pool, "queue": queue, "ledger": ledger, "chunks": chunks}


@pytest.fixture()
def patched(monkeypatch, tmp_path):
    state = {"inputs": make_inputs()}
    monkeypatch.setattr(rp, "load_inputs", lambda version="v2": state["inputs"])
    monkeypatch.setattr(rp, "ASSESS_DIR", tmp_path / "analysis")
    monkeypatch.setattr(rp, "LIVE_PATH", tmp_path / "live.json")
    monkeypatch.setattr(rp.review, "write_progress", lambda prog, path=None: (tmp_path / "progress.json").write_text(json.dumps(prog)))
    monkeypatch.setattr(rp.ver, "dataset_path", lambda v: Path("evaluation_dataset_v2.jsonl"))
    return state, tmp_path


def test_analyze_writes_every_output_with_dataset_identity(patched):
    state, tmp = patched
    out = tmp / "results"
    res = rp.analyze("v2", out)
    names = {p.name for p in out.iterdir()}
    assert {"pooling_coverage.json", "human_label_evaluation.json", "unanswerable_analysis.json", "unanswerable_analysis.md",
            "reranker_regression.json", "reranker_regression.md"} <= names
    for n in ("pooling_coverage.json", "human_label_evaluation.json", "unanswerable_analysis.json", "reranker_regression.json"):
        doc = json.loads((out / n).read_text(encoding="utf-8"))
        assert doc["dataset_version"] == "v2" and doc["dataset_sha256"] == "ab" * 32 and doc["queries"] == 3
    assert res["progress"]["status"] == "not_started"


def test_analyze_without_human_review_is_pending_not_numbers(patched):
    _, tmp = patched
    rp.analyze("v2", tmp / "r")
    doc = json.loads((tmp / "r" / "human_label_evaluation.json").read_text(encoding="utf-8"))
    assert doc["headline"]["status"] == "pending_human_validation" and "results" not in doc["headline"]
    assert doc["review_progress"]["human_reviewed_items"] == 0 and doc["counts"]["human_reviewed_queries"] == 0


def test_analyze_uses_human_grades_once_a_query_is_fully_reviewed(patched):
    state, tmp = patched
    q2_required = {r["item_id"]: 3 if r["chunk_id"] == cid(20) else 0 for r in state["inputs"]["queue"]
                   if r["query_id"] == "q2" and r["required"] == "yes"}
    state["inputs"] = make_inputs(q2_required)
    rp.analyze("v2", tmp / "r")
    doc = json.loads((tmp / "r" / "human_label_evaluation.json").read_text(encoding="utf-8"))
    assert doc["headline"]["status"] == "human_reviewed_subset" and doc["headline"]["queries"] == 1
    assert doc["review_progress"]["fully_human_reviewed_queries"] == ["q2"]
    assert doc["counts"]["human_graded_judgments"] == len(q2_required)
    # q1 stays on AI labels and is reported separately
    assert doc["groups"]["unreviewed_ai_labels"]["label_source"] == "ai"


def test_regression_report_lists_the_priority_queries_only_when_present(patched):
    _, tmp = patched
    rp.analyze("v2", tmp / "r")
    reg = json.loads((tmp / "r" / "reranker_regression.json").read_text(encoding="utf-8"))
    assert reg["cases"] == [] and reg["n_reranker_hurts_ndcg5"] == 2  # q014/q022/q002 are not in the fake dataset
    assert set(reg["hurt_query_signal_patterns"]) == {"relevant_demoted_and_nonrelevant_promoted", "relevant_demoted_only",
                                                      "nonrelevant_promoted_only", "reorder_within_relevant_only"}
    assert sum(len(v) for v in reg["hurt_query_signal_patterns"].values()) == 2


def test_outputs_containing_something_that_looks_like_a_key_are_refused(tmp_path):
    fake_key = "gsk_" + "A1b2C3d4" * 4
    with pytest.raises(RuntimeError, match="API key"):
        rp._write_json(tmp_path / "x.json", {"note": fake_key})
    with pytest.raises(RuntimeError, match="API key"):
        rp._write_text(tmp_path / "x.md", f"key {fake_key}")
    rp._write_json(tmp_path / "ok.json", {"note": "GROQ_API_KEY is the variable name"})
    assert (tmp_path / "ok.json").exists()


def test_phase12_cli_modules_never_import_an_api_sdk():
    import ast
    src = Path(__file__).resolve().parents[1] / "src" / "evaluation"
    banned = {"groq", "google", "openai", "anthropic", "requests", "httpx", "urllib3"}
    for name in ("run_phase12", "review", "pooling", "build_v2", "versioning", "human_eval", "regression", "unanswerable",
                 "profile_reranker", "run_profile"):
        tree = ast.parse((src / f"{name}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not any(m.split(".")[0] in banned for m in mods), (name, mods)
