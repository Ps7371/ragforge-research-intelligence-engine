"""Phase 12 command line: dataset validation, pooled coverage, human-label evaluation, regression and unanswerable analysis,
reranker profiling. Everything except ``collect-live`` and ``profile`` runs offline from cached retrieval runs and needs no model.

    python -m src.evaluation.run_phase12 analyze        # re-compute every offline table (uses human labels when present)
    python -m src.evaluation.run_phase12 collect-live   # hybrid top-50 + cross-encoder scores for the regression queries
    python -m src.evaluation.run_phase12 profile        # reranker stage timings and experiments (CPU heavy, run on an idle machine)
    python -m src.evaluation.run_phase12 manifest       # refresh dataset_manifest.json (hashes, counts, review status)

No API is called and no key is read. Results are written to ``data/evaluation/results/v2/`` and name the exact dataset version
and SHA-256 they were computed on. The Phase 11 (v1) results are not touched.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.evaluation import dataset as ds
from src.evaluation import human_eval, pooling, regression, review, unanswerable
from src.evaluation import versioning as ver

RESULTS_V2 = ds.EVAL_DIR / "results" / "v2"
ASSESS_DIR = ds.EVAL_DIR / "analysis"
REGRESSION_QUERIES = ("q014", "q022", "q002")  # priority queries named by the Phase 12 brief
LIVE_PATH = RESULTS_V2 / "regression_live.json"
_SECRET = re.compile(r"(AIza[0-9A-Za-z_\-]{20,}|gsk_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z]{20,})")


def _write_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    if _SECRET.search(text):
        raise RuntimeError(f"refusing to write {path.name}: it contains something that looks like an API key")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _write_text(path: Path, text: str) -> None:
    if _SECRET.search(text):
        raise RuntimeError(f"refusing to write {path.name}: it contains something that looks like an API key")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _load_assessment(name: str) -> dict[str, Any]:
    p = ASSESS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def load_inputs(version: str = "v2") -> dict[str, Any]:
    dset = ds.load_dataset(ver.dataset_path(version))
    raw = pooling.load_runs(pooling.RUNS_PATH)
    queue = review.read_queue()
    ledger = review.load_ledger(queue=queue) if queue else {}
    return {"dataset": dset, "raw": raw, "pool": json.loads(pooling.POOL_PATH.read_text(encoding="utf-8")), "queue": queue,
            "ledger": ledger, "chunks": ds.load_chunk_store()}


def analyze(version: str = "v2", out_dir: Path = RESULTS_V2) -> dict[str, Any]:
    inp = load_inputs(version)
    dset, raw, queue, ledger = inp["dataset"], inp["raw"], inp["queue"], inp["ledger"]
    stamp = ver.version_stamp(version, dset)
    prog = review.progress(queue, ledger)
    human = review.human_grades_by_query(queue, ledger)
    full = prog["fully_human_reviewed_queries"]
    cov = pooling.coverage(raw, dset.queries, inp["pool"])
    evald = human_eval.evaluate_by_provenance(raw, dset.queries, human, full)
    una = unanswerable.report(raw, dset.queries, _load_assessment("unanswerable_assessment.json"))
    grades = {q.query_id: q.grades for q in dset.queries}
    rows = regression.deltas(raw, grades)
    hurt = regression.regressions(rows)
    live = json.loads(LIVE_PATH.read_text(encoding="utf-8")) if LIVE_PATH.is_file() else {}
    by_id = dset.by_id()
    cases = []
    for qid in REGRESSION_QUERIES:
        if qid in by_id:
            q = by_id[qid]
            cases.append(regression.build_case(qid, q.question, raw, grades[qid], inp["chunks"], live.get(qid),
                                               {j.chunk_id: j.rationale for j in q.judgments}))
    assess = _load_assessment("regression_assessment.json")
    patterns = {"relevant_demoted_and_nonrelevant_promoted": [], "relevant_demoted_only": [], "nonrelevant_promoted_only": [],
                "reorder_within_relevant_only": []}
    for r in hurt:  # mechanical signals for EVERY query the reranker made worse (not a cause verdict)
        q = by_id[r["query_id"]]
        s = regression.build_case(q.query_id, q.question, raw, grades[q.query_id], inp["chunks"], live.get(q.query_id))["signals"]
        d, p = bool(s["relevant_demoted_out_of_top5"]), bool(s["entered_top5_judged_not_relevant"] or s["entered_top5_unjudged"])
        patterns["relevant_demoted_and_nonrelevant_promoted" if d and p else "relevant_demoted_only" if d else
                 "nonrelevant_promoted_only" if p else "reorder_within_relevant_only"].append(q.query_id)
    reg = {**stamp, "hurt_query_signal_patterns": patterns, "label_source": "ai (not human-validated)", "n_queries_with_relevant": len(rows),
           "n_reranker_hurts_ndcg5": len(hurt), "n_reranker_helps_ndcg5": sum(r["delta_ndcg@5"] > regression.EPS for r in rows),
           "n_unchanged": sum(abs(r["delta_ndcg@5"]) <= regression.EPS for r in rows),
           "per_query_deltas": rows, "cases": cases, "assessments": assess}
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "pooling_coverage.json", {**stamp, **cov})
    _write_json(out_dir / "human_label_evaluation.json", {**stamp, **evald, "review_progress": {
        k: prog[k] for k in ("status", "queue_items", "required_items", "human_reviewed_items", "pending_items",
                              "fully_human_reviewed_queries", "partially_reviewed_queries")}})
    _write_json(out_dir / "unanswerable_analysis.json", {**stamp, **una})
    _write_text(out_dir / "unanswerable_analysis.md", unanswerable.to_markdown(una))
    _write_json(out_dir / "reranker_regression.json", reg)
    _write_text(out_dir / "reranker_regression.md", regression.to_markdown(cases, assess))
    review.write_progress(prog)
    return {"stamp": stamp, "coverage": cov["summary"], "progress": prog, "evaluation": evald, "unanswerable": una, "regression": reg}


def write_candidate_count_quality(version: str = "v2", out_dir: Path = RESULTS_V2) -> dict[str, Any]:
    """Offline: how retrieval quality (AI labels) changes if the reranker scored only the first N hybrid candidates, derived from
    the cross-encoder scores in ``regression_live.json`` (a pair's score does not depend on the other candidates)."""
    from src.evaluation import profile_reranker as prof
    dset = ds.load_dataset(ver.dataset_path(version))
    live = json.loads(LIVE_PATH.read_text(encoding="utf-8"))
    grades = {q.query_id: q.grades for q in dset.queries}
    res = {**ver.version_stamp(version, dset), "label_source": "ai (not human-validated)",
           "by_candidate_count": prof.quality_by_candidate_count(live, grades),
           "note": "derived offline from full-run cross-encoder scores; ranks 6-10 contain unjudged chunks, so @10 is a lower bound"}
    _write_json(out_dir / "candidate_count_quality.json", res)
    return res


def collect_live(version: str = "v2", qids: Sequence[str] | None = None, out: Path = LIVE_PATH) -> dict[str, Any]:  # pragma: no cover
    """Real hybrid top-50 and cross-encoder scores for every candidate (all queries unless ``qids``). The cross-encoder score of a
    pair does not depend on the other candidates, so any smaller candidate count can be derived offline from these."""
    from src import hybrid_retrieval as hy
    from src import reranker as rr
    dset = ds.load_dataset(ver.dataset_path(version))
    by_id = dset.by_id()
    live: dict[str, Any] = {}
    for qid in (qids if qids is not None else [q.query_id for q in dset.queries]):
        q = by_id[qid].question
        pool = hy.hybrid_search(q, 50)
        ranked = rr.rerank(q, pool, 50)
        live[qid] = {"hybrid_top": [c.chunk_id for c in pool],
                     "rerank_all": {r.chunk_id: [r.rank, r.rerank_score] for r in ranked}}
    _write_json(out, live)
    return live


def refresh_manifest(created: Mapping[str, str] | None = None) -> dict[str, Any]:
    queue = review.read_queue()
    prog = review.progress(queue, review.load_ledger(queue=queue) if queue else {})
    old = ver.read_manifest().get("versions", {}) if ver.MANIFEST_PATH.is_file() else {}
    created = dict(created or {})
    for v in ("v1", "v2"):
        created.setdefault(v, old.get(v, {}).get("created", "2026-12-20"))
    rv = {"v2": {"human_reviewed_judgments": prog["human_reviewed_items"], "review_status":
                 "ai_annotated_pending_human_review" if prog["human_reviewed_items"] == 0 else "partially_human_reviewed"},
          "v1": {"human_reviewed_judgments": 0, "review_status": "ai_annotated_pending_human_review"}}
    m = ver.build_manifest(created, rv)
    # The v2 review queue is a superset of the dataset's judgments; pending review is reported against the queue.
    if "v2" in m["versions"]:
        m["versions"]["v2"]["review_queue_items"] = prog["queue_items"]
        m["versions"]["v2"]["review_queue_items_pending"] = prog["pending_items"]
        m["versions"]["v2"]["review_queue_items_human_reviewed"] = prog["human_reviewed_items"]
    ver.write_manifest(m)
    return m


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("analyze", "collect-live", "profile", "manifest"))
    ap.add_argument("--dataset-version", default="v2")
    a = ap.parse_args(argv)
    if a.command == "analyze":
        res = analyze(a.dataset_version)
        print(json.dumps({"coverage": res["coverage"], "review": res["progress"]["status"],
                          "human_reviewed_items": res["progress"]["human_reviewed_items"]}, indent=2))
    elif a.command == "collect-live":
        collect_live(a.dataset_version)
        print("wrote", LIVE_PATH)
    elif a.command == "manifest":
        print(json.dumps(refresh_manifest(), indent=2)[:2000])
    else:  # pragma: no cover
        from src.evaluation import run_profile
        run_profile.main()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
