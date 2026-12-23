"""Phase 13 Stage 4 command line: ``python -m src.evaluation.run_stage4 <step>``. Development set v3 only.

Steps (each saves its result before exiting and can be resumed):
    pilot     E2 pilot: MiniLM and bge-reranker-base on 12 questions, identical pools, latency and truncation recorded
    bge_full  E2 full evaluation (NOT run: the pilot hit the pre-registered latency stop rule)
    latency   E3 latency: MiniLM at pool 50/30/20 on the fixed latency subset, plus post-processing cost of every variant
    freeze    freeze all rankings, list unjudged top-10 chunks, write blind grading packets
    merge     merge independent graders into the append-only stage-4 grade layer
"""
from __future__ import annotations

import json
import os
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any

from src.evaluation import stage4 as s4

BGE_SCORES = s4.OUT_DIR / "e2_bge_scores.json"
PILOT_OUT = s4.OUT_DIR / "e2_pilot.json"
LATENCY_OUT = s4.OUT_DIR / "e3_latency.json"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(path)


def _setup() -> tuple[Any, Any, dict[str, Any], dict[str, Any], list[str]]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    dset, _, _ = s4.load_dev(False)
    by = {q.query_id: q.question for q in dset.queries}
    return dset, by, s4.load_cache(), s4.chunk_table(), s4.answerable_ids(dset)


def model_info(model: str) -> dict[str, Any]:
    from src import reranker as rr

    return rr.get_reranker(model).backend.describe()


def pilot() -> dict[str, Any]:
    dset, by, cache, table, qids = _setup()
    ids = s4.pilot_ids(qids)
    out: dict[str, Any] = {"pilot_ids": ids, "models": {}, "limit_s": s4.PILOT_LATENCY_LIMIT_S}
    scores = _load(BGE_SCORES)
    for model in (s4.MINILM, s4.BGE):
        t0 = time.perf_counter()
        info = model_info(model)
        cold = time.perf_counter() - t0
        s4.score_pool(model, ids[0], by[ids[0]], cache[ids[0]], table, 10)  # warm-up, not recorded
        rows = {}
        for q in ids:
            r = s4.score_pool(model, q, by[q], cache[q], table, s4.POOL)
            rows[q] = {k: v for k, v in r.items() if k != "scores"}
            if model == s4.BGE:
                scores[q] = r
                _save(BGE_SCORES, scores)
        secs = [v["seconds"] for v in rows.values()]
        out["models"][model] = {"info": info, "cold_start_load_s": round(cold, 2), "per_query": rows,
                                "warm_median_s": round(st.median(secs), 3), "warm_mean_s": round(st.mean(secs), 3),
                                "warm_max_s": round(max(secs), 3),
                                "truncated_pair_total": sum(v["truncated_pairs"] for v in rows.values()),
                                "queries_needing_truncate_policy": sum(v["policy"] == "truncate" for v in rows.values())}
    bge = out["models"][s4.BGE]
    mini = out["models"][s4.MINILM]
    out["slowdown_mean"] = round(bge["warm_mean_s"] / mini["warm_mean_s"], 2)
    out["within_stop_rule"] = bge["warm_median_s"] <= s4.PILOT_LATENCY_LIMIT_S
    out["estimated_full_99_queries_min"] = round(bge["warm_mean_s"] * 99 / 60, 1)
    _save(PILOT_OUT, out)
    return out


def bge_full(budget_s: float = 600.0) -> dict[str, Any]:
    """Score every answerable question not yet scored; stops cleanly after ``budget_s`` so each call is one checkpoint."""
    dset, by, cache, table, qids = _setup()
    scores = _load(BGE_SCORES)
    s4.score_pool(s4.BGE, qids[0], by[qids[0]], cache[qids[0]], table, 10)  # load + warm-up
    t0 = time.perf_counter()
    for q in qids:
        if q in scores:
            continue
        if time.perf_counter() - t0 > budget_s:
            break
        scores[q] = s4.score_pool(s4.BGE, q, by[q], cache[q], table, s4.POOL)
        _save(BGE_SCORES, scores)
    return {"scored": len(scores), "of": len(qids), "remaining": [q for q in qids if q not in scores]}


def post_processing_overhead(dset: Any, by: dict[str, str], cache: dict[str, Any], table: dict[str, Any], qids: list[str]) -> dict[str, Any]:
    """Mean milliseconds per question that each variant spends AFTER the model scores exist: ordering, blending, bibliography filter."""
    from src import context_quality as cq

    cfgs = s4.make_configs(cache, table, cq.get_default_detector())
    out = {}
    for name, f in cfgs.items():
        f(qids[0], by[qids[0]])  # warm
        t0 = time.perf_counter()
        for _ in range(3):
            for q in qids:
                f(q, by[q])
        out[name] = round((time.perf_counter() - t0) / (3 * len(qids)) * 1000, 3)
    return out


def latency() -> dict[str, Any]:
    """Fresh, same-session latency per pool depth on the fixed subset: one warm-up, then one timed run per question and depth."""
    dset, by, cache, table, qids = _setup()
    sub = s4.latency_subset(qids)
    out: dict[str, Any] = {"subset": sub, "n": len(sub), "models": {}}
    models = [s4.MINILM]  # E2 stopped at the pilot (latency stop rule), so bge pool-depth latency is not measured
    for model in models:
        s4.score_pool(model, sub[0], by[sub[0]], cache[sub[0]], table, 10)
        per = {}
        for pool in (50, 30, 20):
            secs = [s4.score_pool(model, q, by[q], cache[q], table, pool)["seconds"] for q in sub]
            per[str(pool)] = {"mean_s": round(st.mean(secs), 4), "median_s": round(st.median(secs), 4),
                              "p95_s": round(sorted(secs)[max(0, int(0.95 * len(secs)) - 1)], 4), "per_query_s": [round(s, 4) for s in secs]}
        out["models"][model] = per
        _save(LATENCY_OUT, out)
    out["post_processing_ms"] = post_processing_overhead(dset, by, cache, table, qids)
    _save(LATENCY_OUT, out)
    return out


# --------------------------------------------------------------------------- #
# Grading steps
# --------------------------------------------------------------------------- #
PILOT_RANKINGS = s4.OUT_DIR / "e2_pilot_bge_rankings_frozen.json"
UNION = s4.GRADING_DIR / "union_unjudged.json"
MERGED = s4.GRADING_DIR / "merged_grades.json"


def freeze() -> dict[str, Any]:
    """Freeze every ranking, find the unjudged top-10 chunks of all of them, write blind packets A and B. Grades come afterwards."""
    from src import context_quality as cq

    dset, by, cache, table, qids = _setup()
    _, book, _ = s4.load_dev(with_stage4_layer=False)
    det = cq.get_default_detector()
    frozen = _load(s4.OUT_DIR / "e134_minilm_rankings_frozen.json")["rankings"]
    pilot_ids = _load(PILOT_OUT)["pilot_ids"]
    bge = {q: v["scores"] for q, v in _load(BGE_SCORES).items()}
    f = s4.make_configs({q: cache[q] for q in pilot_ids}, table, det, {"bge": bge})["bge_p50"]
    pilot_rank = {"bge_p50": {q: f(q, by[q]) for q in pilot_ids}}
    if not PILOT_RANKINGS.exists():
        s4.freeze_rankings(pilot_rank, PILOT_RANKINGS)
    all_rank = {**frozen, **pilot_rank}
    unjudged = s4.unjudged_in_top10(all_rank, book)
    s4.GRADING_DIR.mkdir(parents=True, exist_ok=True)
    _save(UNION, unjudged)
    sizes = {}
    for name in ("A", "B"):
        packet = s4.build_packet({q: list(c) for q, c in unjudged.items()}, dset, table, name)
        _save(s4.GRADING_DIR / f"packet_{name}.json", packet)
        sizes[name] = sum(len(p["candidates"]) for p in packet)
    (s4.GRADING_DIR / "grading_brief.md").write_text(s4.BRIEF_SRC.read_text(encoding="utf-8"), encoding="utf-8")
    return {"queries": len(unjudged), "pairs": sum(len(v) for v in unjudged.values()), "packet_sizes": sizes}


def check(packet_path: str, grades_path: str) -> dict[str, Any]:
    packet = json.loads(Path(packet_path).read_text(encoding="utf-8"))
    grades = json.loads(Path(grades_path).read_text(encoding="utf-8"))
    problems = s4.check_grades(packet, grades)
    print("OK: every candidate graded once" if not problems else "\n".join(problems[:40]))
    return {"problems": len(problems)}


def merge(third: str | None = None) -> dict[str, Any]:
    """Merge graders A and B (and C where needed) with the pre-registered rule; write the append-only layer only when nothing is pending."""
    a = json.loads((s4.GRADING_DIR / "grades_A.json").read_text(encoding="utf-8"))
    b = json.loads((s4.GRADING_DIR / "grades_B.json").read_text(encoding="utf-8"))
    c_path = s4.GRADING_DIR / "grades_C.json"
    c = json.loads(c_path.read_text(encoding="utf-8")) if c_path.is_file() else None
    merged = s4.resolve_grades(a, b, c)
    pending = [(q, k) for q, per in merged.items() for k, r in per.items() if r["grade"] is None]
    _save(MERGED, merged)
    res: dict[str, Any] = {"pairs": sum(len(v) for v in merged.values()), "pending_third_opinion": pending}
    rules: dict[str, int] = {}
    for per in merged.values():
        for r in per.values():
            rules[r["rule"]] = rules.get(r["rule"], 0) + 1
    res["rules"] = rules
    if not pending:
        layer = {q: {k: {"grade": r["grade"], "rationale": r["rationale"], "grader_a": r["grader_a"], "grader_b": r["grader_b"],
                         "rule": r["rule"], **({"grader_c": r["grader_c"]} if "grader_c" in r else {})}
                     for k, r in per.items()} for q, per in merged.items()}
        if s4.GRADES_LAYER.exists():
            raise FileExistsError(f"{s4.GRADES_LAYER} exists: the stage-4 layer is append-only and is written once")
        _save(s4.GRADES_LAYER, layer)
        res["layer_written"] = str(s4.GRADES_LAYER)
    return res


# --------------------------------------------------------------------------- #
# Final comparison (needs the merged stage-4 grade layer)
# --------------------------------------------------------------------------- #
FINAL_JSON = s4.OUT_DIR / "stage4_results.json"
TABLE_MD = s4.OUT_DIR / "comparison_table.md"
PER_QUERY_CSV = s4.OUT_DIR / "per_query_comparison.csv"
LABELS = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid RRF", "hybrid_rerank": "Hybrid + reranker",
          "hybrid_rerank_filter": "Hybrid + reranker + filter (BASELINE)",
          "B1_rrf_1to1": "E1 B1: RRF blend 1:1", "B2_rrf_1to2": "E1 B2: RRF blend 1:2 (CE-leaning)", "B3_minmax_0.5": "E1 B3: min-max blend 0.5",
          "F1_metadata_only": "E4 F1: front-matter penalty (= F2 on dev)", "minilm_p30": "E3: rerank pool 30", "minilm_p20": "E3: rerank pool 20"}


def fm_demotions(base_rank: dict[str, Any], var_rank: dict[str, Any], book: Any, table: dict[str, Any]) -> list[str]:
    """Questions whose baseline top 3 holds a relevant front-matter chunk but the variant's top 3 holds none."""
    from src.evaluation import retrieval_metrics as rm

    g = book.grades("primary")
    out = []
    for q in base_rank:
        rel = rm.relevant_ids(g[q])
        had = [c for c in list(base_rank[q]["top10"] if isinstance(base_rank[q], dict) else base_rank[q])[:3] if c in rel and s4.is_front_matter(table[c])]
        now = [c for c in list(var_rank[q]["top10"] if isinstance(var_rank[q], dict) else var_rank[q])[:3] if c in rel and s4.is_front_matter(table[c])]
        if had and not now:
            out.append(q)
    return out


def final() -> dict[str, Any]:
    import csv
    import hashlib

    from src import context_quality as cq
    from src.evaluation import evaluate_retrieval as er

    dset, by, cache, table, qids = _setup()
    _, book, raw = s4.load_dev(with_stage4_layer=True)
    det = cq.get_default_detector()
    frozen = _load(s4.OUT_DIR / "e134_minilm_rankings_frozen.json")["rankings"]
    recomputed = s4.rank_all(s4.make_configs(cache, table, det), dset, qids)
    deterministic = json.loads(json.dumps(recomputed)) == frozen
    stored = {c: {q: list(raw["runs"][c][q]["retrieved"].chunk_ids) for q in qids} for c in er.CONFIGS}
    base = "hybrid_rerank_filter"
    same_as_stage2 = all(frozen["minilm_p50"][q]["top10"] == stored[base][q] for q in qids)
    ranks = {**stored, **{k: v for k, v in frozen.items() if k != "minilm_p50" and k != "F2_metadata_unless_overview"}}
    rep = s4.build_report(ranks, book, dset, base)
    lat = _load(LATENCY_OUT)
    post = lat["post_processing_ms"]
    mini = {p: lat["models"][s4.MINILM][str(p)]["mean_s"] * 1000 for p in (50, 30, 20)}
    hy_ms = s4.stored_latency_ms(raw, "hybrid", qids)
    latency_ms = {c: round(s4.stored_latency_ms(raw, c, qids), 1) for c in er.CONFIGS}
    pool_of = {"minilm_p30": 30, "minilm_p20": 20}
    for c in ranks:
        if c not in latency_ms:
            latency_ms[c] = round(hy_ms + mini[pool_of.get(c, 50)] + post[c if c != "F1_metadata_only" else "F1_metadata_only"], 1)
    latency_ms["baseline_fresh_composite"] = round(hy_ms + mini[50] + post["minilm_p50"], 1)
    results: dict[str, Any] = {"label": "AI-annotated, seed-anchored evaluation; no human validation.", "population": f"{len(qids)} answerable development questions (v3)", "baseline": base,
                               "deterministic_recompute_equals_frozen": deterministic, "minilm_p50_equals_stored_hybrid_rerank_filter": same_as_stage2,
                               "report": rep, "latency_ms": latency_ms, "adopt": {}, "pool": {}, "top1_profile": {}, "labels": book.summary()}
    for c in ranks:
        results["top1_profile"][c] = s4.top1_profile(ranks[c], book, table)
    for v in ("B1_rrf_1to1", "B2_rrf_1to2", "B3_minmax_0.5", "F1_metadata_only"):
        a = s4.adopt_check(v, rep["configs"][v], latency_ok=(post[v] - post["minilm_p50"]) < 5.0)
        if v.startswith("F"):
            r = rep["configs"][v]["compare"]
            dem = fm_demotions(ranks[base], ranks[v], book, table)
            a["checks"]["e4_ci_excludes_zero_ndcg5_or_mrr"] = bool((r["ndcg@5"]["ci_low"] or -1) > 0 or (r["mrr"]["ci_low"] or -1) > 0)
            a["checks"]["e4_front_matter_answers_demoted_out_of_top3_at_most_1"] = len(dem) <= 1
            a["front_matter_answers_demoted"] = dem
            a["adopt_worthy"] = all(x is True for x in a["checks"].values())
        results["adopt"][v] = a
    for v, p in pool_of.items():
        red = 1 - mini[p] / mini[50]
        results["pool"][v] = {**s4.pool_check(rep["configs"][base], rep["configs"][v], red), "latency_reduction": round(red, 3),
                              "model_ms": {"pool50": round(mini[50], 1), f"pool{p}": round(mini[p], 1)}}
    s4.OUT_DIR.mkdir(parents=True, exist_ok=True)
    _save(FINAL_JSON, results)
    # per-query export
    pq = s4.per_query_metrics(ranks, book)
    with open(PER_QUERY_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["query_id", "category", "difficulty", "config", *s4.METRICS, "top1_chunk", "top10_chunks"])
        cat = {q.query_id: (q.category, q.difficulty) for q in dset.queries}
        for c, per in pq.items():
            for q, m in sorted(per.items()):
                top = ranks[c][q]["top10"] if isinstance(ranks[c][q], dict) else ranks[c][q]
                w.writerow([q, *cat[q], c, *[m[k] for k in s4.METRICS], top[0], ";".join(top)])
    md = ["| Configuration | Hit@1 | Hit@5 | P@5 | R@5 | MRR | nDCG@5 | nDCG@10 | MAP@10 | Latency (ms/query) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in ranks:
        m = rep["configs"][c]["means"]
        md.append(f"| {LABELS.get(c, c)} | " + " | ".join(f"{m[k]:.3f}" for k in ("hit_rate@1", "hit_rate@5", "precision@5", "recall@5", "mrr", "ndcg@5", "ndcg@10", "map@10"))
                  + f" | {latency_ms[c]:,.0f} |")
    TABLE_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    results["files"] = {k: str(v) for k, v in {"results": FINAL_JSON, "table": TABLE_MD, "per_query": PER_QUERY_CSV}.items()}
    return {"deterministic": deterministic, "same_as_stage2": same_as_stage2, "adopt": {k: v["adopt_worthy"] for k, v in results["adopt"].items()},
            "pool": {k: v["meets_tolerance"] for k, v in results["pool"].items()}}


# --------------------------------------------------------------------------- #
# Lock the final configuration
# --------------------------------------------------------------------------- #
MANIFEST = s4.STAGE_DIR / "final_config_manifest.json"
SELECTED = "hybrid_rerank_filter_pool20"


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lock() -> dict[str, Any]:
    """Write the final configuration manifest once (read-only). The selection itself is recorded from ``stage4_results.json``."""
    import hashlib

    from src import bm25_retrieval as br
    from src import context_quality as cq
    from src.embed_chunks import BGE_QUERY_INSTRUCTION, DEFAULT_MODEL, EMBEDDINGS_DIR, resolve_cached_revision
    from src.evaluation import versioning as ver

    if MANIFEST.exists():
        raise FileExistsError(f"{MANIFEST} exists: the final configuration is locked")
    res = _load(FINAL_JSON)
    config = {
        "name": SELECTED,
        "description": "production pipeline of Phases 9-12 with the cross-encoder pool reduced from 50 to 20 candidates; nothing else changed",
        "bm25": {"library": "rank-bm25 BM25Okapi", "k1": br.DEFAULT_K1, "b": br.DEFAULT_B, "stemming": False, "candidates": 100},
        "dense": {"model": DEFAULT_MODEL, "revision": resolve_cached_revision(DEFAULT_MODEL), "dimensions": 384,
                  "query_instruction": BGE_QUERY_INSTRUCTION, "candidates": 100},
        "fusion": {"method": "reciprocal rank fusion", "rrf_k": s4.RRF_K},
        "reranker": {"model": s4.MINILM, "revision": "233902d25c440f23af6f7d6e94d2946bac0bee0a", "rerank_candidates": 20,
                     "score": "raw logit rounded to 4 decimals", "tie_rule": "ascending canonical position", "overlength": "error"},
        "rank_blending": None, "front_matter_adjustment": None,
        "bibliography_filter": {"enabled": True, "threshold": cq.DEFAULT_THRESHOLD, "strong_margin": cq.STRONG_MARGIN,
                                "min_chars": cq.MIN_CHARS, "filter_pool_factor": 3, "filter_pool_at_top_k_10": 20},
        "top_k_evaluated": 10,
    }
    cfg_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
    sel = res["report"]["configs"]["minilm_p20"]
    base = res["report"]["configs"][res["baseline"]]
    manifest = {
        "locked": True, "label": "AI-annotated, seed-anchored evaluation; no human validation.",
        "configuration": config, "configuration_sha256": cfg_hash,
        "dataset": {"version": "v3", "path": str(ver.dataset_path("v3")), "sha256": _sha(ver.dataset_path("v3")),
                    "population": res["population"]},
        "inputs": {"chunks_sha256": _sha(s4.ds.CHUNKS_PATH), "embeddings_dir": str(EMBEDDINGS_DIR),
                   "preregistration_sha256": _sha(s4.PREREG), "stage4_grade_layer_sha256": _sha(s4.GRADES_LAYER),
                   "frozen_rankings_sha256": _sha(s4.OUT_DIR / "e134_minilm_rankings_frozen.json"),
                   "candidate_cache_sha256": _sha(s4.CACHE_PATH)},
        "development_metrics_primary_view": {"selected": sel["means"], "baseline_pool50": base["means"],
                                             "paired_delta_vs_baseline": {k: sel["compare"][k] for k in ("hit_rate@1", "mrr", "ndcg@5", "ndcg@10")}},
        "latency_ms_per_query": {"selected": res["latency_ms"]["minilm_p20"], "baseline": res["latency_ms"]["baseline_fresh_composite"]},
        "evidence_of_quality_gain": "none claimed: pool 20 preserves quality within the pre-registered tolerance; the gain is latency",
        "not_adopted": {k: "see docs/phase13_stage4_optimization.md" for k in ("B1_rrf_1to1", "B2_rrf_1to2", "B3_minmax_0.5", "F1_metadata_only", "bge-reranker-base")},
        "downstream_note": "src/reranker.py is unchanged (default pool 50); Stage 5 must run with rerank_candidates=20 (RetrievalSettings.rerank_candidates)",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    os.chmod(MANIFEST, 0o444)
    return {"configuration_sha256": cfg_hash, "manifest": str(MANIFEST)}


def live_check(every: int = 5) -> dict[str, Any]:
    """Development questions only: the LIVE production path with rerank_candidates=20 must reproduce the frozen Stage 4 pool-20 top 10."""
    from src.evaluation import evaluate_retrieval as er

    dset, by, cache, table, qids = _setup()
    frozen = _load(s4.OUT_DIR / "e134_minilm_rankings_frozen.json")["rankings"]["minilm_p20"]
    backends = er.default_backends()
    settings = er.RetrievalSettings(rerank_candidates=20, repeats=1)
    assert settings.to_dict()["rerank_candidates"] == 20 and settings.filter_pool == 20
    seen: list[int] = []
    inner = backends.rerank
    backends.rerank = lambda q, k, c: (seen.append(c), inner(q, k, c))[1]
    sub = qids[::every]
    bad = [q for q in sub if list(er.retrieve("hybrid_rerank_filter", by[q], backends, settings).chunk_ids) != frozen[q]["top10"]]
    out = {"questions_checked": len(sub), "mismatches": bad, "candidates_passed_to_reranker": sorted(set(seen)), "reproduced": not bad and set(seen) == {20}}
    _save(s4.OUT_DIR / "live_pool20_check_dev.json", out)
    return out


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "check" and len(sys.argv) == 4:
        raise SystemExit(1 if check(sys.argv[2], sys.argv[3])["problems"] else 0)
    fn = {"pilot": pilot, "bge_full": bge_full, "latency": latency, "freeze": freeze, "merge": merge, "final": final, "lock": lock,
          "live_check": live_check}.get(step)
    if fn is None:
        raise SystemExit(__doc__)
    res = fn()
    print(json.dumps({k: v for k, v in res.items() if k not in ("models",)}, indent=1)[:2000])
