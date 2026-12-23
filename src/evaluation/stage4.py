"""Phase 13 Stage 4: retrieval optimisation experiments on the DEVELOPMENT set v3 only.

Label for every number produced here: AI-annotated, seed-anchored evaluation; no human validation.

What this module does
---------------------
* ``build_cache``: for the 99 answerable development questions, the production hybrid top-50 candidates and the
  MiniLM cross-encoder score of every candidate. Questions q001-q104 come from the Phase 12 live dump; the newer ones are
  computed with the existing local models (no download, no new corpus embeddings).
* Pure ranking functions over those cached scores: the baseline, rank/score blends (E1), pool depth (E3) and a
  front-matter adjustment (E4). They never call a model, so a variant is a deterministic function of the cache.
* ``evaluate``: metrics through ``benchmark.LabelBook`` (same path as Stage 2), paired bootstrap, adopt-worthy checks.

The variants, thresholds and decision rules are fixed in ``data/evaluation/stage4/preregistration.json`` before any result.
Nothing here reads the held-out test set; the module has no reference to it.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

from src.evaluation import benchmark as bm
from src.evaluation import dataset as ds
from src.evaluation import evaluate_retrieval as er
from src.evaluation import retrieval_metrics as rm
from src.evaluation import versioning as ver

STAGE_DIR = ds.EVAL_DIR / "stage4"
PREREG = STAGE_DIR / "preregistration.json"
GRADES_LAYER = STAGE_DIR / "ai_stage4_grades_v3.json"          # append-only separate AI layer (new candidates only)
OUT_DIR = ds.EVAL_DIR / "results" / "stage4"
CACHE_PATH = OUT_DIR / "candidate_cache.json"
LIVE_DUMP = ds.EVAL_DIR / "results" / "v2" / "regression_live.json"
DEV_RUNS = (ds.EVAL_DIR / "pooling" / "retrieval_runs_v2.json", ds.EVAL_DIR / "pooling" / "v3_dev" / "retrieval_runs_v2.json")
DEV_GRADES = ds.EVAL_DIR / "pooling" / "ai_pooled_grades_v3_depth10.json"

MINILM = "cross-encoder/ms-marco-MiniLM-L-6-v2"
POOL = 50
FILTER_POOL_MAX = 30
TOP_K = 10
RRF_K = 60
FRONT_PENALTY = 1.0
SCORE_DECIMALS = 4
OVERVIEW_TERMS = ("overview", "summar", "main contribution", "contributions", "abstract", "what is the paper about",
                  "what does the paper", "goal of the paper", "paper's goal", "paper's main", "this paper")
METRICS = ("hit_rate@1", "hit_rate@3", "hit_rate@5", "precision@5", "recall@5", "mrr", "ndcg@5", "ndcg@10", "map@10", "judged@10")
HEADLINE = ("hit_rate@1", "hit_rate@5", "precision@5", "recall@5", "mrr", "ndcg@5", "ndcg@10", "map@10")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_layers() -> dict[str, dict[str, dict[str, Any]]]:
    """Existing AI pooled grades plus the Stage 4 layer. The layers must be disjoint (a new grade never replaces an old one)."""
    base = bm.load_extra_grades(DEV_GRADES)
    new = bm.load_extra_grades(GRADES_LAYER)
    merged = {q: dict(per) for q, per in base.items()}
    for qid, per in new.items():
        for cid, g in per.items():
            if cid in merged.get(qid, {}):
                raise bm.BenchmarkError(f"stage-4 grade for {qid}/{cid} would replace an existing pooled grade")
            merged.setdefault(qid, {})[cid] = g
    return merged


def load_dev(with_stage4_layer: bool = True) -> tuple[ds.Dataset, bm.LabelBook, dict[str, Any]]:
    dset = ds.load_dataset(ver.dataset_path("v3"))
    extra = load_layers() if with_stage4_layer else bm.load_extra_grades(DEV_GRADES)
    return dset, bm.LabelBook(dset, extra), bm.load_merged_runs(DEV_RUNS)


def chunk_table() -> dict[str, dict[str, Any]]:
    """chunk_id -> canonical record plus ``position`` (its line number in the canonical chunk file)."""
    out: dict[str, dict[str, Any]] = {}
    with open(ds.CHUNKS_PATH, encoding="utf-8") as fh:
        for pos, line in enumerate(fh):
            if line.strip():
                r = json.loads(line)
                r["position"] = len(out)
                out[r["chunk_id"]] = r
    return out


def is_front_matter(rec: Mapping[str, Any]) -> bool:
    return (rec.get("page_start") or 99) <= 1 or int(rec["chunk_index"]) <= 2


def overview_intent(question: str) -> bool:
    q = question.lower()
    return any(t in q for t in OVERVIEW_TERMS)


def candidate_objects(cids: Sequence[str], table: Mapping[str, Mapping[str, Any]]) -> list[SimpleNamespace]:
    """Reranker-compatible candidate objects in hybrid order (rank = hybrid rank)."""
    return [SimpleNamespace(chunk_id=c, chunk_text=table[c]["chunk_text"], position=table[c]["position"], rank=i,
                            doc_id=table[c]["arxiv_id"], category=table[c].get("category"), title=table[c].get("title"),
                            chunk_index=table[c]["chunk_index"], page_start=table[c]["page_start"],
                            page_end=table[c]["page_end"]) for i, c in enumerate(cids, start=1)]


# --------------------------------------------------------------------------- #
# Candidate cache (MiniLM scores for the hybrid top-50)
# --------------------------------------------------------------------------- #
def answerable_ids(dset: ds.Dataset) -> list[str]:
    return sorted(q.query_id for q in dset.queries if q.answerable)


def _compute_live(qids: Sequence[str], dset: ds.Dataset) -> dict[str, Any]:
    """Hybrid top-50 and MiniLM scores for ``qids`` with the existing local models (offline; nothing is downloaded)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    from src import hybrid_retrieval as hy
    from src import reranker as rr

    by_id = {q.query_id: q for q in dset.queries}
    out: dict[str, Any] = {}
    for qid in qids:
        question = by_id[qid].question
        pool = hy.hybrid_search(question, POOL)
        try:
            res = rr.get_reranker().rerank_detailed(question, pool, POOL).results
            policy = "error"
        except rr.OverlengthError:
            res = rr.get_reranker(overlength="truncate").rerank_detailed(question, pool, POOL).results
            policy = "truncate"
        out[qid] = {"hybrid": [h.chunk_id for h in pool], "position": {h.chunk_id: h.position for h in pool},
                    "minilm": {r.chunk_id: r.rerank_score for r in res}, "overlength_policy": policy, "source": "live_stage4"}
    return out


def build_cache(path: Path = CACHE_PATH) -> dict[str, Any]:
    dset, _, _ = load_dev(with_stage4_layer=False)
    qids = answerable_ids(dset)
    live = json.loads(LIVE_DUMP.read_text(encoding="utf-8"))
    table = chunk_table()
    cache: dict[str, Any] = {}
    missing = []
    for qid in qids:
        if qid in live:
            hy_ids = list(live[qid]["hybrid_top"])
            ce = {cid: v[1] for cid, v in live[qid]["rerank_all"].items()}
            if len(hy_ids) != POOL or set(ce) != set(hy_ids):
                raise ValueError(f"{qid}: live dump is not a complete 50-candidate record")
            cache[qid] = {"hybrid": hy_ids, "position": {c: table[c]["position"] for c in hy_ids}, "minilm": ce,
                          "overlength_policy": "error", "source": "phase12_live_dump"}
        else:
            missing.append(qid)
    if missing:
        cache.update(_compute_live(missing, dset))
    cache = {q: cache[q] for q in qids}
    for qid, rec in cache.items():  # canonical position must agree with the position the live retriever reported
        for c, p in rec["position"].items():
            if table[c]["position"] != p:
                raise ValueError(f"{qid}/{c}: canonical position mismatch {p} vs {table[c]['position']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pool": POOL, "model": MINILM, "queries": cache}, indent=1), encoding="utf-8")
    return cache


def load_cache(path: Path = CACHE_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))["queries"]


# --------------------------------------------------------------------------- #
# Ranking functions (pure: cached scores in, order out)
# --------------------------------------------------------------------------- #
def _rs(x: float) -> float:
    return round(x, SCORE_DECIMALS)


def order_by_score(rec: Mapping[str, Any], scores: Mapping[str, float], pool: int = POOL, *, tie: str = "position") -> list[str]:
    """Candidates (first ``pool`` hybrid ranks) by descending score; ties by canonical position (as the production reranker) or hybrid rank."""
    cands = rec["hybrid"][:pool]
    hr = {c: i for i, c in enumerate(cands, start=1)}
    if tie == "position":
        return sorted(cands, key=lambda c: (-_rs(scores[c]), rec["position"][c]))
    return sorted(cands, key=lambda c: (-_rs(scores[c]), hr[c], rec["position"][c]))


def ce_rank(order: Sequence[str]) -> dict[str, int]:
    return {c: i for i, c in enumerate(order, start=1)}


def blend_scores(kind: str, rec: Mapping[str, Any], ce: Mapping[str, float], pool: int = POOL) -> dict[str, float]:
    cands = rec["hybrid"][:pool]
    hr = {c: i for i, c in enumerate(cands, start=1)}
    cr = ce_rank(order_by_score(rec, ce, pool))
    if kind == "B1_rrf_1to1":
        return {c: 1 / (RRF_K + hr[c]) + 1 / (RRF_K + cr[c]) for c in cands}
    if kind == "B2_rrf_1to2":
        return {c: 1 / (RRF_K + hr[c]) + 2 / (RRF_K + cr[c]) for c in cands}
    if kind == "B3_minmax_0.5":
        h = {c: 1 / (RRF_K + hr[c]) for c in cands}
        def mm(d: Mapping[str, float]) -> dict[str, float]:
            lo, hi = min(d.values()), max(d.values())
            return {c: (v - lo) / (hi - lo) if hi > lo else 0.0 for c, v in d.items()}
        mh, mc = mm(h), mm({c: ce[c] for c in cands})
        return {c: 0.5 * mh[c] + 0.5 * mc[c] for c in cands}
    raise ValueError(f"unknown blend {kind!r}")


def front_matter_scores(variant: str, rec: Mapping[str, Any], ce: Mapping[str, float], question: str,
                        table: Mapping[str, Mapping[str, Any]], pool: int = POOL) -> dict[str, float]:
    cands = rec["hybrid"][:pool]
    if variant == "F2_metadata_unless_overview" and overview_intent(question):
        return {c: ce[c] for c in cands}
    if variant not in ("F1_metadata_only", "F2_metadata_unless_overview"):
        raise ValueError(f"unknown front-matter variant {variant!r}")
    return {c: ce[c] - (FRONT_PENALTY if is_front_matter(table[c]) else 0.0) for c in cands}


def final_top10(order: Sequence[str], question: str, table: Mapping[str, Mapping[str, Any]], detector: Any,
                pool: int = POOL, top_k: int = TOP_K) -> tuple[list[str], list[str]]:
    """Production tail: the reranked list is cut to ``min(pool, 30)`` and the bibliography filter keeps the first ``top_k``."""
    from src import context_quality as cq

    pool_ids = list(order[:min(pool, FILTER_POOL_MAX)])
    objs = candidate_objects(pool_ids, table)
    sel = cq.select_context_chunks(objs, top_k, detector=detector, enabled=True, query=question)
    return [o.chunk_id for o in sel.kept], [d.chunk_id for d in sel.removed]


# --------------------------------------------------------------------------- #
# Configurations (name -> function(query_id, question) -> (top10, removed_by_filter, full_order))
# --------------------------------------------------------------------------- #
def make_configs(cache: Mapping[str, Any], table: Mapping[str, Mapping[str, Any]], detector: Any,
                 extra_models: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None) -> dict[str, Callable[..., Any]]:
    """Every pre-registered configuration. ``extra_models`` maps a model key to {qid: {chunk_id: score}} (E2)."""
    def run(order_fn: Callable[[str, Mapping[str, Any], str], list[str]], pool: int = POOL) -> Callable[..., Any]:
        def f(qid: str, question: str) -> dict[str, Any]:
            order = order_fn(qid, cache[qid], question)
            top, removed = final_top10(order, question, table, detector, pool)
            return {"top10": top, "removed_by_filter": removed, "order": order}
        return f

    cfgs: dict[str, Callable[..., Any]] = {}
    for pool in (50, 30, 20):
        cfgs[f"minilm_p{pool}"] = run(lambda i, r, q, p=pool: order_by_score(r, r["minilm"], p), pool)
    for kind in ("B1_rrf_1to1", "B2_rrf_1to2", "B3_minmax_0.5"):
        cfgs[kind] = run(lambda i, r, q, k=kind: order_by_score(r, blend_scores(k, r, r["minilm"]), POOL, tie="hybrid"))
    for var in ("F1_metadata_only", "F2_metadata_unless_overview"):
        cfgs[var] = run(lambda i, r, q, v=var: order_by_score(r, front_matter_scores(v, r, r["minilm"], q, table), POOL))
    for key, per_q in (extra_models or {}).items():
        for pool in (50, 30, 20):
            cfgs[f"{key}_p{pool}"] = run(lambda i, r, q, p=pool, pq=per_q: order_by_score(r, pq[i], p), pool)
    return cfgs

def rank_all(cfgs: Mapping[str, Callable[..., Any]], dset: ds.Dataset, qids: Sequence[str]) -> dict[str, dict[str, Any]]:
    by_id = {q.query_id: q for q in dset.queries}
    return {name: {qid: f(qid, by_id[qid].question) for qid in qids} for name, f in cfgs.items()}


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def per_query_metrics(rankings: Mapping[str, Mapping[str, Any]], book: bm.LabelBook, view: str = "primary") -> dict[str, dict[str, dict[str, float]]]:
    """{config: {qid: metrics}}; ``rankings[config][qid]`` is a top-10 list or a dict holding ``top10``."""
    grades = book.grades(view)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for cfg, per in rankings.items():
        out[cfg] = {}
        for qid, rec in per.items():
            ranked = rec["top10"] if isinstance(rec, Mapping) else list(rec)
            if rm.relevant_ids(grades[qid]):
                out[cfg][qid] = bm.query_metrics(ranked, grades[qid])
    return out


def mean(metrics: Mapping[str, Mapping[str, float]], name: str) -> float:
    vals = [m[name] for m in metrics.values()]
    return sum(vals) / len(vals) if vals else float("nan")


def compare(base: Mapping[str, Mapping[str, float]], other: Mapping[str, Mapping[str, float]], name: str, seed: int = 0) -> dict[str, Any]:
    return er.paired_bootstrap({q: m[name] for q, m in base.items()}, {q: m[name] for q, m in other.items() if q in base},
                               seed=seed)


def top1_transitions(base: Mapping[str, Mapping[str, float]], other: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    gains = sorted(q for q in base if q in other and other[q]["hit_rate@1"] > base[q]["hit_rate@1"])
    losses = sorted(q for q in base if q in other and other[q]["hit_rate@1"] < base[q]["hit_rate@1"])
    return {"gains": len(gains), "losses": len(losses), "net": len(gains) - len(losses), "gain_ids": gains, "loss_ids": losses}


def unjudged_in_top10(rankings: Mapping[str, Mapping[str, Any]], book: bm.LabelBook, view: str = "primary") -> dict[str, dict[str, list[str]]]:
    """{qid: {chunk_id: [configs that return it]}} for chunks without any judgment in the view."""
    grades = book.grades(view)
    out: dict[str, dict[str, list[str]]] = {}
    for cfg, per in rankings.items():
        for qid, rec in per.items():
            ranked = rec["top10"] if isinstance(rec, Mapping) else list(rec)
            for c in ranked:
                if c not in grades[qid]:
                    out.setdefault(qid, {}).setdefault(c, []).append(cfg)
    return out


# --------------------------------------------------------------------------- #
# Reproduction of the stored baseline
# --------------------------------------------------------------------------- #
def verify_baseline(cache: Mapping[str, Any], raw: Mapping[str, Any], table: Mapping[str, Mapping[str, Any]], detector: Any,
                    dset: ds.Dataset) -> dict[str, Any]:
    """The reconstruction from cached scores must equal the stored Phase 12/13 ``hybrid_rerank`` and ``hybrid_rerank_filter`` runs."""
    by_id = {q.query_id: q for q in dset.queries}
    bad_rr, bad_f, bad_hy = [], [], []
    for qid, rec in cache.items():
        order = order_by_score(rec, rec["minilm"], POOL)
        stored_rr = list(raw["runs"]["hybrid_rerank"][qid]["retrieved"].chunk_ids)
        stored_f = list(raw["runs"]["hybrid_rerank_filter"][qid]["retrieved"].chunk_ids)
        stored_h = list(raw["runs"]["hybrid"][qid]["retrieved"].chunk_ids)
        top, _ = final_top10(order, by_id[qid].question, table, detector)
        if order[:TOP_K] != stored_rr:
            bad_rr.append(qid)
        if top != stored_f:
            bad_f.append(qid)
        if rec["hybrid"][:TOP_K] != stored_h:
            bad_hy.append(qid)
    return {"queries": len(cache), "hybrid_top10_mismatch": bad_hy, "rerank_top10_mismatch": bad_rr, "rerank_filter_top10_mismatch": bad_f,
            "reproduced": not (bad_rr or bad_f or bad_hy)}


# --------------------------------------------------------------------------- #
# Report: means, paired CIs, regressions, slices, pre-registered adopt-worthy checks
# --------------------------------------------------------------------------- #
CI_METRICS = ("hit_rate@1", "precision@5", "mrr", "ndcg@5", "ndcg@10", "map@10")
CATEGORY_LOSS_LIMIT = 0.05
MIN_CATEGORY_N = 5


def _slice_means(base: Mapping[str, Mapping[str, float]], other: Mapping[str, Mapping[str, float]], groups: Mapping[str, str],
                 name: str = "ndcg@5") -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for g in sorted(set(groups.get(q) for q in base if q in groups)):
        ids = [q for q in base if groups.get(q) == g and q in other]
        d = [other[q][name] - base[q][name] for q in ids]
        out[str(g)] = {"n": len(ids), "base": round(sum(base[q][name] for q in ids) / len(ids), 4),
                       "variant": round(sum(other[q][name] for q in ids) / len(ids), 4), "delta": round(sum(d) / len(d), 4),
                       "hurt": sum(x < -1e-9 for x in d), "helped": sum(x > 1e-9 for x in d)}
    return out


def adopt_check(variant: str, rep: Mapping[str, Any], latency_ok: bool | None = None) -> dict[str, Any]:
    """The pre-registered adopt-worthy rule (see preregistration.json). ``latency_ok`` None means not yet measured."""
    c = rep["compare"]
    ci_ok = (c["ndcg@10"]["ci_low"] or -1) > 0 or (c["mrr"]["ci_low"] or -1) > 0
    t1 = rep["top1"]
    cat_bad = [k for k, v in rep["by_category"].items() if v["n"] >= MIN_CATEGORY_N and v["delta"] < -CATEGORY_LOSS_LIMIT]
    seeds = rep["seed_signs_ndcg@5"]
    repro = (rep["half_delta_ndcg@5"][0] > 0 and rep["half_delta_ndcg@5"][1] > 0 and rep["no_seed_delta_ndcg@5"] > 0
             and all(s > 0 for s in seeds)) if c["ndcg@5"]["mean_diff"] > 0 else False
    checks = {"ci_excludes_zero_positive_ndcg10_or_mrr": ci_ok,
              "net_hit1_gain_ge_3": t1["net"] >= 3, "top1_gains_exceed_losses": t1["gains"] > t1["losses"],
              "ndcg5_not_lower": c["ndcg@5"]["mean_diff"] >= 0, "no_category_loses_more_than_0.05": not cat_bad,
              "judged_coverage_at_10_is_1": abs(rep["means"]["judged@10"] - 1.0) < 1e-9,
              "reproducible_halves_noseed_seeds": repro, "latency_within_tolerance": latency_ok}
    return {"variant": variant, "checks": checks, "categories_failing": cat_bad,
            "adopt_worthy": all(v is True for v in checks.values()),
            "undetermined": [k for k, v in checks.items() if v is None]}


def build_report(name_to_rank: Mapping[str, Mapping[str, Any]], book: bm.LabelBook, dset: ds.Dataset, baseline: str) -> dict[str, Any]:
    """Everything the Stage 4 comparison needs for each configuration versus ``baseline``."""
    pq = per_query_metrics(name_to_rank, book, "primary")
    pq_ns = per_query_metrics(name_to_rank, book, "no_seed")
    cat = {q.query_id: q.category for q in dset.queries}
    diff = {q.query_id: q.difficulty for q in dset.queries}
    qtype = {q.query_id: q.question_type for q in dset.queries}
    qids = sorted(pq[baseline])
    half = [qids[: len(qids) // 2], qids[len(qids) // 2:]]
    base = pq[baseline]
    out: dict[str, Any] = {"baseline": baseline, "n_queries": len(qids), "configs": {}}
    for cfg, per in pq.items():
        rep: dict[str, Any] = {"means": {m: round(mean(per, m), 6) for m in METRICS}}
        if cfg != baseline:
            rep["compare"] = {m: compare(base, per, m) for m in CI_METRICS}
            rep["top1"] = top1_transitions(base, per)
            rep["by_category"] = _slice_means(base, per, cat)
            rep["by_difficulty"] = _slice_means(base, per, diff)
            rep["by_question_type"] = _slice_means(base, per, qtype)
            rep["half_delta_ndcg@5"] = [round(sum(per[q]["ndcg@5"] - base[q]["ndcg@5"] for q in h) / len(h), 6) for h in half]
            rep["no_seed_delta_ndcg@5"] = round(mean(pq_ns[cfg], "ndcg@5") - mean(pq_ns[baseline], "ndcg@5"), 6)
            rep["seed_signs_ndcg@5"] = [compare(base, per, "ndcg@5", seed=s)["mean_diff"] for s in (0, 1, 2)]
            rep["seed_ci_ndcg@5"] = [[compare(base, per, "ndcg@5", seed=s)[k] for k in ("ci_low", "ci_high")] for s in (0, 1, 2)]
            rep["regressions_ndcg@5"] = sorted(
                ({"query_id": q, "delta": round(per[q]["ndcg@5"] - base[q]["ndcg@5"], 4),
                  "hit@1_base": base[q]["hit_rate@1"], "hit@1_variant": per[q]["hit_rate@1"]}
                 for q in qids if per[q]["ndcg@5"] < base[q]["ndcg@5"] - 1e-9), key=lambda r: r["delta"])
            rep["n_improved_ndcg@5"] = sum(per[q]["ndcg@5"] > base[q]["ndcg@5"] + 1e-9 for q in qids)
            rep["n_unchanged_ndcg@5"] = len(qids) - rep["n_improved_ndcg@5"] - len(rep["regressions_ndcg@5"])
        out["configs"][cfg] = rep
    return out


# --------------------------------------------------------------------------- #
# Frozen rankings
# --------------------------------------------------------------------------- #
def freeze_rankings(rankings: Mapping[str, Mapping[str, Any]], path: Path) -> str:
    """Write the rankings (top 10, filter removals, full order) once; refuse to overwrite so they cannot change after grading."""
    import hashlib

    if path.exists():
        raise FileExistsError(f"{path} already exists: frozen rankings are never rewritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rankings": rankings}, indent=1, sort_keys=True)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# E2 / E3: scoring the cached pools with a model, and measuring latency
# --------------------------------------------------------------------------- #
BGE = "BAAI/bge-reranker-base"
BGE_REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"
PILOT_LATENCY_LIMIT_S = 20.0


def pilot_ids(qids: Sequence[str], n: int = 12) -> list[str]:
    """Deterministic pilot: sorted ids at positions round(i*(len-1)/(n-1))."""
    qids = sorted(qids)
    return [qids[round(i * (len(qids) - 1) / (n - 1))] for i in range(n)]


def latency_subset(qids: Sequence[str]) -> list[str]:
    """Fixed subset for the pool-depth latency measurement: every 5th answerable question by sorted id."""
    return sorted(qids)[::5]


def score_pool(model: str, qid: str, question: str, rec: Mapping[str, Any], table: Mapping[str, Mapping[str, Any]],
               n_candidates: int = POOL) -> dict[str, Any]:
    """Score the first ``n_candidates`` hybrid candidates of one question with ``model`` (offline, cached weights only).

    The production policy runs first (``overlength="error"``); a question whose pairs exceed the model limit is rescored with the explicit
    ``truncate`` policy and that is recorded (truncated pair count, dropped tokens).
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    from src import reranker as rr

    cands = candidate_objects(rec["hybrid"][:n_candidates], table)
    t0 = time.perf_counter()
    policy = "error"
    try:
        run = rr.get_reranker(model).rerank_detailed(question, cands, len(cands))
    except rr.OverlengthError:
        policy = "truncate"
        run = rr.get_reranker(model, overlength="truncate").rerank_detailed(question, cands, len(cands))
    wall = time.perf_counter() - t0
    return {"scores": {r.chunk_id: r.rerank_score for r in run.results}, "seconds": wall, "policy": policy,
            "truncated_pairs": sum(r.rerank_truncated for r in run.results),
            "dropped_tokens": sum(r.rerank_dropped_tokens for r in run.results)}


# --------------------------------------------------------------------------- #
# Stage 4 AI grading layer (blind packets, merge of independent graders)
# --------------------------------------------------------------------------- #
GRADING_DIR = STAGE_DIR / "grading"
BRIEF_SRC = ds.EVAL_DIR / "pooling" / "grading_brief_depth10.md"


def build_packet(unjudged: Mapping[str, Mapping[str, Sequence[str]]], dset: ds.Dataset, table: Mapping[str, Mapping[str, Any]],
                 shuffle_seed: int) -> list[dict[str, Any]]:
    """Blind grading input: question, reference answer, key points and chunk text only (no system, score, rank or seed grade)."""
    import random

    by = {q.query_id: q for q in dset.queries}
    packet = []
    for qid in sorted(unjudged):
        q = by[qid]
        cids = sorted(unjudged[qid])
        random.Random(f"{shuffle_seed}:{qid}").shuffle(cids)
        packet.append({"query_id": qid, "question": q.question, "reference_answer": q.reference_answer or "(not provided)",
                       "expected_key_points": list(q.expected_key_points) if q.expected_key_points else "(not provided)",
                       "candidates": [{"chunk_id": c, "chunk_text": table[c]["chunk_text"]} for c in cids]})
    return packet


def check_grades(packet: Sequence[Mapping[str, Any]], grades: Mapping[str, Any]) -> list[str]:
    """Problems of one grader's output against its packet (empty list == valid)."""
    problems = []
    want = {p["query_id"]: {c["chunk_id"] for c in p["candidates"]} for p in packet}
    for qid, cids in want.items():
        got = grades.get(qid, {})
        for c in sorted(cids - set(got)):
            problems.append(f"missing {qid}/{c}")
        for c in sorted(set(got) - cids):
            problems.append(f"extra {qid}/{c}")
        for c, g in got.items():
            if not isinstance(g, dict) or isinstance(g.get("grade"), bool) or g.get("grade") not in ds.GRADES or not str(g.get("rationale", "")).strip():
                problems.append(f"bad {qid}/{c}")
    for qid in set(grades) - set(want):
        problems.append(f"extra query {qid}")
    return problems


def resolve_grades(a: Mapping[str, Any], b: Mapping[str, Any], c: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Pre-registered merge. Agree -> that grade. One grade apart on the same side of the relevance threshold -> the lower grade.
    Relevance flip or a gap of 2+ -> needs the third grader: the median of three (a tie-free rule); without a third grade it is 'pending'."""
    out: dict[str, Any] = {}
    for qid in a:
        for cid, ga in a[qid].items():
            gb = b[qid][cid]
            x, y = ga["grade"], gb["grade"]
            rec: dict[str, Any] = {"grader_a": x, "grader_b": y}
            flip = (x >= ds.RELEVANT_MIN_GRADE) != (y >= ds.RELEVANT_MIN_GRADE)
            if x == y:
                rec.update(grade=x, rule="agree", rationale=ga["rationale"])
            elif not flip and abs(x - y) == 1:
                lo = ga if x < y else gb
                rec.update(grade=min(x, y), rule="one_apart_same_side_lower", rationale=lo["rationale"])
            else:
                gc = (c or {}).get(qid, {}).get(cid)
                if gc is None:
                    rec.update(grade=None, rule="pending_third_opinion", rationale="")
                else:
                    med = sorted([x, y, gc["grade"]])[1]
                    pick = next(g for g in (ga, gb, gc) if g["grade"] == med)
                    rec.update(grader_c=gc["grade"], grade=med, rule="median_of_three", rationale=pick["rationale"])
            out.setdefault(qid, {})[cid] = rec
    return out


# --------------------------------------------------------------------------- #
# Rank-1 profile, E3 tolerance check, latency composite
# --------------------------------------------------------------------------- #
def top1_profile(rankings: Mapping[str, Any], book: bm.LabelBook, table: Mapping[str, Mapping[str, Any]], view: str = "primary") -> dict[str, Any]:
    """What sits at rank 1: a relevant chunk, a non-relevant chunk of a paper that holds a relevant chunk (same-paper distractor), or another paper."""
    grades = book.grades(view)
    counts = {"relevant": 0, "same_paper_distractor": 0, "other_paper": 0}
    ids: dict[str, list[str]] = {k: [] for k in counts}
    for qid, rec in rankings.items():
        rel = rm.relevant_ids(grades[qid])
        if not rel:
            continue
        top = (rec["top10"] if isinstance(rec, Mapping) else list(rec))[0]
        rel_docs = {table[c]["arxiv_id"] for c in rel}
        kind = "relevant" if top in rel else ("same_paper_distractor" if table[top]["arxiv_id"] in rel_docs else "other_paper")
        counts[kind] += 1
        ids[kind].append(qid)
    return {"counts": counts, "ids": ids}


def pool_check(base: Mapping[str, Any], rep: Mapping[str, Any], latency_reduction: float | None) -> dict[str, Any]:
    """Pre-registered E3 tolerance for a smaller pool versus pool 50 (``rep`` = ``build_report`` entry against pool 50)."""
    c = rep["compare"]
    losses = {m: c[m]["mean_diff"] for m in ("ndcg@5", "ndcg@10", "mrr", "precision@5")}
    checks = {"no_metric_loses_more_than_0.010": all(v >= -0.010 for v in losses.values()),
              "hit1_net_loss_at_most_1": rep["top1"]["net"] >= -1,
              "ci_of_delta_ndcg10_not_below_zero": c["ndcg@10"]["ci_high"] >= 0,
              "latency_reduction_at_least_20pct": None if latency_reduction is None else latency_reduction >= 0.20,
              "judged_coverage_at_10_is_1": abs(rep["means"]["judged@10"] - 1.0) < 1e-9}
    return {"checks": checks, "deltas": losses, "meets_tolerance": all(v is True for v in checks.values())}


def stored_latency_ms(raw: Mapping[str, Any], cfg: str, qids: Sequence[str]) -> float:
    """Mean over questions of the median warm latency (ms) stored in the Phase 13 dev run for a Stage 2 configuration."""
    import statistics

    return 1000 * sum(statistics.median(raw["runs"][cfg][q]["latency_s"]) for q in qids) / len(qids)
