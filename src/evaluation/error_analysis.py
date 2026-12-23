"""Phase 13 Stage 3: retrieval error analysis on the DEVELOPMENT set (analysis only).

Reads cached retrieval runs, the development label book and the Phase 12 live rerank dump; it never
runs a model, never searches, and never opens the sealed test set.  Label view is ``primary``
(seed -> pooled -> keyword); relevant means grade >= 2; unjudged is never treated as irrelevant.

Label: AI-annotated, seed-anchored evaluation; no human validation.
"""
from __future__ import annotations

import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from src import context_quality as cq
from src.evaluation import benchmark as bm
from src.evaluation import dataset as ds
from src.evaluation import retrieval_metrics as rm
from src.evaluation import review_v2

CONFIGS = ("bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_filter")
FINAL = "hybrid_rerank_filter"
OK_RANK = 3                # a retriever "succeeds" on a query when its first relevant chunk is in its top 3
FRONT_PAGES, FRONT_CHUNKS = 1, 2   # title / abstract / contribution-list chunks (page 1 or the first three chunks)
EPS = 1e-9
MATERIAL = 0.10            # nDCG difference treated as material in the pairwise tables

_STOP = frozenset("""a an the of in on for to and or is are was were be been being what which who whom how why when where does do did
 can could should would will with without by as at from into than then that this these those it its their there about between
 versus vs over under using use used one two many much more most each per not no if so such via""".split())
_TOK = re.compile(r"[A-Za-z][A-Za-z0-9\-]*|\d+(?:\.\d+)?%?")
_NUM = re.compile(r"\d")
_COMPOUND = re.compile(r",?\s+(and|but)\s+(what|how|why|which|where|when|whether|does|do|did|is|are|was|were)\b|;\s*(what|how|why)\b", re.I)
_FORMULA_WORDS = re.compile(r"\b(equation|formula|loss|objective|gradient|derivative|probability|theorem|complexity|matrix|softmax|dot[- ]product|"
                            r"percent|percentage|accuracy|score|how many|how much|parameters?|dimension)\b", re.I)


class AnalysisError(ValueError):
    pass


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def _stem(t: str) -> str:
    t = t.lower()
    for suf in ("ing", "ed", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def content_tokens(text: str) -> list[str]:
    return [_stem(t) for t in _TOK.findall(text) if t.lower() not in _STOP and len(t) > 1]


def coverage(query_tokens: Sequence[str], chunk_text: str) -> float:
    """Fraction of distinct query content stems that occur (as a stem prefix) in the chunk text."""
    if not query_tokens:
        return 0.0
    words = {_stem(w) for w in _TOK.findall(chunk_text)}
    uniq = set(query_tokens)
    hit = sum(1 for t in uniq if t in words or any(w.startswith(t) for w in words if len(t) >= 5))
    return hit / len(uniq)


def load_chunks(path: Path) -> dict[str, dict[str, Any]]:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[r["chunk_id"]] = r
    return out


class ChunkFeatures:
    """Cached per-chunk descriptors (formula weight, bibliography signal, size, position)."""

    def __init__(self, chunks: Mapping[str, Mapping[str, Any]]) -> None:
        self.chunks = chunks
        self._cache: dict[str, dict[str, Any]] = {}
        self.by_doc: dict[str, dict[int, str]] = defaultdict(dict)
        for cid, c in chunks.items():
            self.by_doc[c["arxiv_id"]][c["chunk_index"]] = cid

    def get(self, cid: str) -> dict[str, Any]:
        if cid not in self._cache:
            c = self.chunks.get(cid)
            if c is None:
                self._cache[cid] = {"known": False}
            else:
                a = cq.assess_text(c["chunk_text"])
                self._cache[cid] = {"known": True, "doc": c["arxiv_id"], "index": c["chunk_index"], "tokens": c["token_count"], "page": c["page_start"], "front_matter": c["page_start"] <= FRONT_PAGES or c["chunk_index"] <= FRONT_CHUNKS,
                                    "formula_heavy": review_v2.is_formula_heavy(c["chunk_text"]),
                                    "bibliography_like": bool(a.is_bibliography), "bib_reason": a.reason, "bib_score": round(a.score, 3)}
        return self._cache[cid]

    def adjacent(self, a: str, b: str) -> bool:
        fa, fb = self.get(a), self.get(b)
        return bool(fa.get("known") and fb.get("known") and fa["doc"] == fb["doc"] and abs(fa["index"] - fb["index"]) == 1)


# --------------------------------------------------------------------------- #
# Per-query records
# --------------------------------------------------------------------------- #
def _first_rank(ranked: Sequence[str], rel: frozenset[str]) -> int | None:
    for i, c in enumerate(ranked, start=1):
        if c in rel:
            return i
    return None


def query_features(q: ds.EvalQuery) -> dict[str, Any]:
    toks = content_tokens(q.question)
    return {"n_content_tokens": len(toks), "n_words": len(q.question.split()), "has_digit": bool(_NUM.search(q.question)),
            "formula_words": bool(_FORMULA_WORDS.search(q.question)), "has_acronym": bool(re.search(r"\b[A-Z]{2,}\b", q.question)), "compound_query": bool(_COMPOUND.search(q.question))}


def _config_block(ranked: Sequence[str], grades: Mapping[str, int], rel_docs: set[str], feats: "ChunkFeatures") -> dict[str, Any]:
    rel = rm.relevant_ids(grades)
    docs = [feats.get(c).get("doc") for c in ranked[:10]]
    m = bm.query_metrics(ranked, grades)
    fr = _first_rank(ranked, rel)
    return {"first_relevant_rank": fr, "ndcg@5": m["ndcg@5"], "ndcg@10": m["ndcg@10"], "precision@5": m["precision@5"],
            "recall@10": m["recall@10"], "hit@1": m["hit_rate@1"], "hit@3": m["hit_rate@3"], "mrr": m["mrr"],
            "n_relevant_in_top10": sum(c in rel for c in ranked[:10]),
            "recall@10_norm": round(sum(c in rel for c in ranked[:10]) / max(min(len(rel), 10), 1), 4),
            "doc_hit@1": bool(docs and docs[0] in rel_docs), "doc_hit@5": any(d in rel_docs for d in docs[:5]),
            "doc_precision@5": round(sum(d in rel_docs for d in docs[:5]) / max(len(docs[:5]), 1), 3),
            "ok": fr is not None and fr <= OK_RANK}


def distractors(ranked: Sequence[str], grades: Mapping[str, int], rel: frozenset[str], rel_docs: set[str],
                feats: ChunkFeatures, limit: int = 3) -> list[dict[str, Any]]:
    """Describe the non-relevant chunks ranked above the first relevant one (or the top ``limit`` when none is relevant)."""
    fr = _first_rank(ranked, rel)
    upto = (fr - 1) if fr else min(limit, len(ranked))
    out = []
    for i, c in enumerate(ranked[:upto][:limit], start=1):
        f = feats.get(c)
        out.append({"rank": i, "chunk_id": c, "grade": grades.get(c), "same_document_as_relevant": bool(f.get("known") and f["doc"] in rel_docs),
                    "adjacent_to_relevant": any(feats.adjacent(c, r) for r in rel), "formula_heavy": f.get("formula_heavy"),
                    "front_matter": f.get("front_matter"), "bibliography_like": f.get("bibliography_like")})
    return out


def analyse_query(q: ds.EvalQuery, runs: Mapping[str, Mapping[str, Any]], grades: Mapping[str, int], book: bm.LabelBook,
                  feats: ChunkFeatures) -> dict[str, Any]:
    rel = rm.relevant_ids(grades)
    rel_docs = {feats.get(c)["doc"] for c in rel if feats.get(c).get("known")}
    qt = content_tokens(q.question)
    ranked = {cfg: list(runs[cfg][q.query_id]["retrieved"].chunk_ids) for cfg in CONFIGS}
    blocks = {cfg: _config_block(ranked[cfg], grades, rel_docs, feats) for cfg in CONFIGS}
    cov_rel = {c: round(coverage(qt, feats.chunks[c]["chunk_text"]), 3) for c in rel if c in feats.chunks}
    best_cov = max(cov_rel.values()) if cov_rel else None
    removed = list(runs[FINAL][q.query_id]["retrieved"].removed_by_filter)
    rec = {
        "query_id": q.query_id, "question": q.question, "category": q.category, "question_type": q.question_type,
        "difficulty": q.difficulty, "tags": list(q.tags), "features": query_features(q), "n_relevant": len(rel),
        "n_relevant_documents": len(rel_docs), "relevant_grade_max": max((grades[c] for c in rel), default=0),
        "best_relevant_query_coverage": best_cov, "configs": blocks,
        "labels_with_seed_conflict": sorted(c for c, r in book.rec[q.query_id].items() if r.get("conflict") in ("grade_differs", "relevance_flip")),
    }
    # ---- pairwise flags -------------------------------------------------------------------------------------
    n10 = {c: blocks[c]["ndcg@10"] for c in CONFIGS}
    n5 = {c: blocks[c]["ndcg@5"] for c in CONFIGS}
    best_single = max(n10["bm25"], n10["dense"])
    rec["pairwise"] = {
        "bm25_minus_dense_ndcg@10": round(n10["bm25"] - n10["dense"], 4),
        "bm25_beats_dense": n10["bm25"] - n10["dense"] > EPS, "dense_beats_bm25": n10["dense"] - n10["bm25"] > EPS,
        "hybrid_below_bm25": n10["hybrid"] - n10["bm25"] < -EPS, "hybrid_below_dense": n10["hybrid"] - n10["dense"] < -EPS,
        "hybrid_below_best_single": n10["hybrid"] - best_single < -EPS,
        "oracle_best_single_ndcg@10": round(best_single, 4),
        "rerank_delta_ndcg@5": round(n5["hybrid_rerank"] - n5["hybrid"], 4),
        "rerank_delta_ndcg@10": round(n10["hybrid_rerank"] - n10["hybrid"], 4),
        "rerank_effect": ("hurts" if n5["hybrid_rerank"] - n5["hybrid"] < -EPS else "helps" if n5["hybrid_rerank"] - n5["hybrid"] > EPS else "unchanged"),
        "filter_delta_ndcg@5": round(n5[FINAL] - n5["hybrid_rerank"], 4),
        "filter_delta_ndcg@10": round(n10[FINAL] - n10["hybrid_rerank"], 4),
        "filter_effect": ("hurts" if n5[FINAL] - n5["hybrid_rerank"] < -EPS else "helps" if n5[FINAL] - n5["hybrid_rerank"] > EPS else "unchanged"),
        "filter_removed": removed,
        "filter_removed_relevant": [c for c in removed if c in rel],
        "ranking_changed_by_filter": ranked["hybrid_rerank"] != ranked[FINAL],
    }
    # ---- retriever profile --------------------------------------------------------------------------------
    b_ok, d_ok = blocks["bm25"]["ok"], blocks["dense"]["ok"]
    rec["retriever_profile"] = ("both_ok" if b_ok and d_ok else "bm25_only_ok" if b_ok else "dense_only_ok" if d_ok else "both_weak")
    # ---- failure stage for the production configuration --------------------------------------------------
    fin = blocks[FINAL]
    in_any_top10 = {cfg: bool(blocks[cfg]["n_relevant_in_top10"]) for cfg in CONFIGS}
    if fin["hit@1"] == 1.0:
        stage = "top1_relevant"
    elif fin["n_relevant_in_top10"]:
        stage = "incorrect_ranking"            # a relevant chunk is retrieved but not first
    else:
        stage = "missing_relevant_candidates"  # nothing relevant in the final top 10
    rec["final_stage"] = stage
    rec["final_failure_locus"] = (None if stage == "top1_relevant" else "right_document_wrong_passage" if fin["doc_hit@1"] else "wrong_document")
    rec["partial_recall_failure"] = stage == "top1_relevant" and fin["recall@10_norm"] < 0.5
    rec["imperfect"] = stage != "top1_relevant" or rec["partial_recall_failure"]
    rec["final_found_by_other_config_top10"] = [c for c in CONFIGS if c != FINAL and in_any_top10[c]] if stage == "missing_relevant_candidates" else []
    rec["missing_detail"] = (None if stage != "missing_relevant_candidates" else
                             "relevant_in_hybrid_top10_lost_by_reranker" if in_any_top10["hybrid"] else "relevant_in_a_single_retriever_top10_only" if (in_any_top10["bm25"] or in_any_top10["dense"])
                             else "no_config_retrieved_a_relevant_chunk_in_top10")
    rec["distractors_final"] = distractors(ranked[FINAL], grades, rel, rel_docs, feats) if stage != "top1_relevant" else []
    rec["distractors_pre_filter"] = distractors(ranked["hybrid_rerank"], grades, rel, rel_docs, feats) if blocks["hybrid_rerank"]["hit@1"] == 0 else []
    # ---- evidence tags (a query can carry several) ---------------------------------------------------------
    tags: list[str] = []
    if best_cov is not None and best_cov < 0.5 and not b_ok:
        tags.append("vocabulary_mismatch")
    elif rec["retriever_profile"] == "dense_only_ok":
        tags.append("vocabulary_mismatch")
    if rec["retriever_profile"] == "bm25_only_ok":
        tags.append("semantic_mismatch")
    best_rel_formula = any(feats.get(c).get("formula_heavy") for c in rel)
    if (set(q.tags) & {"numerical", "formula"}) or ((rec["features"]["has_digit"] or rec["features"]["formula_words"]) and best_rel_formula):
        tags.append("numerical_formula")
    elif best_rel_formula and not b_ok and not d_ok:
        tags.append("numerical_formula")
    if q.question_type == "multi_passage" or len(rel_docs) >= 2:
        tags.append("multi_passage")
    miss_adj = [c for c in rel if c not in ranked[FINAL] and any(feats.adjacent(c, r) and grades.get(r, 0) <= 1 for r in ranked[FINAL])]
    if miss_adj:
        tags.append("chunk_boundary")
    d_all = rec["distractors_final"] + rec["distractors_pre_filter"]
    if any(d["bibliography_like"] for d in d_all) or any(feats.get(c).get("bibliography_like") for c in ranked[FINAL][:3] if c not in rel):
        tags.append("bibliography_contamination")
    if rec["features"]["n_content_tokens"] <= 4:
        tags.append("query_ambiguity")
    rec["evidence_tags"] = sorted(set(tags))
    rec["adjacent_missed_relevant"] = sorted(miss_adj)
    rec["primary_failure_category"] = primary_category(rec, rel, feats) if rec["imperfect"] else None
    return rec


def primary_category(rec: Mapping[str, Any], rel: frozenset[str], feats: ChunkFeatures) -> str:
    """One flat label per imperfect query; observed distractor properties first, then query-side evidence (documented in the report)."""
    d1 = rec["distractors_final"][0] if rec["distractors_final"] else None
    rel_front = any(feats.get(c).get("front_matter") for c in rel)
    if rec["final_stage"] == "missing_relevant_candidates":
        return ("relevant_chunk_lost_by_reranker" if rec.get("missing_detail") == "relevant_in_hybrid_top10_lost_by_reranker" else "missing_relevant_candidates")
    if rec["final_failure_locus"] == "wrong_document":
        return "cross_document_confusion"
    if rec["partial_recall_failure"]:
        return "multi_passage_recall_shortfall"
    if d1 and d1["front_matter"] and not rel_front:
        return "front_matter_overview_chunk_outranks_detail"
    if d1 and d1["adjacent_to_relevant"]:
        return "chunk_boundary_adjacent_confusion"
    if "numerical_formula" in rec["evidence_tags"]:
        return "numerical_formula"
    if d1 and d1["same_document_as_relevant"]:
        return "same_document_topical_distractor"
    return "other"


# --------------------------------------------------------------------------- #
# Reranker analysis (uses the Phase 12 live dump: all 50 rerank candidates with scores)
# --------------------------------------------------------------------------- #
def rerank_case(q: ds.EvalQuery, live: Mapping[str, Any], grades: Mapping[str, int], feats: ChunkFeatures,
                rec: Mapping[str, Any]) -> dict[str, Any]:
    pool = list(live["hybrid_top"])                       # hybrid ranks 1..50
    rr = {c: tuple(v) for c, v in live["rerank_all"].items()}   # chunk -> (rerank rank, ce score)
    rel = rm.relevant_ids(grades)
    hyb_rank = {c: i for i, c in enumerate(pool, start=1)}
    rr_top5 = sorted(rr, key=lambda c: rr[c][0])[:5]
    hy_top5 = pool[:5]
    rel_in_pool = [c for c in pool if c in rel]
    rel_rr_ranks = sorted(rr[c][0] for c in rel_in_pool)
    # oracle ordering of the pool with the known grades (unjudged counted as 0: a lower bound on headroom)
    oracle = sorted(pool, key=lambda c: -grades.get(c, 0))
    ora = bm.query_metrics(oracle[:10], grades)
    demoted = [c for c in hy_top5 if c in rel and c not in rr_top5]
    promoted = [c for c in rr_top5 if c not in hy_top5 and c not in rel]
    promoted_depth = [{"chunk_id": c, "hybrid_rank": hyb_rank.get(c), "rerank_rank": rr[c][0], "grade": grades.get(c),
                       "ce_score": rr[c][1]} for c in promoted]
    top_rel_score = max((rr[c][1] for c in rel_in_pool), default=None)
    top_rr_wrong = next((c for c in sorted(rr, key=lambda c: rr[c][0]) if c not in rel), None)
    if rec["pairwise"]["rerank_effect"] == "unchanged":
        mech = "unchanged"
    elif rec["pairwise"]["rerank_effect"] == "helps":
        mech = "helps"
    else:
        if demoted and promoted:
            mech = "relevant_demoted_and_nonrelevant_promoted"
        elif demoted:
            mech = "relevant_demoted_only"
        elif promoted:
            mech = "nonrelevant_promoted_only"
        else:
            mech = "reordering_within_top5"
    case = {
        "query_id": q.query_id, "effect": rec["pairwise"]["rerank_effect"], "delta_ndcg@5": rec["pairwise"]["rerank_delta_ndcg@5"],
        "mechanism": mech, "top5_identical": rr_top5 == hy_top5, "relevant_in_hybrid_pool50": len(rel_in_pool), "relevant_total_known": len(rel),
        "best_relevant_hybrid_rank": min((hyb_rank[c] for c in rel_in_pool), default=None),
        "best_relevant_rerank_rank": rel_rr_ranks[0] if rel_rr_ranks else None,
        "candidate_generation_failure": not rel_in_pool,   # no relevant chunk in the reranker's input
        "ranking_failure_after_rerank": bool(rel_in_pool) and rel_rr_ranks[0] > 1,
        "relevant_demoted_out_of_top5": demoted, "nonrelevant_promoted_into_top5": promoted_depth,
        "oracle_ndcg@5_on_pool": ora["ndcg@5"], "hybrid_ndcg@5": rec["configs"]["hybrid"]["ndcg@5"],
        "rerank_ndcg@5": rec["configs"]["hybrid_rerank"]["ndcg@5"],
        "relevant_hybrid_ranks": sorted(hyb_rank[c] for c in rel_in_pool),
        "demoted_ce_scores": [rr[c][1] for c in demoted], "promoted_ce_scores": [rr[c][1] for c in promoted],
        "ce_margin_promoted_minus_demoted": (round(max(rr[c][1] for c in promoted) - max(rr[c][1] for c in demoted), 3) if demoted and promoted else None),
        "top_relevant_ce_score": top_rel_score, "top_wrong_ce_score": rr[top_rr_wrong][1] if top_rr_wrong else None,
        "ce_margin_wrong_minus_relevant": (round(rr[top_rr_wrong][1] - top_rel_score, 3)
                                           if top_rr_wrong and top_rel_score is not None else None),
        "demoted_features": [{k: feats.get(c).get(k) for k in ("tokens", "formula_heavy", "bibliography_like", "index", "front_matter")} | {"chunk_id": c,
                             "hybrid_rank": hyb_rank[c], "rerank_rank": rr[c][0]} for c in demoted],
        "promoted_features": [{k: feats.get(p["chunk_id"]).get(k) for k in ("tokens", "formula_heavy", "bibliography_like", "index", "front_matter")}
                              | {"chunk_id": p["chunk_id"]} for p in promoted_depth],
        "promoted_same_document_as_relevant": [p["chunk_id"] for p in promoted_depth
                                               if any(feats.get(p["chunk_id"]).get("doc") == feats.get(r).get("doc") for r in rel)],
        "promoted_adjacent_to_relevant": [p["chunk_id"] for p in promoted_depth if any(feats.adjacent(p["chunk_id"], r) for r in rel)],
    }
    case["promoted_depth_gt10"] = sum((p["hybrid_rank"] or 99) > 10 for p in promoted_depth)
    case["promoted_depth_6_10"] = sum(5 < (p["hybrid_rank"] or 99) <= 10 for p in promoted_depth)
    case["promoted_unjudged"] = sum(p["grade"] is None for p in promoted_depth)
    return case


# --------------------------------------------------------------------------- #
# Complementarity
# --------------------------------------------------------------------------- #
def complementarity(recs: Sequence[Mapping[str, Any]], runs: Mapping[str, Mapping[str, Any]], book: bm.LabelBook,
                    ks: Sequence[int] = (5, 10)) -> dict[str, Any]:
    grades = book.grades("primary")
    out: dict[str, Any] = {}
    for k in ks:
        pair = Counter()
        q_cnt = Counter()
        hyb_lost, hyb_gain, union_total = 0, 0, 0
        gap_q, gaps = 0, []
        for r in recs:
            qid = r["query_id"]
            rel = rm.relevant_ids(grades[qid])
            top = {c: set(runs[c][qid]["retrieved"].chunk_ids[:k]) for c in ("bm25", "dense", "hybrid", "hybrid_rerank")}
            b, d, h = top["bm25"] & rel, top["dense"] & rel, top["hybrid"] & rel
            for c in b | d:
                pair["both" if c in b and c in d else "bm25_only" if c in b else "dense_only"] += 1
            union = b | d
            union_total += len(union)
            hyb_lost += len(union - h)
            hyb_gain += len(h - union)
            pair["relevant_total"] += len(rel)
            pair["relevant_missed_by_both_retrievers"] += len(rel - union)
            q_cnt["queries"] += 1
            q_cnt["dense_found_relevant_bm25_missed"] += bool(d and not b)
            q_cnt["bm25_found_relevant_dense_missed"] += bool(b and not d)
            q_cnt["neither_found_any"] += bool(not b and not d)
            q_cnt["both_found_some"] += bool(b and d)
            q_cnt["dense_adds_something_bm25_lacks"] += bool(d - b)
            q_cnt["bm25_adds_something_dense_lacks"] += bool(b - d)
            q_cnt["hybrid_misses_a_relevant_chunk_a_single_retriever_had"] += bool(union - h)
            q_cnt["hybrid_surfaces_relevant_neither_retriever_had_in_topk"] += bool(h - union)
            if len(union - h) > 0 or len(h - union) > 0:
                gap_q += 1
        out[f"top{k}"] = {"relevant_chunk_pairs": dict(pair), "queries": dict(q_cnt),
                          "rrf_lost_vs_union": hyb_lost, "rrf_gained_vs_union": hyb_gain, "union_relevant_pairs": union_total}
    ndcg = {c: st.fmean(r["configs"][c]["ndcg@10"] for r in recs) for c in CONFIGS}
    oracle = st.fmean(r["pairwise"]["oracle_best_single_ndcg@10"] for r in recs)
    out["ndcg@10"] = {"mean": {c: round(v, 4) for c, v in ndcg.items()}, "oracle_best_of_bm25_dense": round(oracle, 4),
                      "headroom_hybrid_vs_oracle_best_single": round(oracle - ndcg["hybrid"], 4)}
    out["queries_hybrid_below_best_single"] = sum(r["pairwise"]["hybrid_below_best_single"] for r in recs)
    out["queries_hybrid_above_both"] = sum(r["configs"]["hybrid"]["ndcg@10"] > max(r["configs"]["bm25"]["ndcg@10"], r["configs"]["dense"]["ndcg@10"]) + EPS
                                            for r in recs)
    return out


# --------------------------------------------------------------------------- #
# Slices
# --------------------------------------------------------------------------- #
def slice_table(recs: Sequence[Mapping[str, Any]], key) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in recs:
        for g in (key(r) if isinstance(key(r), list) else [key(r)]):
            groups[str(g)].append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        row: dict[str, Any] = {"n": len(rs)}
        for c in CONFIGS:
            row[c] = {"ndcg@10": round(st.fmean(x["configs"][c]["ndcg@10"] for x in rs), 3),
                      "hit@1": round(st.fmean(x["configs"][c]["hit@1"] for x in rs), 3)}
        row["final_stage"] = dict(Counter(x["final_stage"] for x in rs))
        row["rerank_effect"] = dict(Counter(x["pairwise"]["rerank_effect"] for x in rs))
        out[g] = row
    return out



# --------------------------------------------------------------------------- #
# Driver (development set only)
# --------------------------------------------------------------------------- #
def run(dataset: ds.Dataset, raw: Mapping[str, Any], book: bm.LabelBook, chunks: Mapping[str, Mapping[str, Any]],
        live: Mapping[str, Any], phase12_regression: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build every Stage 3 artefact in memory: per-query records, reranker cases, complementarity, slices."""
    feats = ChunkFeatures(chunks)
    grades = book.grades("primary")
    runs = raw["runs"]
    recs, cases = [], []
    for q in dataset.queries:
        if not q.answerable or not rm.relevant_ids(grades[q.query_id]):
            continue
        rec = analyse_query(q, runs, grades[q.query_id], book, feats)
        recs.append(rec)
        if q.query_id in live:
            case = rerank_case(q, live[q.query_id], grades[q.query_id], feats, rec)
            cases.append(case)
            rec["rerank_mechanism"] = case["mechanism"]
    p12_hurt = set()
    if phase12_regression is not None:
        p12_hurt = {d["query_id"] for d in phase12_regression["per_query_deltas"] if d["delta_ndcg@5"] < 0}
    for c in cases:
        c["hurt_in_phase12_report"] = c["query_id"] in p12_hurt
    pool_whatif = pool_depth_whatif(live, grades, [c["query_id"] for c in cases])
    return {"records": recs, "rerank_cases": cases, "pool_whatif": pool_whatif, "phase12_hurt_ids": sorted(p12_hurt),
            "complementarity": complementarity(recs, runs, book),
            "slices": {"category": slice_table(recs, lambda r: r["category"]), "difficulty": slice_table(recs, lambda r: r["difficulty"]),
                       "question_type": slice_table(recs, lambda r: r["question_type"]),
                       "tag": slice_table([r for r in recs if r["tags"]], lambda r: r["tags"])}}


def pool_depth_whatif(live: Mapping[str, Any], grades: Mapping[str, Mapping[str, int]], qids: Sequence[str],
                      depths: Sequence[int] = (10, 20, 30, 50)) -> dict[str, Any]:
    """Diagnostic only (NOT a tuned setting): re-order the first K hybrid candidates with the cached cross-encoder scores."""
    out = {}
    for k in depths:
        rows = []
        for q in qids:
            order = sorted(live[q]["hybrid_top"][:k], key=lambda c: live[q]["rerank_all"][c][0])
            rows.append(bm.query_metrics(order[:10], grades[q]))
        out[f"pool{k}"] = {m: _mean(r[m] for r in rows) for m in ("ndcg@5", "ndcg@10", "hit_rate@1", "mrr")} | {"n_queries": len(rows)}
    return out


def _binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    from math import comb
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def _mean(xs) -> float:
    xs = list(xs)
    return round(st.fmean(xs), 4) if xs else float("nan")


def pool_depth_coverage(cases: Sequence[Mapping[str, Any]], depths: Sequence[int] = (5, 10, 20, 30, 50)) -> dict[str, Any]:
    """How deep the hybrid list must be to contain the relevant chunks (the reranker's candidate-generation ceiling)."""
    out = {}
    tot = sum(c["relevant_total_known"] for c in cases)
    for d in depths:
        out[f"top{d}"] = {"queries_with_a_relevant_chunk": round(sum(any(r <= d for r in c["relevant_hybrid_ranks"]) for c in cases) / len(cases), 4),
                          "share_of_all_relevant_chunks": round(sum(sum(r <= d for r in c["relevant_hybrid_ranks"]) for c in cases) / tot, 4)}
    return out


def summarise(out: Mapping[str, Any], chunks: Mapping[str, Mapping[str, Any]], feats: ChunkFeatures) -> dict[str, Any]:
    recs, cases = out["records"], out["rerank_cases"]
    n = len(recs)
    s: dict[str, Any] = {"label": bm.BANNER, "dataset": "development v3 (answerable queries with >=1 relevant chunk)", "n_queries": n,
                         "label_view": "primary", "relevant_definition": "grade >= 2; unjudged never counted as irrelevant"}
    s["mean_metrics"] = {c: {k: _mean(r["configs"][c][k] for r in recs) for k in ("hit@1", "mrr", "ndcg@5", "ndcg@10", "precision@5", "recall@10_norm",
                                                                                     "doc_hit@1", "doc_hit@5", "doc_precision@5")} for c in CONFIGS}
    pw = lambda k: sum(bool(r["pairwise"][k]) for r in recs)
    d = [r["pairwise"]["bm25_minus_dense_ndcg@10"] for r in recs]
    hb = [r["configs"]["hybrid"]["ndcg@10"] - r["configs"]["bm25"]["ndcg@10"] for r in recs]
    hd = [r["configs"]["hybrid"]["ndcg@10"] - r["configs"]["dense"]["ndcg@10"] for r in recs]
    hs = [r["configs"]["hybrid"]["ndcg@10"] - r["pairwise"]["oracle_best_single_ndcg@10"] for r in recs]
    s["pairwise_ndcg@10"] = {"bm25_beats_dense": pw("bm25_beats_dense"), "dense_beats_bm25": pw("dense_beats_bm25"),
                             "tied": n - pw("bm25_beats_dense") - pw("dense_beats_bm25"),
                             f"bm25_beats_dense_by_>={MATERIAL}": sum(x >= MATERIAL for x in d), f"dense_beats_bm25_by_>={MATERIAL}": sum(x <= -MATERIAL for x in d),
                             "hybrid_below_bm25": pw("hybrid_below_bm25"), f"hybrid_below_bm25_by_>={MATERIAL}": sum(x <= -MATERIAL for x in hb),
                             "hybrid_above_bm25": sum(x > EPS for x in hb), "hybrid_below_dense": pw("hybrid_below_dense"),
                             f"hybrid_below_dense_by_>={MATERIAL}": sum(x <= -MATERIAL for x in hd), "hybrid_above_dense": sum(x > EPS for x in hd),
                             "hybrid_below_best_single": pw("hybrid_below_best_single"), f"hybrid_below_best_single_by_>={MATERIAL}": sum(x <= -MATERIAL for x in hs)}
    s["query_coverage_by_relevant_chunk"] = {  # does lexical overlap explain which retriever wins? (validation of the vocabulary-mismatch rule)
        "mean_coverage_when_bm25_beats_dense": _mean(r["best_relevant_query_coverage"] for r in recs if r["pairwise"]["bm25_beats_dense"]),
        "mean_coverage_when_dense_beats_bm25": _mean(r["best_relevant_query_coverage"] for r in recs if r["pairwise"]["dense_beats_bm25"]),
        "ndcg@10_by_coverage_bin": {nm: {"n": len(g), **{c: _mean(x["configs"][c]["ndcg@10"] for x in g) for c in CONFIGS}} for nm, g in
                                     (("coverage<0.6", [r for r in recs if r["best_relevant_query_coverage"] < 0.6]),
                                      ("0.6<=coverage<0.8", [r for r in recs if 0.6 <= r["best_relevant_query_coverage"] < 0.8]),
                                      ("coverage>=0.8", [r for r in recs if r["best_relevant_query_coverage"] >= 0.8]))}}
    s["retriever_profile_counts"] = dict(Counter(r["retriever_profile"] for r in recs))
    s["final_stage_counts"] = dict(Counter(r["final_stage"] for r in recs))
    s["missing_detail_counts"] = dict(Counter(r["missing_detail"] for r in recs if r["missing_detail"]))
    s["final_failure_locus_counts"] = dict(Counter(r["final_failure_locus"] for r in recs if r["final_failure_locus"]))
    imp = [r for r in recs if r["imperfect"]]
    s["imperfect_queries"] = {"n": len(imp), "ids": [r["query_id"] for r in imp],
                              "primary_category_counts": dict(Counter(r["primary_failure_category"] for r in imp)),
                              "primary_category_ids": {c: [r["query_id"] for r in imp if r["primary_failure_category"] == c] for c in sorted({r["primary_failure_category"] for r in imp})},
                              "evidence_tag_counts_imperfect": dict(Counter(t for r in imp for t in r["evidence_tags"])),
                              "evidence_tag_counts_all_queries": dict(Counter(t for r in recs for t in r["evidence_tags"])),
                              "imperfect_without_any_tag": sum(not r["evidence_tags"] for r in imp)}
    # front-matter / overview chunks
    allc = [feats.get(c) for c in chunks]
    base = sum(bool(f["front_matter"]) for f in allc) / len(allc)
    d1 = [r["distractors_final"][0] for r in imp if r["distractors_final"]]
    prom = [p for c in cases if c["effect"] == "hurts" for p in c["promoted_features"]]
    top1_all = [feats.get(r["_top1"]) for r in recs] if recs and "_top1" in recs[0] else []
    s["front_matter"] = {"definition": f"page_start <= {FRONT_PAGES} or chunk_index <= {FRONT_CHUNKS}", "share_of_all_chunks": round(base, 4),
                         "share_of_top1_distractors_in_imperfect_queries": round(sum(bool(x["front_matter"]) for x in d1) / max(len(d1), 1), 4), "n_top1_distractors": len(d1),
                         "n_front_matter_top1_distractors": sum(bool(x["front_matter"]) for x in d1),
                         "exact_binomial_p_vs_base_rate": round(_binom_sf(sum(bool(x["front_matter"]) for x in d1), len(d1), base), 6),
                         "note": "hypothesis-generating: the front-matter definition was chosen after reading failing cases; not corrected for multiple looks",
                         "share_of_reranker_promoted_chunks_in_hurt_queries": round(sum(bool(p["front_matter"]) for p in prom) / max(len(prom), 1), 4), "n_promoted": len(prom)}
    comp = [r for r in recs if r["features"]["compound_query"]]
    non = [r for r in recs if not r["features"]["compound_query"]]
    s["compound_queries"] = {"n_compound": len(comp), "n_other": len(non),
                             "final_hit@1_compound": _mean(r["configs"][FINAL]["hit@1"] for r in comp), "final_hit@1_other": _mean(r["configs"][FINAL]["hit@1"] for r in non),
                             "final_ndcg@10_compound": _mean(r["configs"][FINAL]["ndcg@10"] for r in comp), "final_ndcg@10_other": _mean(r["configs"][FINAL]["ndcg@10"] for r in non),
                             "imperfect_rate_compound": _mean(r["imperfect"] for r in comp), "imperfect_rate_other": _mean(r["imperfect"] for r in non),
                             "verdict": "compound (two-part) questions are NOT harder for this pipeline; hypothesis not supported"}
    # reranker
    hurt = [c for c in cases if c["effect"] == "hurts"]
    helps = [c for c in cases if c["effect"] == "helps"]
    unch = [c for c in cases if c["effect"] == "unchanged"]
    by = {r["query_id"]: r for r in recs}
    tr = lambda g: dict(Counter(f"{int(by[c['query_id']]['configs']['hybrid']['hit@1'])}->{int(by[c['query_id']]['configs']['hybrid_rerank']['hit@1'])}" for c in g))
    s["reranker"] = {
        "n_cases_with_live_pool": len(cases), "note": "q001-q104 only; q105-q120 have depth-10 runs but no 50-candidate rerank dump",
        "effect_counts": dict(Counter(c["effect"] for c in cases)),
        "phase12_hurt_ids_reproduced_exactly": sorted(c["query_id"] for c in hurt) == out["phase12_hurt_ids"],
        "hurt_mechanism_counts": dict(Counter(c["mechanism"] for c in hurt)),
        "delta_ndcg@5": {"hurt_mean": _mean(c["delta_ndcg@5"] for c in hurt), "hurt_median": round(st.median([c["delta_ndcg@5"] for c in hurt]), 4),
                         "hurt_worse_than_-0.2": sum(c["delta_ndcg@5"] < -0.2 for c in hurt), "helps_mean": _mean(c["delta_ndcg@5"] for c in helps),
                         "helps_median": round(st.median([c["delta_ndcg@5"] for c in helps]), 4)},
        "hit@1_transitions_hybrid_to_rerank": {"hurt_queries": tr(hurt), "helps_queries": tr(helps), "all": tr(cases)},
        "best_relevant_rerank_rank_in_hurt_queries": dict(Counter(min(c["best_relevant_rerank_rank"] or 99, 11) for c in hurt)),
        "candidate_generation_failures": [c["query_id"] for c in cases if c["candidate_generation_failure"]],
        "ranking_failures_after_rerank_(relevant_in_pool_not_first)": sum(c["ranking_failure_after_rerank"] for c in cases),
        "pool_depth_coverage": pool_depth_coverage(cases),
        "mean_ndcg@5": {k: _mean(c[k] for c in cases) for k in ("hybrid_ndcg@5", "rerank_ndcg@5", "oracle_ndcg@5_on_pool")},
        "promoted_chunks_in_hurt_queries": {"n": len(prom), "from_hybrid_rank_6_10": sum(c["promoted_depth_6_10"] for c in hurt),
                                            "from_hybrid_rank_gt10": sum(c["promoted_depth_gt10"] for c in hurt),
                                            "grade_counts": dict(Counter(p["grade"] for c in hurt for p in c["nonrelevant_promoted_into_top5"])),
                                            "same_document_as_relevant": sum(len(c["promoted_same_document_as_relevant"]) for c in hurt),
                                            "adjacent_to_relevant": sum(len(c["promoted_adjacent_to_relevant"]) for c in hurt),
                                            "formula_heavy_share": round(sum(bool(p["formula_heavy"]) for p in prom) / max(len(prom), 1), 4),
                                            "front_matter_share": s["front_matter"]["share_of_reranker_promoted_chunks_in_hurt_queries"]},
        "demoted_relevant_chunks_in_hurt_queries": {"n": sum(len(c["demoted_features"]) for c in hurt),
                                                    "formula_heavy_share": round(sum(bool(f["formula_heavy"]) for c in hurt for f in c["demoted_features"]) / max(sum(len(c["demoted_features"]) for c in hurt), 1), 4),
                                                    "mean_tokens": _mean(f["tokens"] for c in hurt for f in c["demoted_features"])},
        "ce_margin_promoted_minus_demoted_hurt": {"mean": _mean(c["ce_margin_promoted_minus_demoted"] for c in hurt if c["ce_margin_promoted_minus_demoted"] is not None),
                                                  "median": round(st.median([c["ce_margin_promoted_minus_demoted"] for c in hurt if c["ce_margin_promoted_minus_demoted"] is not None]), 3),
                                                  "n_within_1.0": sum(abs(c["ce_margin_promoted_minus_demoted"]) <= 1.0 for c in hurt if c["ce_margin_promoted_minus_demoted"] is not None)},
        "pool_depth_whatif_diagnostic_not_tuning": out["pool_whatif"],
        "promoted_hybrid_rank_bins_in_hurt_queries": dict(Counter("6-10" if p["hybrid_rank"] <= 10 else "11-20" if p["hybrid_rank"] <= 20 else "21-30" if p["hybrid_rank"] <= 30 else "31-50"
                                                                   for c in hurt for p in c["nonrelevant_promoted_into_top5"])),
        "unchanged_ids": [c["query_id"] for c in unch], "unchanged_with_identical_top5": sum(c["top5_identical"] for c in unch),
        "formula_numerical_tagged_queries": {r["query_id"]: r["pairwise"]["rerank_effect"] for r in recs if set(r["tags"]) & {"formula", "numerical"}},
    }
    # bibliography filter
    s["bibliography_filter"] = {"queries_where_filter_changed_ranking": pw("ranking_changed_by_filter"), "effect_counts_ndcg@5": dict(Counter(r["pairwise"]["filter_effect"] for r in recs)),
                                "queries_with_removed_chunks": sum(bool(r["pairwise"]["filter_removed"]) for r in recs),
                                "removed_chunks_total": sum(len(r["pairwise"]["filter_removed"]) for r in recs),
                                "removed_chunks_that_were_relevant": sum(len(r["pairwise"]["filter_removed_relevant"]) for r in recs),
                                "queries_with_bibliography_like_distractor_in_imperfect": sum("bibliography_contamination" in r["evidence_tags"] for r in imp)}
    s["complementarity"] = out["complementarity"]
    s["slices"] = out["slices"]
    return s


def write_outputs(out: Mapping[str, Any], summary: Mapping[str, Any], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"per_query": out_dir / "per_query_error_analysis.jsonl", "reranker": out_dir / "reranker_cases.jsonl", "summary": out_dir / "summary.json"}
    with open(paths["per_query"], "w", encoding="utf-8", newline="\n") as fh:
        for r in out["records"]:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    with open(paths["reranker"], "w", encoding="utf-8", newline="\n") as fh:
        for c in out["rerank_cases"]:
            fh.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
    paths["summary"].write_text(json.dumps(summary, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return paths


# --------------------------------------------------------------------------- #
# Entry point: python -m src.evaluation.error_analysis
# --------------------------------------------------------------------------- #
DEV_RUNS = (ds.EVAL_DIR / "pooling" / "retrieval_runs_v2.json", ds.EVAL_DIR / "pooling" / "v3_dev" / "retrieval_runs_v2.json")
DEV_GRADES = ds.EVAL_DIR / "pooling" / "ai_pooled_grades_v3_depth10.json"
LIVE_RERANK = ds.EVAL_DIR / "results" / "v2" / "regression_live.json"
PHASE12_REGRESSION = ds.EVAL_DIR / "results" / "v2" / "reranker_regression.json"
OUT_DIR = ds.EVAL_DIR / "results" / "v3_error_analysis"


def main(out_dir: Path = OUT_DIR) -> dict[str, Path]:
    from src.evaluation import versioning as ver
    dset = ds.load_dataset(ver.dataset_path("v3"))
    book = bm.LabelBook(dset, bm.load_extra_grades(DEV_GRADES))
    raw = bm.load_merged_runs(DEV_RUNS)
    chunks = load_chunks(ds.CHUNKS_PATH)
    live = json.loads(LIVE_RERANK.read_text(encoding="utf-8"))
    p12 = json.loads(PHASE12_REGRESSION.read_text(encoding="utf-8"))
    out = run(dset, raw, book, chunks, live, p12)
    summary = summarise(out, chunks, ChunkFeatures(chunks))
    return write_outputs(out, summary, out_dir)


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
