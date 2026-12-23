"""Reranker regression investigation: where and why the cross-encoder made a query worse than plain hybrid retrieval.

Read-only analysis of retrieval runs and relevance grades; no reranker parameter is changed and nothing is re-implemented.
For one query the report shows the BM25, dense, hybrid and reranked top-10 with scores and grades, each reranked chunk's
ORIGINAL hybrid rank (needs the hybrid top-50 that the reranker saw, collected live for the investigated queries), the
metric deltas, and the automatically detectable SIGNALS. The final cause is a human-style judgment recorded separately
(``regression_assessment.json``, labelled AI analysis) because deciding "retrieval behaviour or wrong label" means reading the chunks.

Cause categories: relevant_chunk_demoted, irrelevant_chunk_promoted, query_ambiguity, acronym_terminology_mismatch,
weak_relevance_judgment, other.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from src.evaluation import retrieval_metrics as rm
from src.evaluation.dataset import RELEVANT_MIN_GRADE

CAUSES = ("relevant_chunk_demoted", "irrelevant_chunk_promoted", "query_ambiguity", "acronym_terminology_mismatch",
          "weak_relevance_judgment", "other")
DELTA_METRICS = ("precision@5", "recall@5", "mrr", "ndcg@5")
EPS = 1e-9


def metric_row(ranked: Sequence[str], grades: Mapping[str, int]) -> dict[str, float]:
    m = rm.evaluate_query(ranked, grades)
    return {k: m[k] for k in DELTA_METRICS}


def deltas(raw: Mapping[str, Any], grades: Mapping[str, Mapping[str, int]], qids: Sequence[str] | None = None,
           a: str = "hybrid", b: str = "hybrid_rerank") -> list[dict[str, Any]]:
    """Per-query metric change from config ``a`` to ``b`` for queries that have a relevant chunk (worst nDCG@5 change first)."""
    rows = []
    for qid in (qids if qids is not None else sorted(grades)):
        g = grades.get(qid, {})
        if not any(v >= RELEVANT_MIN_GRADE for v in g.values()) or qid not in raw["runs"][a] or qid not in raw["runs"][b]:
            continue
        ma = metric_row(raw["runs"][a][qid]["retrieved"].chunk_ids, g)
        mb = metric_row(raw["runs"][b][qid]["retrieved"].chunk_ids, g)
        rows.append({"query_id": qid, **{f"{m}_{a}": ma[m] for m in DELTA_METRICS}, **{f"{m}_{b}": mb[m] for m in DELTA_METRICS},
                     **{f"delta_{m}": round(mb[m] - ma[m], 6) for m in DELTA_METRICS}})
    return sorted(rows, key=lambda r: (r["delta_ndcg@5"], r["query_id"]))


def regressions(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in rows if r["delta_ndcg@5"] < -EPS]


def _top(raw: Mapping[str, Any], cfg: str, qid: str, grades: Mapping[str, int], chunks: Mapping[str, Mapping[str, Any]],
         origin: Mapping[str, int] | None = None, snippet: int = 220) -> list[dict[str, Any]]:
    r = raw["runs"][cfg][qid]["retrieved"]
    out = []
    for rank, cid, score in zip(r.ranks, r.chunk_ids, r.scores):
        row = {"rank": rank, "chunk_id": cid, "score": None if score is None else round(score, 4), "grade": grades.get(cid),
               "snippet": " ".join(chunks[cid]["chunk_text"].split())[:snippet] if cid in chunks else None}
        if origin is not None:
            row["hybrid_rank"] = origin.get(cid)
        out.append(row)
    return out


def build_case(qid: str, question: str, raw: Mapping[str, Any], grades: Mapping[str, int], chunks: Mapping[str, Mapping[str, Any]],
               live: Mapping[str, Any] | None = None, rationales: Mapping[str, str] | None = None) -> dict[str, Any]:
    """One query's comparison. ``live`` (optional) = ``{"hybrid_top": [chunk_id...], "rerank_all": {chunk_id: (rank, score)}}``,
    the hybrid top-N the reranker saw and every candidate's cross-encoder rank and score."""
    hyb_rank = {c: i for i, c in enumerate(live["hybrid_top"], start=1)} if live else None
    relevant = sorted((c for c, g in grades.items() if g >= RELEVANT_MIN_GRADE), key=lambda c: (-grades[c], c))
    case: dict[str, Any] = {"query_id": qid, "query": question,
                            "relevant_chunks": [{"chunk_id": c, "grade": grades[c], "rationale": (rationales or {}).get(c),
                                                 "hybrid_rank": hyb_rank.get(c) if hyb_rank else None,
                                                 "cross_encoder_rank": (live["rerank_all"].get(c) or [None, None])[0] if live else None,
                                                 "cross_encoder_score": (live["rerank_all"].get(c) or [None, None])[1] if live else None}
                                                for c in relevant],
                            "bm25_top10": _top(raw, "bm25", qid, grades, chunks), "dense_top10": _top(raw, "dense", qid, grades, chunks),
                            "hybrid_top10": _top(raw, "hybrid", qid, grades, chunks),
                            "reranked_top10": _top(raw, "hybrid_rerank", qid, grades, chunks, hyb_rank)}
    mh = metric_row(raw["runs"]["hybrid"][qid]["retrieved"].chunk_ids, grades)
    mr = metric_row(raw["runs"]["hybrid_rerank"][qid]["retrieved"].chunk_ids, grades)
    case["metrics"] = {"hybrid": mh, "hybrid_rerank": mr, "delta": {m: round(mr[m] - mh[m], 6) for m in DELTA_METRICS}}
    case["signals"] = signals(case)
    return case


def signals(case: Mapping[str, Any]) -> dict[str, Any]:
    """Facts that can be read off the ranking (not a verdict): what left the top-5, what entered, and with what labels."""
    hyb5 = [r["chunk_id"] for r in case["hybrid_top10"][:5]]
    rr5 = case["reranked_top10"][:5]
    rr5_ids = [r["chunk_id"] for r in rr5]
    rel = {r["chunk_id"] for r in case["relevant_chunks"]}
    demoted = [c for c in hyb5 if c in rel and c not in rr5_ids]
    entered = [r for r in rr5 if r["chunk_id"] not in hyb5]
    promoted_bad = [r["chunk_id"] for r in entered if (r["grade"] or 0) < RELEVANT_MIN_GRADE and r["grade"] is not None]
    promoted_unjudged = [r["chunk_id"] for r in entered if r["grade"] is None]
    return {"relevant_demoted_out_of_top5": demoted, "entered_top5": [r["chunk_id"] for r in entered],
            "entered_top5_judged_not_relevant": promoted_bad, "entered_top5_unjudged": promoted_unjudged,
            "relevant_in_hybrid_top5": [c for c in hyb5 if c in rel], "relevant_in_reranked_top5": [c for c in rr5_ids if c in rel],
            "relevant_chunks_not_in_reranked_top10": [c for c in sorted(rel) if c not in [r["chunk_id"] for r in case["reranked_top10"]]]}


def to_markdown(cases: Sequence[Mapping[str, Any]], assessments: Mapping[str, Mapping[str, Any]] | None = None) -> str:
    assessments = assessments or {}
    out = ["# Reranker regression investigation", "",
           "Read-only analysis; reranker parameters were not changed. Scores of different configurations are on different scales.",
           "Grades shown are the dataset's AI grades unless stated; `-` means the chunk was not judged.", ""]
    for c in cases:
        d = c["metrics"]["delta"]
        out += [f"## {c['query_id']}: {c['query']}", "",
                "Metric change hybrid -> hybrid+rerank: " + ", ".join(f"{m} {c['metrics']['hybrid'][m]:.3f} -> "
                                                                       f"{c['metrics']['hybrid_rerank'][m]:.3f} ({d[m]:+.3f})" for m in DELTA_METRICS), ""]
        out += ["Relevant chunks:", ""]
        for r in c["relevant_chunks"]:
            out.append(f"- `{r['chunk_id']}` grade {r['grade']}; hybrid rank {r['hybrid_rank'] or '-'}; "
                       f"cross-encoder rank {r['cross_encoder_rank'] or '-'} (score {r['cross_encoder_score'] if r['cross_encoder_score'] is not None else '-'})")
        for title, key in (("Hybrid top 10", "hybrid_top10"), ("Reranked top 10", "reranked_top10")):
            out += ["", f"{title}:", "", "| rank | chunk | grade | score" + (" | hybrid rank |" if key == "reranked_top10" else " |"),
                    "|---|---|---|---|" + ("---|" if key == "reranked_top10" else "")]
            for r in c[key]:
                g = "-" if r["grade"] is None else r["grade"]
                out.append(f"| {r['rank']} | `{r['chunk_id']}` | {g} | {r['score']}" + (f" | {r.get('hybrid_rank') or '-'} |" if key == "reranked_top10" else " |"))
        s = c["signals"]
        out += ["", f"Signals: relevant chunks demoted out of the top 5: {len(s['relevant_demoted_out_of_top5'])}; chunks that entered "
                    f"the top 5: {len(s['entered_top5'])} (judged not relevant {len(s['entered_top5_judged_not_relevant'])}, "
                    f"unjudged {len(s['entered_top5_unjudged'])}).", ""]
        a = assessments.get(c["query_id"])
        if a:
            out += [f"Assessment (AI analysis, not human-validated): **{a['cause']}**; label vs retrieval: {a['label_or_retrieval']}.", "", a["explanation"], ""]
    return "\n".join(out) + "\n"
