"""Retrieval evaluation split by label provenance, with paired comparisons.

Two label sets are NEVER blended:

* ``human``      queries whose every required review row has a human grade; graded with the human grades only.
* ``ai``         every other query, graded with the AI grades from the dataset (unreviewed).

The headline "human-reviewed" metrics use only the first set. With no human reviews it is empty and reported as
``pending_human_validation`` (no numbers are invented). The AI-label tables are always labelled as such.

Paired comparisons (Hybrid vs BM25, Hybrid vs Dense, Reranker vs Hybrid, Filter vs Reranker) report the mean per-query
difference, a 95% paired bootstrap interval, and the numbers of queries improved / worsened / unchanged. A difference whose
interval contains 0 is not called significant, and with few queries the intervals are wide whatever the point estimate says.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from src.evaluation import evaluate_retrieval as er
from src.evaluation import retrieval_metrics as rm
from src.evaluation.dataset import CATEGORIES, EvalQuery

PAIRS = (("bm25", "hybrid", "Hybrid vs BM25"), ("dense", "hybrid", "Hybrid vs Dense"),
         ("hybrid", "hybrid_rerank", "Reranker vs Hybrid"), ("hybrid_rerank", "hybrid_rerank_filter", "Filter vs Reranker"))
HEADLINE_METRICS = ("precision@5", "recall@5", "hit_rate@5", "mrr", "ndcg@5", "ndcg@10")
COMPARE_METRICS = ("ndcg@5", "mrr", "precision@5", "recall@5")
KS = rm.DEFAULT_KS
EPS = 1e-9
MIN_QUERIES_FOR_INTERVAL = 2


def score_group(raw: Mapping[str, Any], grades_by_query: Mapping[str, Mapping[str, int]], qids: Sequence[str],
                configs: Sequence[str] | None = None, ks: Sequence[int] = KS) -> dict[str, Any]:
    """``evaluate_run`` per configuration restricted to ``qids`` and the given grades (queries without a relevant chunk are excluded)."""
    configs = tuple(configs) if configs is not None else tuple(raw["runs"])
    judg = {q: dict(grades_by_query[q]) for q in qids if q in grades_by_query}
    out: dict[str, Any] = {}
    for cfg in configs:
        run = {q: list(raw["runs"][cfg][q]["retrieved"].chunk_ids) for q in judg if q in raw["runs"][cfg]}
        out[cfg] = rm.evaluate_run(run, judg, ks)
    return out


def paired_comparisons(scored: Mapping[str, Any], pairs=PAIRS, metrics: Sequence[str] = COMPARE_METRICS,
                       n_resamples: int = 2000, seed: int = 0) -> list[dict[str, Any]]:
    """Per pair and metric: n, mean difference (b - a), 95% CI, improved / worsened / unchanged query counts and the verdict."""
    rows: list[dict[str, Any]] = []
    for a, b, label in pairs:
        if a not in scored or b not in scored:
            continue
        for m in metrics:
            pa = {q: v[m] for q, v in scored[a]["per_query"].items()}
            pb = {q: v[m] for q, v in scored[b]["per_query"].items()}
            qids = sorted(set(pa) & set(pb))
            d = [pb[q] - pa[q] for q in qids]
            row: dict[str, Any] = {"comparison": label, "a": a, "b": b, "metric": m, "n_queries": len(qids),
                                   "improved": sum(x > EPS for x in d), "worsened": sum(x < -EPS for x in d),
                                   "unchanged": sum(abs(x) <= EPS for x in d)}
            if len(qids) < MIN_QUERIES_FOR_INTERVAL:
                row.update(mean_diff=round(sum(d) / len(d), 6) if d else None, ci_low=None, ci_high=None, excludes_zero=None,
                           verdict="not enough queries for an interval; no significance claim")
            else:
                bs = er.paired_bootstrap(pa, pb, n_resamples=n_resamples, seed=seed)
                row.update(mean_diff=bs["mean_diff"], ci_low=bs["ci_low"], ci_high=bs["ci_high"], excludes_zero=bs["excludes_zero"],
                           verdict=("95% interval excludes 0 (difference unlikely to be sampling noise on this query set)"
                                    if bs["excludes_zero"] else "95% interval includes 0: no significance claim"))
            rows.append(row)
    return rows


def split_queries(queries: Sequence[EvalQuery], fully_reviewed: Sequence[str]) -> dict[str, list[str]]:
    """Query-id groups. ``human_*`` need human review; ``ai_*`` are the AI-labelled (unreviewed) remainder."""
    full = set(fully_reviewed)
    groups: dict[str, list[str]] = {"human_reviewed": [q.query_id for q in queries if q.query_id in full],
                                    "unreviewed_ai_labels": [q.query_id for q in queries if q.query_id not in full]}
    for label, pred in (("answerable", lambda q: q.answerable), ("unanswerable", lambda q: not q.answerable)):
        groups[f"human_{label}"] = [q.query_id for q in queries if q.query_id in full and pred(q)]
        groups[f"ai_{label}"] = [q.query_id for q in queries if q.query_id not in full and pred(q)]
    for c in CATEGORIES:
        groups[f"human_category:{c}"] = [q.query_id for q in queries if q.query_id in full and q.category == c]
        groups[f"ai_category:{c}"] = [q.query_id for q in queries if q.query_id not in full and q.category == c]
    return groups


def _summary(scored: Mapping[str, Any]) -> dict[str, Any]:
    return {cfg: {"queries_included": r["queries_included"], "queries_excluded": r["queries_excluded"],
                  "excluded": r["excluded"], "aggregate": r["aggregate"]} for cfg, r in scored.items()}


def evaluate_by_provenance(raw: Mapping[str, Any], queries: Sequence[EvalQuery],
                           human_grades: Mapping[str, Mapping[str, int]], fully_reviewed: Sequence[str]) -> dict[str, Any]:
    """The complete provenance-separated evaluation document."""
    by_id = {q.query_id: q for q in queries}
    groups = split_queries(queries, fully_reviewed)
    ai_grades = {q.query_id: q.grades for q in queries}
    doc: dict[str, Any] = {"label_sets": {
        "human": "human grades only, queries with every required review row graded by a person",
        "ai": "AI grades from the dataset; NOT human-validated; every query not in the human set"},
        "groups": {}, "headline": {}}
    n_human = len(groups["human_reviewed"])
    doc["counts"] = {"queries_total": len(queries), "human_reviewed_queries": n_human,
                     "unreviewed_queries": len(groups["unreviewed_ai_labels"]),
                     "human_graded_judgments": sum(len(human_grades.get(q, {})) for q in groups["human_reviewed"]),
                     "ai_judgments_in_unreviewed_queries": sum(len(by_id[q].judgments) for q in groups["unreviewed_ai_labels"])}
    for name, qids in groups.items():
        if not qids:
            doc["groups"][name] = {"queries": 0, "label_source": "human" if name.startswith("human") else "ai",
                                   "status": "empty" if not name.startswith("human") else "pending_human_validation"}
            continue
        human = name.startswith("human")
        scored = score_group(raw, human_grades if human else ai_grades, qids)
        doc["groups"][name] = {"queries": len(qids), "label_source": "human" if human else "ai",
                               "judgments": sum(len((human_grades if human else ai_grades).get(q, {})) for q in qids),
                               "results": _summary(scored)}
    if n_human:
        scored = score_group(raw, human_grades, groups["human_reviewed"])
        doc["headline"] = {"status": "human_reviewed_subset", "queries": n_human, "label_source": "human",
                           "results": _summary(scored), "paired": paired_comparisons(scored),
                           "caveat": f"{n_human} of {len(queries)} queries are human-reviewed; this subset is not a random sample"}
    else:
        doc["headline"] = {"status": "pending_human_validation", "queries": 0, "label_source": "human",
                           "message": "No query is fully human-reviewed yet, so there are no human-label metrics. Complete the "
                                      "review queue (data/evaluation/review/) and re-run the evaluation."}
    scored_ai = score_group(raw, ai_grades, [q.query_id for q in queries])
    doc["ai_label_all_queries"] = {"label_source": "ai (not human-validated)", "results": _summary(scored_ai),
                                   "paired": paired_comparisons(scored_ai),
                                   "unjudged_note": "ranks 6-10 of new queries may contain unjudged chunks; judged@K is in the pooling coverage"}
    return doc
