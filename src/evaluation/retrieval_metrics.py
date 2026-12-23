"""Ranked-retrieval metrics: Precision@K, Recall@K, Hit Rate@K, MRR and nDCG@K. Pure functions, no I/O, no randomness.

Conventions (all deliberate, all tested):

* A ranking is a list of chunk ids, best first. A duplicate id is an error (a ranking cannot return a chunk twice).
* ``grades`` maps chunk id -> graded relevance 0..3. Chunks absent from it are UNJUDGED and count as non-relevant;
  ``judged_fraction_at_k`` reports how many of the top-K had a judgment so that this assumption stays visible.
* Binary metrics call a chunk relevant when its grade is >= 2 (``RELEVANT_MIN_GRADE``); nDCG uses the grades.
* Precision@K divides by K even if fewer than K chunks were returned (a short list is not rewarded).
* Recall@K divides by ALL judged-relevant chunks of the query, not by the number that fit in the top K, so Recall@1
  is below 1 whenever a query has more than one relevant chunk. It is recall against the JUDGED relevant set.
* MRR uses the rank of the first relevant chunk in the whole returned list (0 if none); ``rr@k`` is the version cut at K.
* nDCG@K = DCG@K / IDCG@K with gain 2**grade - 1 and discount log2(rank + 1). IDCG comes from ALL graded chunks of the
  query, so a ranking cannot exceed 1. If IDCG is 0 (no chunk of grade >= 1) nDCG is defined as 0.0, and such queries are
  excluded from aggregates anyway (see ``evaluate_run``).
* Queries with no relevant chunk (unanswerable ones) are EXCLUDED from the aggregate and reported, never averaged in as 0.
* Aggregates are macro averages: every included query has the same weight regardless of how many chunks it has labelled.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from src.evaluation.dataset import GRADES, RELEVANT_MIN_GRADE, check_grade

DEFAULT_KS = (1, 3, 5, 10)
DECIMALS = 6


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def check_k(k: Any) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"K must be a positive integer, got {k!r}")
    return k


def check_ks(ks: Sequence[int]) -> tuple[int, ...]:
    if isinstance(ks, (str, bytes)) or not isinstance(ks, Sequence) or not ks:
        raise ValueError("ks must be a non-empty sequence of positive integers")
    return tuple(sorted({check_k(k) for k in ks}))


def check_ranking(ranked: Sequence[str]) -> list[str]:
    if isinstance(ranked, (str, bytes)) or not isinstance(ranked, Sequence):
        raise ValueError("a ranking must be a sequence of chunk ids")
    out = list(ranked)
    for cid in out:
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"invalid chunk id in ranking: {cid!r}")
    if len(set(out)) != len(out):
        dup = sorted({c for c in out if out.count(c) > 1})
        raise ValueError(f"duplicate chunk id(s) in ranking: {dup}")
    return out


def check_grades(grades: Mapping[str, int]) -> dict[str, int]:
    if not isinstance(grades, Mapping):
        raise ValueError("grades must be a mapping chunk_id -> grade")
    return {str(cid): check_grade(g) for cid, g in grades.items()}


def relevant_ids(grades: Mapping[str, int], min_grade: int = RELEVANT_MIN_GRADE) -> frozenset[str]:
    return frozenset(cid for cid, g in grades.items() if g >= min_grade)


# --------------------------------------------------------------------------- #
# Single-query metrics
# --------------------------------------------------------------------------- #
def precision_at_k(ranked: Sequence[str], relevant: frozenset[str] | set[str], k: int) -> float:
    k = check_k(k)
    ranked = check_ranking(ranked)
    return sum(1 for c in ranked[:k] if c in relevant) / k


def recall_at_k(ranked: Sequence[str], relevant: frozenset[str] | set[str], k: int) -> float:
    k = check_k(k)
    ranked = check_ranking(ranked)
    if not relevant:
        return 0.0
    return sum(1 for c in ranked[:k] if c in relevant) / len(relevant)


def hit_rate_at_k(ranked: Sequence[str], relevant: frozenset[str] | set[str], k: int) -> float:
    k = check_k(k)
    ranked = check_ranking(ranked)
    return 1.0 if any(c in relevant for c in ranked[:k]) else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: frozenset[str] | set[str], k: int | None = None) -> float:
    """1 / rank of the first relevant chunk (within the top ``k`` if given); 0.0 when there is none."""
    ranked = check_ranking(ranked)
    if k is not None:
        ranked = ranked[:check_k(k)]
    for i, c in enumerate(ranked, start=1):
        if c in relevant:
            return 1.0 / i
    return 0.0


def dcg(gains_by_rank: Sequence[int], k: int | None = None) -> float:
    """DCG of a list of grades in rank order: sum (2**g - 1) / log2(rank + 1)."""
    vals = list(gains_by_rank if k is None else gains_by_rank[:check_k(k)])
    return sum((2 ** check_grade(g) - 1) / math.log2(i + 1) for i, g in enumerate(vals, start=1))


def ndcg_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float:
    k = check_k(k)
    ranked = check_ranking(ranked)
    grades = check_grades(grades)
    ideal = sorted(grades.values(), reverse=True)
    idcg = dcg(ideal, k)
    if idcg == 0.0:
        return 0.0  # documented: nothing to find, so there is nothing to normalise by
    return dcg([grades.get(c, 0) for c in ranked[:k]], k) / idcg


def judged_fraction_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float:
    """Share of the top-K chunks that have any judgment (graded 0..3). 1.0 for an empty list."""
    k = check_k(k)
    top = check_ranking(ranked)[:k]
    return 1.0 if not top else sum(1 for c in top if c in grades) / len(top)


def condense(ranked: Sequence[str], grades: Mapping[str, int]) -> list[str]:
    """The ranking with every UNJUDGED chunk removed (the 'condensed list' sensitivity check)."""
    return [c for c in check_ranking(ranked) if c in grades]


def evaluate_query(ranked: Sequence[str], grades: Mapping[str, int], ks: Sequence[int] = DEFAULT_KS) -> dict[str, float]:
    """All metrics for one query. Keys: precision@K, recall@K, hit_rate@K, rr@K, ndcg@K, mrr, judged@K."""
    ks = check_ks(ks)
    ranked = check_ranking(ranked)
    grades = check_grades(grades)
    rel = relevant_ids(grades)
    out: dict[str, float] = {}
    for k in ks:
        out[f"precision@{k}"] = precision_at_k(ranked, rel, k)
        out[f"recall@{k}"] = recall_at_k(ranked, rel, k)
        out[f"hit_rate@{k}"] = hit_rate_at_k(ranked, rel, k)
        out[f"rr@{k}"] = reciprocal_rank(ranked, rel, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, grades, k)
        out[f"judged@{k}"] = judged_fraction_at_k(ranked, grades, k)
    out["mrr"] = reciprocal_rank(ranked, rel)
    return {k: round(v, DECIMALS) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# Many queries
# --------------------------------------------------------------------------- #
def macro_average(per_query: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """Unweighted mean of each metric over the queries. Empty input gives an empty dict (not zeros)."""
    if not per_query:
        return {}
    keys = sorted(next(iter(per_query.values())))
    n = len(per_query)
    return {k: round(sum(m[k] for m in per_query.values()) / n, DECIMALS) for k in keys}


def evaluate_run(run: Mapping[str, Sequence[str]], judgments: Mapping[str, Mapping[str, int]],
                 ks: Sequence[int] = DEFAULT_KS) -> dict[str, Any]:
    """Per-query and macro-averaged metrics for one configuration.

    ``run`` maps query id -> ranked chunk ids; ``judgments`` maps query id -> {chunk_id: grade}. A query is INCLUDED when
    it has at least one relevant (grade >= 2) chunk; the others are listed in ``excluded`` with the reason, and a query
    that was judged but has no ranking in ``run`` is excluded as ``not_run`` rather than silently scored 0.
    """
    ks = check_ks(ks)
    per_query: dict[str, dict[str, float]] = {}
    excluded: list[dict[str, str]] = []
    for qid in sorted(judgments):
        grades = check_grades(judgments[qid])
        if not relevant_ids(grades):
            excluded.append({"query_id": qid, "reason": "no_relevant_chunks"})
            continue
        if qid not in run:
            excluded.append({"query_id": qid, "reason": "not_run"})
            continue
        per_query[qid] = evaluate_query(run[qid], grades, ks)
    extra = sorted(set(run) - set(judgments))
    for qid in extra:
        excluded.append({"query_id": qid, "reason": "no_judgments"})
    return {"ks": list(ks), "queries_included": len(per_query), "queries_excluded": len(excluded),
            "excluded": excluded, "aggregate": macro_average(per_query), "per_query": per_query,
            "grades": list(GRADES)}


def evaluate_condensed(run: Mapping[str, Sequence[str]], judgments: Mapping[str, Mapping[str, int]],
                       ks: Sequence[int] = DEFAULT_KS) -> dict[str, Any]:
    """Same as ``evaluate_run`` after removing unjudged chunks from every ranking (sensitivity check)."""
    condensed = {qid: condense(r, judgments[qid]) for qid, r in run.items() if qid in judgments}
    return evaluate_run(condensed, judgments, ks)
