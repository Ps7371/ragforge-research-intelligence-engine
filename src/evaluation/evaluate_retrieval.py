"""Retrieval experiment runner: five configurations, one dataset, one set of judgments. No API access, no generation.

Configurations (production modules and their public APIs only; nothing is re-implemented here):

    bm25                    ``BM25Index.search``
    dense                   ``DenseIndex.search``                   (BGE query instruction applied by the module)
    hybrid                  ``hybrid_search``                       (RRF, k=60, 100 BM25 + 100 dense candidates)
    hybrid_rerank           ``rerank_search``                       (hybrid top ``rerank_candidates`` re-scored by the cross-encoder)
    hybrid_rerank_filter    ``rerank_search`` + ``select_context_chunks``   (what the generator does: rerank a pool of
                            ``filter_pool_factor * top_k`` chunks, drop bibliography chunks, keep the first ``top_k`` survivors)

Documented differences forced by the existing interfaces:

* Every configuration is asked for ``top_k`` results ONCE, and metrics at smaller K are computed on prefixes of that list.
  This is valid because each retriever's top-K is a prefix of its top-K' for K < K'. (The filter configuration obeys the same
  rule: its survivors are examined in rank order and the first K are kept.)
* ``hybrid_rerank`` can only reorder the hybrid top ``rerank_candidates`` (default 50), so its recall is bounded by that pool.
* Scores are RECORDED but not comparable across configurations (BM25, cosine, RRF and a cross-encoder logit are different
  scales); only rank-based metrics are compared. ``score_type`` is stored beside every score.
* Latency is the warm wall time of the whole call for that configuration, median of ``repeats`` runs; the first call of each
  configuration (index and model loading) is timed separately as cold start and excluded from the warm statistics.
"""

from __future__ import annotations

import hashlib
import logging
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from src.evaluation import performance_metrics as pm
from src.evaluation import retrieval_metrics as rm
from src.evaluation.dataset import EvalQuery

log = logging.getLogger("evaluate_retrieval")

CONFIGS = ("bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_filter")
CONFIG_LABELS = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid RRF", "hybrid_rerank": "Hybrid + Reranker",
                 "hybrid_rerank_filter": "Hybrid + Reranker + Filter"}
SCORE_TYPES = {"bm25": "bm25", "dense": "cosine", "hybrid": "rrf", "hybrid_rerank": "cross_encoder_logit",
               "hybrid_rerank_filter": "cross_encoder_logit"}


@dataclass(frozen=True)
class RetrievalSettings:
    top_k: int = 10
    rerank_candidates: int = 50
    filter_pool_factor: int = 3  # the generator reranks 3x as many chunks as it keeps, then filters
    repeats: int = 3  # timed runs per query and configuration (rankings come from the first)
    ks: tuple[int, ...] = rm.DEFAULT_KS

    def __post_init__(self) -> None:
        for name in ("top_k", "rerank_candidates", "filter_pool_factor", "repeats"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{name} must be a positive integer, got {v!r}")
        ks = rm.check_ks(self.ks)
        if max(ks) > self.top_k:
            raise ValueError(f"the largest K ({max(ks)}) cannot exceed top_k ({self.top_k})")
        object.__setattr__(self, "ks", ks)

    @property
    def filter_pool(self) -> int:
        return min(self.rerank_candidates, self.filter_pool_factor * self.top_k)

    def to_dict(self) -> dict[str, Any]:
        return {"top_k": self.top_k, "ks": list(self.ks), "rerank_candidates": self.rerank_candidates,
                "filter_pool_factor": self.filter_pool_factor, "filter_pool": self.filter_pool, "repeats": self.repeats}


@dataclass
class Backends:
    """The callables a run uses. ``default_backends()`` wires the production modules; tests inject fakes."""

    bm25: Callable[[str, int], Sequence[Any]]
    dense: Callable[[str, int], Sequence[Any]]
    hybrid: Callable[[str, int], Sequence[Any]]
    rerank: Callable[[str, int, int], Sequence[Any]]  # (query, top_k, candidates)
    select: Callable[..., Any]  # context_quality.select_context_chunks
    detector: Callable[[], Any] | None = None
    rerank_only: Callable[[str, Sequence[Any], int], Sequence[Any]] | None = None  # (query, candidates, top_k), no hybrid step


#: Queries whose rerank call needed the explicit ``truncate`` fallback (filled by ``default_backends``; hashes only, never text).
OVERLENGTH_FALLBACKS: list[dict[str, Any]] = []


def default_backends() -> Backends:
    """Production retrievers, imported lazily (loading them pulls in torch and the embedding model)."""
    from src import bm25_retrieval as br
    from src import context_quality as cq
    from src import dense_retrieval as dr
    from src import hybrid_retrieval as hy
    from src import reranker as rr

    def rerank_with_fallback(q: str, k: int, c: int) -> Sequence[Any]:
        """Production policy first (``overlength="error"``). A query so long that (query, chunk) pairs exceed the cross-encoder limit
        raises ``OverlengthError``; the pair would otherwise be silently cut, so the retry uses the explicit ``truncate`` policy and
        the event is recorded in ``OVERLENGTH_FALLBACKS`` (reported with the run). Queries that fit are unaffected."""
        try:
            return rr.rerank_search(q, k, c)
        except rr.OverlengthError as exc:
            OVERLENGTH_FALLBACKS.append({"query_sha256": hashlib.sha256(q.encode("utf-8")).hexdigest(), "query_chars": len(q),
                                         "message": str(exc)[:160]})
            return rr.rerank_search(q, k, c, reranker=rr.get_reranker(overlength="truncate"))

    return Backends(
        bm25=lambda q, k: br.get_default_index().search(q, k),
        dense=lambda q, k: dr.get_default_dense_index().search(q, k),
        hybrid=lambda q, k: hy.hybrid_search(q, k),
        rerank=rerank_with_fallback,
        select=cq.select_context_chunks, detector=cq.get_default_detector,
        rerank_only=lambda q, pool, k: rr.rerank(q, pool, k))


def _score(r: Any) -> float | None:
    for attr in ("rerank_score", "rrf_score", "score"):
        v = getattr(r, attr, None)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


@dataclass(frozen=True)
class Retrieved:
    """One configuration's ranked answer to one query."""

    chunk_ids: tuple[str, ...]
    doc_ids: tuple[str | None, ...]
    ranks: tuple[int, ...]
    scores: tuple[float | None, ...]
    removed_by_filter: tuple[str, ...] = ()
    filter_applied: bool | None = None


def _pack(results: Sequence[Any], removed: Sequence[str] = (), applied: bool | None = None) -> Retrieved:
    ids = tuple(r.chunk_id for r in results)
    return Retrieved(ids, tuple(getattr(r, "doc_id", None) for r in results), tuple(range(1, len(ids) + 1)),
                     tuple(_score(r) for r in results), tuple(removed), applied)


def retrieve(config: str, query: str, backends: Backends, settings: RetrievalSettings) -> Retrieved:
    """Run one configuration for one query and return its top ``settings.top_k`` chunks, best first."""
    k = settings.top_k
    if config == "bm25":
        return _pack(backends.bm25(query, k))
    if config == "dense":
        return _pack(backends.dense(query, k))
    if config == "hybrid":
        return _pack(backends.hybrid(query, k))
    if config == "hybrid_rerank":
        return _pack(backends.rerank(query, k, settings.rerank_candidates))
    if config == "hybrid_rerank_filter":
        pool = backends.rerank(query, settings.filter_pool, settings.rerank_candidates)
        detector = backends.detector() if backends.detector is not None else None
        sel = backends.select(pool, k, detector=detector, enabled=True, query=query)
        return _pack(sel.kept, [d.chunk_id for d in sel.removed], sel.filter_applied)
    raise ValueError(f"unknown configuration {config!r}; choose from {CONFIGS}")


def check_configs(configs: Sequence[str] | None) -> tuple[str, ...]:
    if configs is None:
        return CONFIGS
    bad = [c for c in configs if c not in CONFIGS]
    if bad:
        raise ValueError(f"unknown configuration(s) {bad}; choose from {CONFIGS}")
    if not configs:
        raise ValueError("no configurations selected")
    return tuple(dict.fromkeys(configs))


def run_retrieval(queries: Sequence[EvalQuery], backends: Backends, settings: RetrievalSettings | None = None,
                  configs: Sequence[str] | None = None) -> dict[str, Any]:
    """Run every selected configuration over ``queries``; no metrics yet (see ``score_run``).

    The first call of each configuration is a cold start (index/model loading) and is timed separately; every query is then
    run ``settings.repeats`` times for warm latency. Returns ``{"cold_start_s", "runs": {config: {query_id: record}}}``
    where a record holds the ranking plus ``latency_s`` (list of warm timings) and ``stable`` (all repeats agreed).
    """
    settings = settings or RetrievalSettings()
    configs = check_configs(configs)
    if not queries:
        raise ValueError("no queries to run")
    cold: dict[str, float] = {}
    runs: dict[str, dict[str, dict[str, Any]]] = {c: {} for c in configs}
    for cfg in configs:
        _, cold[cfg] = pm.time_call(retrieve, cfg, queries[0].question, backends, settings)
        for q in queries:
            box: dict[str, Retrieved] = {}

            def once(cfg=cfg, q=q, box=box) -> Retrieved:
                r = retrieve(cfg, q.question, backends, settings)
                box["last"] = r
                return r

            first, times = pm.measure(once, settings.repeats)
            runs[cfg][q.query_id] = {"retrieved": first, "latency_s": [round(t, 6) for t in times],
                                     "stable": box["last"].chunk_ids == first.chunk_ids}
    return {"cold_start_s": {c: round(t, 6) for c, t in cold.items()}, "runs": runs, "settings": settings.to_dict()}


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score_run(raw: Mapping[str, Any], queries: Sequence[EvalQuery], ks: Sequence[int] | None = None) -> dict[str, Any]:
    """Metrics per configuration from ``run_retrieval`` output and the dataset's judgments."""
    judgments = {q.query_id: q.grades for q in queries}
    ks = tuple(ks) if ks is not None else tuple(raw["settings"]["ks"])
    out: dict[str, Any] = {}
    for cfg, per_query in raw["runs"].items():
        rankings = {qid: list(rec["retrieved"].chunk_ids) for qid, rec in per_query.items()}
        main = rm.evaluate_run(rankings, judgments, ks)
        cond = rm.evaluate_condensed(rankings, judgments, ks)
        lat = [t for rec in per_query.values() for t in rec["latency_s"]]
        medians = [pm.summarize_latency(rec["latency_s"])["median"] for rec in per_query.values()]
        judged = {f"judged@{k}": round(sum(rm.judged_fraction_at_k(rankings[qid], judgments[qid], k)
                                           for qid in main["per_query"]) / max(1, len(main["per_query"])), 6) for k in ks}
        out[cfg] = {"metrics": main, "condensed_list_aggregate": cond["aggregate"], "judged_coverage": judged,
                    "latency_all_runs_s": pm.summarize_latency(lat),
                    "latency_per_query_median_s": pm.summarize_latency(medians),
                    "unstable_queries": sorted(qid for qid, rec in per_query.items() if not rec["stable"])}
    return out


def serialise_runs(raw: Mapping[str, Any], queries: Sequence[EvalQuery]) -> dict[str, Any]:
    """The per-query record the spec asks for: id, text, chunk/doc ids, ranks, scores, labels, latency, configuration."""
    by_id = {q.query_id: q for q in queries}
    out: dict[str, Any] = {}
    for cfg, per_query in raw["runs"].items():
        recs = []
        for qid, rec in per_query.items():
            q, r = by_id[qid], rec["retrieved"]
            grades = q.grades
            recs.append({"query_id": qid, "query": q.question, "configuration": cfg, "score_type": SCORE_TYPES[cfg],
                         "chunk_ids": list(r.chunk_ids), "document_ids": list(r.doc_ids), "ranks": list(r.ranks),
                         "scores": list(r.scores), "relevance_labels": [grades.get(c) for c in r.chunk_ids],
                         "latency_s": rec["latency_s"], "stable_across_repeats": rec["stable"],
                         "removed_by_filter": list(r.removed_by_filter), "filter_applied": r.filter_applied})
        out[cfg] = recs
    return out


# --------------------------------------------------------------------------- #
# Comparisons between configurations
# --------------------------------------------------------------------------- #
def compare_configs(scored: Mapping[str, Any], a: str, b: str, metric: str = "ndcg@5", eps: float = 1e-9) -> dict[str, Any]:
    """Queries where ``b`` is better / worse / equal to ``a`` on ``metric`` (same included queries by construction)."""
    pa, pb = scored[a]["metrics"]["per_query"], scored[b]["metrics"]["per_query"]
    better, worse, same = [], [], []
    for qid in sorted(set(pa) & set(pb)):
        d = pb[qid][metric] - pa[qid][metric]
        row = {"query_id": qid, f"{a}": pa[qid][metric], f"{b}": pb[qid][metric], "delta": round(d, 6)}
        (better if d > eps else worse if d < -eps else same).append(row)
    return {"a": a, "b": b, "metric": metric, "b_better": better, "b_worse": worse, "tied": len(same)}


def hybrid_vs_components(scored: Mapping[str, Any], metric: str = "ndcg@5", eps: float = 1e-9) -> dict[str, Any]:
    """Queries where hybrid beats BOTH single retrievers, and where it is below the better of the two."""
    pb, pd, ph = (scored[c]["metrics"]["per_query"] for c in ("bm25", "dense", "hybrid"))
    beats_both, below_best = [], []
    for qid in sorted(set(pb) & set(pd) & set(ph)):
        best = max(pb[qid][metric], pd[qid][metric])
        row = {"query_id": qid, "bm25": pb[qid][metric], "dense": pd[qid][metric], "hybrid": ph[qid][metric]}
        if ph[qid][metric] > best + eps:
            beats_both.append(row)
        elif ph[qid][metric] < best - eps:
            below_best.append(row)
    return {"metric": metric, "hybrid_beats_both": beats_both, "hybrid_below_best_single": below_best}


def filter_effects(raw: Mapping[str, Any], queries: Sequence[EvalQuery], k: int = 5) -> list[dict[str, Any]]:
    """Queries where bibliography filtering changed the top-K context, with the judged grade of what left and entered."""
    by_id = {q.query_id: q for q in queries}
    rr_runs, fl_runs = raw["runs"].get("hybrid_rerank", {}), raw["runs"].get("hybrid_rerank_filter", {})
    out = []
    for qid in sorted(set(rr_runs) & set(fl_runs)):
        before, after = rr_runs[qid]["retrieved"].chunk_ids[:k], fl_runs[qid]["retrieved"].chunk_ids[:k]
        if before == after:
            continue
        g = by_id[qid].grades
        out.append({"query_id": qid, "removed": [c for c in before if c not in after],
                    "added": [c for c in after if c not in before],
                    "removed_grades": {c: g.get(c) for c in before if c not in after},
                    "added_grades": {c: g.get(c) for c in after if c not in before},
                    "removed_by_filter_in_pool": list(fl_runs[qid]["retrieved"].removed_by_filter)})
    return out


def error_examples(raw: Mapping[str, Any], queries: Sequence[EvalQuery], config: str, k: int = 5,
                   limit: int = 6) -> dict[str, list[dict[str, Any]]]:
    """False positives (judged grade 0 in the top K) and false negatives (relevant chunks missing from the top K)."""
    by_id = {q.query_id: q for q in queries}
    fps, fns = [], []
    for qid, rec in raw["runs"][config].items():
        q = by_id[qid]
        if not q.has_relevant:
            continue
        top = list(rec["retrieved"].chunk_ids)
        g = q.grades
        for rank, c in enumerate(top[:k], start=1):
            if g.get(c) == 0:
                fps.append({"query_id": qid, "chunk_id": c, "rank": rank})
        for c in sorted(q.relevant_set):
            if c not in top[:k]:
                fns.append({"query_id": qid, "chunk_id": c, "rank_in_top_k_list": top.index(c) + 1 if c in top else None})
    return {"false_positives_judged_0": fps[:limit], "false_negatives": fns[:limit],
            "n_false_positives": len(fps), "n_false_negatives": len(fns)}


def paired_bootstrap(a: Mapping[str, float], b: Mapping[str, float], *, n_resamples: int = 2000, seed: int = 0,
                     confidence: float = 0.95) -> dict[str, Any]:
    """Paired bootstrap of mean(b - a) over queries present in both maps. Deterministic for a given seed.

    With few queries the interval is wide; an interval that contains 0 means the difference is NOT distinguishable from
    sampling noise on this dataset, whatever the point estimate says.
    """
    qids = sorted(set(a) & set(b))
    if not qids:
        return {"n": 0, "mean_diff": None, "ci_low": None, "ci_high": None, "excludes_zero": None}
    d = [b[q] - a[q] for q in qids]
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n_resamples))
    lo = means[int(((1 - confidence) / 2) * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 - (1 - confidence) / 2) * n_resamples))]
    return {"n": len(d), "mean_diff": round(sum(d) / len(d), 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6),
            "excludes_zero": bool(lo > 0 or hi < 0), "resamples": n_resamples, "seed": seed, "confidence": confidence}


def pairwise_significance(scored: Mapping[str, Any], pairs: Sequence[tuple[str, str]], metrics: Sequence[str] = ("ndcg@5", "mrr")
                          ) -> list[dict[str, Any]]:
    out = []
    for a, b in pairs:
        if a in scored and b in scored:
            for m in metrics:
                pa = {q: v[m] for q, v in scored[a]["metrics"]["per_query"].items()}
                pb = {q: v[m] for q, v in scored[b]["metrics"]["per_query"].items()}
                out.append({"a": a, "b": b, "metric": m, **paired_bootstrap(pa, pb)})
    return out


def unanswerable_analysis(raw: Mapping[str, Any], queries: Sequence[EvalQuery], config: str = "hybrid_rerank") -> dict[str, Any]:
    """Top-1 score of ``config`` for answerable vs unanswerable queries (descriptive: can a score threshold separate them?)."""
    if config not in raw["runs"]:
        return {"config": config, "available": False}
    top1 = {"answerable": [], "unanswerable": []}
    for q in queries:
        rec = raw["runs"][config].get(q.query_id)
        if rec and rec["retrieved"].scores and rec["retrieved"].scores[0] is not None:
            top1["answerable" if q.answerable else "unanswerable"].append(
                {"query_id": q.query_id, "top1_score": rec["retrieved"].scores[0]})
    stat = lambda xs: ({"n": len(xs), "min": round(min(x["top1_score"] for x in xs), 4),  # noqa: E731
                        "mean": round(sum(x["top1_score"] for x in xs) / len(xs), 4),
                        "max": round(max(x["top1_score"] for x in xs), 4)} if xs else {"n": 0})
    ans, una = top1["answerable"], top1["unanswerable"]
    overlap = bool(ans and una and max(x["top1_score"] for x in una) >= min(x["top1_score"] for x in ans))
    return {"config": config, "available": True, "score_type": SCORE_TYPES[config], "answerable_top1": stat(ans),
            "unanswerable_top1": stat(una), "unanswerable_scores": una,
            "ranges_overlap": overlap,
            "note": "descriptive only; with overlapping ranges no single score threshold separates answerable from unanswerable queries"}
