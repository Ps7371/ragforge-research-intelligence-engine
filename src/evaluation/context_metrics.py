"""Context-quality metrics for the chunks that are handed to the generator.

``METRIC_KINDS`` says what each number is, so the report can keep apart what is measured against manually reviewed labels
and what is only a lexical stand-in:

* ``label_based``    deterministic, computed from the dataset's graded judgments (the manual relevance labels).
* ``lexical_proxy``  deterministic word-overlap baseline. NOT a semantic judgment.
* ``llm_judge`` / ``human_review`` are produced elsewhere (``llm_judge.py``, the citation review file) and never here.

Definitions, for a context of N chunks in rank order and a query's judged labels (relevant == grade >= 2):

* Contextual Precision   rank-aware precision: mean of Precision@i over the positions i that hold a relevant chunk
                         (average precision of the context list); 0 when the context has no relevant chunk. It rewards
                         putting relevant chunks FIRST, unlike plain precision.
* Contextual Recall      share of the query's judged-relevant chunks that are in the context. Chunk-level, against the
                         judged set only (so a relevant chunk nobody judged cannot be missed or found).
* Context Relevancy      share of the context's chunks that are relevant; companions: ``mean_grade`` (grades 0..3 averaged
                         over judged chunks, scaled to 0..1), ``noise_share`` (judged grade 0), ``unjudged_share``.
* Key-point coverage     (lexical proxy) share of the expected key points whose content words are mostly present in the
                         context text. It says a key point's words occur, not that the passage supports it.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from src.evaluation import lexical
from src.evaluation.dataset import RELEVANT_MIN_GRADE, EvalQuery

METRIC_KINDS = {
    "contextual_precision": "label_based", "contextual_recall": "label_based", "context_relevancy": "label_based",
    "context_mean_grade": "label_based", "context_noise_share": "label_based", "context_unjudged_share": "label_based",
    "context_hit": "label_based", "bibliography_chunks_in_context": "deterministic_detector",
    "context_tokens_est": "deterministic_estimate", "keypoint_lexical_coverage": "lexical_proxy"}
KEYPOINT_THRESHOLD = 0.6  # share of a key point's content stems that must occur in the context
DECIMALS = 6


def contextual_precision(context_ids: Sequence[str], relevant: frozenset[str] | set[str]) -> float:
    """Average precision of the context list (see module docstring). 0.0 for an empty context or no relevant chunk."""
    if len(set(context_ids)) != len(context_ids):
        raise ValueError("duplicate chunk id in context")
    hits, total = 0, 0.0
    for i, cid in enumerate(context_ids, start=1):
        if cid in relevant:
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


def contextual_recall(context_ids: Sequence[str], relevant: frozenset[str] | set[str]) -> float:
    if not relevant:
        return 0.0
    return len(set(context_ids) & set(relevant)) / len(relevant)


def context_relevancy(context_ids: Sequence[str], grades: Mapping[str, int]) -> dict[str, float]:
    n = len(context_ids)
    if n == 0:
        return {"relevancy": 0.0, "mean_grade": 0.0, "noise_share": 0.0, "unjudged_share": 0.0}
    judged = [grades[c] for c in context_ids if c in grades]
    return {"relevancy": sum(1 for c in context_ids if grades.get(c, 0) >= RELEVANT_MIN_GRADE) / n,
            "mean_grade": (sum(judged) / len(judged) / 3.0) if judged else 0.0,
            "noise_share": sum(1 for g in judged if g == 0) / n,
            "unjudged_share": (n - len(judged)) / n}


def keypoint_lexical_coverage(key_points: Sequence[str], texts: Sequence[str]) -> dict[str, Any]:
    """Lexical-proxy coverage of ``key_points`` by the concatenated ``texts``."""
    have = lexical.stems(" ".join(texts))
    rows = []
    for kp in key_points:
        r = lexical.recall(kp, have)
        rows.append({"key_point": kp, "stem_recall": None if r is None else round(r, 3),
                     "covered": bool(r is not None and r >= KEYPOINT_THRESHOLD)})
    scored = [x for x in rows if x["stem_recall"] is not None]
    return {"coverage": (sum(x["covered"] for x in scored) / len(scored)) if scored else None, "per_key_point": rows}


def evaluate_context(query: EvalQuery, context_ids: Sequence[str], chunk_store: Mapping[str, Mapping[str, Any]],
                     detector: Any | None = None) -> dict[str, Any]:
    """Every context metric for one query and one context (list of chunk ids from the canonical chunk store)."""
    ids = list(context_ids)
    grades, relevant = query.grades, query.relevant_set
    rel = context_relevancy(ids, grades)
    texts = [chunk_store[c]["chunk_text"] for c in ids if c in chunk_store]
    out: dict[str, Any] = {
        "query_id": query.query_id, "context_chunk_ids": ids, "n_chunks": len(ids),
        "contextual_precision": contextual_precision(ids, relevant), "contextual_recall": contextual_recall(ids, relevant),
        "context_hit": 1.0 if set(ids) & set(relevant) else 0.0, "context_relevancy": rel["relevancy"],
        "context_mean_grade": rel["mean_grade"], "context_noise_share": rel["noise_share"],
        "context_unjudged_share": rel["unjudged_share"],
        "context_tokens_est": sum(max(1, round(len(t) / 3.0)) for t in texts)}
    if query.expected_key_points:
        kc = keypoint_lexical_coverage(query.expected_key_points, texts)
        out["keypoint_lexical_coverage"] = kc["coverage"]
    if detector is not None:
        bib = [c for c in ids if c in chunk_store and detector.assess(
            SimpleNamespace(chunk_id=c, chunk_text=chunk_store[c]["chunk_text"])).is_bibliography]
        out["bibliography_chunks_in_context"] = len(bib)
        out["bibliography_chunk_ids"] = bib
    return {k: (round(v, DECIMALS) if isinstance(v, float) else v) for k, v in out.items()}


def aggregate_contexts(per_query: Mapping[str, Mapping[str, Any]]) -> dict[str, float | int]:
    """Macro average of every numeric metric over the given queries (equal weight per query)."""
    if not per_query:
        return {}
    keys = sorted({k for m in per_query.values() for k, v in m.items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "n_chunks"})
    out: dict[str, float | int] = {}
    for k in keys:
        vals = [m[k] for m in per_query.values() if isinstance(m.get(k), (int, float)) and m.get(k) is not None]
        if vals:
            out[k] = round(sum(vals) / len(vals), DECIMALS)
    out["queries"] = len(per_query)
    return out
