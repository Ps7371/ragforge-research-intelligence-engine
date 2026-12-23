"""Phase 13 Stage 5: final held-out metrics, slices, paired CIs, answerability and latency.

Label for every number: AI-annotated, seed-anchored evaluation; no human validation.

This module computes; it never opens a dataset file. The caller (``run_phase13``) hands in the dataset object, the label layers, the
rankings (``run_retrieval`` structure) and the thresholds frozen on development data. Nothing here chooses a configuration, a
threshold or a parameter.

Metric definitions (answerable questions only, relevant = grade >= 2, "primary" view = seed + AI pooled + keyword layers):
* Precision@K  relevant chunks in the top K / K                      (binary; a short list is not rewarded)
* Recall@K     relevant chunks in the top K / all judged-relevant chunks of the question          (binary)
* Hit@K        1 if any relevant chunk is in the top K (passage hit), else 0                      (binary)
* MRR          1 / rank of the first relevant chunk in the returned top 10, 0 if none            (binary)
* MAP@10       sum over relevant ranks of precision at that rank / min(#relevant, 10)            (binary)
* nDCG@K       DCG@K / IDCG@K, gain 2^grade - 1, discount log2(rank+1), IDCG over all graded chunks (GRADED 0-3)
* Judged@K     share of the top K with any judgment (this is Judged Coverage@K)
* Document Hit@K  1 if any of the top K chunks belongs to a paper that holds a relevant chunk (binary)
Unjudged chunks are never treated as grade 0 in any statement of coverage; for the binary and nDCG metrics they count as
non-relevant (conventional) and Judged@K shows how often that happens. A condensed-list sensitivity (unjudged removed) is reported.
"""
from __future__ import annotations

import csv
import math
import statistics as st
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.evaluation import benchmark as bm
from src.evaluation import dataset as ds
from src.evaluation import retrieval_metrics as rm

BANNER = bm.BANNER
MAIN = ("hit_rate@1", "hit_rate@5", "precision@5", "recall@5", "mrr", "ndcg@5", "ndcg@10", "map@10")
ALL_KS = bm.KS
SLICE_METRICS = ("hit_rate@1", "mrr", "ndcg@5", "ndcg@10", "precision@5")
SMALL_N = 15  # slices below this are descriptive only
LABELS = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid RRF", "hybrid_rerank": "Hybrid + reranker (pool 50, no filter)",
          "hybrid_rerank_filter": "Hybrid + reranker + filter (pool 50, frozen baseline)",
          "locked_pool20": "Locked production (pool 20)",
          "rerun_pool50": "Pool 50, same-session re-run", "rerun_pool30": "Pool 30, same-session re-run"}


def _r(x: float | None, n: int = 4) -> float | None:
    return None if x is None else round(x, n)


def per_query(raw: Mapping[str, Any], book: bm.LabelBook, view: str) -> dict[str, dict[str, dict[str, float]]]:
    rows = bm.per_query_table(raw, book, view)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for r in rows:
        if r["included"]:
            out.setdefault(r["config"], {})[r["query_id"]] = {k: v for k, v in r.items() if "@" in k or k in ("mrr",)}
    return out


def doc_hits(raw: Mapping[str, Any], book: bm.LabelBook, doc_of: Mapping[str, str], view: str) -> dict[str, dict[str, dict[str, float]]]:
    """Document Hit@K per config and answerable question: a top-K chunk from a paper that holds a relevant chunk."""
    grades = book.grades(view)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for cfg, per in raw["runs"].items():
        out[cfg] = {}
        for qid, rec in per.items():
            if not book.queries[qid].answerable:
                continue
            rel = rm.relevant_ids(grades[qid])
            if not rel:
                continue
            docs = {doc_of[c] for c in rel}
            ranked = list(rec["retrieved"].chunk_ids)
            out[cfg][qid] = {f"doc_hit@{k}": float(any(doc_of[c] in docs for c in ranked[:k])) for k in ALL_KS}
    return out


def mean_ci(values: Sequence[float]) -> dict[str, Any]:
    lo, hi = bm.bootstrap_ci(list(values))
    return {"n": len(values), "mean": _r(sum(values) / len(values), 4) if values else None, "ci_low": _r(lo), "ci_high": _r(hi)}


def slice_rows(pq: Mapping[str, Mapping[str, float]], groups: Mapping[str, Sequence[str]], metrics: Sequence[str] = SLICE_METRICS) -> list[dict[str, Any]]:
    rows = []
    for g, ids in sorted(groups.items()):
        ids = [q for q in ids if q in pq]
        if not ids:
            continue
        row: dict[str, Any] = {"slice": g, "n": len(ids), "descriptive_only": len(ids) < SMALL_N}
        for m in metrics:
            c = mean_ci([pq[q][m] for q in ids])
            row[m] = c["mean"]
            row[f"{m}_ci"] = [c["ci_low"], c["ci_high"]]
        rows.append(row)
    return rows


def groups_of(dset: ds.Dataset) -> dict[str, dict[str, list[str]]]:
    out: dict[str, dict[str, list[str]]] = {"category": {}, "difficulty": {}, "question_type": {}, "tag": {}}
    for q in dset.queries:
        if not q.answerable:
            continue
        out["category"].setdefault(q.category, []).append(q.query_id)
        out["difficulty"].setdefault(q.difficulty, []).append(q.query_id)
        out["question_type"].setdefault(q.question_type, []).append(q.query_id)
        for t in q.tags:
            out["tag"].setdefault(t, []).append(q.query_id)
    return out


def top1_transitions(a: Mapping[str, Mapping[str, float]], b: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    ids = sorted(set(a) & set(b))
    gains = [q for q in ids if b[q]["hit_rate@1"] > a[q]["hit_rate@1"]]
    losses = [q for q in ids if b[q]["hit_rate@1"] < a[q]["hit_rate@1"]]
    return {"n": len(ids), "gains": gains, "losses": losses, "net": len(gains) - len(losses)}


def top1_profile(raw: Mapping[str, Any], cfg: str, book: bm.LabelBook, doc_of: Mapping[str, str], view: str = "primary") -> dict[str, int]:
    grades = book.grades(view)
    counts = {"relevant": 0, "same_paper_distractor": 0, "other_paper": 0}
    for qid, rec in raw["runs"][cfg].items():
        q = book.queries[qid]
        rel = rm.relevant_ids(grades[qid])
        if not q.answerable or not rel:
            continue
        top = rec["retrieved"].chunk_ids[0]
        docs = {doc_of[c] for c in rel}
        counts["relevant" if top in rel else "same_paper_distractor" if doc_of[top] in docs else "other_paper"] += 1
    return counts


def condensed_means(raw: Mapping[str, Any], cfg: str, book: bm.LabelBook, view: str = "primary") -> dict[str, Any]:
    """Sensitivity: unjudged chunks removed from every ranking before scoring (only judged evidence counts)."""
    grades = book.grades(view)
    rows = []
    for qid, rec in raw["runs"][cfg].items():
        if not book.queries[qid].answerable or not rm.relevant_ids(grades[qid]):
            continue
        rows.append(bm.query_metrics(rm.condense(list(rec["retrieved"].chunk_ids), grades[qid]), grades[qid]))
    return {m: _r(sum(r[m] for r in rows) / len(rows), 4) for m in MAIN} | {"n": len(rows)}


def latency_stats(raw: Mapping[str, Any], cfg: str) -> dict[str, Any]:
    per = [st.median(rec["latency_s"]) * 1000 for rec in raw["runs"][cfg].values()]
    per.sort()
    return {"n_questions": len(per), "mean_ms": _r(st.mean(per), 1), "median_ms": _r(st.median(per), 1),
            "p95_ms": _r(per[max(0, math.ceil(0.95 * len(per)) - 1)], 1), "max_ms": _r(per[-1], 1),
            "repeats_per_question": len(next(iter(raw["runs"][cfg].values()))["latency_s"]),
            "cold_start_s": raw.get("cold_start_s", {}).get(cfg)}


def classification(tau: float | None, scores: Mapping[str, float], ans: Sequence[str], una: Sequence[str]) -> dict[str, Any]:
    """Answerability as a classifier: 'answer' = top-1 score >= tau (tau None = never abstain)."""
    answered = (lambda q: True) if tau is None else (lambda q: scores[q] >= tau)
    tp = sum(answered(q) for q in ans)
    fp = sum(answered(q) for q in una)
    fn = len(ans) - tp
    tn = len(una) - fp
    d = lambda a, b: None if b == 0 else round(a / b, 4)  # noqa: E731
    return {"tau": tau, "answerable": len(ans), "unanswerable": len(una), "answered_answerable": tp, "answered_unanswerable": fp,
            "abstained_answerable": fn, "abstained_unanswerable": tn,
            "answer_precision": d(tp, tp + fp), "answer_recall": d(tp, tp + fn),
            "abstain_precision": d(tn, tn + fn), "abstain_recall": d(tn, tn + fp),
            "answered_question_coverage": d(tp + fp, len(ans) + len(una))}


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def table_md(means: Mapping[str, Mapping[str, float]], latency: Mapping[str, Any], order: Sequence[str], n: int) -> str:
    head = f"| Configuration (n = {n} answerable) | Hit@1 | Hit@5 | P@5 | R@5 | MRR | nDCG@5 | nDCG@10 | MAP@10 | Latency mean / median / p95 (ms) |"
    lines = [head, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in order:
        m = means[c]
        lat = latency.get(c)
        ls = "not measured here" if not lat else f"{lat['mean_ms']:,.0f} / {lat['median_ms']:,.0f} / {lat['p95_ms']:,.0f}"
        lines.append(f"| {LABELS.get(c, c)} | " + " | ".join(f"{m[k]:.3f}" for k in MAIN) + f" | {ls} |")
    return "\n".join(lines) + "\n"
