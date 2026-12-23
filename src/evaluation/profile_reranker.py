"""Where does the reranker's time go? A measurement script, not an optimisation.

Production code is NOT modified or re-implemented. The real ``Reranker`` runs unchanged on top of ``TimedBackend``, a thin
wrapper around the real cross-encoder backend that records how long each backend call takes. Stages:

* ``model_load``        constructing the cross-encoder (measured once, in this process: cold)
* ``token_count``       the per-chunk tokenization the reranker does to check the length limit
* ``score``             the backend ``score`` calls; inside them ``score_precheck_tokenize`` (the pair tokenization used for
                        the over-length guard) and ``score_predict`` (``CrossEncoder.predict``: tokenize again + forward)
* ``other``             what is left of the call: pair construction, de-duplication, sorting, result building (post-processing)

Micro-benchmarks split the forward pass from tokenization, and measure candidate count, batch size, de-duplication, length
bucketing, thread count and dynamic int8 quantization. Quantization and bucketing are measured for their effect on scores and
rankings (they would change production behaviour), so they are recommendations only. All numbers are wall-clock on this machine.
"""

from __future__ import annotations

import statistics
import time
from typing import Any, Callable, Mapping, Sequence  # noqa: E402

import numpy as np


class TimedBackend:
    """Same interface as the cross-encoder backend; accumulates per-method wall time and call counts."""

    def __init__(self, inner: Any, clock: Callable[[], float] = time.perf_counter) -> None:
        self._inner, self._clock = inner, clock
        self.reset()

    def reset(self) -> None:
        self.t = {"token_count": 0.0, "truncate_text": 0.0, "score": 0.0, "score_precheck_tokenize": 0.0, "score_predict": 0.0}
        self.calls = {k: 0 for k in self.t}
        self.pairs_scored = 0

    # -- the backend protocol the reranker uses -------------------------------- #
    max_length = property(lambda self: self._inner.max_length)
    pair_special_tokens = property(lambda self: self._inner.pair_special_tokens)

    def describe(self) -> dict[str, Any]:
        return self._inner.describe()

    def _timed(self, key: str, fn: Callable[..., Any], *a: Any) -> Any:
        t0 = self._clock()
        try:
            return fn(*a)
        finally:
            self.t[key] += self._clock() - t0
            self.calls[key] += 1

    def token_count(self, text: str) -> int:
        return self._timed("token_count", self._inner.token_count, text)

    def truncate_text(self, text: str, max_tokens: int) -> str:
        return self._timed("truncate_text", self._inner.truncate_text, text, max_tokens)

    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        self.pairs_scored += len(pairs)
        return self._timed("score", self._inner.score, pairs)


def split_score_internals(backend: Any, pairs: Sequence[tuple[str, str]]) -> dict[str, float]:
    """Seconds spent in the two halves of the real ``SentenceTransformersCrossEncoder.score`` for one batch of pairs:
    the over-length pre-check tokenization and ``CrossEncoder.predict`` (which tokenizes again, then runs the model)."""
    import torch
    t0 = time.perf_counter()
    backend._tok([q for q, _ in pairs], [d for _, d in pairs], add_special_tokens=True, truncation=False, padding=False, verbose=False)
    t1 = time.perf_counter()
    backend._model.predict(list(pairs), batch_size=len(pairs), show_progress_bar=False, activation_fn=torch.nn.Identity(),
                           convert_to_numpy=True)
    t2 = time.perf_counter()
    return {"precheck_tokenize_s": t1 - t0, "predict_s": t2 - t1}


def split_tokenize_forward(backend: Any, pairs: Sequence[tuple[str, str]], repeats: int = 3) -> dict[str, float]:
    """Median seconds for tokenization (padded batch, as the model sees it) vs the forward pass alone, same pairs."""
    import torch
    tok_t, fwd_t = [], []
    model = backend._model.model
    model.eval()
    for _ in range(repeats):
        t0 = time.perf_counter()
        enc = backend._tok([q for q, _ in pairs], [d for _, d in pairs], padding=True, truncation=True,
                           max_length=backend.max_length, return_tensors="pt")
        t1 = time.perf_counter()
        with torch.no_grad():
            model(**enc)
        t2 = time.perf_counter()
        tok_t.append(t1 - t0)
        fwd_t.append(t2 - t1)
    return {"tokenize_s": statistics.median(tok_t), "forward_s": statistics.median(fwd_t),
            "padded_tokens": int(enc["input_ids"].numel()), "real_tokens": int(enc["attention_mask"].sum())}


def summarize(values: Sequence[float]) -> dict[str, float]:
    v = sorted(values)
    if not v:
        return {"n": 0}
    return {"n": len(v), "median_s": round(statistics.median(v), 5), "mean_s": round(sum(v) / len(v), 5), "min_s": round(v[0], 5),
            "max_s": round(v[-1], 5), "p90_s": round(v[min(len(v) - 1, int(0.9 * len(v)))], 5)}


def stage_breakdown(rows: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """Median seconds per stage and each stage's share of the median total, from per-call timing rows
    (``total`` plus the ``TimedBackend`` stage keys); ``other`` = total - token_count - truncate_text - score."""
    stages: dict[str, list[float]] = {}
    for r in rows:
        other = r["total"] - r["token_count"] - r["truncate_text"] - r["score"]
        for k, v in (("total", r["total"]), ("token_count", r["token_count"]), ("score", r["score"]),
                     ("score_precheck_tokenize", r.get("score_precheck_tokenize", 0.0)),
                     ("score_predict", r.get("score_predict", 0.0)), ("other", other)):
            stages.setdefault(k, []).append(v)
    med = {k: statistics.median(v) for k, v in stages.items()}
    total = med.get("total") or 1.0
    return {k: {"median_s": round(m, 5), "share_of_total": round(m / total, 4)} for k, m in med.items()}


def rank_agreement(a: Sequence[str], b: Sequence[str], k: int = 5) -> dict[str, float]:
    """How much two rankings agree on their top-K: set overlap and whether the order is identical."""
    sa, sb = list(a)[:k], list(b)[:k]
    return {"top_k_overlap": round(len(set(sa) & set(sb)) / max(1, k), 4), "identical_order": float(sa == sb)}


def rerank_from_scores(hybrid_top: Sequence[str], scores: Mapping[str, Sequence[float]], n_candidates: int, top_k: int = 10) -> list[str]:
    """What the reranker would return if it only scored the first ``n_candidates`` hybrid results, derived from the cross-encoder
    scores of a full run. A pair's score does not depend on the other candidates, so this equals a real smaller run (ties keep
    hybrid order, as the production tie rule does)."""
    pool = list(hybrid_top)[:n_candidates]
    order = sorted(range(len(pool)), key=lambda i: (-round(scores[pool[i]][1], 4), i))
    return [pool[i] for i in order[:top_k]]


def quality_by_candidate_count(live: Mapping[str, Mapping[str, Any]], grades: Mapping[str, Mapping[str, int]],
                               counts: Sequence[int] = (50, 30, 20, 10), k: int = 5) -> dict[str, Any]:
    """Macro nDCG@K / precision@K / recall@K and top-K agreement with the 50-candidate result, per candidate count (offline)."""
    from src.evaluation import retrieval_metrics as rm
    out: dict[str, Any] = {}
    full = {q: rerank_from_scores(v["hybrid_top"], v["rerank_all"], max(counts)) for q, v in live.items()}
    for n in counts:
        per, agree = {}, []
        for q, v in live.items():
            g = grades.get(q, {})
            ranked = rerank_from_scores(v["hybrid_top"], v["rerank_all"], n)
            agree.append(rank_agreement(full[q], ranked, k)["top_k_overlap"])
            if rm.relevant_ids(g):
                per[q] = rm.evaluate_query(ranked, g, (k, 10))
        agg = rm.macro_average(per)
        out[str(n)] = {"queries": len(per), f"ndcg@{k}": agg.get(f"ndcg@{k}"), f"precision@{k}": agg.get(f"precision@{k}"),
                       f"recall@{k}": agg.get(f"recall@{k}"), "mrr": agg.get("mrr"), "ndcg@10": agg.get("ndcg@10"),
                       f"mean_top{k}_overlap_with_{max(counts)}": round(sum(agree) / max(1, len(agree)), 4)}
    return out


def duplicate_stats(texts_per_query: Sequence[Sequence[str]]) -> dict[str, Any]:
    total = sum(len(t) for t in texts_per_query)
    unique = sum(len(set(t)) for t in texts_per_query)
    return {"queries": len(texts_per_query), "candidates": total, "unique_texts": unique, "duplicates": total - unique,
            "duplicate_share": round((total - unique) / total, 4) if total else 0.0}
