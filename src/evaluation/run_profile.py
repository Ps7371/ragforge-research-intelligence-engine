"""Run the reranker profiling experiments (CPU heavy: start it on an otherwise idle machine). Measurement only.

Writes ``data/evaluation/results/v2/performance_profile.json`` and ``performance_profile.md``. No production code is changed
and nothing here calls an API. See ``profile_reranker`` for the stage definitions.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation import dataset as ds
from src.evaluation import profile_reranker as pr
from src.evaluation import versioning as ver

OUT = ds.EVAL_DIR / "results" / "v2"
N_QUERIES = int(os.environ.get("PROFILE_QUERIES", "15"))  # shorter runs: set PROFILE_QUERIES / PROFILE_REPEATS
REPEATS = int(os.environ.get("PROFILE_REPEATS", "3"))


def _median_total(fn, repeats: int = REPEATS) -> float:
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main() -> int:  # pragma: no cover - needs the real models and an idle machine
    t_proc = time.perf_counter()
    import torch
    t_torch = time.perf_counter() - t_proc
    t0 = time.perf_counter()
    import sentence_transformers  # noqa: F401
    t_st = time.perf_counter() - t0

    from src import hybrid_retrieval as hy
    from src import reranker as rr

    dset = ds.load_dataset(ver.dataset_path("v2"))
    qs = [q for q in dset.queries if q.answerable]
    sample = qs[:: max(1, len(qs) // N_QUERIES)][:N_QUERIES]

    # -- cold start: first hybrid search (BM25 + dense index load) then model load --------------------------------- #
    t0 = time.perf_counter()
    pools = {q.query_id: hy.hybrid_search(q.question, 50) for q in sample}
    t_hybrid_first = time.perf_counter() - t0
    t0 = time.perf_counter()
    real = rr.get_cross_encoder_backend()
    t_model_load = time.perf_counter() - t0
    info = real.describe()
    timed = pr.TimedBackend(real)
    reranker = rr.Reranker(backend_factory=lambda: timed, batch_size=rr.DEFAULT_BATCH_SIZE)

    q0 = sample[0]
    t0 = time.perf_counter()
    reranker.rerank_detailed(q0.question, pools[q0.query_id], 10)
    t_first_inference = time.perf_counter() - t0  # cold: first forward pass in this process

    # -- warm stage breakdown through the unchanged production Reranker -------------------------------------------- #
    rows = []
    for q in sample:
        for _ in range(REPEATS):
            timed.reset()
            t0 = time.perf_counter()
            reranker.rerank_detailed(q.question, pools[q.query_id], 10)
            total = time.perf_counter() - t0
            rows.append({"total": total, **{k: timed.t[k] for k in ("token_count", "truncate_text", "score")}})
    # the two halves of backend.score and the tokenize/forward split, measured separately on the same batches
    pre, pred, tokb, fwdb = [], [], [], []
    for q in sample:
        texts = list(dict.fromkeys(c.chunk_text for c in pools[q.query_id]))
        p_t = h_t = 0.0
        for s in range(0, len(texts), rr.DEFAULT_BATCH_SIZE):
            pairs = [(q.question, t) for t in texts[s:s + rr.DEFAULT_BATCH_SIZE]]
            d = pr.split_score_internals(real, pairs)
            p_t += d["precheck_tokenize_s"]
            h_t += d["predict_s"]
        pre.append(p_t)
        pred.append(h_t)
        pairs50 = [(q.question, t) for t in texts]
        d2 = pr.split_tokenize_forward(real, pairs50, repeats=2)
        tokb.append(d2["tokenize_s"])
        fwdb.append(d2["forward_s"])
        last_tf = d2
    for r, a, b in zip(rows, [x for x in pre for _ in range(REPEATS)], [x for x in pred for _ in range(REPEATS)]):
        r["score_precheck_tokenize"], r["score_predict"] = a, b
    breakdown = pr.stage_breakdown(rows)

    # -- experiments ------------------------------------------------------------------------------------------------ #
    exp: dict[str, Any] = {}
    # candidate count (latency; quality is derived offline from the collected cross-encoder scores)
    exp["candidate_count"] = {}
    for n in (50, 30, 20, 10):
        exp["candidate_count"][str(n)] = {"median_total_s": round(statistics.median(
            [_median_total(lambda q=q, n=n: reranker.rerank_detailed(q.question, pools[q.query_id], 10, n_candidates=n)) for q in sample]), 5)}
    # batch size
    exp["batch_size"] = {}
    for b in (8, 16, 32, 50):
        rb = rr.Reranker(backend_factory=lambda: real, batch_size=b)
        exp["batch_size"][str(b)] = {"median_total_s": round(statistics.median(
            [_median_total(lambda q=q, rb=rb: rb.rerank_detailed(q.question, pools[q.query_id], 10)) for q in sample]), 5)}
    # duplicate texts
    exp["duplicate_text_elimination"] = pr.duplicate_stats([[c.chunk_text for c in pools[q.query_id]] for q in sample])
    exp["duplicate_text_elimination"]["note"] = "the production Reranker already scores identical chunk texts once"
    # length bucketing: same batches, sorted by token length
    def run_batches(order):
        for s in range(0, len(order), rr.DEFAULT_BATCH_SIZE):
            real.score(order[s:s + rr.DEFAULT_BATCH_SIZE])
    plain, bucket = [], []
    for q in sample:
        texts = list(dict.fromkeys(c.chunk_text for c in pools[q.query_id]))
        pairs = [(q.question, t) for t in texts]
        srt = sorted(pairs, key=lambda p: real.token_count(p[1]))
        plain.append(_median_total(lambda: run_batches(pairs), 2))
        bucket.append(_median_total(lambda: run_batches(srt), 2))
    exp["length_bucketing"] = {"unsorted_median_s": round(statistics.median(plain), 5), "sorted_median_s": round(statistics.median(bucket), 5),
                               "note": "same scores; only batch composition (padding) differs"}
    # torch threads
    exp["torch_threads"] = {"default": torch.get_num_threads()}
    q = sample[0]
    pairs50 = [(q.question, t) for t in dict.fromkeys(c.chunk_text for c in pools[q.query_id])]
    for n in sorted({1, 2, 4, max(1, torch.get_num_threads())}):
        torch.set_num_threads(n)
        exp["torch_threads"][str(n)] = round(_median_total(lambda: [real.score(pairs50[s:s + 16]) for s in range(0, len(pairs50), 16)], 2), 5)
    torch.set_num_threads(exp["torch_threads"]["default"])
    # dynamic int8 quantization: speed and score drift against fp32 (would change production behaviour)
    try:
        model = real._model.model
        qmodel = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        drift, agree5, t32, t8 = [], [], [], []
        for qq in sample[:4]:
            texts = list(dict.fromkeys(c.chunk_text for c in pools[qq.query_id]))
            enc = real._tok([qq.question] * len(texts), texts, padding=True, truncation=True, max_length=real.max_length, return_tensors="pt")
            with torch.no_grad():
                t0 = time.perf_counter(); a = model(**enc).logits.reshape(-1).numpy(); t32.append(time.perf_counter() - t0)
                t0 = time.perf_counter(); b = qmodel(**enc).logits.reshape(-1).numpy(); t8.append(time.perf_counter() - t0)
            drift.append(float(np.max(np.abs(a - b))))
            agree5.append(len(set(np.argsort(-a)[:5]) & set(np.argsort(-b)[:5])) / 5)
        exp["dynamic_int8_quantization"] = {"queries": min(4, len(sample)), "fp32_forward_median_s": round(statistics.median(t32), 5),
                                            "int8_forward_median_s": round(statistics.median(t8), 5),
                                            "max_abs_logit_diff_max": round(max(drift), 4),
                                            "top5_overlap_mean": round(sum(agree5) / len(agree5), 4),
                                            "note": "measured only; changes scores, so it would need its own evaluation before any adoption"}
    except Exception as exc:  # noqa: BLE001
        exp["dynamic_int8_quantization"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    doc = {"profile_mode": {"queries": len(sample), "repeats": REPEATS, "shortened": N_QUERIES < 15 or REPEATS < 3},
           "dataset_version": "v2", "queries_profiled": [q.query_id for q in sample], "repeats": REPEATS,
           "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "cpu_count": os.cpu_count(),
                       "torch": torch.__version__, "device": info["device"], "model": info["model"], "parameters": info["parameters"]},
           "cold_start": {"import_torch_s": round(t_torch, 3), "import_sentence_transformers_s": round(t_st, 3),
                          "first_hybrid_search_incl_index_load_s": round(t_hybrid_first, 3), "model_load_s": round(t_model_load, 3),
                          "first_inference_s": round(t_first_inference, 3)},
           "warm_stage_breakdown_median": breakdown,
           "warm_total_per_call": pr.summarize([r["total"] for r in rows]),
           "tokenize_vs_forward_50_pairs": {"tokenize_median_s": round(statistics.median(tokb), 5), "forward_median_s": round(statistics.median(fwdb), 5),
                                            "example_padded_tokens": last_tf["padded_tokens"], "example_real_tokens": last_tf["real_tokens"]},
           "experiments": exp,
           "notes": ["stage timings come from the unchanged production Reranker wrapped by TimedBackend; score internals are measured on the same batches separately",
                     "numbers are wall-clock on this machine and vary with load; the ordering of stages is the finding, not the decimals"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "performance_profile.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: doc[k] for k in ("cold_start", "warm_stage_breakdown_median", "warm_total_per_call")}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


