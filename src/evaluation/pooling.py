"""Pooled candidate generation: the union of every configuration's top-N, deduplicated, with source attribution.

For each query the pool is the top ``depth`` (default 10) of BM25, dense, hybrid RRF, hybrid + reranker and hybrid + reranker +
filter. A chunk retrieved by several configurations appears ONCE and records which configuration retrieved it at which rank.
Candidates are presented in a deterministic pseudo-random order (seeded by the query id) so a reviewer cannot infer a
configuration's preference from list position; the attribution is kept in the pool record, not in the review queue.

Unjudged pooled chunks are reported, never silently treated as irrelevant: ``coverage`` gives per-query judged and unjudged counts
for the pool and for each configuration's top-5 / top-10.

This module also holds the on-disk cache of a retrieval run (``dump_runs`` / ``load_runs``) so later analyses (regression,
unanswerable, human-label evaluation, statistics) run offline from the same rankings.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.evaluation import dataset as ds
from src.evaluation import evaluate_retrieval as er
from src.evaluation.dataset import EvalQuery

POOL_DIR = ds.EVAL_DIR / "pooling"
RUNS_PATH = POOL_DIR / "retrieval_runs_v2.json"
POOL_PATH = POOL_DIR / "pooled_candidates.json"
POOL_DEPTH = 10
COVERAGE_KS = (5, 10)
ORDER_SEED = 12


# --------------------------------------------------------------------------- #
# Run cache
# --------------------------------------------------------------------------- #
def dump_runs(raw: Mapping[str, Any]) -> dict[str, Any]:
    """A JSON-safe copy of ``run_retrieval`` output (rankings, scores, filter info and timings)."""
    runs: dict[str, Any] = {}
    for cfg, per_query in raw["runs"].items():
        runs[cfg] = {}
        for qid, rec in per_query.items():
            r = rec["retrieved"]
            runs[cfg][qid] = {"chunk_ids": list(r.chunk_ids), "doc_ids": list(r.doc_ids), "ranks": list(r.ranks),
                              "scores": list(r.scores), "removed_by_filter": list(r.removed_by_filter),
                              "filter_applied": r.filter_applied, "latency_s": list(rec["latency_s"]), "stable": rec["stable"]}
    return {"settings": raw["settings"], "cold_start_s": raw.get("cold_start_s", {}), "runs": runs}


def load_runs(data: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Rebuild the ``run_retrieval`` structure from ``dump_runs`` output (or a file written from it)."""
    if not isinstance(data, Mapping):
        data = json.loads(Path(data).read_text(encoding="utf-8"))
    runs: dict[str, Any] = {}
    for cfg, per_query in data["runs"].items():
        runs[cfg] = {}
        for qid, r in per_query.items():
            runs[cfg][qid] = {"retrieved": er.Retrieved(tuple(r["chunk_ids"]), tuple(r["doc_ids"]), tuple(r["ranks"]),
                                                        tuple(r["scores"]), tuple(r["removed_by_filter"]), r["filter_applied"]),
                              "latency_s": list(r["latency_s"]), "stable": r["stable"]}
    return {"settings": dict(data["settings"]), "cold_start_s": dict(data.get("cold_start_s", {})), "runs": runs}


# --------------------------------------------------------------------------- #
# Pooling
# --------------------------------------------------------------------------- #
def _shuffle_key(query_id: str, chunk_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}|{query_id}|{chunk_id}".encode()).hexdigest()


def pool_query(query_id: str, raw: Mapping[str, Any], depth: int = POOL_DEPTH, seed: int = ORDER_SEED,
               configs: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Deduplicated candidates for one query: ``[{chunk_id, document_id, sources: {config: rank}, best_rank}]`` in randomized order."""
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise ValueError(f"pool depth must be a positive integer, got {depth!r}")
    configs = tuple(configs) if configs is not None else tuple(raw["runs"])
    cand: dict[str, dict[str, Any]] = {}
    for cfg in configs:
        rec = raw["runs"][cfg].get(query_id)
        if rec is None:
            continue
        r = rec["retrieved"]
        for rank, cid, doc in zip(r.ranks[:depth], r.chunk_ids[:depth], r.doc_ids[:depth]):
            c = cand.setdefault(cid, {"chunk_id": cid, "document_id": doc, "sources": {}})
            c["sources"][cfg] = rank
            if c["document_id"] is None:
                c["document_id"] = doc
    for c in cand.values():
        c["best_rank"] = min(c["sources"].values())
    return sorted(cand.values(), key=lambda c: _shuffle_key(query_id, c["chunk_id"], seed))


def build_pool(raw: Mapping[str, Any], queries: Iterable[EvalQuery], depth: int = POOL_DEPTH, seed: int = ORDER_SEED
               ) -> dict[str, Any]:
    """The pool for every query, each candidate annotated with the AI grade it already has (``None`` == unjudged)."""
    per_query: dict[str, Any] = {}
    for q in queries:
        grades = q.grades
        cands = pool_query(q.query_id, raw, depth, seed)
        for c in cands:
            c["ai_grade"] = grades.get(c["chunk_id"])
            c["in_top5"] = any(rank <= 5 for rank in c["sources"].values())
        per_query[q.query_id] = {"query": q.question, "candidates": cands}
    return {"depth": depth, "order_seed": seed, "configs": list(raw["runs"]), "queries": per_query}


# --------------------------------------------------------------------------- #
# Coverage
# --------------------------------------------------------------------------- #
def coverage(raw: Mapping[str, Any], queries: Iterable[EvalQuery], pool: Mapping[str, Any], ks: Sequence[int] = COVERAGE_KS
             ) -> dict[str, Any]:
    """Judged / unjudged counts per query (pool and per-configuration top-K) and the macro coverage summary."""
    per_query: dict[str, Any] = {}
    for q in queries:
        grades = q.grades
        cands = pool["queries"][q.query_id]["candidates"]
        top5 = [c for c in cands if c["in_top5"]]
        row: dict[str, Any] = {"pool_size": len(cands), "pool_judged": sum(c["chunk_id"] in grades for c in cands),
                               "pool_top5_size": len(top5), "pool_top5_judged": sum(c["chunk_id"] in grades for c in top5)}
        row["pool_unjudged"] = row["pool_size"] - row["pool_judged"]
        row["pool_top5_unjudged"] = row["pool_top5_size"] - row["pool_top5_judged"]
        for cfg in raw["runs"]:
            rec = raw["runs"][cfg].get(q.query_id)
            ids = rec["retrieved"].chunk_ids if rec else ()
            for k in ks:
                top = ids[:k]
                row[f"{cfg}_judged@{k}"] = sum(c in grades for c in top)
                row[f"{cfg}_n@{k}"] = len(top)
        per_query[q.query_id] = row
    n = max(1, len(per_query))
    summary: dict[str, Any] = {"queries": len(per_query),
                               "pool_candidates": sum(r["pool_size"] for r in per_query.values()),
                               "pool_judged": sum(r["pool_judged"] for r in per_query.values()),
                               "pool_unjudged": sum(r["pool_unjudged"] for r in per_query.values()),
                               "pool_top5_candidates": sum(r["pool_top5_size"] for r in per_query.values()),
                               "pool_top5_unjudged": sum(r["pool_top5_unjudged"] for r in per_query.values())}
    summary["pool_judged_fraction"] = round(summary["pool_judged"] / max(1, summary["pool_candidates"]), 4)
    summary["pool_top5_judged_fraction"] = round(
        1 - summary["pool_top5_unjudged"] / max(1, summary["pool_top5_candidates"]), 4)
    by_cfg: dict[str, Any] = {}
    for cfg in raw["runs"]:
        by_cfg[cfg] = {f"judged@{k}": round(sum(r[f"{cfg}_judged@{k}"] / max(1, r[f"{cfg}_n@{k}"]) for r in per_query.values()) / n, 4)
                       for k in ks}
    summary["by_config"] = by_cfg
    return {"summary": summary, "per_query": per_query}


def shuffled_rng(seed: int, key: str) -> random.Random:
    """A reproducible RNG for a (seed, key) pair (used for any further randomized presentation)."""
    return random.Random(f"{seed}|{key}")


# --------------------------------------------------------------------------- #
# CLI: run the real retrievers once and write the run cache + pool
# --------------------------------------------------------------------------- #
class PoolOverwriteError(RuntimeError):
    """A pooling run would overwrite the Phase 12 pool files (a protected baseline)."""


def run_and_write(dset: ds.Dataset, out: Path, depth: int = POOL_DEPTH, only: Sequence[str] | None = None, *,
                  overwrite_phase12_pool: bool = False, backends: er.Backends | None = None) -> dict[str, Any]:
    """Run the five configurations on ``dset`` (or ``only`` its named queries), write the run cache + pool to ``out``.

    Refuses to write into the Phase 12 pooling directory when that would replace existing baseline files (the directory the
    Phase 12 cache and pool live in) unless ``overwrite_phase12_pool`` is set explicitly. Returns the coverage summary.
    """
    out = Path(out)
    if out.resolve() == POOL_DIR.resolve() and not overwrite_phase12_pool and ((out / RUNS_PATH.name).is_file() or (out / POOL_PATH.name).is_file()):
        raise PoolOverwriteError(f"{out} holds the Phase 12 pool and run cache; pass an explicit different --out-dir "
                                 "(or --overwrite-phase12-pool if replacing them is really intended)")
    out.mkdir(parents=True, exist_ok=True)
    settings = er.RetrievalSettings(top_k=depth, repeats=1)
    backends = backends or er.default_backends()
    if only:
        part = er.run_retrieval(dset.select(only), backends, settings)
        if (out / RUNS_PATH.name).is_file():
            raw = load_runs(out / RUNS_PATH.name)
            for cfg, per in part["runs"].items():
                raw["runs"][cfg].update(per)
        else:  # first run for this directory: the selected queries only
            raw = part
    else:
        raw = er.run_retrieval(dset.queries, backends, settings)
    (out / RUNS_PATH.name).write_text(json.dumps(dump_runs(raw), ensure_ascii=False) + "\n", encoding="utf-8")
    if er.OVERLENGTH_FALLBACKS:  # queries whose rerank needed the explicit truncate policy (hashes only)
        uniq = {f["query_sha256"]: f for f in er.OVERLENGTH_FALLBACKS}
        (out / "overlength_fallbacks.json").write_text(json.dumps({"queries": len(uniq), "events": list(uniq.values())}, indent=1) + "\n",
                                                       encoding="utf-8")
        print(f"overlength fallback used for {len(uniq)} query(ies); see overlength_fallbacks.json")
    pooled = [q for q in dset.queries if q.query_id in next(iter(raw["runs"].values()))]
    pool = build_pool(raw, pooled, depth)
    (out / POOL_PATH.name).write_text(json.dumps(pool, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return coverage(raw, pooled, pool)["summary"]


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - needs the real models
    import argparse
    ap = argparse.ArgumentParser(description="Run every retrieval configuration on the v2 queries and pool the top-N candidates.")
    ap.add_argument("--dataset-version", default="v2")
    ap.add_argument("--dataset-path", help="pool the queries of this dataset file instead of a registered version; needs --out-dir")
    ap.add_argument("--depth", type=int, default=POOL_DEPTH)
    ap.add_argument("--out-dir", help=f"default for a registered version: {POOL_DIR}; required with --dataset-path")
    ap.add_argument("--only", nargs="*", help="re-run just these query ids and merge them into the existing run cache")
    ap.add_argument("--overwrite-phase12-pool", action="store_true", help="allow replacing the Phase 12 pool files (a protected baseline)")
    a = ap.parse_args(argv)
    if a.dataset_path and not a.out_dir:
        ap.error("--dataset-path requires an explicit --out-dir (the default directory holds the Phase 12 pool)")
    from src.evaluation import versioning as ver
    dset = ds.load_dataset(a.dataset_path if a.dataset_path else ver.dataset_path(a.dataset_version))
    summary = run_and_write(dset, Path(a.out_dir) if a.out_dir else POOL_DIR, a.depth, a.only,
                            overwrite_phase12_pool=a.overwrite_phase12_pool)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
