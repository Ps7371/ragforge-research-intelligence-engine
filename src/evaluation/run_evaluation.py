"""Evaluation CLI.  ``uv run python -m src.evaluation.run_evaluation --mode retrieval``

Modes: retrieval | context | generation | citation | performance | full.

NO external API is called unless you ask for it:

* retrieval, context, performance and citation-with-saved-answers work entirely offline (local models only);
* ``--generate`` is the only switch that makes the generator call Groq/Gemini (needs an API key in the environment / .env);
* ``--llm-judge`` is the only switch that makes the optional judge call an API, and it is capped by ``--judge-limit``
  questions and ``--judge-max-calls`` calls;
* without answers (``--answers FILE`` or ``--generate``) the generation and citation modes report "skipped", not zeros.

Outputs go to ``--output-dir`` (default ``data/evaluation/results``); the dataset, the canonical chunks and the embeddings are
never written. Exit codes: 0 ok, 2 usage/dataset error, 3 dataset/chunk integrity problem, 4 requested API unavailable.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from src import llm_providers as lp
from src.evaluation import citation_metrics as cm
from src.evaluation import context_metrics as xm
from src.evaluation import dataset as ds
from src.evaluation import evaluate_retrieval as er
from src.evaluation import generation_metrics as gm
from src.evaluation import llm_judge as lj
from src.evaluation import performance_metrics as pm
from src.evaluation import retrieval_metrics as rm

log = logging.getLogger("run_evaluation")

RESULTS_DIR = ds.EVAL_DIR / "results"
MODES = ("retrieval", "context", "generation", "citation", "performance", "full")
CONTEXT_CONFIGS = ("hybrid", "hybrid_rerank", "hybrid_rerank_filter")
CONTEXT_K = 5
OUTPUT_FILES = {"retrieval": "retrieval_results.json", "retrieval_csv": "retrieval_summary.csv", "context": "context_results.json",
                "generation": "generation_results.json", "citation": "citation_results.json",
                "performance": "performance_results.json", "report": "evaluation_report.md",
                "answers": "generation_answers.json", "review_template": "citation_review_template.jsonl"}
_SECRET_NAME = re.compile(r"(API_KEY|TOKEN|SECRET|PASSWORD)", re.IGNORECASE)
_SECRET_SHAPES = re.compile(r"gsk_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_\-]{30,}|sk-[A-Za-z0-9_\-]{30,}")
VOLATILE_KEYS = {"generated_at", "latency_s", "latency_all_runs_s", "latency_per_query_median_s", "cold_start_s",
                 "latency", "timings", "python", "packages"}


class OutputGuardError(RuntimeError):
    """Refused to write somewhere an evaluation must never write (the dataset, canonical data, embeddings)."""


class SecretLeakError(RuntimeError):
    """An output would have contained something that looks like an API key."""


# --------------------------------------------------------------------------- #
# Safe output
# --------------------------------------------------------------------------- #
def guard_output_path(path: Path, dataset_path: Path = ds.DATASET_PATH) -> Path:
    p = path.resolve()
    forbidden = [dataset_path.resolve(), (ds.PROJECT_ROOT / "data" / "processed").resolve(),
                 (ds.PROJECT_ROOT / "storage").resolve(), ds.EVAL_DIR.resolve() / "evaluation_dataset.jsonl"]
    for bad in forbidden:
        if p == bad or bad in p.parents:
            raise OutputGuardError(f"refusing to write to {p}: it is the evaluation dataset or canonical data")
    return p


def assert_no_secrets(text: str, env: Mapping[str, str] | None = None) -> None:
    env = os.environ if env is None else env
    for name, value in env.items():
        if _SECRET_NAME.search(name) and isinstance(value, str) and len(value.strip()) >= 8 and value.strip().strip("'\"") in text:
            raise SecretLeakError(f"an output would contain the value of {name}; nothing was written")
    if _SECRET_SHAPES.search(text):
        raise SecretLeakError("an output contains something that looks like an API key; nothing was written")


def write_text(path: Path, text: str, *, dataset_path: Path = ds.DATASET_PATH, env: Mapping[str, str] | None = None) -> Path:
    p = guard_output_path(path, dataset_path)
    assert_no_secrets(text, env)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(p)
    return p


def dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def write_json(path: Path, obj: Any, **kw: Any) -> Path:
    return write_text(path, dumps(obj), **kw)


def strip_volatile(obj: Any) -> Any:
    """The reproducible part of a results document: timing/timestamp/platform fields removed, recursively."""
    if isinstance(obj, Mapping):
        return {k: strip_volatile(v) for k, v in obj.items() if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [strip_volatile(v) for v in obj]
    return obj


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def _pkg(name: str) -> str | None:
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _dataset_version(path: Path) -> str | None:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.loads(fh.readline()).get("dataset_version")
    except (OSError, ValueError, AttributeError):
        return None


def build_provenance(dataset: ds.Dataset, settings: er.RetrievalSettings, args: Mapping[str, Any] | None = None, *,
                     chunks_path: Path = ds.CHUNKS_PATH, manifest_path: Path | None = None,
                     resolve_revision: Any = None) -> dict[str, Any]:
    manifest_path = manifest_path or (ds.PROJECT_ROOT / "storage" / "embeddings" / "embedding_manifest.json")
    chunk_sha = ds.sha256_file(chunks_path) if Path(chunks_path).is_file() else None
    manifest: dict[str, Any] = {}
    if Path(manifest_path).is_file():
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    reranker_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    revision = None
    try:
        if resolve_revision is None:
            from src.embed_chunks import resolve_cached_revision as resolve_revision
        revision = resolve_revision(reranker_name)
    except Exception:  # revision is informational; never fail an evaluation because it is unavailable
        revision = None
    model = manifest.get("model", {})
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": {"path": str(Path(dataset.path).name), "sha256": dataset.sha256, "version": _dataset_version(dataset.path),
                    "summary": dataset.summary()},
        "chunks": {"path": "data/processed/chunks.jsonl", "sha256": chunk_sha,
                   "count": (manifest.get("chunks") or {}).get("count"),
                   "matches_embedding_manifest": bool(chunk_sha and chunk_sha == (manifest.get("chunks") or {}).get("sha256"))},
        "embeddings": {"manifest": "storage/embeddings/embedding_manifest.json",
                       "manifest_sha256": ds.sha256_file(manifest_path) if Path(manifest_path).is_file() else None,
                       "model": model.get("name"), "model_revision": model.get("revision"), "dimension": model.get("dimension"),
                       "embeddings_sha256": (manifest.get("embeddings") or {}).get("sha256")},
        "reranker": {"model": reranker_name, "revision": revision},
        "bm25": {"library": "rank-bm25 (Lucene-IDF variant), k1=1.5, b=0.75 as configured in src/bm25_retrieval.py"},
        "hybrid": {"method": "Reciprocal Rank Fusion, k=60, 100 candidates from each retriever"},
        "settings": settings.to_dict(),
        "arguments": dict(args or {}),
        "python": platform.python_version(),
        "packages": {n: _pkg(n) for n in ("numpy", "sentence-transformers", "rank-bm25", "torch")},
    }


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
def retrieval_document(raw: Mapping[str, Any], queries: Sequence[ds.EvalQuery], dataset: ds.Dataset, provenance: dict[str, Any],
                       configs: Sequence[str]) -> dict[str, Any]:
    scored = er.score_run(raw, queries)
    configurations = {}
    for cfg, s in scored.items():
        configurations[cfg] = {"label": er.CONFIG_LABELS[cfg], "score_type": er.SCORE_TYPES[cfg], **s}
    pairs = [("bm25", "hybrid"), ("dense", "hybrid"), ("hybrid", "hybrid_rerank"), ("hybrid_rerank", "hybrid_rerank_filter"),
             ("bm25", "hybrid_rerank")]
    analysis: dict[str, Any] = {"paired_bootstrap": er.pairwise_significance(scored, pairs),
                                "unanswerable": er.unanswerable_analysis(raw, queries)}
    if all(c in scored for c in ("bm25", "dense", "hybrid")):
        analysis["hybrid_vs_components_ndcg@5"] = er.hybrid_vs_components(scored, "ndcg@5")
    if "hybrid" in scored and "hybrid_rerank" in scored:
        analysis["rerank_vs_hybrid_ndcg@5"] = er.compare_configs(scored, "hybrid", "hybrid_rerank", "ndcg@5")
        analysis["rerank_vs_hybrid_mrr"] = er.compare_configs(scored, "hybrid", "hybrid_rerank", "mrr")
    if "hybrid_rerank" in scored and "hybrid_rerank_filter" in scored:
        analysis["filter_context_changes@5"] = er.filter_effects(raw, queries, 5)
    analysis["error_examples@5"] = {c: er.error_examples(raw, queries, c, 5) for c in configs}
    included = {qid for s in scored.values() for qid in s["metrics"]["per_query"]}
    answerable_ids = [q.query_id for q in queries if q.has_relevant]
    return {"provenance": provenance, "settings": raw["settings"], "configurations": configurations,
            "queries": {"evaluated": [q.query_id for q in queries], "included_in_metrics": sorted(included),
                        "excluded": [{"query_id": q.query_id, "reason": "unanswerable" if not q.answerable else "no_relevant_chunks"}
                                     for q in queries if not q.has_relevant],
                        "answerable_with_labels": len(answerable_ids)},
            "annotation_status": {"human_reviewed_queries": dataset.summary()["human_reviewed_queries"],
                                  "note": "labels were written by an AI assistant and have not been audited by a human"},
            "cold_start_s": raw["cold_start_s"], "analysis": analysis,
            "per_query_retrievals": er.serialise_runs(raw, queries)}


def summary_csv(doc: Mapping[str, Any], ks: Sequence[int]) -> str:
    cols = ["configuration", "label", "queries_included"]
    for k in ks:
        cols += [f"precision@{k}", f"recall@{k}", f"hit_rate@{k}", f"ndcg@{k}"]
    cols += ["mrr", "judged@5", "judged@10", "median_latency_s", "p95_latency_s"]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for cfg, v in doc["configurations"].items():
        a = v["metrics"]["aggregate"]
        row = [cfg, v["label"], v["metrics"]["queries_included"]]
        for k in ks:
            row += [a.get(f"precision@{k}"), a.get(f"recall@{k}"), a.get(f"hit_rate@{k}"), a.get(f"ndcg@{k}")]
        lat = v["latency_all_runs_s"]
        jc = v["judged_coverage"]
        row += [a.get("mrr"), jc.get("judged@5"), jc.get("judged@10"), lat["median"], lat["p95"]]
        w.writerow(row)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Context
# --------------------------------------------------------------------------- #
def context_document(raw: Mapping[str, Any], queries: Sequence[ds.EvalQuery], store: Mapping[str, Mapping[str, Any]],
                     detector: Any, provenance: dict[str, Any], k: int = CONTEXT_K) -> dict[str, Any]:
    configs = {}
    for cfg in CONTEXT_CONFIGS:
        if cfg not in raw["runs"]:
            continue
        per_query = {}
        for q in queries:
            if not q.has_relevant:
                continue
            ids = list(raw["runs"][cfg][q.query_id]["retrieved"].chunk_ids[:k])
            per_query[q.query_id] = xm.evaluate_context(q, ids, store, detector)
        configs[cfg] = {"label": er.CONFIG_LABELS[cfg], "context_size": k, "aggregate": xm.aggregate_contexts(per_query),
                        "per_query": per_query}
    return {"provenance": provenance, "context_size": k, "metric_kinds": xm.METRIC_KINDS, "configurations": configs,
            "notes": ["label_based metrics use the manually reviewed relevance judgments; unjudged chunks count as not relevant "
                      "(see context_unjudged_share)", "keypoint_lexical_coverage is a word-overlap proxy, not a semantic judgment",
                      "no LLM judge is used for context metrics", "unanswerable queries are excluded (no relevant chunks)"]}


# --------------------------------------------------------------------------- #
# Performance
# --------------------------------------------------------------------------- #
def run_performance(queries: Sequence[ds.EvalQuery], backends: er.Backends, settings: er.RetrievalSettings, iterations: int,
                    warmed: bool = False) -> dict[str, Any]:
    """Per-stage warm latency. One chained pipeline execution per query and iteration yields every stage AND the total."""
    if backends.rerank_only is None:
        raise ValueError("performance evaluation needs a rerank_only backend")
    if not queries:
        raise ValueError("no queries to run")
    first = queries[0].question
    cold: dict[str, float | None] = {}
    if warmed:
        cold = {k: None for k in ("bm25", "dense", "hybrid", "rerank", "filter")}
    else:
        cold["bm25"] = pm.time_call(backends.bm25, first, settings.top_k)[1]
        cold["dense"] = pm.time_call(backends.dense, first, settings.top_k)[1]
        pool0, cold["hybrid"] = pm.time_call(backends.hybrid, first, settings.rerank_candidates)
        ranked0, cold["rerank"] = pm.time_call(backends.rerank_only, first, pool0, settings.filter_pool)
        det0 = backends.detector() if backends.detector else None
        cold["filter"] = pm.time_call(backends.select, ranked0, settings.top_k, detector=det0, enabled=True, query=first)[1]
    detector = backends.detector() if backends.detector else None
    stages: dict[str, list[float]] = {k: [] for k in ("bm25", "dense", "hybrid_candidates", "rerank", "bibliography_filter",
                                                      "total_retrieval_pipeline")}
    per_query: dict[str, dict[str, list[float]]] = {}
    for q in queries:
        rec = {k: [] for k in stages}
        for _ in range(iterations):
            rec["bm25"].append(pm.time_call(backends.bm25, q.question, settings.top_k)[1])
            rec["dense"].append(pm.time_call(backends.dense, q.question, settings.top_k)[1])
            t0 = time.perf_counter()
            pool, t_h = pm.time_call(backends.hybrid, q.question, settings.rerank_candidates)
            ranked, t_r = pm.time_call(backends.rerank_only, q.question, pool, settings.filter_pool)
            _, t_f = pm.time_call(backends.select, ranked, settings.top_k, detector=detector, enabled=True, query=q.question)
            total = time.perf_counter() - t0
            rec["hybrid_candidates"].append(t_h)
            rec["rerank"].append(t_r)
            rec["bibliography_filter"].append(t_f)
            rec["total_retrieval_pipeline"].append(total)
        for k, v in rec.items():
            stages[k].extend(v)
        per_query[q.query_id] = {k: pm.summarize_latency(v)["median"] for k, v in rec.items()}
    return {"cold_start_s": {k: (None if v is None else round(v, 6)) for k, v in cold.items()},
            "cold_start_note": ("components were already loaded in this process; cold start not measured" if warmed else
                                "first call of each component in the order bm25, dense, hybrid, rerank, filter; later components "
                                "reuse earlier loads (hybrid reuses the BM25/dense indexes), so each figure is the INCREMENTAL cold cost"),
            "iterations": iterations, "queries": len(queries),
            "warm_latency_s": {k: pm.summarize_latency(v) for k, v in stages.items()},
            "per_query_median_latency_s": per_query,
            "stage_definitions": {
                "bm25": f"BM25 search, top {settings.top_k}", "dense": f"dense search incl. query embedding, top {settings.top_k}",
                "hybrid_candidates": f"hybrid RRF search, top {settings.rerank_candidates} (runs BM25 + dense internally)",
                "rerank": f"cross-encoder over the hybrid candidates, keeping {settings.filter_pool} (retrieval not included)",
                "bibliography_filter": f"select_context_chunks over those {settings.filter_pool}, keeping {settings.top_k}",
                "total_retrieval_pipeline": "hybrid_candidates + rerank + bibliography_filter executed back to back, timed end to end"}}


# --------------------------------------------------------------------------- #
# Generation / citation
# --------------------------------------------------------------------------- #
def load_answers(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    answers = data.get("answers", data) if isinstance(data, dict) else None
    if not isinstance(answers, dict):
        raise ValueError("answers file must map query_id -> generation result")
    return answers


def generation_document(queries: Sequence[ds.EvalQuery], answers: Mapping[str, Mapping[str, Any]], judge: lj.LLMJudge | None,
                        provenance: dict[str, Any]) -> dict[str, Any]:
    per_query: dict[str, Any] = {}
    stopped = None
    judge_queries = 0
    for q in queries:
        rec = answers.get(q.query_id)
        if rec is None:
            continue
        use = judge
        if judge is not None and (stopped or judge_queries >= judge.config.max_questions):
            use = None
        try:
            per_query[q.query_id] = gm.evaluate_answer(q, rec, judge=use)
            judge_queries += 1 if use is not None else 0
        except lj.JudgeBudgetExceeded as exc:
            stopped = str(exc)
            per_query[q.query_id] = gm.evaluate_answer(q, rec, judge=None)
    return {"provenance": provenance, "metric_kinds": gm.METRIC_KINDS,
            "answers_available": len(per_query), "queries_requested": len(queries),
            "aggregate": gm.aggregate_generation(per_query) if per_query else None,
            "llm_judge_usage": judge.usage if judge else None,
            "llm_judge_config": ({"provider": judge.config.provider, "model": judge.config.resolved_model,
                                  "temperature": judge.config.temperature, "max_questions": judge.config.max_questions,
                                  "max_calls": judge.config.max_calls} if judge else None),
            "llm_judge_stopped": stopped, "per_query": per_query,
            "usage_and_latency": pm.summarize_usage([answers[q.query_id] for q in queries if q.query_id in answers])}


def citation_document(queries: Sequence[ds.EvalQuery], answers: Mapping[str, Mapping[str, Any]],
                      reviews: Mapping[tuple[str, str, str], Mapping[str, Any]] | None, provenance: dict[str, Any]
                      ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_query, claims_by_q = {}, {}
    for q in queries:
        rec = answers.get(q.query_id)
        if rec is None or gm.is_abstention(rec):
            continue
        sources = gm.sources_from_dicts(rec.get("sources") or [])
        per_query[q.query_id] = cm.evaluate_citations(q.query_id, str(rec.get("answer") or ""), sources, reviews, q.grades)
        claims_by_q[q.query_id] = cm.extract_claims(q.query_id, str(rec.get("answer") or ""), sources)
    template = cm.review_template(claims_by_q)
    return ({"provenance": provenance, "answers_evaluated": len(per_query), "reviews_loaded": len(reviews or {}),
             "aggregate": cm.aggregate_citations(per_query.values()) if per_query else None, "per_query": per_query,
             "notes": ["support is judged only by reviews; the lexical claim checker is not used", "unreviewed claims are never "
                       "assumed supported: see lower_bound / upper_bound"]}, template)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_ks(text: str) -> tuple[int, ...]:
    try:
        return rm.check_ks([int(x) for x in text.split(",") if x.strip()])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.evaluation.run_evaluation", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=MODES, default="retrieval")
    p.add_argument("--dataset", type=Path, default=ds.DATASET_PATH)
    p.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--queries", default=None, help="comma-separated query ids (default: all)")
    p.add_argument("--limit", type=int, default=None, help="evaluate only the first N (selected) queries")
    p.add_argument("--k", type=parse_ks, default=rm.DEFAULT_KS, help="comma-separated K values (default 1,3,5,10)")
    p.add_argument("--configs", default=None, help=f"comma-separated subset of {','.join(er.CONFIGS)}")
    p.add_argument("--top-k", type=int, default=10, help="results requested per configuration (>= largest K)")
    p.add_argument("--rerank-candidates", type=int, default=50)
    p.add_argument("--repeats", type=int, default=2, help="timed repeats per query/configuration in retrieval mode")
    p.add_argument("--iterations", type=int, default=3, help="iterations per query in performance mode")
    p.add_argument("--answers", type=Path, default=None, help="saved generation results (query_id -> result) to evaluate")
    p.add_argument("--generate", action="store_true", help="EXPLICITLY allow generation API calls (Groq/Gemini)")
    p.add_argument("--provider", default=None, help="generation provider (with --generate)")
    p.add_argument("--model", default=None, help="generation model (with --generate)")
    p.add_argument("--min-interval", type=float, default=None, help="seconds between generation requests (with --generate)")
    p.add_argument("--tokens-per-minute", type=int, default=None, help="generation token pacing (with --generate)")
    p.add_argument("--llm-judge", action="store_true", help="EXPLICITLY enable the optional LLM judge (API calls)")
    p.add_argument("--judge-limit", type=int, default=5, help="maximum number of questions the judge may score")
    p.add_argument("--judge-max-calls", type=int, default=None, help="maximum judge API calls (default 2 per question)")
    p.add_argument("--judge-provider", default=None)
    p.add_argument("--judge-model", default=None, help="judge model (should differ from the generation model)")
    p.add_argument("--citation-reviews", type=Path, default=None, help="reviewed citation-support file (JSONL)")
    p.add_argument("--no-report", action="store_true", help="do not rewrite evaluation_report.md")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def _select(args: argparse.Namespace, dataset: ds.Dataset) -> tuple[ds.EvalQuery, ...]:
    ids = [x.strip() for x in args.queries.split(",") if x.strip()] if args.queries else None
    return dataset.select(ids, args.limit)


def main(argv: Sequence[str] | None = None, *, backends: er.Backends | None = None, env: Mapping[str, str] | None = None,
         provider_factory: Any | None = None, generator_factory: Any | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if (args.generate or args.llm_judge) and env is None:
        # keys are read from the environment / .env ONLY when the user has opted into an API-using feature
        try:
            from dotenv import load_dotenv
            load_dotenv(override=False)
        except ImportError:
            pass
    env = os.environ if env is None else env
    try:
        dataset = ds.load_dataset(args.dataset)
        queries = _select(args, dataset)
        settings = er.RetrievalSettings(top_k=args.top_k, rerank_candidates=args.rerank_candidates, repeats=args.repeats,
                                        ks=args.k)
        configs = er.check_configs(args.configs.split(",") if args.configs else None)
        for name, v in (("--iterations", args.iterations), ("--judge-limit", args.judge_limit)):
            if v < 1:
                raise ValueError(f"{name} must be at least 1")
    except (ds.DatasetError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    problems = ds.verify_against_chunks(dataset) if Path(ds.CHUNKS_PATH).is_file() else ["canonical chunk file not found"]
    if problems:
        print("dataset integrity problems:\n  " + "\n  ".join(problems[:10]), file=sys.stderr)
        return 3

    mode = args.mode
    out = args.output_dir
    want = {"retrieval": mode in ("retrieval", "full"), "context": mode in ("context", "full"),
            "performance": mode in ("performance", "full"), "generation": mode in ("generation", "full"),
            "citation": mode in ("citation", "full")}
    provenance = build_provenance(dataset, settings, {"mode": mode, "queries": args.queries, "limit": args.limit,
                                                      "configs": list(configs), "generate": args.generate,
                                                      "llm_judge": args.llm_judge})
    backends = backends or er.default_backends()
    written: list[Path] = []
    warmed = False

    # --- performance first, so that its cold-start figures are real ---
    if want["performance"]:
        doc = {"provenance": provenance, **run_performance(queries, backends, settings, args.iterations)}
        warmed = True
        answers_for_usage = None
        if args.answers:
            answers_for_usage = load_answers(args.answers)
        doc["llm"] = (pm.summarize_usage([answers_for_usage[q.query_id] for q in queries if q.query_id in answers_for_usage])
                      if answers_for_usage else {"measured": False, "reason": "no generation was run (no API calls were made)"})
        written.append(write_json(out / OUTPUT_FILES["performance"], doc, dataset_path=args.dataset, env=env))

    raw = None
    if want["retrieval"] or want["context"]:
        ctx_configs = configs if want["retrieval"] else tuple(c for c in CONTEXT_CONFIGS if c in configs) or CONTEXT_CONFIGS
        raw = er.run_retrieval(queries, backends, settings, ctx_configs)
        warmed = True
    if want["retrieval"] and raw is not None:
        doc = retrieval_document(raw, queries, dataset, provenance, configs)
        written.append(write_json(out / OUTPUT_FILES["retrieval"], doc, dataset_path=args.dataset, env=env))
        written.append(write_text(out / OUTPUT_FILES["retrieval_csv"], summary_csv(doc, settings.ks), dataset_path=args.dataset, env=env))
    if want["context"] and raw is not None:
        store = ds.load_chunk_store()
        detector = backends.detector() if backends.detector else None
        written.append(write_json(out / OUTPUT_FILES["context"], context_document(raw, queries, store, detector, provenance),
                                  dataset_path=args.dataset, env=env))

    # --- answers: from a file, or (only with --generate) from the generator ---
    answers: dict[str, dict[str, Any]] | None = None
    if want["generation"] or want["citation"]:
        if args.answers:
            answers = load_answers(args.answers)
        elif args.generate:
            try:
                answers = _generate(queries, args, env, generator_factory)
            except (lj.JudgeUnavailable, lp.ProviderError, RuntimeError, ValueError) as exc:
                print(f"error: cannot generate answers: {exc}", file=sys.stderr)
                return 4
            written.append(write_json(out / OUTPUT_FILES["answers"], {"provenance": provenance, "answers": answers},
                                      dataset_path=args.dataset, env=env))
    skipped = {"status": "skipped", "reason": "no answers: pass --answers FILE, or --generate to call the generation API "
                                              "(no API calls are made by default)", "provenance": provenance}
    if want["generation"]:
        judge = None
        if args.llm_judge:
            if answers is None:
                print("error: --llm-judge needs answers (--answers FILE or --generate)", file=sys.stderr)
                return 2
            try:
                cfg = lj.JudgeConfig.from_env(env, provider=args.judge_provider, model=args.judge_model, max_questions=args.judge_limit,
                                              max_calls=args.judge_max_calls or 2 * args.judge_limit)
                judge = lj.build_judge(cfg, enabled=True, env=env, provider=provider_factory(cfg) if provider_factory else None)
            except lj.JudgeUnavailable as exc:
                print(f"error: LLM judge unavailable: {exc}", file=sys.stderr)
                return 4
        doc = generation_document(queries, answers, judge, provenance) if answers is not None else skipped
        written.append(write_json(out / OUTPUT_FILES["generation"], doc, dataset_path=args.dataset, env=env))
    if want["citation"]:
        if answers is None:
            written.append(write_json(out / OUTPUT_FILES["citation"], skipped, dataset_path=args.dataset, env=env))
        else:
            from src.evaluation.citation_metrics import load_reviews
            reviews = load_reviews(args.citation_reviews) if args.citation_reviews else {}
            doc, template = citation_document(queries, answers, reviews, provenance)
            written.append(write_json(out / OUTPUT_FILES["citation"], doc, dataset_path=args.dataset, env=env))
            written.append(write_text(out / OUTPUT_FILES["review_template"], "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in template),
                                      dataset_path=args.dataset, env=env))
    if not args.no_report:
        from src.evaluation import report
        written.append(write_text(out / OUTPUT_FILES["report"], report.build_report(out), dataset_path=args.dataset, env=env))
    for p in written:
        print(f"wrote {p}")
    return 0


def _generate(queries: Sequence[ds.EvalQuery], args: argparse.Namespace, env: Mapping[str, str], generator_factory: Any | None
              ) -> dict[str, dict[str, Any]]:
    """Live generation. Reached ONLY through ``--generate``. Keys are read by the provider layer from the environment."""
    from src import generator as gen
    cfg = gen.GeneratorConfig.from_env(env, provider=args.provider, model=args.model, min_request_interval_s=args.min_interval,
                                       tokens_per_minute=args.tokens_per_minute)
    g = generator_factory(cfg) if generator_factory else gen.Generator(cfg, env=env)
    print(f"API calls ENABLED: generating {len(queries)} answer(s) with {cfg.provider}/{cfg.resolved_model}", file=sys.stderr)
    return gm.generate_answers(queries, g.answer)


if __name__ == "__main__":
    raise SystemExit(main())
