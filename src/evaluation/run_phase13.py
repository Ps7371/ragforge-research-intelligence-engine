"""Phase 13 Stage 2 command line: sealed test set, review packages, imports, adjudication and manifests.

    uv run python -m src.evaluation.run_phase13 seal
    uv run python -m src.evaluation.run_phase13 pool-sealed       (after sealing; retrieval + pooling only, no metrics)
    uv run python -m src.evaluation.run_phase13 export --package dev|sealed     (sealed: no metrics, Stage 6 only)
    uv run python -m src.evaluation.run_phase13 review-build --package dev|sealed
    uv run python -m src.evaluation.run_phase13 review-import --package dev|sealed --file export.csv [--reviewer NAME] [--allow-revision]
    uv run python -m src.evaluation.run_phase13 adjudicate --package dev|sealed
    uv run python -m src.evaluation.run_phase13 progress --package dev|sealed
    uv run python -m src.evaluation.run_phase13 manifest

Nothing here calls a model or an API. Sealed questions are opened only through ``sealed.load_sealed`` (logged); this module never
prints question text and computes no metric.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.evaluation import dataset as ds
from src.evaluation import pooling
from src.evaluation import review as rv
from src.evaluation import review_v2 as r2
from src.evaluation import sealed
from src.evaluation import versioning as ver

DEV_PACKAGE_DIR = ds.EVAL_DIR / "review" / "v3"
SEALED_PACKAGE_DIR = sealed.SEALED_DIR / "review"
DEV_NEW_POOL = ds.EVAL_DIR / "pooling" / "v3_dev" / "pooled_candidates.json"
SEALED_POOL = sealed.SEALED_DIR / "pooling" / "pooled_candidates.json"
PHASE12_QUEUE_LEDGER = rv.REVIEWED_PATH


@dataclass(frozen=True)
class Package:
    name: str
    directory: Path

    @property
    def queue(self) -> Path: return self.directory / "relevance_review_queue.csv"
    @property
    def ledger(self) -> Path: return self.directory / "relevance_reviewed.csv"
    @property
    def html(self) -> Path: return self.directory / "review_page.html"
    @property
    def progress(self) -> Path: return self.directory / "review_progress.json"
    @property
    def adjudication(self) -> Path: return self.directory / "adjudication_queue.csv"
    @property
    def summary(self) -> Path: return self.directory / "queue_summary.json"
    @property
    def revisions(self) -> Path: return self.directory / "review_revisions.jsonl"
    @property
    def instructions(self) -> Path: return self.directory / "relevance_review_instructions.md"


PACKAGES = {"dev": Package("dev", DEV_PACKAGE_DIR), "sealed": Package("sealed", SEALED_PACKAGE_DIR)}


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def _load_inputs(pkg: Package) -> tuple[ds.Dataset, dict[str, Any]]:
    if pkg.name == "dev":
        dset = ds.load_dataset(ver.dataset_path("v3"))
        pool = json.loads(pooling.POOL_PATH.read_text(encoding="utf-8"))
        extra = json.loads(DEV_NEW_POOL.read_text(encoding="utf-8"))
        merged = {"depth": pool["depth"], "order_seed": pool["order_seed"], "configs": pool["configs"],
                  "queries": {**pool["queries"], **extra["queries"]}}
        return dset, merged
    dset = sealed.load_sealed("build the sealed human-review queue (labels only; no metrics)", purpose="human_review_queue")
    return with_extra_grades(dset, SEALED_GRADES), json.loads(SEALED_POOL.read_text(encoding="utf-8"))


def with_extra_grades(dset: ds.Dataset, grades_path: Path) -> ds.Dataset:
    """A copy of ``dset`` whose queries also carry the pooled AI grades from ``grades_path`` as ``pooled_review`` judgments.

    For queue DISPLAY only (the reviewer sees the AI grade next to each candidate). A chunk that already has a judgment (e.g. a seed label)
    keeps it: the grade in the file is not added, so no label is replaced. The dataset file itself is never rewritten.
    """
    import dataclasses
    from src.evaluation import benchmark as bm
    extra = bm.load_extra_grades(grades_path)
    if not extra:
        return dset
    store = ds.load_chunk_store()
    out = []
    for q in dset.queries:
        have = {j.chunk_id for j in q.judgments}
        add = tuple(ds.Judgment(cid, store[cid]["arxiv_id"], g["grade"], g["rationale"], "pooled_review",
                                ds.sha256_text(store[cid]["chunk_text"]), store[cid]["chunk_index"])
                    for cid, g in sorted(extra.get(q.query_id, {}).items()) if cid not in have)
        out.append(dataclasses.replace(q, judgments=q.judgments + add))
    return ds.Dataset(tuple(out), dset.path, dset.sha256)


def build_package(name: str) -> dict[str, Any]:
    pkg = PACKAGES[name]
    pkg.directory.mkdir(parents=True, exist_ok=True)
    dset, pool = _load_inputs(pkg)
    existing = rv.read_queue(pkg.queue) if pkg.queue.is_file() else []
    rows, orphans = r2.build_priority_queue(dset.queries, pool, ds.load_chunk_store(), existing=existing)
    r2.write_queue_v2(rows, pkg.queue)
    if not pkg.ledger.is_file():
        seed = rv._read_csv(PHASE12_QUEUE_LEDGER) if name == "dev" else []
        rv.write_ledger(seed, pkg.ledger)  # dev starts from the Phase 12 ledger (empty unless a human reviewed something)
    label = "dev-v3" if name == "dev" else "sealed-test"
    title = ("Relevance review - development set v3" if name == "dev" else "Relevance review - SEALED test set (do not tune on it)")
    pkg.html.write_text(r2.render_review_html(rows, label, title), encoding="utf-8", newline="\n")
    summary = {"package": name, "dataset_sha256": dset.sha256, "built_at": _now(), **r2.priority_summary(rows),
               "orphaned_human_rows_preserved": len(orphans)}
    pkg.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    refresh_progress(name)
    return summary


def refresh_progress(name: str) -> dict[str, Any]:
    pkg = PACKAGES[name]
    queue = rv.read_queue(pkg.queue)
    prog = rv.progress(queue, rv.load_ledger(pkg.ledger, queue=queue))
    rv.write_progress(prog, pkg.progress)
    return prog


def import_reviews(name: str, export_path: Path, reviewer: str = "", allow_revision: bool = False) -> dict[str, Any]:
    pkg = PACKAGES[name]
    queue = rv.read_queue(pkg.queue)
    export_rows = r2.parse_export_text(Path(export_path).read_text(encoding="utf-8"))
    ledger_rows = rv._read_csv(pkg.ledger)
    merged, stats = r2.import_export(export_rows, queue, ledger_rows, reviewer, allow_revision)
    rv.write_ledger(merged, pkg.ledger)
    rv.load_ledger(pkg.ledger, queue=queue)  # raises if the written ledger is invalid
    if stats["revised"]:
        with open(pkg.revisions, "a", encoding="utf-8", newline="\n") as f:
            for r in stats["revised"]:
                f.write(json.dumps({"time": _now(), **r}) + "\n")
    stats["progress"] = {k: v for k, v in refresh_progress(name).items()
                         if k in ("status", "queue_items", "human_reviewed_items", "pending_items", "required_pending")}
    return stats


def build_adjudication(name: str) -> int:
    pkg = PACKAGES[name]
    queue = rv.read_queue(pkg.queue)
    rows = r2.adjudication_rows(queue, rv._read_csv(pkg.ledger))
    existing = rv._read_csv(pkg.adjudication)
    r2.write_adjudication(rows, pkg.adjudication, existing)
    return len(rows)


def pool_sealed(depth: int = pooling.POOL_DEPTH, *, force: bool = False) -> dict[str, Any]:
    """Run the five frozen configurations on the sealed questions and write the run cache + pool to ``sealed_test/pooling/``.

    Label creation only (no metric is computed). Requires the set to be sealed first, reads it through ``load_sealed`` (logged) and
    never writes outside the sealed pooling directory; an existing sealed pool is not replaced without ``force``.
    """
    if not sealed.SEAL_MANIFEST.is_file():
        raise sealed.SealError("seal the test set before pooling it (python -m src.evaluation.run_phase13 seal)")
    out = sealed.SEALED_DIR / "pooling"
    if SEALED_POOL.is_file() and not force:
        raise sealed.SealError("a sealed pool already exists; pass force only to rebuild it deliberately")
    dset = sealed.load_sealed("pool the five retrieval configurations on the sealed questions for label creation (no metrics)",
                              purpose="label_creation")
    return pooling.run_and_write(dset, out, depth)


DEV_RUNS = (ds.EVAL_DIR / "pooling" / "retrieval_runs_v2.json", ds.EVAL_DIR / "pooling" / "v3_dev" / "retrieval_runs_v2.json")
DEV_GRADES = ds.EVAL_DIR / "pooling" / "ai_pooled_grades_v3_depth10.json"
DEV_RESULTS = ds.EVAL_DIR / "results" / "v3_benchmark"
SEALED_RUNS = sealed.SEALED_DIR / "pooling" / "retrieval_runs_v2.json"
SEALED_GRADES = sealed.SEALED_DIR / "pooling" / "ai_pooled_grades.json"
SEALED_RESULTS = sealed.SEALED_DIR / "results"


def export_benchmark(name: str) -> dict[str, Any]:
    """Raw export for ``dev`` (labels, rankings, scores, provenance, coverage AND metrics) or ``sealed`` (everything except metrics).

    Sealed metrics are Stage 6 only: this function never computes one for the sealed set.
    """
    from src.evaluation import benchmark as bm
    if name == "dev":
        dset = ds.load_dataset(ver.dataset_path("v3"))
        extra = bm.load_extra_grades(DEV_GRADES)
        raw = bm.load_merged_runs(DEV_RUNS)
        inputs = {"dataset": ver.dataset_path("v3"), "extra_grades": DEV_GRADES, "runs_phase12": DEV_RUNS[0], "runs_phase13_dev": DEV_RUNS[1]}
        return bm.export_raw(DEV_RESULTS, raw, bm.LabelBook(dset, extra), with_metrics=True, inputs=inputs,
                             label="development set v3 (120 questions)")
    dset = sealed.load_sealed("export sealed labels, rankings, scores and provenance for audit (label creation; no metrics)",
                              purpose="label_creation")
    extra = bm.load_extra_grades(SEALED_GRADES)
    raw = bm.load_merged_runs([SEALED_RUNS])
    inputs = {"dataset": sealed.SEALED_DATASET, "extra_grades": SEALED_GRADES, "runs": SEALED_RUNS}
    return bm.export_raw(SEALED_RESULTS, raw, bm.LabelBook(dset, extra), with_metrics=False, inputs=inputs,
                         label="sealed test set (72 questions): labels and rankings only, metrics withheld until Stage 6")


def write_dataset_manifest() -> dict[str, Any]:
    """Refresh ``dataset_manifest.json`` (v1, v2, v3) and write ``splits_manifest.json``. Review counts come from the progress files."""
    old = ver.read_manifest() if ver.MANIFEST_PATH.is_file() else {"versions": {}}
    created = {v: e.get("created", "unknown") for v, e in old.get("versions", {}).items()}
    created.setdefault("v3", _dt.date.today().isoformat())
    review = {}
    p12 = rv.progress(rv.read_queue(), rv.load_ledger(queue=rv.read_queue()))
    review["v2"] = {"human_reviewed_judgments": p12["human_reviewed_items"]}
    p3 = json.loads(DEV_PACKAGE_DIR.joinpath("review_progress.json").read_text(encoding="utf-8")) if DEV_PACKAGE_DIR.joinpath("review_progress.json").is_file() else {}
    review["v3"] = {"human_reviewed_judgments": p3.get("human_reviewed_items", 0)}
    m = ver.build_manifest(created, review)
    if "v2" in m["versions"]:  # keep the Phase 12 review-queue counts the manifest already carried
        m["versions"]["v2"]["review_queue_items"] = p12["queue_items"]
        m["versions"]["v2"]["review_queue_items_pending"] = p12["pending_items"]
        m["versions"]["v2"]["review_queue_items_human_reviewed"] = p12["human_reviewed_items"]
    if "v3" in m["versions"]:
        m["versions"]["v3"]["review_queue_items"] = p3.get("queue_items", 0)
        m["versions"]["v3"]["review_queue_items_human_reviewed"] = p3.get("human_reviewed_items", 0)
        m["versions"]["v3"]["note"] = ("development set: v2's lines unchanged plus 16 Phase 13 development questions; the sealed "
                                       "final-test set is not part of any version here (see splits_manifest.json)")
    ver.write_manifest(m)
    out: dict[str, Any] = {"dataset_manifest": "written"}
    if sealed.SEAL_MANIFEST.is_file() and "v3" in m["versions"]:
        sm = json.loads(sealed.SEAL_MANIFEST.read_text(encoding="utf-8"))
        dev = ds.load_dataset(ver.dataset_path("v3"))
        v2_ids = [q.query_id for q in ds.load_dataset(ver.dataset_path("v2")).queries]
        extra: dict[str, Any] = {"label_policy": {
            "banner": "AI-annotated, seed-anchored evaluation; no human validation.",
            "seed_labels": {"source": "seed_chunk_review", "count": sm["judgments"], "preserved_unchanged": True,
                            "in_primary_metrics": True, "note": "provisional AI author labels, written by the question's author; not human validated"},
            "pooled_grades": {"file": "sealed_test/pooling/ai_pooled_grades.json", "sha256": (ds.sha256_file(SEALED_GRADES) if SEALED_GRADES.is_file() else None),
                              "kind": "blind AI grades of the full depth-10 pool of five configurations, seed chunks included as second opinions"},
            "views": {"primary": "seed grade where present, else pooled, else keyword (a seed label is never replaced)",
                      "no_seed": "pooled only; seed-only chunks are unjudged (sensitivity analysis)"},
            "unjudged_chunks": "never graded 0; reported through judged coverage@K",
            "human_reviewed_judgments": 0, "metrics_before_stage6": "none computed (labels, rankings and coverage only)"}}
        sealed.write_splits_manifest(dev, "v3", ver.SEMVER["v3"], sm, v2_ids, sealed_extra=extra)
        out["splits_manifest"] = "written"
    return out


# --------------------------------------------------------------------------- #
# Stage 5: the one-time final held-out evaluation (locked configuration, frozen thresholds, no tuning)
# --------------------------------------------------------------------------- #
FINAL_DIR = ds.EVAL_DIR / "results" / "final"
LOCKED_MANIFEST = ds.EVAL_DIR / "stage4" / "final_config_manifest.json"
ABSTENTION_THRESHOLDS = DEV_RESULTS / "abstention_thresholds_dev.json"
SEALED_EXPORT_MANIFEST = SEALED_RESULTS / "export_manifest.json"
FINAL_PURPOSE = "stage6_final_evaluation"  # the sealed module's name for the one scoring purpose; this is the final (Stage 5) evaluation
FINAL_POOLS = (20, 50, 30)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def held_out_state() -> dict[str, Any]:
    """Read-only integrity summary of the held-out set for the final verification (hashes, read-only bits, access-log counts). Logs nothing."""
    import stat

    man = json.loads(sealed.SEAL_MANIFEST.read_text(encoding="utf-8"))
    log = sealed.read_access_log()
    digest = _sha256_file(sealed.SEALED_DATASET)
    ro = lambda p: not (p.stat().st_mode & stat.S_IWRITE)  # noqa: E731
    return {"dataset_sha256": digest, "equals_seal_manifest": digest == man["sha256"], "seal_problems": sealed.verify_seal(),
            "dataset_read_only": ro(sealed.SEALED_DATASET), "seal_manifest_read_only": ro(sealed.SEAL_MANIFEST),
            "seal_manifest_sha256": _sha256_file(sealed.SEAL_MANIFEST), "queries": man["queries"], "answerable": man["answerable"],
            "unanswerable": man["unanswerable"], "access_log_entries": len(log),
            "access_log_by_purpose": {p: sum(e["purpose"] == p for e in log) for p in sorted({e["purpose"] for e in log})},
            "last_access": log[-1]["time"]}


def final_preflight(allowed_final_entries: int = 0) -> dict[str, Any]:
    """Everything that must hold BEFORE the sealed questions are scored. Reads no question text; returns booleans, counts and full hashes."""
    import stat as _stat
    out: dict[str, Any] = {}
    seal_m = json.loads(sealed.SEAL_MANIFEST.read_text(encoding="utf-8"))
    out["seal_problems"] = sealed.verify_seal()
    out["sealed_dataset_sha256"] = _sha256_file(sealed.SEALED_DATASET)
    out["sealed_dataset_sha256_matches_manifest"] = out["sealed_dataset_sha256"] == seal_m["sha256"]
    out["sealed_dataset_read_only"] = not (sealed.SEALED_DATASET.stat().st_mode & _stat.S_IWRITE)
    out["seal_manifest_read_only"] = not (sealed.SEAL_MANIFEST.stat().st_mode & _stat.S_IWRITE)
    log = sealed.read_access_log()
    out["access_log_entries"] = len(log)
    out["access_log_purposes"] = sorted({e["purpose"] for e in log})
    out["scoring_access_entries"] = sum(e["purpose"] == FINAL_PURPOSE for e in log)
    out["no_prior_scoring_access"] = out["scoring_access_entries"] <= allowed_final_entries
    exp = json.loads(SEALED_EXPORT_MANIFEST.read_text(encoding="utf-8"))
    out["judgment_layers"] = {"extra_grades_sha256": _sha256_file(SEALED_GRADES), "stage2_runs_sha256": _sha256_file(SEALED_RUNS)}
    out["judgment_layers_match_stage2_export"] = (out["judgment_layers"]["extra_grades_sha256"] == exp["input_sha256"]["extra_grades"]
                                                  and out["judgment_layers"]["stage2_runs_sha256"] == exp["input_sha256"]["runs"])
    out["stage2_export_metrics_included"] = exp["metrics_included"]
    man = json.loads(LOCKED_MANIFEST.read_text(encoding="utf-8"))
    cfg_hash = hashlib.sha256(json.dumps(man["configuration"], sort_keys=True).encode("utf-8")).hexdigest()
    out["locked_config"] = {"manifest_sha256": _sha256_file(LOCKED_MANIFEST), "configuration_sha256_recomputed": cfg_hash,
                            "configuration_sha256_in_manifest": man["configuration_sha256"],
                            "full_hash_matches": cfg_hash == man["configuration_sha256"],
                            "starts_with_e1f4664c_ends_with_c0f7": cfg_hash.startswith("e1f4664c") and cfg_hash.endswith("c0f7"),
                            "rerank_candidates": man["configuration"]["reranker"]["rerank_candidates"],
                            "manifest_read_only": not (LOCKED_MANIFEST.stat().st_mode & _stat.S_IWRITE)}
    thr = json.loads(ABSTENTION_THRESHOLDS.read_text(encoding="utf-8"))
    from src.evaluation import versioning as ver
    out["frozen_thresholds"] = {"file_sha256": _sha256_file(ABSTENTION_THRESHOLDS), "calibrated_on": thr["calibrated_on"],
                                "calibration_dataset_sha256": thr["calibration_dataset_sha256"],
                                "equals_dev_v3_sha256": thr["calibration_dataset_sha256"] == _sha256_file(ver.dataset_path("v3")),
                                "hybrid_rerank_filter": thr["thresholds"]["hybrid_rerank_filter"]}
    out["ok"] = bool(not out["seal_problems"] and out["sealed_dataset_sha256_matches_manifest"] and out["sealed_dataset_read_only"]
                     and out["seal_manifest_read_only"] and out["no_prior_scoring_access"] and out["judgment_layers_match_stage2_export"]
                     and out["locked_config"]["full_hash_matches"] and out["locked_config"]["starts_with_e1f4664c_ends_with_c0f7"]
                     and out["locked_config"]["rerank_candidates"] == 20 and out["frozen_thresholds"]["equals_dev_v3_sha256"])
    return out


def final_run(pools: Sequence[int] = FINAL_POOLS, repeats: int = 2) -> dict[str, Any]:
    """Run the locked configuration (rerank_candidates=20) and, for a same-session comparison, pools 50 and 30 on all 72 sealed questions.

    One logged read of the sealed set. Writes one run cache per pool (checkpoints). No metric is computed here, the pool is never changed.
    """
    from src.evaluation import evaluate_retrieval as er
    pre = final_preflight()
    if not pre["ok"]:
        raise sealed.SealError(f"pre-flight failed: {json.dumps({k: v for k, v in pre.items() if k != 'ok'})[:600]}")
    dset = sealed.load_sealed("final held-out benchmark: run the locked pool-20 production configuration (and pools 50/30 for same-session latency) "
                              "on the 72 sealed questions", purpose=FINAL_PURPOSE)
    (FINAL_DIR / "runs").mkdir(parents=True, exist_ok=True)
    (FINAL_DIR / "preflight.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
    result: dict[str, Any] = {}
    for pool in pools:
        target = FINAL_DIR / "runs" / f"runs_pool{pool}.json"
        if target.exists():
            result[pool] = "already present (not rerun)"
            continue
        settings = er.RetrievalSettings(top_k=10, rerank_candidates=pool, repeats=repeats)
        backends = er.default_backends()
        seen: list[int] = []
        inner = backends.rerank
        backends.rerank = lambda q, k, c, _i=inner: (seen.append(c), _i(q, k, c))[1]
        er.OVERLENGTH_FALLBACKS.clear()
        raw = er.run_retrieval(list(dset.queries), backends, settings, configs=["hybrid_rerank_filter"])
        if set(seen) != {pool} or raw["settings"]["rerank_candidates"] != pool:
            raise RuntimeError(f"rerank_candidates mismatch: asked {pool}, reranker received {sorted(set(seen))}")
        doc = pooling.dump_runs(raw)
        doc["rerank_candidates_passed_to_reranker"] = sorted(set(seen))
        doc["overlength_fallbacks"] = list({f["query_sha256"]: f for f in er.OVERLENGTH_FALLBACKS}.values())
        target.write_text(json.dumps(doc, ensure_ascii=False) + "\n", encoding="utf-8")
        result[pool] = {"queries": len(raw["runs"]["hybrid_rerank_filter"]), "cold_start_s": raw["cold_start_s"], "reranker_received": sorted(set(seen))}
    return result


def _machine() -> dict[str, Any]:
    import os
    import platform
    import subprocess
    info: dict[str, Any] = {"platform": platform.platform(), "python": platform.python_version(), "logical_cpus": os.cpu_count()}
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor | Select-Object -First 1 | ForEach-Object { $_.Name + '|' + $_.NumberOfCores + '|' + $_.NumberOfLogicalProcessors }); "
                              "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"],
                             capture_output=True, text=True, timeout=30).stdout.split()
        parts = " ".join(out[:-1]).split("|")
        info.update(cpu=parts[0].strip(), physical_cores=int(parts[1]), logical_processors=int(parts[2]), ram_gb=float(out[-1]))
    except Exception:  # pragma: no cover - best effort only
        pass
    try:
        import torch
        info.update(torch=torch.__version__, torch_threads=torch.get_num_threads(), device="cpu")
    except Exception:  # pragma: no cover
        pass
    return info


def final_evaluate() -> dict[str, Any]:
    """Score the sealed questions once with the code and labels of Stage 2, the locked configuration and the thresholds frozen on development data."""
    from src.evaluation import benchmark as bm
    from src.evaluation import context_metrics as xm
    from src.evaluation import final_report as fr
    from src.evaluation import retrieval_metrics as rm
    from src import context_quality as cq

    pre = final_preflight(allowed_final_entries=2)  # the logged read of final_run() plus one earlier evaluation attempt that crashed on a coding error before any output
    if not pre["ok"]:
        raise sealed.SealError("pre-flight failed; nothing was scored")
    for pool in FINAL_POOLS:
        if not (FINAL_DIR / "runs" / f"runs_pool{pool}.json").is_file():
            raise FileNotFoundError(f"run the final retrieval first (missing pool {pool})")
    dset = sealed.load_sealed("final held-out benchmark: compute the final metrics with the locked configuration and the frozen development thresholds "
                              "(no tuning, no threshold change)", purpose=FINAL_PURPOSE)
    extra = bm.load_extra_grades(SEALED_GRADES)
    book = bm.LabelBook(dset, extra)
    frozen = bm.load_merged_runs([SEALED_RUNS])
    new = {p: pooling.load_runs(FINAL_DIR / "runs" / f"runs_pool{p}.json") for p in FINAL_POOLS}
    run_meta = {p: json.loads((FINAL_DIR / "runs" / f"runs_pool{p}.json").read_text(encoding="utf-8")) for p in FINAL_POOLS}
    runs = {c: frozen["runs"][c] for c in ("bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_filter")}
    runs.update({"locked_pool20": new[20]["runs"]["hybrid_rerank_filter"], "rerun_pool50": new[50]["runs"]["hybrid_rerank_filter"],
                 "rerun_pool30": new[30]["runs"]["hybrid_rerank_filter"]})
    cold = dict(frozen.get("cold_start_s", {}))
    cold.update({"locked_pool20": new[20]["cold_start_s"].get("hybrid_rerank_filter"), "rerun_pool50": new[50]["cold_start_s"].get("hybrid_rerank_filter"),
                 "rerun_pool30": new[30]["cold_start_s"].get("hybrid_rerank_filter")})
    raw = {"settings": {"note": "mixed: Stage 2 pooled runs (pool 50, repeats 1) plus Stage 5 runs (pools 20/50/30, repeats 2)"}, "cold_start_s": cold, "runs": runs}
    thr = json.loads(ABSTENTION_THRESHOLDS.read_text(encoding="utf-8"))["thresholds"]
    chunks = ds.load_chunk_store()
    doc_of = {cid: r["arxiv_id"] for cid, r in chunks.items()}
    order = ["bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_filter", "locked_pool20"]
    answerable = [q for q in dset.queries if q.answerable]

    out: dict[str, Any] = {"banner": bm.BANNER, "population": {"queries": len(dset.queries), "answerable": len(answerable),
                           "unanswerable": len(dset.queries) - len(answerable)}, "preflight": pre, "views": {}}
    rows = bm.per_query_table(raw, book, "primary") + bm.per_query_table(raw, book, "no_seed")
    agg = bm.aggregate(rows)
    pairs = [("hybrid_rerank_filter", "locked_pool20"), ("rerun_pool50", "locked_pool20"), ("hybrid", "locked_pool20"), ("bm25", "locked_pool20"),
             ("hybrid_rerank_filter", "rerun_pool50"), ("hybrid", "hybrid_rerank_filter")]
    paired = bm.paired_comparisons(rows, pairs, metrics=fr.MAIN + ("hit_rate@3", "ndcg@1"))
    for view in bm.VIEWS:
        pq = fr.per_query(raw, book, view)
        means = {c: {m: sum(x[m] for x in pq[c].values()) / len(pq[c]) for m in pq[c][next(iter(pq[c]))]} for c in pq}
        v: dict[str, Any] = {"n_queries": {c: len(pq[c]) for c in pq}, "means": {c: {m: fr._r(x, 4) for m, x in ms.items()} for c, ms in means.items()},
                             "table_md": fr.table_md(means, {c: fr.latency_stats(raw, c) for c in raw["runs"]}, order, len(next(iter(pq.values()))))}
        dh = fr.doc_hits(raw, book, doc_of, view)
        v["document_hit"] = {c: {k: fr._r(sum(x[k] for x in per.values()) / len(per), 4) for k in next(iter(per.values()))} for c, per in dh.items()}
        v["top1_transitions_pool50_to_pool20"] = {k: (len(x) if isinstance(x, list) else x) for k, x in fr.top1_transitions(pq["hybrid_rerank_filter"], pq["locked_pool20"]).items()}
        v["top1_transitions_ids"] = fr.top1_transitions(pq["hybrid_rerank_filter"], pq["locked_pool20"])
        v["top1_profile"] = {c: fr.top1_profile(raw, c, book, doc_of, view) for c in order}
        v["slices"] = {}
        groups = fr.groups_of(dset)
        for cfg in ("locked_pool20", "hybrid_rerank_filter"):
            v["slices"][cfg] = {kind: fr.slice_rows(pq[cfg], g) for kind, g in groups.items()}
        v["condensed_sensitivity"] = {c: fr.condensed_means(raw, c, book, view) for c in ("hybrid_rerank_filter", "locked_pool20")}
        out["views"][view] = v
    out["aggregate_with_ci"] = agg
    out["paired_comparisons"] = paired
    out["judged_coverage_all_72"] = bm.coverage_table(raw, book)
    # identical rankings
    same = lambda a, b, n: sum(list(runs[a][q]["retrieved"].chunk_ids)[:n] == list(runs[b][q]["retrieved"].chunk_ids)[:n] for q in runs[a])  # noqa: E731
    out["reproducibility"] = {"rerun_pool50_top10_equals_stage2_frozen": same("rerun_pool50", "hybrid_rerank_filter", 10), "of": len(runs["rerun_pool50"]),
                              "locked_pool20_top10_equals_pool50": same("locked_pool20", "rerun_pool50", 10),
                              "locked_pool20_top1_equals_pool50": same("locked_pool20", "rerun_pool50", 1),
                              "rerank_candidates_passed": {p: run_meta[p]["rerank_candidates_passed_to_reranker"] for p in FINAL_POOLS},
                              "overlength_fallback_queries": {p: len(run_meta[p]["overlength_fallbacks"]) for p in FINAL_POOLS},
                              "stable_across_repeats": {c: all(r["stable"] for r in runs[c].values()) for c in runs}}
    # labels, provenance, conflicts
    summ = book.summary()
    rel_by_source = {"seed": 0, "pooled": 0, "keyword": 0}
    for qid, per in book.rec.items():
        if book.queries[qid].answerable:
            for r in per.values():
                if (r["grade_primary"] or 0) >= ds.RELEVANT_MIN_GRADE:
                    rel_by_source[r["source_primary"]] += 1
    out["labels"] = {"summary": summ, "relevant_chunks_in_primary_view_by_deciding_layer": rel_by_source,
                     "adjudication_policy": "primary view: the seed grade wins where it exists (65 chunks), otherwise the blind pooled AI grade; no_seed view: pooled AI grade only. "
                                            "Every conflict is exported with both grades (conflicts.csv); no grade was overwritten or deleted.",
                     "conflict_sources": "seed (question author, provisional) vs blind pooled AI second opinion on the same chunk",
                     "human_reviewed_labels": 0}
    # abstention (frozen development thresholds)
    ab_frozen = bm.abstention_report(frozen, book, thresholds=thr)
    raw_l = {"runs": {"hybrid_rerank_filter": runs["locked_pool20"]}, "settings": frozen["settings"]}
    ab_locked = bm.abstention_report(raw_l, book, ["hybrid_rerank_filter"], thresholds=thr)
    ans_ids = [q.query_id for q in answerable]
    una_ids = [q.query_id for q in dset.queries if not q.answerable]
    cls: dict[str, Any] = {}
    for name, rr_, cfg in [(c, frozen, c) for c in ("bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_filter")] + [("locked_pool20", raw_l, "hybrid_rerank_filter")]:
        sc = bm.top1_scores(rr_, cfg, dset.queries)
        taus = {"never_abstain": None, "retain90": thr[cfg if name != "locked_pool20" else "hybrid_rerank_filter"]["retain90"],
                "youden": thr[cfg if name != "locked_pool20" else "hybrid_rerank_filter"]["youden"]}
        cls[name] = {k: fr.classification(t, sc, ans_ids, una_ids) for k, t in taus.items()}
        cls[name]["auroc"] = bm.auroc([sc[q] for q in ans_ids], [sc[q] for q in una_ids])
    # t036 sensitivity: exclude it from every answerability-specific metric; its record is untouched
    dset_wo = ds.Dataset(tuple(q for q in dset.queries if q.query_id != "t036"), dset.path, dset.sha256)
    extra_wo = {q: per for q, per in extra.items() if q != "t036"}
    book_wo = bm.LabelBook(dset_wo, extra_wo)
    raw_l_wo = {"runs": {"hybrid_rerank_filter": {q: r for q, r in runs["locked_pool20"].items() if q != "t036"}}, "settings": frozen["settings"]}
    ab_locked_wo = bm.abstention_report(raw_l_wo, book_wo, ["hybrid_rerank_filter"], thresholds=thr)
    una_wo = [q for q in una_ids if q != "t036"]
    sc_l = bm.top1_scores(raw_l, "hybrid_rerank_filter", dset.queries)
    sc_l_wo = {q: s for q, s in sc_l.items() if q != "t036"}
    cls_wo = {k: fr.classification(t, sc_l_wo, ans_ids, una_wo) for k, t in
              {"never_abstain": None, "retain90": thr["hybrid_rerank_filter"]["retain90"], "youden": thr["hybrid_rerank_filter"]["youden"]}.items()}
    cls_wo["auroc"] = bm.auroc([sc_l_wo[q] for q in ans_ids], [sc_l_wo[q] for q in una_wo])
    t = book.queries["t036"]
    g = book.grades("primary")["t036"]
    top5 = list(runs["locked_pool20"]["t036"]["retrieved"].chunk_ids)[:5]
    out["answerability"] = {
        "threshold_source": "development set only (abstention_thresholds_dev.json); calibrated on pool-50 scores and applied unchanged to pool 20; never recalibrated here",
        "operating_points": {"retain90": thr["hybrid_rerank_filter"]["retain90"], "youden": thr["hybrid_rerank_filter"]["youden"]},
        "frozen_configs_report": ab_frozen, "locked_pool20_report": ab_locked, "classification": cls,
        "t036": {"original_label_answerable": t.answerable, "original_label_unchanged": True, "unanswerable_reason_recorded": t.unanswerable_reason is not None,
                 "chunks_graded_2_or_more": {c: x for c, x in g.items() if x >= ds.RELEVANT_MIN_GRADE},
                 "locked_top1_score": fr._r(sc_l["t036"], 4),
                 "answered_at_retain90": sc_l["t036"] >= thr["hybrid_rerank_filter"]["retain90"], "answered_at_youden": sc_l["t036"] >= thr["hybrid_rerank_filter"]["youden"],
                 "graded_2plus_chunk_in_locked_top5": any(x >= ds.RELEVANT_MIN_GRADE and c in top5 for c, x in g.items())},
        "sensitivity_excluding_t036": {"unanswerable_questions": len(una_wo), "locked_pool20_report": ab_locked_wo, "classification": cls_wo},
        "scope_note": "retrieval-side abstention only: it asks whether the top-1 retrieval score separates answerable from unanswerable questions. "
                      "No answer was generated, so nothing here measures whether an answer would be correct or faithful."}
    # label-based context metrics (deterministic) for the 5 chunks a generator would receive
    aug = with_extra_grades(dset, SEALED_GRADES)
    det = cq.get_default_detector()
    ctx = {}
    for name in ("hybrid_rerank_filter", "locked_pool20"):
        per = {q.query_id: xm.evaluate_context(q, list(runs[name][q.query_id]["retrieved"].chunk_ids)[:5], chunks, det) for q in aug.queries if q.answerable}
        ctx[name] = xm.aggregate_contexts(per)
    out["context_metrics_label_based_top5"] = {"kinds": xm.METRIC_KINDS, "per_config": ctx,
                                              "note": "deterministic, computed from the stored relevance labels; not LLM-judged, no answer involved"}
    out["latency"] = {c: fr.latency_stats(raw, c) for c in runs}
    out["latency_note"] = ("Stage 5 sealed-question latency: locked_pool20, rerun_pool50, rerun_pool30 were measured in one session (repeats 2). "
                           "bm25/dense/hybrid and hybrid_rerank* come from the Stage 2 pooling run (repeats 1, an earlier session) and are descriptive only.")
    out["machine"] = _machine()
    # development reference (Stage 4), kept apart from the held-out numbers
    s4 = json.loads((ds.EVAL_DIR / "results" / "stage4" / "stage4_results.json").read_text(encoding="utf-8"))
    out["stage4_development_reference"] = {"label": "development set v3 (99 answerable), different judgment set; NOT comparable to the held-out numbers",
                                           "baseline_pool50": s4["report"]["configs"]["hybrid_rerank_filter"]["means"],
                                           "pool20": s4["report"]["configs"]["minilm_p20"]["means"], "latency_ms": {k: s4["latency_ms"][k] for k in ("hybrid_rerank_filter", "minilm_p20", "minilm_p30")}}
    # write
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    (FINAL_DIR / "final_metrics.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    fr.write_csv(FINAL_DIR / "aggregate_metrics.csv", agg)
    fr.write_csv(FINAL_DIR / "per_query_metrics.csv", rows)
    fr.write_csv(FINAL_DIR / "conflicts.csv", book.conflicts())
    fr.write_csv(FINAL_DIR / "judged_coverage.csv", out["judged_coverage_all_72"])
    (FINAL_DIR / "paired_comparisons.json").write_text(json.dumps(paired, indent=1), encoding="utf-8")
    (FINAL_DIR / "comparison_table_primary.md").write_text(out["views"]["primary"]["table_md"], encoding="utf-8")
    (FINAL_DIR / "comparison_table_no_seed.md").write_text(out["views"]["no_seed"]["table_md"], encoding="utf-8")
    ranked_rows = []
    cat = {q.query_id: q for q in dset.queries}
    for c in order + ["rerun_pool50", "rerun_pool30"]:
        for qid, rec in runs[c].items():
            r = rec["retrieved"]
            ranked_rows.append({"config": c, "query_id": qid, "answerable": cat[qid].answerable, "category": cat[qid].category, "difficulty": cat[qid].difficulty,
                                "question_type": cat[qid].question_type, "tags": ";".join(cat[qid].tags), "top1_score": r.scores[0] if r.scores else None,
                                "top10_chunk_ids": ";".join(r.chunk_ids), "latency_median_ms": round(st_median(rec["latency_s"]) * 1000, 1)})
    fr.write_csv(FINAL_DIR / "rankings_per_query.csv", ranked_rows)
    import shutil
    shutil.copyfile(LOCKED_MANIFEST, FINAL_DIR / "locked_config_manifest.json")
    man = {"banner": bm.BANNER, "evaluated_at": _now(), "inputs_sha256": {"sealed_dataset": pre["sealed_dataset_sha256"], "seal_manifest": _sha256_file(sealed.SEAL_MANIFEST),
           "sealed_pooled_grades": pre["judgment_layers"]["extra_grades_sha256"], "stage2_frozen_runs": pre["judgment_layers"]["stage2_runs_sha256"],
           "locked_config_manifest": pre["locked_config"]["manifest_sha256"], "frozen_thresholds": pre["frozen_thresholds"]["file_sha256"],
           "runs_pool20": _sha256_file(FINAL_DIR / "runs" / "runs_pool20.json"), "runs_pool50": _sha256_file(FINAL_DIR / "runs" / "runs_pool50.json"),
           "runs_pool30": _sha256_file(FINAL_DIR / "runs" / "runs_pool30.json"), "chunks": _sha256_file(ds.CHUNKS_PATH)},
           "configuration_sha256": pre["locked_config"]["configuration_sha256_recomputed"], "machine": out["machine"]}
    (FINAL_DIR / "run_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return {"preflight_ok": pre["ok"], "answerable": len(answerable), "files": sorted(p.name for p in FINAL_DIR.iterdir())}


def st_median(xs: Sequence[float]) -> float:
    import statistics
    return statistics.median(xs)


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - thin CLI
    import argparse
    ap = argparse.ArgumentParser(description="Phase 13 Stage 2 tools (no model or API calls).")
    ap.add_argument("command", choices=("seal", "pool-sealed", "export", "review-build", "review-import", "adjudicate", "progress", "manifest", "final-preflight", "final-run", "final-eval"))
    ap.add_argument("--package", choices=sorted(PACKAGES), default="dev")
    ap.add_argument("--file")
    ap.add_argument("--reviewer", default="")
    ap.add_argument("--allow-revision", action="store_true")
    a = ap.parse_args(argv)
    if a.command == "seal":
        m = sealed.seal(note="sealed in Phase 13 Stage 2, before any Stage 4 tuning")
        print(json.dumps({k: m[k] for k in ("sealed_at", "sha256", "query_ids_sha256", "queries", "answerable", "unanswerable")}, indent=2))
    elif a.command == "final-preflight":
        print(json.dumps(final_preflight(), indent=1))
    elif a.command == "final-run":
        print(json.dumps(final_run(), indent=1, default=str))
    elif a.command == "final-eval":
        print(json.dumps(final_evaluate(), indent=1, default=str))
    elif a.command == "pool-sealed":
        print(json.dumps(pool_sealed(), indent=2))
    elif a.command == "export":
        m = export_benchmark(a.package)
        print(json.dumps({k: m[k] for k in ("label", "metrics_included", "queries", "label_summary")}, indent=2))
    elif a.command == "review-build":
        print(json.dumps(build_package(a.package), indent=2))
    elif a.command == "review-import":
        if not a.file:
            ap.error("--file is required")
        print(json.dumps(import_reviews(a.package, Path(a.file), a.reviewer, a.allow_revision), indent=2))
    elif a.command == "adjudicate":
        print(f"adjudication queue: {build_adjudication(a.package)} item(s)")
    elif a.command == "progress":
        p = refresh_progress(a.package)
        print(json.dumps({k: p[k] for k in ("status", "queue_items", "required_items", "human_reviewed_items", "pending_items")}))
    else:
        print(json.dumps(write_dataset_manifest(), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
