"""Read-only access to the SAVED final evaluation outputs (``data/evaluation/results/final/``).

The dashboard never re-runs the benchmark, never opens the sealed question file and never writes to the results directory.
Every number shown on the Evaluation Lab is read from these files; nothing is typed in by hand. A missing or corrupted file produces a
``BenchmarkData`` with ``errors`` filled in, not an exception, so the rest of the page still renders.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dashboard import config

METRICS_OF_INTEREST = ("hit_rate@1", "hit_rate@5", "precision@5", "recall@5", "recall@10", "mrr", "ndcg@5", "ndcg@10", "map@10")
METRIC_LABELS = {"hit_rate@1": "Hit@1", "hit_rate@3": "Hit@3", "hit_rate@5": "Hit@5", "hit_rate@10": "Hit@10", "precision@5": "P@5",
                 "recall@5": "R@5", "recall@10": "Recall@10", "mrr": "MRR", "ndcg@5": "nDCG@5", "ndcg@10": "nDCG@10", "map@10": "MAP@10"}


@dataclass(frozen=True)
class MetricValue:
    mean: float
    ci_low: float | None
    ci_high: float | None


@dataclass
class BenchmarkData:
    errors: list[str] = field(default_factory=list)
    banner: str = config.EVAL_QUALIFIER
    population: dict[str, int] = field(default_factory=dict)
    metrics: dict[str, dict[str, dict[str, MetricValue]]] = field(default_factory=dict)  # view -> config -> metric -> value
    latency_ms: dict[str, dict[str, float]] = field(default_factory=dict)  # config -> {mean_ms, median_ms, p95_ms, ...}
    paired: list[dict[str, Any]] = field(default_factory=list)
    document_hit: dict[str, dict[str, float]] = field(default_factory=dict)
    answerability: dict[str, Any] = field(default_factory=dict)
    labels: dict[str, Any] = field(default_factory=dict)
    slices: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    dev_reference: dict[str, Any] = field(default_factory=dict)
    latency_note: str = ""
    reproducibility: dict[str, Any] = field(default_factory=dict)
    machine: dict[str, Any] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)
    locked_config: dict[str, Any] = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return bool(self.metrics.get("primary"))

    def value(self, config_key: str, metric: str, view: str = "primary") -> MetricValue | None:
        return self.metrics.get(view, {}).get(config_key, {}).get(metric)

    def paired_row(self, a: str, b: str, metric: str, view: str = "primary") -> dict[str, Any] | None:
        for r in self.paired:
            if (r.get("view"), r.get("a"), r.get("b"), r.get("metric")) == (view, a, b, metric):
                return r
        return None


def _read_json(path: Path, errors: list[str]) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        errors.append(f"{path.name} is missing")
    except (OSError, ValueError):
        errors.append(f"{path.name} could not be read (corrupted?)")
    return None


def _load_metrics(path: Path, errors: list[str]) -> dict[str, dict[str, dict[str, MetricValue]]]:
    out: dict[str, dict[str, dict[str, MetricValue]]] = {}
    try:
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    mean = float(row["mean"])
                    lo = float(row["ci95_low"]) if row.get("ci95_low") not in (None, "") else None
                    hi = float(row["ci95_high"]) if row.get("ci95_high") not in (None, "") else None
                    out.setdefault(row["view"], {}).setdefault(row["config"], {})[row["metric"]] = MetricValue(mean, lo, hi)
                except (KeyError, ValueError, TypeError):
                    errors.append(f"{path.name}: skipped a malformed row")
                    break
    except FileNotFoundError:
        errors.append(f"{path.name} is missing")
    except (OSError, UnicodeDecodeError, csv.Error):
        errors.append(f"{path.name} could not be read (corrupted?)")
    return out


def load_benchmark(results_dir: Path | None = None) -> BenchmarkData:
    base = Path(results_dir) if results_dir is not None else config.FINAL_RESULTS_DIR
    data = BenchmarkData()
    data.metrics = _load_metrics(base / "aggregate_metrics.csv", data.errors)
    fm = _read_json(base / "final_metrics.json", data.errors)
    if isinstance(fm, dict):
        data.banner = fm.get("banner") or config.EVAL_QUALIFIER
        data.population = dict(fm.get("population") or {})
        data.latency_ms = {k: dict(v) for k, v in (fm.get("latency") or {}).items() if isinstance(v, dict)}
        data.latency_note = str(fm.get("latency_note") or "")
        data.paired = [r for r in (fm.get("paired_comparisons") or []) if isinstance(r, dict)]
        data.document_hit = dict((fm.get("views") or {}).get("primary", {}).get("document_hit") or {})
        data.answerability = dict(fm.get("answerability") or {})
        data.labels = dict(fm.get("labels") or {})
        data.slices = dict(((fm.get("views") or {}).get("primary", {}).get("slices") or {}).get("locked_pool20") or {})
        data.dev_reference = dict(fm.get("stage4_development_reference") or {})
        data.reproducibility = dict(fm.get("reproducibility") or {})
        data.machine = dict(fm.get("machine") or {})
    ver = _read_json(base / "final_verification.json", [])  # optional
    if isinstance(ver, dict):
        data.verification = ver
    man = _read_json(base / "locked_config_manifest.json", [])  # optional
    if isinstance(man, dict):
        data.locked_config = man
    if data.metrics and not data.metrics.get("primary"):
        data.errors.append("aggregate_metrics.csv has no 'primary' view")
    return data


def comparison_rows(data: BenchmarkData, view: str = "primary", metrics: tuple[str, ...] = METRICS_OF_INTEREST) -> list[dict[str, Any]]:
    """One row per benchmark configuration, in display order. Missing values stay None (never 0)."""
    rows = []
    for key, label in config.BENCHMARK_CONFIGS.items():
        vals = data.metrics.get(view, {}).get(key)
        if not vals:
            continue
        row: dict[str, Any] = {"key": key, "Configuration": label}
        for m in metrics:
            v = vals.get(m)
            row[METRIC_LABELS.get(m, m)] = None if v is None else v.mean
        lat = data.latency_ms.get(key)
        row["Latency mean (ms)"] = lat.get("mean_ms") if lat else None
        rows.append(row)
    return rows


def latency_pool_comparison(data: BenchmarkData) -> list[dict[str, Any]]:
    """Same-session pool 50 / 30 / 20 timings on the held-out questions (the only like-for-like latency comparison)."""
    rows = []
    for key, label in (("rerun_pool50", "Pool 50"), ("rerun_pool30", "Pool 30"), ("locked_pool20", "Pool 20 (locked)")):
        lat = data.latency_ms.get(key)
        if lat:
            rows.append({"Pool": label, "Mean (ms)": lat.get("mean_ms"), "Median (ms)": lat.get("median_ms"), "P95 (ms)": lat.get("p95_ms"),
                         "Questions": lat.get("n_questions"), "Repeats": lat.get("repeats_per_question")})
    return rows


def project_test_count(report_path: Path | None = None) -> int | None:
    """The test count recorded in the project's final report (a project statistic, not something this dashboard re-runs)."""
    path = report_path or (config.ROOT / "docs" / "final_project_report.md")
    try:
        m = re.search(r"\*\*([\d,]+)\s+passed", path.read_text(encoding="utf-8"))
    except OSError:
        return None
    return int(m.group(1).replace(",", "")) if m else None


# --------------------------------------------------------------------------------------------------------------------------- #
# Derived views (pure functions of the saved data)
# --------------------------------------------------------------------------------------------------------------------------- #
def _locked_answerability(data: BenchmarkData, excluding_t036: bool = False) -> dict[str, Any]:
    root = data.answerability
    if excluding_t036:
        root = (root.get("sensitivity_excluding_t036") or {})
    return ((root.get("locked_pool20_report") or {}).get("per_config") or {}).get("hybrid_rerank_filter") or {}


def answerability_rows(data: BenchmarkData, excluding_t036: bool = False, view: str = "primary") -> list[dict[str, Any]]:
    """Retrieval-side abstention results for the locked configuration at the frozen development thresholds."""
    rep = _locked_answerability(data, excluding_t036)
    rows = []
    for key, label in (("never_abstain", "Never abstain"), ("retain90", "Dev threshold: retain 90% of answerable"), ("youden", "Dev threshold: Youden")):
        r = ((rep.get(key) or {}).get(view)) or {}
        if not r:
            continue
        rows.append({"Policy": label, "tau": r.get("tau"), "Answered questions": r.get("answered_questions"),
                     "Correct abstention": r.get("correct_abstention_rate"), "False answer": r.get("false_answer_rate"),
                     "False abstention": r.get("false_abstention_rate"), "Unsupported-answer rate": r.get("unsupported_answer_rate")})
    return rows


def auroc(data: BenchmarkData, excluding_t036: bool = False) -> float | None:
    v = _locked_answerability(data, excluding_t036).get("auroc_answerable_vs_unanswerable")
    return float(v) if isinstance(v, (int, float)) else None


def findings(data: BenchmarkData) -> list[tuple[str, str]]:
    """Plain-language conclusions generated FROM the saved paired comparisons, so the wording tracks the data.
    Returns (tone, sentence) pairs; tone is one of good / warn / bad / info."""
    out: list[tuple[str, str]] = []

    def fmt_row(r: dict[str, Any]) -> str:
        return f"{r['mean_diff']:+.3f} (95% CI {r['ci_low']:+.3f} to {r['ci_high']:+.3f})"

    for a, name in (("bm25", "BM25"), ("hybrid", "Hybrid RRF")):
        rows = [r for m in ("mrr", "ndcg@10") if (r := data.paired_row(a, "locked_pool20", m))]
        if not rows:
            continue
        detail = "; ".join(f"{ev_label(r['metric'])} {fmt_row(r)}" for r in rows)
        worse = [r for r in rows if r["excludes_zero"] and r["mean_diff"] < 0]
        better = [r for r in rows if r["excludes_zero"] and r["mean_diff"] > 0]
        if worse:
            out.append(("bad", f"{name} outperformed the locked reranked pipeline on held-out retrieval metrics (locked minus {name}: {detail})."))
        elif better:
            out.append(("good", f"The locked pipeline outperformed {name} (locked minus {name}: {detail})."))
        else:
            out.append(("warn", f"No statistically significant difference between {name} and the locked pipeline was demonstrated; every "
                                f"interval includes zero (locked minus {name}: {detail})."))
    p = data.paired_row("rerun_pool50", "locked_pool20", "ndcg@10")
    lat50, lat20 = data.latency_ms.get("rerun_pool50", {}), data.latency_ms.get("locked_pool20", {})
    if p and lat50.get("mean_ms") and lat20.get("mean_ms"):
        cut = 100 * (1 - lat20["mean_ms"] / lat50["mean_ms"])
        out.append(("good", f"Pool 20 was adopted to cut reranking latency, not to improve accuracy: mean latency {lat50['mean_ms']:.0f} ms to "
                            f"{lat20['mean_ms']:.0f} ms ({cut:.0f}% lower), with nDCG@10 {fmt_row(p)} versus pool 50."))
    out.append(("warn", "Relevance labels are AI-generated (65 seed labels plus blind AI grading); none were validated by a human."))
    out.append(("warn", "Generation quality, faithfulness and citation accuracy were not evaluated in the final benchmark; these results are retrieval-only."))
    return out


def ev_label(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric)
