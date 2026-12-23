"""AI-annotated, seed-anchored retrieval benchmark: layered labels, metrics, abstention analysis and raw exports.

Every label in this benchmark is an AI judgment; none is human validated. Result files carry ``BANNER``.

Label layers (kept separate and traceable; nothing is overwritten):

* ``seed``     - the grade the question's author gave the chunk it wrote the question from (``seed_chunk_review``).
* ``pooled``   - a grade of a pooled candidate: ``pooled_review`` judgments in the dataset, plus the extra blind grades read from a
  grades file. Grades in that file for a chunk that also has a seed label are a blind SECOND OPINION on the seed chunk.
* ``keyword``  - Phase 11 keyword-scan judgments (``keyword_scan_review``).

Views (what a metric is computed against):

* ``primary``  - seed grade where one exists, else pooled, else keyword. A seed label is never replaced by a pooled grade.
* ``no_seed``  - pooled, else keyword; seed-only chunks become UNJUDGED. This is the sensitivity analysis that shows how much the
  seed labels influence the results.

A chunk with no label in a view is UNJUDGED: it is never given grade 0, it is flagged in every export, and judged coverage@K says how
often it occurs. Binary metrics count a chunk as relevant at grade >= 2; nDCG uses the graded gains 2**g - 1.

Seed/pooled conflicts (a chunk with both) are classified ``agree`` / ``grade_differs`` (same side of the relevance threshold) /
``relevance_flip`` (one side >= 2, the other < 2) and listed in ``conflicts.csv``. In ``primary`` the seed grade stands; in ``no_seed``
the pooled grade is used; the two views therefore bracket the effect of every conflict.

Average precision: AP@K = (1 / min(R, K)) * sum_{i<=K} P@i * rel_i where R is the number of relevant chunks of the query in that view;
MAP@K is its macro mean over included queries.

Abstention (retrieval-side, no generation): a configuration "answers" a question when its top-1 score >= tau, otherwise it abstains.
Thresholds are calibrated on the development set only. See ``abstention_report``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import shutil
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.evaluation import dataset as ds
from src.evaluation import evaluate_retrieval as er
from src.evaluation import pooling
from src.evaluation import retrieval_metrics as rm

BANNER = "AI-annotated, seed-anchored evaluation; no human validation."
VIEWS = ("primary", "no_seed")
KS = rm.DEFAULT_KS            # 1, 3, 5, 10
MAP_K = 10
DEC = 6
CONFLICT_KINDS = ("agree", "grade_differs", "relevance_flip")


class BenchmarkError(ValueError):
    """Inconsistent labels, runs or export request."""


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
def load_extra_grades(path: str | Path | None) -> dict[str, dict[str, dict[str, Any]]]:
    """``{query_id: {chunk_id: {"grade", "rationale"}}}`` from a blind-grades file (absent file == none)."""
    if path is None or not Path(path).is_file():
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    for qid, per in raw.items():
        for cid, g in per.items():
            ds.check_grade(g["grade"])
            if not str(g.get("rationale", "")).strip():
                raise BenchmarkError(f"{qid}/{cid}: a grade needs a rationale")
    return raw


class LabelBook:
    """Per (query, chunk) label layers for one dataset plus optional extra pooled grades."""

    def __init__(self, dataset: ds.Dataset, extra: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None) -> None:
        self.dataset = dataset
        self.queries = {q.query_id: q for q in dataset.queries}
        self.rec: dict[str, dict[str, dict[str, Any]]] = {q.query_id: {} for q in dataset.queries}
        for q in dataset.queries:
            for j in q.judgments:
                if j.judgment_source == "human_review":
                    raise BenchmarkError(f"{q.query_id}: human grades are present; use the human-label evaluation, not this benchmark")
                r = self.rec[q.query_id].setdefault(j.chunk_id, {"document_id": j.document_id})
                layer = {"seed_chunk_review": "seed", "pooled_review": "pooled", "keyword_scan_review": "keyword"}[j.judgment_source]
                r[layer] = j.grade
                r[f"{layer}_rationale"] = j.rationale
        for qid, per in (extra or {}).items():
            if qid not in self.rec:
                raise BenchmarkError(f"extra grades for unknown query {qid}")
            for cid, g in per.items():
                m = re.match(r"(.+?)v\d+-c\d+", cid)  # chunk ids look like 2501.09223v4-c0048-d0672a20; dataset document ids drop the version
                r = self.rec[qid].setdefault(cid, {"document_id": m.group(1) if m else None})
                r["extra"] = g["grade"]
                r["extra_rationale"] = g["rationale"]
                if "pooled" not in r:
                    r["pooled"] = g["grade"]
                    r["pooled_rationale"] = g["rationale"]
                    r["pooled_origin"] = "extra_grades_file"
        for qid, per in self.rec.items():
            for cid, r in per.items():
                r["grade_primary"], r["source_primary"] = self._pick(r, ("seed", "pooled", "keyword"))
                r["grade_no_seed"], r["source_no_seed"] = self._pick(r, ("pooled", "keyword"))
                r["conflict"] = self._conflict(r)

    @staticmethod
    def _pick(r: Mapping[str, Any], order: Sequence[str]) -> tuple[int | None, str]:
        for layer in order:
            if r.get(layer) is not None:
                return r[layer], layer
        return None, "unjudged"

    @staticmethod
    def _conflict(r: Mapping[str, Any]) -> str | None:
        if r.get("seed") is None or r.get("pooled") is None:
            return None
        s, p = r["seed"], r["pooled"]
        if s == p:
            return "agree"
        return "relevance_flip" if (s >= ds.RELEVANT_MIN_GRADE) != (p >= ds.RELEVANT_MIN_GRADE) else "grade_differs"

    def grades(self, view: str) -> dict[str, dict[str, int]]:
        if view not in VIEWS:
            raise BenchmarkError(f"unknown view {view!r}; choose from {VIEWS}")
        key = f"grade_{view}"
        return {qid: {cid: r[key] for cid, r in per.items() if r[key] is not None} for qid, per in self.rec.items()}

    def conflicts(self) -> list[dict[str, Any]]:
        out = []
        for qid, per in self.rec.items():
            for cid, r in sorted(per.items()):
                if r["conflict"] is not None:
                    out.append({"query_id": qid, "chunk_id": cid, "seed_grade": r["seed"], "pooled_grade": r["pooled"],
                                "conflict": r["conflict"], "primary_uses": r["grade_primary"], "no_seed_uses": r["grade_no_seed"]})
        return out

    def summary(self) -> dict[str, Any]:
        n = {k: 0 for k in ("seed", "pooled", "keyword")}
        for per in self.rec.values():
            for r in per.values():
                for k in n:
                    n[k] += r.get(k) is not None
        conf = self.conflicts()
        kinds = {k: sum(c["conflict"] == k for c in conf) for k in CONFLICT_KINDS}
        seed_total = n["seed"]
        return {"labels_by_layer": n, "labelled_pairs": sum(len(p) for p in self.rec.values()),
                "seed_labels_with_blind_second_opinion": len(conf), "seed_labels_without_second_opinion": seed_total - len(conf),
                "conflicts": kinds,
                "possibly_answerable_unanswerable": sorted(
                    qid for qid, q in self.queries.items() if not q.answerable
                    and any(g >= ds.RELEVANT_MIN_GRADE for g in self.grades("primary")[qid].values()))}


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #
def load_merged_runs(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Merge several run caches (disjoint query sets, identical settings) into one ``run_retrieval`` structure."""
    merged: dict[str, Any] | None = None
    for p in paths:
        r = pooling.load_runs(p)
        if merged is None:
            merged = r
            continue
        if r["settings"] != merged["settings"]:
            raise BenchmarkError(f"{p}: retrieval settings differ from the first run cache")
        for cfg, per in r["runs"].items():
            clash = set(per) & set(merged["runs"][cfg])
            if clash:
                raise BenchmarkError(f"{p}: queries already present in another run cache: {sorted(clash)[:5]}")
            merged["runs"][cfg].update(per)
    if merged is None:
        raise BenchmarkError("no run caches given")
    return merged


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def average_precision_at_k(ranked: Sequence[str], relevant: frozenset[str] | set[str], k: int = MAP_K) -> float:
    """AP@K normalised by min(R, K); 0.0 when the query has no relevant chunk."""
    ranked = rm.check_ranking(ranked)[:rm.check_k(k)]
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for i, c in enumerate(ranked, start=1):
        if c in relevant:
            hits += 1
            total += hits / i
    return total / min(len(relevant), k)


def query_metrics(ranked: Sequence[str], grades: Mapping[str, int], ks: Sequence[int] = KS) -> dict[str, float]:
    m = rm.evaluate_query(ranked, grades, ks)
    m[f"map@{MAP_K}"] = round(average_precision_at_k(ranked, rm.relevant_ids(grades), MAP_K), DEC)
    return m


def metric_names(ks: Sequence[int] = KS) -> list[str]:
    names = []
    for k in ks:
        names += [f"precision@{k}", f"recall@{k}", f"hit_rate@{k}", f"ndcg@{k}", f"judged@{k}"]
    return names + ["mrr", f"map@{MAP_K}"]


def per_query_table(raw: Mapping[str, Any], book: LabelBook, view: str, ks: Sequence[int] = KS) -> list[dict[str, Any]]:
    """One row per (query, configuration) for ANSWERABLE queries; ``included`` is False when the view has no relevant chunk."""
    grades = book.grades(view)
    rows = []
    for cfg, per_query in raw["runs"].items():
        for qid in sorted(per_query):
            q = book.queries[qid]
            if not q.answerable:
                continue
            ranked = list(per_query[qid]["retrieved"].chunk_ids)
            g = grades[qid]
            rel = rm.relevant_ids(g)
            row = {"query_id": qid, "config": cfg, "view": view, "n_relevant": len(rel), "n_labelled": len(g),
                   "included": bool(rel)}
            if rel:
                row.update(query_metrics(ranked, g, ks))
            rows.append(row)
    return rows


def bootstrap_ci(values: Sequence[float], n_resamples: int = 2000, seed: int = 0, confidence: float = 0.95) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    lo = means[int(((1 - confidence) / 2) * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 - (1 - confidence) / 2) * n_resamples))]
    return round(lo, DEC), round(hi, DEC)


def aggregate(rows: Sequence[Mapping[str, Any]], ks: Sequence[int] = KS) -> list[dict[str, Any]]:
    """Macro means with 95% bootstrap CIs per (config, view) over included queries."""
    out = []
    keys = sorted({(r["config"], r["view"]) for r in rows})
    for cfg, view in keys:
        inc = [r for r in rows if r["config"] == cfg and r["view"] == view and r["included"]]
        total = sum(1 for r in rows if r["config"] == cfg and r["view"] == view)
        for name in metric_names(ks):
            vals = [r[name] for r in inc]
            lo, hi = bootstrap_ci(vals)
            out.append({"config": cfg, "view": view, "metric": name, "mean": round(sum(vals) / len(vals), DEC) if vals else None,
                        "ci95_low": lo, "ci95_high": hi, "n_queries": len(vals), "n_answerable_queries": total})
    return out


def paired_comparisons(rows: Sequence[Mapping[str, Any]], pairs: Sequence[tuple[str, str]],
                       metrics: Sequence[str] = ("ndcg@5", "ndcg@10", "mrr", "map@10", "precision@5", "recall@10")) -> list[dict[str, Any]]:
    out = []
    for view in VIEWS:
        for a, b in pairs:
            for m in metrics:
                pa = {r["query_id"]: r[m] for r in rows if r["config"] == a and r["view"] == view and r["included"]}
                pb = {r["query_id"]: r[m] for r in rows if r["config"] == b and r["view"] == view and r["included"]}
                if pa and pb:
                    out.append({"view": view, "a": a, "b": b, "metric": m, **er.paired_bootstrap(pa, pb)})
    return out


# --------------------------------------------------------------------------- #
# Abstention (retrieval-side)
# --------------------------------------------------------------------------- #
def top1_scores(raw: Mapping[str, Any], cfg: str, queries: Iterable[ds.EvalQuery]) -> dict[str, float]:
    """Top-1 score per query; an empty ranking scores -inf (the system has nothing to answer with)."""
    out = {}
    for q in queries:
        rec = raw["runs"][cfg].get(q.query_id)
        sc = [s for s in (rec["retrieved"].scores if rec else ()) if s is not None]
        out[q.query_id] = sc[0] if sc else float("-inf")
    return out


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    """P(random answerable top-1 score > random unanswerable top-1 score), ties count half."""
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), DEC)


def _answer_stats(tau: float | None, scores: Mapping[str, float], book: LabelBook, raw: Mapping[str, Any], cfg: str,
                  grades: Mapping[str, Mapping[str, int]], k: int = 5) -> dict[str, Any]:
    ans_q = [q for q in book.queries.values() if q.answerable]
    una_q = [q for q in book.queries.values() if not q.answerable]
    answered = lambda q: tau is None or scores[q.query_id] >= tau  # noqa: E731 - tau None == never abstain
    una_answered = [q for q in una_q if answered(q)]
    ans_answered = [q for q in ans_q if answered(q)]
    def top(q: ds.EvalQuery) -> list[str]:
        rec = raw["runs"][cfg].get(q.query_id)
        return list(rec["retrieved"].chunk_ids[:k]) if rec else []
    def unsupported(q: ds.EvalQuery) -> bool:
        return not any(grades[q.query_id].get(c, 0) >= ds.RELEVANT_MIN_GRADE for c in top(q))
    all_answered = ans_answered + una_answered
    unsup = [q for q in all_answered if unsupported(q)]
    unjudged_top = sum(1 for q in all_answered for c in top(q) if c not in grades[q.query_id])
    return {"tau": None if tau is None else round(tau, 4),
            "correct_abstention_rate": round(1 - len(una_answered) / len(una_q), DEC) if una_q else None,
            "false_answer_rate": round(len(una_answered) / len(una_q), DEC) if una_q else None,
            "false_abstention_rate": round(1 - len(ans_answered) / len(ans_q), DEC) if ans_q else None,
            "answered_questions": len(all_answered),
            "unsupported_answer_rate": round(len(unsup) / len(all_answered), DEC) if all_answered else None,
            "unsupported_answers": len(unsup), "unjudged_chunks_in_top5_of_answered": unjudged_top,
            "n_answerable": len(ans_q), "n_unanswerable": len(una_q)}


def abstention_report(raw: Mapping[str, Any], book: LabelBook, configs: Sequence[str] | None = None,
                      thresholds: Mapping[str, Mapping[str, float]] | None = None) -> dict[str, Any]:
    """Per configuration: AUROC of the top-1 score, the never-abstain baseline, and two operating points.

    * ``retain90``  - the largest tau that still answers >= 90% of the answerable questions.
    * ``youden``    - the tau maximising (answered share of answerable) - (answered share of unanswerable).

    With ``thresholds`` (calibrated on another set, e.g. development) those taus are applied unchanged instead of calibrating here, so a
    held-out set is never used to choose them. Seed labels are not evidence for unanswerable questions (they have none); "unsupported"
    is judged against the ``primary`` view, with the ``no_seed`` sensitivity alongside. Calibration on the same set is in-sample.
    """
    configs = list(configs or raw["runs"])
    ans = [q for q in book.queries.values() if q.answerable]
    una = [q for q in book.queries.values() if not q.answerable]
    gp, gn = book.grades("primary"), book.grades("no_seed")
    out: dict[str, Any] = {"banner": BANNER, "definition": {
        "answered": "top-1 score >= tau", "correct_abstention_rate": "abstained unanswerable / unanswerable",
        "false_answer_rate": "answered unanswerable / unanswerable", "false_abstention_rate": "abstained answerable / answerable",
        "unsupported_answer_rate": "answered questions whose top-5 holds no chunk with grade >= 2, / answered questions"},
        "calibrated_on_this_set": thresholds is None, "per_config": {}}
    for cfg in configs:
        sc = top1_scores(raw, cfg, book.queries.values())
        a_s, u_s = [sc[q.query_id] for q in ans], [sc[q.query_id] for q in una]
        entry: dict[str, Any] = {"score_type": er.SCORE_TYPES[cfg], "auroc_answerable_vs_unanswerable": auroc(a_s, u_s)}
        taus: dict[str, float | None] = {"never_abstain": None}
        if thresholds is None:
            cand = sorted({s for s in a_s + u_s if math.isfinite(s)})
            keep = [t for t in cand if sum(s >= t for s in a_s) / max(1, len(a_s)) >= 0.9]
            taus["retain90"] = max(keep) if keep else None
            best = max(cand, key=lambda t: (sum(s >= t for s in a_s) / max(1, len(a_s)) - sum(s >= t for s in u_s) / max(1, len(u_s)), -t)) if cand else None
            taus["youden"] = best
        else:
            for name in ("retain90", "youden"):
                taus[name] = thresholds[cfg][name]
        for name, tau in taus.items():
            if name != "never_abstain" and tau is None:
                entry[name] = None
                continue
            entry[name] = {"primary": _answer_stats(tau, sc, book, raw, cfg, gp),
                           "no_seed": {k: v for k, v in _answer_stats(tau, sc, book, raw, cfg, gn).items()
                                       if k in ("unsupported_answer_rate", "unsupported_answers", "unjudged_chunks_in_top5_of_answered")}}
        entry["top1_scores"] = {"answerable": _summ(a_s), "unanswerable": _summ(u_s)}
        out["per_config"][cfg] = entry
    return out


def _summ(xs: Sequence[float]) -> dict[str, Any]:
    f = sorted(x for x in xs if math.isfinite(x))
    return {"n": len(xs), "min": round(f[0], 4), "median": round(f[len(f) // 2], 4), "max": round(f[-1], 4)} if f else {"n": len(xs)}


def frozen_thresholds(report: Mapping[str, Any], calibration_dataset_sha256: str) -> dict[str, Any]:
    return {"banner": BANNER, "calibrated_on": "development set only", "calibration_dataset_sha256": calibration_dataset_sha256,
            "thresholds": {cfg: {"retain90": e["retain90"]["primary"]["tau"] if e.get("retain90") else None,
                                 "youden": e["youden"]["primary"]["tau"] if e.get("youden") else None}
                           for cfg, e in report["per_config"].items()}}


# --------------------------------------------------------------------------- #
# Coverage and export
# --------------------------------------------------------------------------- #
def coverage_table(raw: Mapping[str, Any], book: LabelBook, ks: Sequence[int] = KS) -> list[dict[str, Any]]:
    """Judged coverage@K per (config, view), macro-averaged over ALL queries (answerable and unanswerable)."""
    rows = []
    for view in VIEWS:
        grades = book.grades(view)
        for cfg, per_query in raw["runs"].items():
            for k in ks:
                fr = [rm.judged_fraction_at_k(list(rec["retrieved"].chunk_ids), grades[qid], k) for qid, rec in per_query.items()]
                rows.append({"config": cfg, "view": view, "k": k, "judged_coverage": round(sum(fr) / len(fr), DEC),
                             "queries_fully_judged": sum(f == 1.0 for f in fr), "queries": len(fr)})
    return rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str] | None = None) -> None:
    fields = list(fields or (rows[0].keys() if rows else []))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_raw(out_dir: Path, raw: Mapping[str, Any], book: LabelBook, *, with_metrics: bool, label: str,
               inputs: Mapping[str, str | Path], thresholds: Mapping[str, Any] | None = None,
               pairs: Sequence[tuple[str, str]] = (("bm25", "hybrid"), ("dense", "hybrid"), ("hybrid", "hybrid_rerank"),
                                                   ("hybrid_rerank", "hybrid_rerank_filter"))) -> dict[str, Any]:
    """Write the raw per-query, per-configuration export. ``with_metrics=False`` writes labels, rankings, scores, provenance and
    judged coverage only (no relevance metric), which is what is allowed for a sealed set before its final evaluation."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gp, gn = book.grades("primary"), book.grades("no_seed")
    # labels
    lab, rat = [], []
    for qid in sorted(book.rec):
        for cid, r in sorted(book.rec[qid].items()):
            lab.append({"query_id": qid, "chunk_id": cid, "document_id": r.get("document_id"), "seed_grade": r.get("seed"),
                        "pooled_grade": r.get("pooled"), "keyword_grade": r.get("keyword"), "grade_primary": r["grade_primary"],
                        "source_primary": r["source_primary"], "grade_no_seed": r["grade_no_seed"], "source_no_seed": r["source_no_seed"],
                        "conflict": r["conflict"], "pooled_origin": r.get("pooled_origin", "dataset_pooled_review" if r.get("pooled") is not None else None),
                        "human_reviewed": False})
            rat.append({"query_id": qid, "chunk_id": cid, **{k: r[k] for k in r if k.endswith("_rationale")}})
    _write_csv(out / "labels_long.csv", lab)
    with open(out / "labels_rationales.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rat:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    _write_csv(out / "conflicts.csv", book.conflicts())
    # rankings
    ranked_rows = []
    for cfg, per_query in raw["runs"].items():
        for qid in sorted(per_query):
            r = per_query[qid]["retrieved"]
            for rank, cid, doc, sc in zip(r.ranks, r.chunk_ids, r.doc_ids, r.scores):
                rec = book.rec[qid].get(cid, {})
                ranked_rows.append({"query_id": qid, "answerable": book.queries[qid].answerable, "config": cfg, "rank": rank,
                                    "chunk_id": cid, "document_id": doc, "score": sc, "score_type": er.SCORE_TYPES[cfg],
                                    "judged_primary": cid in gp[qid], "grade_primary": gp[qid].get(cid), "source_primary": rec.get("source_primary", "unjudged"),
                                    "judged_no_seed": cid in gn[qid], "grade_no_seed": gn[qid].get(cid),
                                    "seed_grade": rec.get("seed"), "pooled_grade": rec.get("pooled"), "keyword_grade": rec.get("keyword")})
    _write_csv(out / "retrieval_ranked_long.csv", ranked_rows)
    cov = coverage_table(raw, book)
    _write_csv(out / "judged_coverage.csv", cov)
    per_cov = []
    for cfg, per_query in raw["runs"].items():
        for qid in sorted(per_query):
            ids = list(per_query[qid]["retrieved"].chunk_ids)
            row = {"query_id": qid, "config": cfg}
            for view, g in (("primary", gp), ("no_seed", gn)):
                for k in KS:
                    row[f"judged@{k}_{view}"] = round(rm.judged_fraction_at_k(ids, g[qid], k), DEC)
            per_cov.append(row)
    _write_csv(out / "judged_coverage_per_query.csv", per_cov)
    manifest: dict[str, Any] = {"banner": BANNER, "label": label, "metrics_included": with_metrics, "queries": len(book.queries),
                                "answerable": sum(q.answerable for q in book.queries.values()),
                                "unanswerable": sum(not q.answerable for q in book.queries.values()),
                                "configs": list(raw["runs"]), "retrieval_settings": raw["settings"], "ks": list(KS),
                                "label_summary": book.summary(), "input_sha256": {k: _sha256(Path(v)) for k, v in inputs.items()},
                                "human_reviewed_labels": 0}
    if with_metrics:
        rows = per_query_table(raw, book, "primary") + per_query_table(raw, book, "no_seed")
        _write_csv(out / "per_query_metrics.csv", rows, ["query_id", "config", "view", "n_relevant", "n_labelled", "included", *metric_names()])
        agg = aggregate(rows)
        _write_csv(out / "aggregate_metrics.csv", agg)
        comp = paired_comparisons(rows, pairs)
        (out / "paired_comparisons.json").write_text(json.dumps(comp, indent=1) + "\n", encoding="utf-8", newline="\n")
        rep = abstention_report(raw, book, thresholds=(thresholds or {}).get("thresholds"))
        (out / "abstention.json").write_text(json.dumps(rep, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
        manifest["queries_included"] = {f"{c}|{v}": sum(1 for r in rows if r["config"] == c and r["view"] == v and r["included"])
                                        for c in raw["runs"] for v in VIEWS}
        manifest["abstention_report"] = "abstention.json"
        shutil.copyfile(Path(__file__).with_name("verify_export_standalone.py"), out / "verify_export_standalone.py")
        manifest["independent_verifier"] = "verify_export_standalone.py (standard library only; python verify_export_standalone.py)"
        if thresholds is None:
            (out / "abstention_thresholds_dev.json").write_text(json.dumps(frozen_thresholds(rep, book.dataset.sha256), indent=1) + "\n",
                                                               encoding="utf-8", newline="\n")
    else:
        manifest["note"] = "relevance metrics withheld: this set is evaluated once, in Stage 6; labels, rankings, scores, provenance and judged coverage only"
    manifest["dataset_sha256"] = book.dataset.sha256
    (out / "export_manifest.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    return manifest
