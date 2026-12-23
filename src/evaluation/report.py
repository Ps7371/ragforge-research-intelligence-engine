"""Builds ``evaluation_report.md`` from the result JSON files already in the results directory.

The report only restates what the files contain (no number is computed from anything but them) and it regenerates from
whichever files exist, so a retrieval-only run still produces a complete retrieval report and says plainly which sections
were not run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.evaluation import evaluate_retrieval as er

MIN_QUERIES_FOR_CONCLUSIONS = 100  # below this, differences between configurations are treated as indicative only
HEADLINE = ("precision@5", "recall@5", "hit_rate@5", "mrr", "ndcg@5")
HEADLINE_NAMES = {"precision@5": "P@5", "recall@5": "R@5", "hit_rate@5": "Hit@5", "mrr": "MRR", "ndcg@5": "nDCG@5"}


def _load(directory: Path, name: str) -> dict[str, Any] | None:
    p = directory / name
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None


def _f(v: Any, nd: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _ms(v: Any) -> str:
    return "n/a" if v is None else f"{v * 1000:.1f}"


def table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _label(cfg: str) -> str:
    return er.CONFIG_LABELS.get(cfg, cfg)


# --------------------------------------------------------------------------- #
def _overview(doc: Mapping[str, Any]) -> list[str]:
    p = doc["provenance"]
    d, s = p["dataset"], p["dataset"]["summary"]
    emb, ch = p["embeddings"], p["chunks"]
    lines = ["## 1. Run overview", "",
             table(["Item", "Value"], [
                 ["Generated (UTC)", p["generated_at"]],
                 ["Dataset", f"`{d['path']}` v{d.get('version')} sha256 `{d['sha256'][:16]}...`"],
                 ["Queries", f"{s['queries']} total ({s['answerable']} answerable, {s['unanswerable']} unanswerable); "
                             f"{s['judgments']} graded judgments; {s['judged_relevant_chunks']} judged-relevant chunks"],
                 ["Human-reviewed queries", f"{s['human_reviewed_queries']} of {s['queries']}"],
                 ["Chunks", f"sha256 `{(ch['sha256'] or 'n/a')[:16]}...`, {ch.get('count')} chunks; "
                            f"matches embedding manifest: {ch['matches_embedding_manifest']}"],
                 ["Embedding model", f"`{emb.get('model')}` revision `{(emb.get('model_revision') or 'n/a')[:12]}`, "
                                     f"{emb.get('dimension')}-dim"],
                 ["Reranker", f"`{p['reranker']['model']}` revision `{(p['reranker'].get('revision') or 'n/a')[:12]}`"],
                 ["Settings", f"`{json.dumps(p['settings'])}`"],
                 ["Python", p.get("python")]]), ""]
    q = doc["queries"]
    lines += [f"Queries scored: {len(q['included_in_metrics'])}. Excluded from rank metrics: "
              + (", ".join(f"{e['query_id']} ({e['reason']})" for e in q["excluded"]) or "none") + ".", ""]
    return lines


def _caveats(doc: Mapping[str, Any]) -> list[str]:
    s = doc["provenance"]["dataset"]["summary"]
    n_included = len(doc["queries"]["included_in_metrics"])
    out = ["## 2. Read this first: how far these numbers can be trusted", ""]
    out.append(f"* **The dataset is too small for firm conclusions.** {n_included} queries contribute to the rank metrics. "
               f"A difference of a few hundredths between two configurations is within sampling noise here (see the bootstrap "
               f"intervals in section 5). Treat the table as a regression check and a rough ordering, not as a benchmark.")
    if s["human_reviewed_queries"] == 0:
        out.append("* **No label has been reviewed by a human.** All relevance judgments were written by an AI assistant "
                   "from chunk excerpts (keyword-scan candidates, then a pooled review of every chunk any configuration returned in its "
                   "top 5). Systematic annotator bias or mistakes would affect every configuration, and could favour or penalise "
                   "one retriever more than another.")
    judged = {c: v["judged_coverage"] for c, v in doc["configurations"].items()}
    j10 = [v.get("judged@10") for v in judged.values() if v.get("judged@10") is not None]
    if j10:
        out.append(f"* **Judgment coverage.** Every chunk in a configuration's top 5 was judged (judged@5 = "
                   f"{', '.join(_f(v.get('judged@5'), 2) for v in judged.values())}), but only {_f(min(j10), 2)}-{_f(max(j10), 2)} "
                   f"of the top 10 were. Unjudged chunks are scored as not relevant, so metrics at K=10 can only be under-estimated and "
                   f"are less reliable than those at K=5. Recall is measured against the judged-relevant set, not against every "
                   f"relevant chunk that exists in the corpus.")
    out.append("* **Scores are not compared across configurations** (BM25, cosine, RRF and cross-encoder logits are on different "
               "scales); only rank-based metrics are.")
    out.append("* **No improvement is claimed from a single metric.** Each statement below names the metrics it rests on and whether "
               "the paired-bootstrap interval excludes zero.")
    out.append("")
    return out


def _comparison(doc: Mapping[str, Any]) -> list[str]:
    cfgs = doc["configurations"]
    rows = []
    for cfg, v in cfgs.items():
        a = v["metrics"]["aggregate"]
        rows.append([_label(cfg)] + [_f(a.get(m)) for m in HEADLINE] + [_ms(v["latency_per_query_median_s"]["median"])])
    out = ["## 3. Retrieval comparison (K=5, macro average over scored queries)", "",
           table(["Configuration"] + [HEADLINE_NAMES[m] for m in HEADLINE] + ["Median latency (ms)"], rows), "",
           "Latency is the warm wall time of the whole retrieval call, per-query median then median over queries; "
           "cold start is reported in the performance section. MRR is computed over the returned top 10.", ""]
    ks = doc["settings"]["ks"]
    ext = []
    for cfg, v in cfgs.items():
        a = v["metrics"]["aggregate"]
        ext.append([_label(cfg)] + [f"{_f(a.get(f'precision@{k}'), 2)} / {_f(a.get(f'recall@{k}'), 2)} / {_f(a.get(f'ndcg@{k}'), 2)}"
                                    for k in ks])
    out += ["Precision / Recall / nDCG at every K:", "", table(["Configuration"] + [f"K={k}" for k in ks], ext), ""]
    cond = []
    for cfg, v in cfgs.items():
        c, a = v["condensed_list_aggregate"], v["metrics"]["aggregate"]
        cond.append([_label(cfg), _f(a.get("ndcg@10")), _f(c.get("ndcg@10")), _f(v["judged_coverage"].get("judged@10"), 2)])
    out += ["Sensitivity to unjudged chunks (nDCG@10 with unjudged chunks counted as non-relevant, versus with them removed from the "
            "list):", "", table(["Configuration", "nDCG@10 (unjudged = 0)", "nDCG@10 (unjudged removed)", "judged@10"], cond), ""]
    out += ["### Best configuration per metric (K=5)", ""]
    best_rows = []
    for m in HEADLINE:
        vals = {c: v["metrics"]["aggregate"].get(m) for c, v in cfgs.items()}
        top = max(x for x in vals.values() if x is not None)
        winners = [_label(c) for c, x in vals.items() if x is not None and abs(x - top) < 1e-9]
        best_rows.append([HEADLINE_NAMES[m], _f(top), ", ".join(winners) + (" (tie)" if len(winners) > 1 else "")])
    lat = {c: v["latency_per_query_median_s"]["median"] for c, v in cfgs.items() if v["latency_per_query_median_s"]["median"] is not None}
    if lat:
        c = min(lat, key=lat.get)
        best_rows.append(["Median latency (lower is better)", f"{_ms(lat[c])} ms", _label(c)])
    out += [table(["Metric", "Best value", "Configuration(s)"], best_rows), "",
            "A configuration that is best on one metric is not thereby better: see the intervals below.", ""]
    return out


def _significance(doc: Mapping[str, Any]) -> list[str]:
    rows = []
    for r in doc["analysis"].get("paired_bootstrap", []):
        if r.get("n", 0) == 0:
            continue
        verdict = ("interval excludes 0" if r["excludes_zero"] else "interval contains 0: not distinguishable from noise")
        rows.append([f"{_label(r['a'])} -> {_label(r['b'])}", r["metric"], _f(r["mean_diff"], 3),
                     f"[{_f(r['ci_low'], 3)}, {_f(r['ci_high'], 3)}]", verdict])
    out = ["## 5. Are the differences real? Paired bootstrap", "",
           "Mean per-query difference (second minus first), 95% percentile interval, 2000 resamples of queries, seed 0.", "",
           table(["Comparison", "Metric", "Mean diff", "95% interval", "Reading"], rows), ""]
    return out


def _qlist(rows: Sequence[Mapping[str, Any]], a: str, b: str, limit: int = 12) -> str:
    if not rows:
        return "none"
    shown = [f"{r['query_id']} ({_f(r[a], 2)}->{_f(r[b], 2)})" for r in rows[:limit]]
    return ", ".join(shown) + (f", ... (+{len(rows) - limit} more)" if len(rows) > limit else "")


def _per_query(doc: Mapping[str, Any]) -> list[str]:
    an = doc["analysis"]
    out = ["## 4. Where the configurations differ (nDCG@5 per query)", ""]
    if not any(k in an for k in ("hybrid_vs_components_ndcg@5", "rerank_vs_hybrid_ndcg@5", "filter_context_changes@5")):
        return out + ["Per-query comparisons need the BM25, dense and hybrid configurations (hybrid vs. components) or hybrid and "
                      "hybrid + reranker (reranking effect); select them with `--configs`.", ""]
    hv = an.get("hybrid_vs_components_ndcg@5")
    if hv:
        out += ["**Hybrid vs. its components**", "",
                f"* Hybrid beats BOTH BM25 and dense on {len(hv['hybrid_beats_both'])} queries: "
                + (", ".join(f"{r['query_id']} (bm25 {_f(r['bm25'], 2)}, dense {_f(r['dense'], 2)}, hybrid {_f(r['hybrid'], 2)})"
                             for r in hv["hybrid_beats_both"][:12]) or "none") + ".",
                f"* Hybrid is below the better single retriever on {len(hv['hybrid_below_best_single'])} queries: "
                + (", ".join(f"{r['query_id']} (bm25 {_f(r['bm25'], 2)}, dense {_f(r['dense'], 2)}, hybrid {_f(r['hybrid'], 2)})"
                             for r in hv["hybrid_below_best_single"][:12]) or "none") + ".", ""]
    rv = an.get("rerank_vs_hybrid_ndcg@5")
    if rv:
        out += ["**Reranking vs. hybrid (nDCG@5)**", "",
                f"* Reranking helps on {len(rv['b_better'])} queries: {_qlist(rv['b_better'], 'hybrid', 'hybrid_rerank')}.",
                f"* Reranking hurts on {len(rv['b_worse'])} queries: {_qlist(rv['b_worse'], 'hybrid', 'hybrid_rerank')}.",
                f"* Unchanged on {rv['tied']} queries.", ""]
    fe = an.get("filter_context_changes@5")
    if fe is not None:
        out += ["**Bibliography filter: queries whose top-5 context changed**", ""]
        if fe:
            rows = [[r["query_id"], ", ".join(f"{c.split('-')[0]}:{c.split('-c')[-1][:4]} (grade {r['removed_grades'].get(c)})"
                                              for c in r["removed"]) or "-",
                     ", ".join(f"{c.split('-')[0]}:{c.split('-c')[-1][:4]} (grade {r['added_grades'].get(c)})" for c in r["added"]) or "-"]
                    for r in fe]
            out += [table(["Query", "Left the top 5 (judged grade)", "Entered the top 5 (judged grade)"], rows), ""]
        else:
            out += ["The filter did not change the top-5 context of any scored query on this dataset, so no effect of the "
                    "filter can be measured here (this does not mean it is useless: the filter targets reference-list chunks, "
                    "which the queries rarely retrieve).", ""]
    return out


def _errors(doc: Mapping[str, Any]) -> list[str]:
    out = ["## 6. Error examples (K=5)", "",
           "False positive = a top-5 chunk judged grade 0 (judged, not merely unjudged). False negative = a judged-relevant chunk "
           "(grade >= 2) that is not in the top 5. `rank` for a false negative is its position in the top-10 list if it appears "
           "there, else not retrieved.", ""]
    for cfg, ex in doc["analysis"].get("error_examples@5", {}).items():
        out += [f"**{_label(cfg)}**: {ex['n_false_positives']} false positives and {ex['n_false_negatives']} false negatives in total.", ""]
        fp = ex["false_positives_judged_0"][:4]
        fn = ex["false_negatives"][:4]
        if fp:
            out.append("* False positives: " + "; ".join(f"{r['query_id']} rank {r['rank']} `{r['chunk_id']}`" for r in fp))
        if fn:
            out.append("* False negatives: " + "; ".join(
                f"{r['query_id']} `{r['chunk_id']}` (" + (f"rank {r['rank_in_top_k_list']}" if r["rank_in_top_k_list"] else "not in top 10") + ")"
                for r in fn))
        out.append("")
    return out


def _unanswerable(doc: Mapping[str, Any]) -> list[str]:
    u = doc["analysis"].get("unanswerable") or {}
    out = ["## 7. Unanswerable questions", ""]
    if not u.get("available"):
        return out + ["Not available (the reranking configuration was not run).", ""]
    a, n = u["answerable_top1"], u["unanswerable_top1"]
    out += ["Retrieval has no notion of 'unanswerable': it always returns its top K. The question is whether the top-1 reranker score "
            "could be used as an abstention signal.", "",
            table(["Group", "n", "min top-1 score", "mean", "max"], [
                ["answerable", a.get("n"), _f(a.get("min")), _f(a.get("mean")), _f(a.get("max"))],
                ["unanswerable", n.get("n"), _f(n.get("min")), _f(n.get("mean")), _f(n.get("max"))]]), ""]
    if n.get("n"):
        out.append("Score ranges " + ("**overlap**: no single threshold separates the two groups on this dataset, so abstention must come "
                                      "from the generator's grounded prompt, not from a score cut-off."
                                      if u["ranges_overlap"] else "do not overlap on this dataset, which with only "
                                      f"{n['n']} unanswerable queries is not evidence that a threshold would generalise."))
        out.append("")
        out.append("Unanswerable queries: " + ", ".join(f"{x['query_id']} (top-1 {_f(x['top1_score'])})" for x in u["unanswerable_scores"]) + ".")
        out.append("")
    return out


def _context(ctx: Mapping[str, Any] | None) -> list[str]:
    out = ["## 8. Context metrics (what would be handed to the generator)", ""]
    if not ctx:
        return out + ["Not run. Use `--mode context` or `--mode full`.", ""]
    cols = ["contextual_precision", "contextual_recall", "context_relevancy", "context_noise_share", "context_unjudged_share",
            "bibliography_chunks_in_context", "context_tokens_est", "keypoint_lexical_coverage"]
    rows = [[_label(c)] + [_f(v["aggregate"].get(k), 3 if k != "context_tokens_est" else 0) for k in cols] for c, v in ctx["configurations"].items()]
    out += [f"Context = top {ctx['context_size']} chunks of each configuration. Label-based metrics use the manual judgments; they involve "
            "no LLM. `keypoint_lexical_coverage` is a word-overlap proxy.", "",
            table(["Configuration", "Ctx precision", "Ctx recall", "Ctx relevancy", "Noise share", "Unjudged share", "Bibliography chunks / query",
                   "Est. tokens", "Key-point lexical cov."], rows), ""]
    return out


def _skipped_or(doc: Mapping[str, Any] | None, title: str, how: str) -> tuple[bool, list[str]]:
    if doc is None:
        return True, [title, "", f"Not run. {how}", ""]
    if doc.get("status") == "skipped":
        return True, [title, "", f"**Skipped.** {doc['reason']}", ""]
    return False, [title, ""]


def _generation(gen: Mapping[str, Any] | None) -> list[str]:
    skipped, out = _skipped_or(gen, "## 9. Generation metrics", "Generation needs answers (`--answers FILE`) or explicit `--generate`.")
    if skipped:
        return out
    agg = gen.get("aggregate") or {}
    out += [f"Answers evaluated: {gen['answers_available']} of {gen['queries_requested']} requested.", ""]
    det = agg.get("deterministic_proxies")
    if det:
        out += ["**Deterministic proxies** (word-overlap and rule based; transparent, but they cannot judge meaning):", "", "```json",
                json.dumps(det, indent=2), "```", ""]
    llm = agg.get("llm_judge")
    if llm:
        out += ["**LLM judge** (separate from the above; model " + f"`{(gen.get('llm_judge_config') or {}).get('model')}`):", "", "```json",
                json.dumps(llm, indent=2), "```", ""]
    else:
        out += ["LLM judge: not run.", ""]
    return out


def _citation(cit: Mapping[str, Any] | None) -> list[str]:
    skipped, out = _skipped_or(cit, "## 10. Citation metrics", "Citation metrics need answers (`--answers FILE`) and, for support, human reviews (`--citation-reviews FILE`).")
    if skipped:
        return out
    out += [f"Answers evaluated: {cit['answers_evaluated']}; reviews loaded: {cit['reviews_loaded']}. Support is never inferred from the "
            "lexical claim checker; unreviewed claim-citation pairs are reported as unreviewed.", "", "```json",
            json.dumps(cit.get("aggregate"), indent=2), "```", ""]
    return out


def _performance(perf: Mapping[str, Any] | None) -> list[str]:
    out = ["## 11. Performance", ""]
    if not perf:
        return out + ["Not run. Use `--mode performance`.", ""]
    warm = perf["warm_latency_s"]
    rows = [[k, v["n"], _ms(v["mean"]), _ms(v["median"]), _ms(v["p95"]), _ms(v["min"]), _ms(v["max"])] for k, v in warm.items()]
    out += [f"Warm latency per stage over {perf['queries']} queries x {perf['iterations']} iterations (milliseconds, `time.perf_counter`). "
            "LLM latency is never mixed into these figures.", "",
            table(["Stage", "n", "mean", "median", "p95", "min", "max"], rows), "",
            "Cold start (first call, incremental): " + ", ".join(f"{k} {_f(v, 2)} s" if v is not None else f"{k} n/a"
                                                                 for k, v in perf["cold_start_s"].items()) + ".", "",
            f"_{perf['cold_start_note']}_", ""]
    llm = perf.get("llm") or {}
    if llm.get("measured") is False:
        out += ["**LLM latency and tokens: not measured.** " + llm["reason"] + ".", ""]
    else:
        out += ["**LLM usage** (from saved/generated answers):", "", "```json", json.dumps(llm, indent=2), "```", ""]
    return out


def _tradeoffs(ret: Mapping[str, Any] | None, perf: Mapping[str, Any] | None) -> list[str]:
    out = ["## 12. Trade-offs", ""]
    if not ret:
        return out + ["Needs retrieval results.", ""]
    cfgs = ret["configurations"]
    base = cfgs.get("hybrid")
    if base and "hybrid_rerank" in cfgs:
        lat_h = base["latency_per_query_median_s"]["median"]
        lat_r = cfgs["hybrid_rerank"]["latency_per_query_median_s"]["median"]
        a, b = base["metrics"]["aggregate"], cfgs["hybrid_rerank"]["metrics"]["aggregate"]
        sig = {(r["a"], r["b"], r["metric"]): r for r in ret["analysis"]["paired_bootstrap"]}.get(("hybrid", "hybrid_rerank", "ndcg@5"))
        sig_mrr = {(r["a"], r["b"], r["metric"]): r for r in ret["analysis"]["paired_bootstrap"]}.get(("hybrid", "hybrid_rerank", "mrr"))
        rv = ret["analysis"].get("rerank_vs_hybrid_ndcg@5")
        if lat_h and lat_r:
            out.append(f"* Reranking changed nDCG@5 from {_f(a.get('ndcg@5'))} to {_f(b.get('ndcg@5'))} and MRR from {_f(a.get('mrr'))} to "
                       f"{_f(b.get('mrr'))}, and multiplied median retrieval latency by {lat_r / lat_h:.0f}x ({_ms(lat_h)} -> {_ms(lat_r)} ms). "
                       + ("The nDCG@5 interval excludes zero" if sig and sig["excludes_zero"] else
                          "The nDCG@5 interval contains zero")
                       + (" and the MRR interval excludes zero." if sig_mrr and sig_mrr["excludes_zero"] else
                          " and the MRR interval contains zero (or touches it), so no single metric settles the question."))
            if rv:
                out.append(f"* The average gain hides per-query variation: reranking raised nDCG@5 on {len(rv['b_better'])} queries and "
                           f"lowered it on {len(rv['b_worse'])} (section 4). Whether that trade is worth the latency depends on the application.")
    out.append("* Token cost applies only to generation (the context handed to the LLM) and the optional judge; retrieval uses local models "
               "and no tokens. Context size per configuration is in section 8; LLM token usage is reported only when answers were produced.")
    out.append("")
    return out


def build_report(directory: Path) -> str:
    directory = Path(directory)
    ret = _load(directory, "retrieval_results.json")
    ctx = _load(directory, "context_results.json")
    gen = _load(directory, "generation_results.json")
    cit = _load(directory, "citation_results.json")
    perf = _load(directory, "performance_results.json")
    lines = ["# RAG Evaluation Report", "",
             "Generated by `python -m src.evaluation.run_evaluation`. Every figure below is read from the JSON files in this directory; "
             "nothing here was typed by hand.", ""]
    if ret:
        lines += _overview(ret) + _caveats(ret) + _comparison(ret) + _per_query(ret) + _significance(ret) + _errors(ret) + _unanswerable(ret)
    else:
        lines += ["## Retrieval", "", "Not run. Use `--mode retrieval`.", ""]
    lines += _context(ctx) + _generation(gen) + _citation(cit) + _performance(perf) + _tradeoffs(ret, perf)
    return "\n".join(lines).rstrip() + "\n"
