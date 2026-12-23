"""Evaluation & Benchmark Lab: the SAVED final held-out results. Nothing is re-run here and nothing is written."""
from __future__ import annotations

import streamlit as st

from dashboard import config, state
from dashboard.components import charts
from dashboard.components.metric_cards import callout, fmt, fmt_ms, kpi_row, page_header, pill_html
from dashboard.services import evaluation_service as ev

page_header("Evaluation Lab", "Saved results of the sealed held-out benchmark. Read-only: the dashboard never re-runs the benchmark, "
            "opens the sealed questions or modifies the results.", eyebrow="Benchmark")
bench = state.get_benchmark()
if not bench.available:
    callout("The saved benchmark results could not be loaded" + (": " + "; ".join(bench.errors) if bench.errors else ".")
            + " Expected files are in data/evaluation/results/final/.", "bad")
    st.stop()
for e in bench.errors:
    st.warning(e)

pop = bench.population
st.markdown(pill_html(bench.banner, "warn") + " " + pill_html(f"{pop.get('queries', '?')} held-out questions \u00b7 {pop.get('answerable', '?')} answerable "
            f"\u00b7 {pop.get('unanswerable', '?')} unanswerable", "off"), unsafe_allow_html=True)

view = st.radio("Judgment view", ("primary", "no_seed"), horizontal=True, key="eval_view",
                format_func=lambda v: {"primary": "Primary (seed labels + AI grades)", "no_seed": "No-seed sensitivity (AI grades only)"}[v])
rows = ev.comparison_rows(bench, view)

tab_sum, tab_cmp, tab_pool, tab_slice, tab_method = st.tabs(
    ["Summary", "Benchmark comparison", "Pool 20 vs Pool 50", "Slices and answerability", "Methodology and limitations"])

# --- summary --------------------------------------------------------------------------------------------------------------------
with tab_sum:
    st.markdown("##### Locked production configuration (hybrid + cross-encoder over 20 candidates + bibliography filter)")

    def card(metric: str) -> tuple[str, str, str | None]:
        v = bench.value("locked_pool20", metric, view)
        cap = f"95% CI {fmt(v.ci_low)} to {fmt(v.ci_high)}" if v and v.ci_low is not None else None
        return ev.METRIC_LABELS[metric], fmt(v.mean) if v else "n/a", cap

    lat = bench.latency_ms.get("locked_pool20", {})
    kpi_row([card(m) for m in ("hit_rate@1", "hit_rate@5", "mrr", "ndcg@10", "recall@10")] +
            [("Latency (mean)", fmt_ms(lat.get("mean_ms")), f"P95 {fmt_ms(lat.get('p95_ms'))}; CPU, no LLM")],
            accents=("purple", "cyan", "green", "amber", "purple", "cyan"))
    st.markdown("##### What the results say")
    for tone, text in ev.findings(bench):
        callout(text, tone)
    dh = bench.document_hit.get("locked_pool20", {})
    if dh:
        st.caption(f"Document-level hit (a top-K chunk comes from a paper that holds a relevant chunk): @1 {fmt(dh.get('doc_hit@1'))}, "
                   f"@5 {fmt(dh.get('doc_hit@5'))}, @10 {fmt(dh.get('doc_hit@10'))}. The right paper is found far more often than the exact answer chunk is ranked first.")

# --- comparison -----------------------------------------------------------------------------------------------------------------
with tab_cmp:
    st.markdown("##### Retrieval comparison on the held-out set")
    st.dataframe(rows, width="stretch", hide_index=True,
                 column_config={"key": None, **{c: st.column_config.NumberColumn(format="%.3f") for c in
                                                [ev.METRIC_LABELS[m] for m in ev.METRICS_OF_INTEREST]},
                                "Latency mean (ms)": st.column_config.NumberColumn(format="%.0f")})
    st.caption("Queries: answerable held-out questions only (retrieval metrics are undefined for unanswerable ones). Latency: retrieval pipeline only, no LLM. "
               "BM25, dense, hybrid and the frozen pool-50 row were timed in an earlier session with one repeat; use the 'Pool 20 vs Pool 50' tab for the "
               "like-for-like latency comparison. " + bench.latency_note)
    a, b = st.columns(2)
    a.plotly_chart(charts.grouped_bars(rows, "MRR", "MRR", yrange=(0, 1)), width="stretch")
    b.plotly_chart(charts.grouped_bars(rows, "nDCG@10", "nDCG@10", yrange=(0, 1)), width="stretch")
    c, d = st.columns(2)
    c.plotly_chart(charts.grouped_bars(rows, "Hit@5", "Hit@5", yrange=(0, 1.08)), width="stretch")
    d.plotly_chart(charts.grouped_bars(rows, "Latency mean (ms)", "Mean retrieval latency (ms, log scale)", digits=0).update_yaxes(type="log"),
                   width="stretch")
    # confidence intervals for one metric
    metric = st.selectbox("Metric with 95% bootstrap interval", [m for m in ev.METRICS_OF_INTEREST], format_func=ev.ev_label, index=ev.METRICS_OF_INTEREST.index("mrr"))
    ci_rows = []
    for key in config.BENCHMARK_CONFIGS:
        v = bench.value(key, metric, view)
        if v:
            ci_rows.append({"label": config.BENCHMARK_SHORT[key], "mean": v.mean, "lo": v.ci_low, "hi": v.ci_high, "color": config.BENCHMARK_COLORS[key]})
    st.plotly_chart(charts.metric_ci_bars(ci_rows, f"{ev.ev_label(metric)} with 95% confidence interval"), width="stretch")
    st.caption("Intervals that overlap do not prove two systems are equal; use the paired differences below for comparisons.")

    st.markdown("##### Paired differences: locked pipeline minus comparison")
    delta_rows = []
    for a_key, name in (("bm25", "BM25"), ("hybrid", "Hybrid RRF")):
        for m in ("mrr", "ndcg@10"):
            r = bench.paired_row(a_key, "locked_pool20", m, view)
            if r:
                delta_rows.append({"label": f"vs {name}: {ev.ev_label(m)}", "diff": r["mean_diff"], "lo": r["ci_low"], "hi": r["ci_high"]})
    if delta_rows:
        st.plotly_chart(charts.paired_delta_chart(delta_rows, "Paired bootstrap differences (2,000 resamples)"), width="stretch")

# --- pool 20 vs 50 --------------------------------------------------------------------------------------------------------------
with tab_pool:
    pool_rows = ev.latency_pool_comparison(bench)
    st.markdown("##### Reranking latency by candidate pool (same session, all held-out questions)")
    if pool_rows:
        st.dataframe(pool_rows, width="stretch", hide_index=True, column_config={
            c: st.column_config.NumberColumn(format="%.0f") for c in ("Mean (ms)", "Median (ms)", "P95 (ms)")})
        st.plotly_chart(charts.latency_bars(pool_rows, "Latency by rerank pool size"), width="stretch")
        m = bench.machine
        st.caption(f"Measured on {m.get('cpu', 'unknown CPU')} ({m.get('physical_cores', '?')} cores / {m.get('logical_processors', '?')} threads), "
                   f"{m.get('ram_gb', '?')} GB RAM, torch {m.get('torch', '?')} on {m.get('device', 'cpu')}. Mean, median and P95 are over the per-question "
                   "median of 2 repeats. Cold start (loading models and indexes) is excluded from these statistics.")
    else:
        st.info("Pool latency measurements are not available in the saved results.")
    st.markdown("##### Quality difference, pool 20 minus pool 50 (paired, held-out)")
    q_rows = []
    for m in ("hit_rate@1", "mrr", "ndcg@5", "ndcg@10", "map@10", "precision@5", "recall@5"):
        r = bench.paired_row("rerun_pool50", "locked_pool20", m, view)
        if r:
            q_rows.append({"label": ev.ev_label(m), "diff": r["mean_diff"], "lo": r["ci_low"], "hi": r["ci_high"]})
    if q_rows:
        st.plotly_chart(charts.paired_delta_chart(q_rows, "Pool 20 minus pool 50"), width="stretch")
        callout("Every interval includes zero: pool 20 shows no measurable quality loss on this benchmark. That is not an accuracy improvement; "
                "the benefit is latency.", "good")
    dev = bench.dev_reference
    if dev:
        with st.expander("Development-set reference (different questions and judgments; not comparable with the held-out numbers)"):
            b50, p20, dl = dev.get("baseline_pool50", {}), dev.get("pool20", {}), dev.get("latency_ms", {})
            st.dataframe([{"Configuration": "Pool 50 (baseline)", "Hit@1": b50.get("hit_rate@1"), "nDCG@10": b50.get("ndcg@10"), "Latency (ms)": dl.get("hybrid_rerank_filter")},
                          {"Configuration": "Pool 20 (selected)", "Hit@1": p20.get("hit_rate@1"), "nDCG@10": p20.get("ndcg@10"), "Latency (ms)": dl.get("minilm_p20")}],
                         hide_index=True, width="stretch")
            st.caption(dev.get("label", ""))

# --- slices and answerability ------------------------------------------------------------------------------------------------------
with tab_slice:
    st.markdown("##### Slices of the locked configuration (answerable questions)")
    if bench.slices:
        group = st.selectbox("Slice by", list(bench.slices), format_func=lambda g: g.replace("_", " ").title(), key="eval_slice_group")
        srows = [{"Slice": r["slice"], "n": r["n"], "Hit@1": r.get("hit_rate@1"), "Hit@1 95% CI": f"{r['hit_rate@1_ci'][0]:.2f} to {r['hit_rate@1_ci'][1]:.2f}"
                  if r.get("hit_rate@1_ci") else "", "MRR": r.get("mrr"), "nDCG@10": r.get("ndcg@10"),
                  "Reliability": "descriptive only (n < 15)" if r.get("descriptive_only") else "n >= 15"} for r in bench.slices[group]]
        st.dataframe(srows, width="stretch", hide_index=True, column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in ("Hit@1", "MRR", "nDCG@10")})
        callout("Most slices contain fewer than 15 questions. Treat them as descriptions of where the system struggles (technical, formula and "
                "multi-passage questions), not as rankings.", "warn")
    st.markdown("##### Answerability and abstention (retrieval-side only)")
    st.caption("Rule: answer if the top-1 reranker score >= tau. Thresholds were frozen on the development set and applied unchanged; they were not "
               "recalibrated on held-out data. This measures the retrieval score, not whether an LLM answer is correct.")
    au = ev.auroc(bench)
    au2 = ev.auroc(bench, excluding_t036=True)
    kc1, kc2 = st.columns(2)
    kc1.metric("AUROC, answerable vs unanswerable (original labels)", fmt(au))
    kc2.metric("AUROC excluding t036", fmt(au2))
    fmt_cols = {c: st.column_config.NumberColumn(format="%.3f") for c in ("Correct abstention", "False answer", "False abstention", "Unsupported-answer rate")}
    st.markdown("**Primary: original labels (16 unanswerable)**")
    st.dataframe(ev.answerability_rows(bench, view=view), width="stretch", hide_index=True, column_config=fmt_cols)
    st.markdown("**Sensitivity: excluding t036 (15 unanswerable)**")
    st.dataframe(ev.answerability_rows(bench, excluding_t036=True, view=view), width="stretch", hide_index=True, column_config=fmt_cols)
    t036 = bench.answerability.get("t036") or {}
    if t036:
        callout(f"t036 is labelled unanswerable, but a blind AI grader rated {len(t036.get('chunks_graded_2_or_more', {}))} of its candidate chunks as relevant "
                f"(grade 2 or higher). The label was not changed. Its top-1 score ({t036.get('locked_top1_score')}) is the highest of all unanswerable questions, "
                "so it is answered at both thresholds: it makes abstention look slightly worse than it would if the label were corrected.", "warn")

# --- methodology ----------------------------------------------------------------------------------------------------------------
with tab_method:
    lab = bench.labels.get("summary", {}) if bench.labels else {}
    conf = lab.get("conflicts", {})
    st.markdown(f"""
##### How the benchmark was built and scored
* **Held-out set:** {pop.get('queries', '?')} questions written and sealed before optimisation ({pop.get('answerable', '?')} answerable, {pop.get('unanswerable', '?')} unanswerable); read-only, every access logged.
* **Locked configuration:** chosen on the development set and frozen by hash before scoring (`rerank_candidates = 20`). The held-out results were never used for tuning.
* **Judgments:** {lab.get('labels_by_layer', {}).get('seed', '?')} seed labels plus {lab.get('labels_by_layer', {}).get('pooled', '?')} blind AI grades over pooled candidates. Relevant means grade >= 2. Where a seed label exists it wins in the primary view; the no-seed view uses AI grades only. No grade was reviewed by a human.
* **Label layers disagree in places:** {conf.get('agree', '?')} agree exactly, {conf.get('grade_differs', '?')} differ in grade on the same side of the threshold, {conf.get('relevance_flip', '?')} flips relevance.
* **Metrics:** Precision@K = relevant in top K / K; Recall@K = relevant in top K / all judged-relevant chunks; Hit@K; MRR (first relevant rank in the top 10); MAP@10; nDCG@K with gain 2^g - 1. Unjudged chunks are never counted as grade 0: they count as not relevant, and judged coverage is reported.
* **Intervals:** 95% percentile bootstrap over queries (2,000 resamples, seed 0); paired for comparisons.

##### Benchmark measurements are not live measurements
Everything on this page is a saved result from a controlled run on 2026-12-20. The latency you see on the Assistant and Playground pages is a single live run
on your machine right now (warm or cold), with different queries. The two are never mixed.

##### Limitations
* AI-annotated labels without human validation; small corpus (50 papers) and small slices.
* **BM25 outperformed the locked reranked pipeline** on MRR and nDCG; the cross-encoder gain seen on the development set did not replicate on held-out questions.
* Judged coverage at K=10 is below 1 for pool 20, so K=10 values are slight lower bounds.
* **End-to-end generation, citation quality and faithfulness were not evaluated.** There are no benchmark numbers for the Assistant's answers.
* Latency is CPU-only on one machine; the sealed benchmark is spent and must not be used for further tuning.
""")
    repro = bench.reproducibility
    if repro:
        st.caption(f"Reproducibility check: the pool-50 re-run matched the frozen earlier run for {repro.get('rerun_pool50_top10_equals_stage2_frozen')}/{repro.get('of')} queries; "
                   f"pool-20 top-1 equals pool-50 top-1 for {repro.get('locked_pool20_top1_equals_pool50')}/{repro.get('of')} queries.")
    if bench.locked_config:
        st.caption(f"Locked configuration hash: {bench.locked_config.get('configuration_sha256', 'n/a')}")
