"""Retrieval Playground: run one query through BM25, dense and hybrid RRF, compare them, and watch the reranker move results."""
from __future__ import annotations

import streamlit as st

from dashboard import config, state
from dashboard.components import charts
from dashboard.components.metric_cards import callout, esc, fmt_ms, page_header
from dashboard.components.result_cards import score_text
from dashboard.components.sample_queries import render_sample_queries
from dashboard.services.rag_service import DashboardError, overlap

QUERY_KEY = "playground_query"
COMPARE_KEY = "playground_compare"
RERANK_KEY = "playground_rerank"
ERROR_KEY = "playground_error"

page_header("Retrieval Playground", "Run the same research question through BM25, dense retrieval and hybrid Reciprocal Rank Fusion, and "
            "inspect how the rankings differ. Local models only: no API call is made on this page.", eyebrow="Retrieval engineering")
service = state.get_rag_service()
st.session_state.setdefault(QUERY_KEY, "")

st.text_area("Research question", key=QUERY_KEY, height=90, max_chars=2000, placeholder="e.g. How does hybrid retrieval combine lexical and semantic search?")
c1, c2, _ = st.columns([1.4, 1.2, 3])
top_k = c1.slider("Top-K per method", 1, config.MAX_TOP_K, 5, key="playground_top_k")
go_compare = c2.button("Compare retrieval methods", type="primary", width="stretch", key="playground_run")

with st.expander("Explore RAGForge with Sample Queries", expanded=False):
    render_sample_queries(QUERY_KEY, ns="playground")

if go_compare:
    st.session_state.pop(ERROR_KEY, None)
    try:
        with st.spinner("Running BM25, dense and hybrid retrieval (the first run also loads the indexes and the embedding model)..."):
            st.session_state[COMPARE_KEY] = service.compare(st.session_state.get(QUERY_KEY, ""), top_k)
        st.session_state.pop(RERANK_KEY, None)  # a new query invalidates the old reranking demo
    except DashboardError as exc:
        st.session_state.pop(COMPARE_KEY, None)
        st.session_state[ERROR_KEY] = (exc.kind, str(exc))

err = st.session_state.get(ERROR_KEY)
if err:
    callout(err[1], "warn" if err[0] == "input" else "bad")

cmp = st.session_state.get(COMPARE_KEY)
if cmp is None:
    st.info("Enter a question and press **Compare retrieval methods**.")
    st.stop()

if all(not v for v in cmp.results.values()):
    callout("None of the retrieval methods returned a passage for this question.", "warn")
    st.stop()
for n in cmp.notes:
    st.caption(n)

tab_side, tab_rank, tab_scores, tab_rrf, tab_rerank = st.tabs(
    ["Side by side", "Overlap and ranking", "Scores and latency", "RRF fusion", "Reranking demonstration"])

# --- side by side --------------------------------------------------------------------------------------------------------------
with tab_side:
    rows = [h.to_row() for s in config.STRATEGIES for h in cmp.results[s]]
    st.dataframe(rows, width="stretch", hide_index=True)
    st.caption("Scores are on different scales per method (BM25 score, cosine similarity, RRF score) and are not comparable across rows.")
    cols = st.columns(len(config.STRATEGIES))
    for col, s in zip(cols, config.STRATEGIES):
        with col:
            st.markdown(f"**{config.STRATEGY_LABELS[s]}** \u00b7 {fmt_ms(cmp.latency_ms.get(s))}")
            if not cmp.results[s]:
                st.caption("no results")
            for h in cmp.results[s]:
                with st.expander(f"#{h.rank} {(h.title or h.doc_id or '')[:44]}"):
                    st.caption(f"{h.chunk_id} \u00b7 {h.score_label} {score_text(h)}" + (f" \u00b7 page {h.pages}" if h.pages else ""))
                    st.markdown(f'<div class="rf-passage">{esc(h.chunk_text[:900])}{"..." if len(h.chunk_text) > 900 else ""}</div>', unsafe_allow_html=True)

# --- overlap and ranking -------------------------------------------------------------------------------------------------------
with tab_rank:
    by_chunk, by_doc = overlap(cmp.results, "chunk_id"), overlap(cmp.results, "doc_id")
    a, b = st.columns(2)
    a.plotly_chart(charts.overlap_heatmap(by_chunk, config.STRATEGIES, "Chunk overlap in the top-K"), width="stretch")
    b.plotly_chart(charts.overlap_heatmap(by_doc, config.STRATEGIES, "Paper (document) overlap in the top-K"), width="stretch")
    union: dict[str, dict] = {}
    for s in config.STRATEGIES:
        for h in cmp.results[s]:
            row = union.setdefault(h.chunk_id, {"Chunk ID": h.chunk_id, "Document": h.title or h.doc_id or ""})
            row[config.STRATEGY_LABELS[s] + " rank"] = h.rank
    table = sorted(union.values(), key=lambda r: min(v for k, v in r.items() if k.endswith(" rank")))
    st.markdown("**Rank of every returned chunk in each method** (blank = not in that method's top-K)")
    st.dataframe(table, width="stretch", hide_index=True)

# --- scores and latency --------------------------------------------------------------------------------------------------------
with tab_scores:
    st.plotly_chart(charts.score_distribution(cmp.results), width="stretch")
    lat_rows = [{"Configuration": config.STRATEGY_LABELS[s], "Mean (ms)": cmp.latency_ms[s]} for s in config.STRATEGIES]
    import plotly.graph_objects as go

    fig = go.Figure(go.Bar(x=[r["Configuration"] for r in lat_rows], y=[r["Mean (ms)"] for r in lat_rows],
                           marker_color=[config.SERIES_COLORS[s] for s in config.STRATEGIES], text=[fmt_ms(r["Mean (ms)"]) for r in lat_rows],
                           textposition="outside", cliponaxis=False))
    st.plotly_chart(charts._layout(fig, "Retrieval latency for this query (one live run)", height=300, legend=False), width="stretch")
    st.caption("A single live run, so the first query after start-up also includes warm-up effects. For measured benchmark latency see the Evaluation Lab.")

# --- RRF -----------------------------------------------------------------------------------------------------------------------
with tab_rrf:
    k = cmp.rrf_k
    st.markdown("Reciprocal Rank Fusion scores each chunk by adding one term per ranking that contains it.")
    st.latex(r"\mathrm{RRF}(d)=\sum_{r\in\{\mathrm{BM25},\,\mathrm{dense}\}}\frac{1}{k+\mathrm{rank}_r(d)}")
    st.markdown(f"The project uses **k = {k}**, takes the top 100 candidates from each retriever, and orders ties by canonical chunk position.")
    hy_hits = cmp.results["hybrid"]
    if not hy_hits:
        st.info("The hybrid ranking is empty for this query.")
    else:
        st.plotly_chart(charts.rrf_contributions(hy_hits, k), width="stretch")
        st.dataframe([{"Rank": h.rank, "Document": h.title or h.doc_id, "BM25 rank": h.bm25_rank, "Dense rank": h.dense_rank,
                       f"BM25 term 1/({k}+rank)": None if h.bm25_rrf is None else round(h.bm25_rrf, 5),
                       f"Dense term 1/({k}+rank)": None if h.dense_rrf is None else round(h.dense_rrf, 5), "RRF score": round(h.rrf_score or 0, 5),
                       "Found by": h.retrieved_by} for h in hy_hits], width="stretch", hide_index=True)
        top = hy_hits[0]
        parts = [f"1/({k}+{r})" for r in (top.bm25_rank, top.dense_rank) if r is not None]
        st.markdown(f"Worked example, rank 1 (`{top.chunk_id}`): RRF = {' + '.join(parts)} = **{top.rrf_score:.5f}**"
                    + (" (found by only one retriever, so only one term)" if len(parts) == 1 else ""))

# --- reranking demo ------------------------------------------------------------------------------------------------------------
with tab_rerank:
    callout("This is a ranking demonstration, not evidence that reranking improves accuracy. On the sealed held-out benchmark the reranked "
            "pipeline did not beat BM25 on MRR and nDCG (see the Evaluation Lab).", "warn")
    d1, d2, d3 = st.columns([1.2, 1.2, 1.4])
    n_cand = d1.number_input("Candidates to rerank", min_value=5, max_value=100, value=config.LOCKED_RERANK_CANDIDATES, step=5, key="playground_cands")
    n_top = d2.number_input("Show top", min_value=1, max_value=min(20, int(n_cand)), value=min(10, int(n_cand)), step=1, key="playground_rr_top")
    if d3.button("Run reranking demonstration", width="stretch", key="playground_rr_run"):
        st.session_state.pop(ERROR_KEY, None)
        try:
            with st.spinner("Scoring candidates with the cross-encoder (the first run loads the model)..."):
                st.session_state[RERANK_KEY] = service.rerank_demo(cmp.query, int(n_cand), int(n_top))
        except DashboardError as exc:
            st.session_state.pop(RERANK_KEY, None)
            st.error(str(exc))
    demo = st.session_state.get(RERANK_KEY)
    if demo is not None:
        for n in demo.notes:
            st.caption(n)
        if not demo.reranked:
            st.info("No candidates were available to rerank.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Hybrid retrieval", fmt_ms(demo.timings_ms.get("retrieval_ms")))
            m2.metric(f"Cross-encoder ({len(demo.candidates)} candidates)", fmt_ms(demo.timings_ms.get("rerank_ms")))
            m3.metric("Chunks that changed rank", sum(1 for h in demo.reranked if h.rank_change))
            st.dataframe([{"New rank": h.rank, "Hybrid rank": h.hybrid_rank, "Movement": h.rank_change, "Cross-encoder logit": h.rerank_score,
                           "RRF score": None if h.rrf_score is None else round(h.rrf_score, 5), "Document": h.title or h.doc_id, "Chunk ID": h.chunk_id}
                          for h in demo.reranked], width="stretch", hide_index=True)
            st.plotly_chart(charts.rank_movement(demo.candidates, demo.reranked), width="stretch")
            st.caption("Green = moved up, red = moved down. Cross-encoder scores are raw logits: they order passages for this one question "
                       "and have no meaning across questions. Only the reranked top results are plotted.")
