"""Overview / command centre: verified corpus statistics, real component status, evaluation highlights."""
from __future__ import annotations

import streamlit as st

from dashboard import config, state
from dashboard.components import charts
from dashboard.components.metric_cards import callout, esc, fmt, fmt_ms, kpi_row, page_header, pill_html
from dashboard.services import evaluation_service as ev

page_header(config.APP_NAME, "Research Intelligence Engine", eyebrow=config.TAGLINE)
st.markdown("Explore, retrieve and generate grounded insights from research literature.")

# --- load everything defensively -------------------------------------------------------------------------------------------------
kb = state.get_knowledge()
facts = state.get_project_facts()
bench = state.get_benchmark()
service = state.get_rag_service()
for e in kb.errors:
    st.warning(e)

# --- KPI cards (project statistics read from the repository's own files) ---------------------------------------------------------
tests = state.get_recorded_test_count()
st.markdown("##### Project statistics")
kpi_row([
    ("Research papers", f"{len(kb.papers):,}", "read from papers_metadata.json"),
    ("Indexed chunks", f"{kb.total_chunks:,}", "canonical chunk file"),
    ("Embedding dimensions", facts.get("embedding_dimension") or "n/a", facts.get("embedding_model") or "embedding manifest missing"),
    ("Automated tests passed", f"{tests:,}" if tests else "n/a", "recorded in the final project report at closure; not re-run here"),
])
st.caption("These four cards are project statistics read from files on disk. The component status below is a live check of this machine.")

# --- engine status ---------------------------------------------------------------------------------------------------------------
head, btn = st.columns([5, 1])
head.markdown("##### Retrieval engine status")
if btn.button("Re-check", help="Re-read .env and re-check components", width="stretch"):
    state.reload_service()
    st.rerun()
status = service.component_status()
cols = st.columns(3)
for i, s in enumerate(status):
    tone = "ok" if s.available else "off"
    cols[i % 3].markdown(
        f'<div class="rf-card rf-status" style="margin-bottom:.6rem"><div style="display:flex;justify-content:space-between;align-items:center">'
        f'<b>{esc(s.label)}</b>{pill_html("Available" if s.available else "Unavailable", tone)}</div>'
        f'<div class="rf-kpi-caption" style="margin-top:.4rem">{esc(s.detail)}</div></div>', unsafe_allow_html=True)
st.caption("Available means the data files, packages and (for the LLMs) an API key are present. Models load on first use. "
           "A provider is never called from this page.")
if not any(s.available for s in status if s.key in ("groq", "gemini")):
    callout("No LLM provider is configured, so answer generation is off. Retrieval, the playground, the explorer and the evaluation pages "
            "all work without a key. See docs/dashboard_guide.md to add one.", "warn")

# --- charts ----------------------------------------------------------------------------------------------------------------------
left, right = st.columns([1, 1])
with left:
    st.plotly_chart(charts.category_distribution(kb.category_counts), width="stretch")
with right:
    st.markdown("##### RAG pipeline")
    st.markdown(
        '<div class="rf-flow">'
        '<div class="rf-node"><b>Research PDFs</b><span>extract, chunk, embed</span></div><div class="rf-arrow">\u2193</div>'
        '<div class="rf-fork"><div class="rf-node rf-node-cyan"><b>BM25</b><span>lexical</span></div>'
        '<div class="rf-node rf-node-cyan"><b>Dense</b><span>BGE embeddings</span></div></div><div class="rf-arrow">\u2193</div>'
        '<div class="rf-node rf-node-purple"><b>Reciprocal Rank Fusion</b><span>hybrid candidates</span></div><div class="rf-arrow">\u2193</div>'
        '<div class="rf-node rf-node-purple"><b>Cross-encoder reranking</b><span>top candidates</span></div><div class="rf-arrow">\u2193</div>'
        '<div class="rf-node rf-node-green"><b>Grounded generation</b><span>cited answer</span></div></div>', unsafe_allow_html=True)

# --- component cards + stack -----------------------------------------------------------------------------------------------------
bm25, dense, fusion, rerank = facts.get("bm25", {}), facts.get("dense", {}), facts.get("fusion", {}), facts.get("reranker", {})
st.markdown("##### Retrieval engine components")
c1, c2, c3, c4 = st.columns(4)
c1.markdown(f'<div class="rf-card rf-accent-cyan"><b>BM25</b><div class="rf-kpi-caption">{esc(bm25.get("library", "rank-bm25"))}; '
            f'k1 {esc(bm25.get("k1", "?"))}, b {esc(bm25.get("b", "?"))}; {esc(bm25.get("candidates", "?"))} candidates</div></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="rf-card rf-accent-cyan"><b>Dense retrieval</b><div class="rf-kpi-caption">{esc(dense.get("model", "?"))}; '
            f'{esc(dense.get("dimensions", "?"))}-d, cosine similarity</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="rf-card rf-accent-purple"><b>Hybrid RRF</b><div class="rf-kpi-caption">{esc(fusion.get("method", "reciprocal rank fusion"))}, '
            f'k = {esc(fusion.get("rrf_k", "?"))}</div></div>', unsafe_allow_html=True)
c4.markdown(f'<div class="rf-card rf-accent-purple"><b>Cross-encoder reranker</b><div class="rf-kpi-caption">{esc(rerank.get("model", "?"))}; '
            f'{esc(rerank.get("rerank_candidates", "?"))} candidates (locked)</div></div>', unsafe_allow_html=True)

st.markdown("##### Technology stack")
st.markdown(" ".join(pill_html(t, "purple" if i % 2 else "off") for i, t in enumerate(
    ["Python", "rank-bm25", "sentence-transformers", "BAAI/bge-small-en-v1.5", "cross-encoder/ms-marco-MiniLM-L-6-v2", "NumPy", "Groq SDK",
     "Google GenAI SDK", "Streamlit", "Plotly", "pytest", "uv"])), unsafe_allow_html=True)
st.caption("No LangChain or LlamaIndex: every retrieval, fusion, reranking, prompting and citation step is project code.")

# --- evaluation highlights -------------------------------------------------------------------------------------------------------
st.markdown("##### Evaluation highlights (sealed held-out benchmark, locked configuration)")
if not bench.available:
    callout("Saved benchmark results could not be loaded: " + "; ".join(bench.errors or ["no data"]), "warn")
else:
    def card(metric: str):
        v = bench.value("locked_pool20", metric)
        return fmt(v.mean) if v else "n/a", (f"95% CI {fmt(v.ci_low)} to {fmt(v.ci_high)}" if v and v.ci_low is not None else None)

    lat = bench.latency_ms.get("locked_pool20", {})
    pop = bench.population
    items = [(ev.METRIC_LABELS[m], *card(m)) for m in ("hit_rate@5", "mrr", "ndcg@10", "recall@10")]
    items.append(("Retrieval latency (mean)", fmt_ms(lat.get("mean_ms")), "pool 20, CPU, no LLM"))
    kpi_row(items, accents=("purple", "cyan", "green", "amber", "purple"))
    st.caption(f"{pop.get('queries', '?')} held-out questions ({pop.get('answerable', '?')} answerable, {pop.get('unanswerable', '?')} unanswerable). "
               f"{bench.banner} Generation and citation quality were not evaluated. Details and the honest comparison with BM25 are in the Evaluation Lab.")
