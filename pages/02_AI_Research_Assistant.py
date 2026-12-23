"""AI Research Assistant: retrieve evidence from the 50-paper corpus and (only on an explicit click) generate a grounded, cited answer."""
from __future__ import annotations

import datetime as dt

import streamlit as st

from dashboard import config, state
from dashboard.components.metric_cards import callout, esc, fmt_ms, page_header, pill_html
from dashboard.components.result_cards import evidence_list, results_table
from dashboard.components.sample_queries import render_sample_queries
from dashboard.components.source_viewer import render_answer, render_claim_checks, render_sources, render_timings
from dashboard.services.rag_service import DashboardError

QUERY_KEY = "assistant_query"
RESULT_KEY = "assistant_result"
ERROR_KEY = "assistant_error"

page_header("AI Research Assistant", "Ask a question about the indexed research papers. Evidence is retrieved from the corpus; an LLM answer is "
            "generated only when you press Generate Answer.", eyebrow="Grounded answers")
service = state.get_rag_service()
providers = service.provider_states()
st.session_state.setdefault(QUERY_KEY, "")

# --- question and controls -------------------------------------------------------------------------------------------------------
st.text_area("Research question", key=QUERY_KEY, height=100, max_chars=2000,
             placeholder="e.g. How does cross-encoder reranking improve retrieval quality?")

c1, c2, c3, c4 = st.columns([2.0, 1.3, 1.6, 1.5])
strategy = c1.radio("Retrieval strategy", config.STRATEGIES, index=config.STRATEGIES.index(config.DEFAULT_STRATEGY),
                    format_func=config.STRATEGY_LABELS.get, horizontal=True, key="assistant_strategy")
top_k = c2.slider("Top-K passages", 1, config.MAX_TOP_K, config.DEFAULT_TOP_K, key="assistant_top_k")
rerank = c3.toggle("Cross-encoder rerank", value=True, key="assistant_rerank",
                   help="Re-scores the top candidates with the local cross-encoder. The locked production setting reranks 20 candidates.")
provider = c4.selectbox("LLM provider", config.PROVIDERS, key="assistant_provider",
                        format_func=lambda p: f"{config.PROVIDER_LABELS[p]} ({'ready' if providers[p].available else 'not configured'})")
with st.expander("Advanced"):
    candidates = st.number_input("Rerank candidates", min_value=1, max_value=100, value=config.LOCKED_RERANK_CANDIDATES, step=1,
                                 key="assistant_candidates", help="Locked production value is 20. Used only when reranking is on.")

if not providers[provider].available:
    callout(f"{config.PROVIDER_LABELS[provider]} is not configured ({providers[provider].detail}). You can still retrieve evidence; "
            "answer generation needs a key in your environment or .env file.", "warn")

b1, b2, _ = st.columns([1.3, 1.3, 4])
run_generate = b1.button("Generate Answer", type="primary", width="stretch", key="assistant_generate",
                         help="Retrieves evidence, then sends ONE request to the selected provider. May use API quota.")
run_retrieve = b2.button("Retrieve evidence only", width="stretch", key="assistant_retrieve",
                         help="Local retrieval only: no API call, no cost.")

with st.expander("Explore RAGForge with Sample Queries", expanded=True):
    render_sample_queries(QUERY_KEY, ns="assistant")

# --- run (only inside an explicit click) ---------------------------------------------------------------------------------------
if run_generate or run_retrieve:
    query = st.session_state.get(QUERY_KEY, "")
    signature = (query.strip(), strategy, top_k, rerank, int(candidates), provider if run_generate else None, bool(run_generate))
    st.session_state.pop(ERROR_KEY, None)
    if not state.claim_request("assistant", signature):
        st.info("That exact request was just submitted; the duplicate was ignored.")
    else:
        try:
            if run_generate:
                with st.spinner(f"Retrieving evidence and asking {config.PROVIDER_LABELS[provider]} (the first run also loads the models)..."):
                    outcome = service.generate(query, strategy, top_k, rerank=rerank, provider=provider, rerank_candidates=int(candidates))
                st.session_state[RESULT_KEY] = {"kind": "answer", "outcome": outcome, "provider": config.PROVIDER_LABELS[provider]}
                state.push_history({"time": dt.datetime.now().strftime("%H:%M:%S"), "query": outcome.search.query, "mode": "answer",
                                    "strategy": config.STRATEGY_LABELS[strategy], "status": outcome.result.status})
            else:
                with st.spinner("Retrieving evidence (the first run also loads the models)..."):
                    outcome = service.search(query, strategy, top_k, rerank=rerank, rerank_candidates=int(candidates))
                st.session_state[RESULT_KEY] = {"kind": "retrieval", "outcome": outcome, "provider": None}
                state.push_history({"time": dt.datetime.now().strftime("%H:%M:%S"), "query": outcome.query, "mode": "retrieval only",
                                    "strategy": config.STRATEGY_LABELS[strategy], "status": "no results" if outcome.empty else "ok"})
        except DashboardError as exc:
            st.session_state.pop(RESULT_KEY, None)
            st.session_state[ERROR_KEY] = (exc.kind, str(exc))

# --- results -------------------------------------------------------------------------------------------------------------------
err = st.session_state.get(ERROR_KEY)
if err:
    callout(err[1], "warn" if err[0] in ("config", "input") else "bad")

stored = st.session_state.get(RESULT_KEY)
if stored:
    outcome = stored["outcome"]
    if stored["kind"] == "answer":
        search, result = outcome.search, outcome.result
        tabs = st.tabs(["Answer", "Retrieved evidence", "Context sent to the model", "Claim checks (heuristic)", "Timing"])
        with tabs[0]:
            render_answer(result, stored["provider"])
        evidence_tab, context_tab, claims_tab, timing_tab = tabs[1], tabs[2], tabs[3], tabs[4]
        timings = dict(outcome.timings_ms)
    else:
        search, result = outcome, None
        tabs = st.tabs(["Retrieved evidence", "Timing"])
        evidence_tab, timing_tab = tabs[0], tabs[1]
        context_tab = claims_tab = None
        timings = dict(search.timings_ms)

    with evidence_tab:
        label = config.STRATEGY_LABELS[search.strategy] + (" + cross-encoder reranker" if search.reranked else "")
        st.markdown(f"**{len(search.hits[:search.top_k])} passage(s)** for *{esc(search.query)}* \u00b7 " + pill_html(label, "purple"), unsafe_allow_html=True)
        for n in search.notes:
            st.caption(n)
        if search.empty:
            callout("No passages matched this question. Try different wording or another retrieval strategy.", "warn")
        else:
            hits = search.hits[:search.top_k]
            st.dataframe(results_table(hits), width="stretch", hide_index=True)
            st.caption("The Score column uses a different scale for each retrieval method (BM25 score, cosine similarity, RRF score, "
                       "cross-encoder logit), so scores from different methods cannot be compared with each other.")
            evidence_list(hits)
    if context_tab is not None and result is not None:
        with context_tab:
            render_sources(result)
        with claims_tab:
            render_claim_checks(result.claim_checks)
    with timing_tab:
        render_timings(timings, result.usage if result else {}, result.timings.get("attempts") if result else None)

hist = st.session_state.get(state.HISTORY_KEY, [])
if hist:
    with st.expander(f"Session history ({len(hist)})"):
        st.dataframe([{"Time": h["time"], "Question": h["query"], "Mode": h["mode"], "Strategy": h["strategy"], "Status": h["status"]} for h in hist],
                     width="stretch", hide_index=True)
