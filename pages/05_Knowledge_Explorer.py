"""Research Knowledge Explorer: browse the 50 indexed papers and inspect the chunks the retrievers search over."""
from __future__ import annotations

import streamlit as st

from dashboard import state
from dashboard.components import charts
from dashboard.components.metric_cards import callout, esc, kpi_row, page_header, pill_html
from dashboard.services import knowledge_service as ks

page_header("Knowledge Explorer", "Browse the indexed research papers, inspect individual chunks and search the passages. Metadata and text come from "
            "the canonical chunk file; raw PDFs are not exposed.", eyebrow="Corpus")
kb = state.get_knowledge()
for e in kb.errors:
    st.warning(e)
if not kb.papers:
    callout("No papers could be loaded. Check data/processed/chunks.jsonl and data/processed/papers_metadata.json.", "bad")
    st.stop()

tab_papers, tab_passages, tab_stats = st.tabs(["Papers", "Passage search", "Statistics"])

# --- papers --------------------------------------------------------------------------------------------------------------------
with tab_papers:
    f1, f2 = st.columns([2, 2])
    text = f1.text_input("Search title, authors, abstract or arXiv id", key="kx_paper_search", placeholder="e.g. reranking, Karpukhin, 2005.11401")
    cats = f2.multiselect("Research category", kb.categories, key="kx_paper_cats", placeholder="All categories")
    found = ks.filter_papers(kb.papers, text, cats)
    st.caption(f"{len(found)} of {len(kb.papers)} papers")
    st.dataframe([{"Title": p.title, "Category": p.category, "Published": p.published, "arXiv": p.arxiv_id, "Pages": p.pages, "Chunks": p.chunk_count}
                  for p in found], width="stretch", hide_index=True,
                 column_config={"Chunks": st.column_config.NumberColumn(format="%d")})
    if not found:
        st.info("No paper matches. Clear the search box or the category filter.")
    else:
        pick = st.selectbox("Inspect a paper", found, format_func=lambda p: f"{p.title}  ({p.arxiv_id})", key="kx_pick")
        left, right = st.columns([3, 2])
        with left:
            st.markdown(f"#### {esc(pick.title)}")
            st.markdown(pill_html(pick.category, "purple") + " " + pill_html(f"arXiv:{pick.arxiv_id}{pick.version}", "off") + " " +
                        pill_html(f"{pick.chunk_count} chunks", "off"), unsafe_allow_html=True)
            if pick.authors:
                st.caption("Authors: " + ", ".join(pick.authors))
            st.markdown(pick.abstract or "_No abstract in the metadata._")
        with right:
            st.markdown(f"**Published:** {pick.published or 'n/a'}  \n**Primary category:** {pick.primary_category or 'n/a'}  \n"
                        f"**All arXiv categories:** {', '.join(pick.arxiv_categories) or 'n/a'}  \n**PDF pages:** {pick.pages if pick.pages else 'n/a'}")
            st.markdown(f"[Open on arXiv]({pick.url})")
        chunks = kb.chunks_of(pick.arxiv_id)
        st.markdown(f"##### Chunks of this paper ({len(chunks)})")
        if not chunks:
            st.info("This paper has no chunks in the index.")
        else:
            idx = st.slider("Chunk", 0, len(chunks) - 1, 0, key=f"kx_chunk_{pick.arxiv_id}") if len(chunks) > 1 else 0
            c = chunks[idx]
            st.markdown(pill_html(c.chunk_id, "off") + " " + pill_html(f"chunk {c.chunk_index}", "off") + " " +
                        (pill_html(f"page {c.pages}", "off") if c.pages else "") + " " +
                        (pill_html(f"{c.token_count} tokens", "off") if c.token_count else ""), unsafe_allow_html=True)
            st.markdown(f'<div class="rf-passage">{esc(c.text)}</div>', unsafe_allow_html=True)

# --- passages ------------------------------------------------------------------------------------------------------------------
with tab_passages:
    st.caption("Keyword filter over chunk text (every word must appear). This is for browsing; it is not the ranked retrieval pipeline, so results "
               "are ordered only by how often the words occur.")
    p1, p2, p3 = st.columns([2.2, 1.6, 1.6])
    q = p1.text_input("Search passages", key="kx_passage_q", placeholder="e.g. reciprocal rank fusion")
    pcats = p2.multiselect("Category", kb.categories, key="kx_passage_cats", placeholder="All categories")
    only = p3.selectbox("Paper", [None, *kb.papers], format_func=lambda p: "All papers" if p is None else p.title[:60], key="kx_passage_paper")
    limit = st.slider("Show at most", 5, 100, 25, step=5, key="kx_passage_limit")
    if not q.strip():
        st.info(f"Type one or more words to search the {kb.total_chunks:,} indexed passages." if kb.total_chunks else "No passages loaded.")
    else:
        hits, total = ks.search_passages(kb, q, arxiv_id=only.arxiv_id if only else None, categories=pcats, limit=limit)
        st.caption(f"{total} matching passage(s)" + (f"; showing the first {len(hits)}" if total > len(hits) else ""))
        if not hits:
            st.info("No passage contains all of those words.")
        for c in hits:
            with st.expander(f"{c.title[:70]}  \u00b7  {c.chunk_id}" + (f"  \u00b7  page {c.pages}" if c.pages else "")):
                st.markdown(pill_html(c.category, "purple"), unsafe_allow_html=True)
                st.markdown(f'<div class="rf-passage">{esc(c.text)}</div>', unsafe_allow_html=True)

# --- statistics ----------------------------------------------------------------------------------------------------------------
with tab_stats:
    per_doc = [p.chunk_count for p in kb.papers]
    kpi_row([("Papers", len(kb.papers), None), ("Chunks", f"{kb.total_chunks:,}", None), ("Categories", len(kb.categories), None),
             ("Chunks per paper", f"{min(per_doc)} to {max(per_doc)}", f"median {sorted(per_doc)[len(per_doc) // 2]}")])
    a, b = st.columns(2)
    a.plotly_chart(charts.category_distribution(kb.category_counts), width="stretch")
    chunk_counts: dict[str, int] = {}
    for p in kb.papers:
        chunk_counts[p.category] = chunk_counts.get(p.category, 0) + p.chunk_count
    b.plotly_chart(charts.category_distribution(dict(sorted(chunk_counts.items())), "Chunks by research category"), width="stretch")
    st.plotly_chart(charts.chunks_per_document([{"title": p.title, "chunks": p.chunk_count, "category": p.category} for p in kb.papers]), width="stretch")
