"""Pipeline Architecture: the real RAG pipeline, with parameters read from the project's manifests."""
from __future__ import annotations

import re

import streamlit as st

from dashboard import config, state
from dashboard.components.metric_cards import esc, page_header, pill_html

page_header("Pipeline Architecture", "From research PDFs to a grounded, cited answer. Every box below is a module in this repository; "
            "parameters are read from its manifests.", eyebrow="How it works")
f = state.get_project_facts()
bm25, dense, fusion, rerank, bib = f.get("bm25", {}), f.get("dense", {}), f.get("fusion", {}), f.get("reranker", {}), f.get("bibliography_filter", {})


def node(title: str, sub: str, tone: str = "") -> str:
    return f'<div class="rf-node {tone}"><b>{esc(title)}</b><span>{esc(sub)}</span></div>'


arrow = '<div class="rf-arrow">\u2193</div>'
st.markdown(
    '<div class="rf-flow">'
    + node("Research PDFs", "50 arXiv papers (data/raw)") + arrow
    + node("PDF extraction", "pypdf, page-aware text") + arrow
    + node("Canonical chunking", f"{f.get('chunk_target_tokens', '?')} tokens, {f.get('chunk_overlap_tokens', '?')} overlap ({f.get('chunk_tokenizer', '?')})") + arrow
    + node("BGE embeddings", f"{f.get('embedding_model', '?')}, {f.get('embedding_dimension', '?')}-d, L2-normalised") + arrow
    + '<div class="rf-fork">' + node("BM25", f"{bm25.get('library', 'rank-bm25')}, {bm25.get('candidates', '?')} candidates", "rf-node-cyan")
    + node("Dense retrieval", f"cosine similarity, {dense.get('candidates', '?')} candidates", "rf-node-cyan") + "</div>" + arrow
    + node("RRF fusion", f"reciprocal rank fusion, k = {fusion.get('rrf_k', '?')}", "rf-node-purple") + arrow
    + node("Cross-encoder reranking", f"{rerank.get('model', '?')}, top {rerank.get('rerank_candidates', '?')} candidates", "rf-node-purple") + arrow
    + node("Top-K context", f"bibliography filter (threshold {bib.get('threshold', '?')}), token budget", "rf-node-purple") + arrow
    + node("LLM generation", "Groq / Gemini, citation markers [S1]...", "rf-node-green") + arrow
    + node("Grounded AI answer", "cited sources + heuristic claim checks", "rf-node-green") + "</div>", unsafe_allow_html=True)
st.caption("The reranker pool of 20 is the locked production setting from Phase 13; the original design reranked 50 candidates. "
           "The Playground lets you choose the pool size for a demonstration.")

st.markdown("##### Stage details")
with st.expander("Chunking strategy"):
    st.markdown(f"""
* Text is extracted per page with `pypdf`, then split into overlapping chunks measured in **{f.get('chunk_tokenizer', 'embedding-model')} WordPiece tokens**:
  target **{f.get('chunk_target_tokens', '?')}** tokens, **{f.get('chunk_overlap_tokens', '?')}** tokens of overlap, average {f.get('avg_chunk_tokens', '?')} tokens.
* Counting with the embedding model's own tokenizer guarantees no chunk is silently truncated by the encoder (max 452 tokens including special tokens, limit 512).
* Each chunk keeps its paper id, title, category and page range, which is what the citations show. Module: `src/chunk_documents.py`.
""")
with st.expander("Embedding model"):
    st.markdown(f"""
* **{f.get('embedding_model', '?')}**, revision `{f.get('embedding_revision', '?')}`, **{f.get('embedding_dimension', '?')}** dimensions, similarity: {f.get('embedding_similarity', 'cosine')}.
* Chunks are embedded once on CPU and stored as a float32 matrix with a hashed manifest, so every search verifies it is using exactly the matching chunk file.
* Queries (not passages) get BGE's retrieval instruction prefix: *"{f.get('query_instruction', '')}"*. Module: `src/embed_chunks.py`.
""")
with st.expander("BM25 retrieval"):
    st.markdown(f"""
* Lexical ranking with `{bm25.get('library', 'rank-bm25')}` (k1 = {bm25.get('k1', '?')}, b = {bm25.get('b', '?')}); the index is built in memory from the chunk file, so it can never go stale.
* Strong when the question shares exact terms (names, acronyms, formulas) with the passage. Returns up to {bm25.get('candidates', '?')} candidates. Module: `src/bm25_retrieval.py`.
""")
with st.expander("Dense retrieval"):
    st.markdown(f"""
* The query is embedded with the same model and compared with every chunk vector by cosine similarity (a dot product of unit vectors); the top {dense.get('candidates', '?')} are kept.
* Strong on paraphrase and meaning, weaker on exact rare terms. Module: `src/dense_retrieval.py`.
""")
with st.expander("RRF fusion"):
    st.latex(r"\mathrm{RRF}(d)=\sum_{r}\frac{1}{k+\mathrm{rank}_r(d)}")
    st.markdown(f"""
* Merges the BM25 and dense rankings **by rank only** (their raw scores are on different scales), with k = **{fusion.get('rrf_k', '?')}**.
* Exact rational arithmetic; equal scores are ordered by canonical chunk position, so results are deterministic. Module: `src/hybrid_retrieval.py`.
""")
with st.expander("Cross-encoder reranking"):
    st.markdown(f"""
* **{rerank.get('model', '?')}** reads each (question, passage) pair together and outputs a relevance logit; the top {rerank.get('rerank_candidates', '?')} hybrid candidates are re-ordered by it.
* Cost grows with the number of candidates (about 98% of reranking time is the model forward pass), which is why the pool was reduced from 50 to 20.
* On the sealed held-out benchmark the reranked pipeline did **not** beat BM25 on MRR and nDCG: see the Evaluation Lab. Module: `src/reranker.py`.
""")
with st.expander("Bibliography filter and context building"):
    st.markdown(f"""
* A text-signal detector (threshold {bib.get('threshold', '?')}) drops reference-list chunks before they can be used as evidence, unless the question asks for references.
* The remaining top chunks are packed into numbered `<source>` blocks under a token budget; what does not fit is reported, not silently cut. Modules: `src/context_quality.py`, `src/rag_prompt.py`.
""")
with st.expander("Grounded generation"):
    st.markdown("""
* The prompt tells the model to answer only from the numbered sources and cite them as `[S1]`. Providers: **Groq** (`openai/gpt-oss-20b`, verified in earlier phases) and **Gemini** (`gemini-2.5-flash`, wired up but not verified).
* After generation the pipeline checks that cited labels exist and runs a lexical claim check. These are heuristics; faithfulness and citation accuracy were **not** evaluated.
* Generation only happens when you press Generate Answer on the Assistant page and a provider key is configured. Modules: `src/generator.py`, `src/llm_providers.py`.
""")

st.markdown("##### Technologies")
st.markdown(" ".join(pill_html(t, "purple" if i % 2 else "off") for i, t in enumerate(
    ["Python 3.11+", "rank-bm25", "sentence-transformers", "PyTorch (CPU)", "NumPy", "pypdf", "arxiv API client", "python-dotenv", "Groq SDK",
     "google-genai", "Streamlit", "Plotly", "pytest", "uv"])), unsafe_allow_html=True)

doc = config.ROOT / "docs" / "final_architecture.md"
try:
    blocks = re.findall(r"^##\s+\d+\.\s+(.+?)\n+```mermaid\n(.*?)```", doc.read_text(encoding="utf-8"), re.S | re.M)
except OSError:
    blocks = []
if blocks:
    with st.expander("Mermaid diagram sources (from docs/final_architecture.md)"):
        st.caption("Paste into any Mermaid renderer, or view the document on a Markdown host that renders Mermaid.")
        for title, code in blocks:
            st.markdown(f"**{title}**")
            st.code(code.strip(), language="text")
