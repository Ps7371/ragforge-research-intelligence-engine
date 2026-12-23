"""Retrieval result presentation: ranked table and expandable evidence cards.

Scores are always shown with their own label (BM25 score, cosine similarity, RRF score, cross-encoder logit). They are different
scales and are never presented as interchangeable.
"""
from __future__ import annotations

from typing import Sequence

import streamlit as st

from dashboard.components.metric_cards import esc, pill_html
from dashboard.services.rag_service import Evidence


DOT = "\u00b7"
DASH = "\u2014"


def _rank(value: int | None) -> str:
    return DASH if value is None else str(value)


def results_table(hits: Sequence[Evidence]) -> list[dict]:
    return [h.to_row() for h in hits]


def score_text(e: Evidence) -> str:
    return "n/a" if e.score is None else (f"{e.score:.4f}" if e.score_kind != "bm25" else f"{e.score:.3f}")


def evidence_card(e: Evidence, *, expanded: bool = False, key_prefix: str = "ev") -> None:
    """One expandable source card: paper title, chunk id, original passage, method, score and final rank."""
    title = e.title or e.doc_id or "Untitled paper"
    with st.expander(f"#{e.rank}  {title}  {DOT}  {e.chunk_id}", expanded=expanded):
        pills = [pill_html(e.method, "purple"), pill_html(f"{e.score_label}: {score_text(e)}", "off"), pill_html(f"final rank {e.rank}", "off")]
        if e.hybrid_rank is not None:
            moved = e.rank_change or 0
            pills.append(pill_html(f"candidate rank {e.hybrid_rank}" + (f" ({moved:+d})" if moved else " (unchanged)"), "warn" if moved else "off"))
        if e.pages:
            pills.append(pill_html(f"page {e.pages}", "off"))
        if e.category:
            pills.append(pill_html(e.category, "off"))
        st.markdown(" ".join(pills), unsafe_allow_html=True)
        meta = [f"chunk {e.chunk_index}" if e.chunk_index is not None else None, f"arXiv:{e.doc_id}" if e.doc_id else None]
        extra = []
        if e.bm25_rank is not None or e.dense_rank is not None:
            extra.append(f"BM25 rank {_rank(e.bm25_rank)} {DOT} dense rank {_rank(e.dense_rank)}")
        st.markdown(f'<div class="rf-meta">{esc(f" {DOT} ".join(m for m in meta + extra if m))}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="rf-passage">{esc(e.chunk_text)}</div>', unsafe_allow_html=True)
        if e.arxiv_url:
            st.markdown(f"[Open the paper on arXiv]({e.arxiv_url})")


def evidence_list(hits: Sequence[Evidence], *, expand_first: bool = True) -> None:
    for i, e in enumerate(hits):
        evidence_card(e, expanded=expand_first and i == 0)
