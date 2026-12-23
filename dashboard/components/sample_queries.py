"""'Explore RAGForge with Sample Queries': eight one-click question cards.

Clicking **Try This** writes the question into the page's query input and does nothing else: no retrieval, no generation, no API call.
The write happens in a button ``on_click`` callback. Streamlit runs callbacks BEFORE the script reruns, i.e. before the text area is
instantiated, so assigning ``st.session_state[input_key]`` there is allowed. (Assigning it after the widget exists raises
``StreamlitAPIException``.) The text area is created with ``key=input_key`` and no ``value=``, so the stored text is what it shows.

The card highlight is derived from the input's current text, not from separate state: a card is "selected" exactly while the input
equals its question, so editing the text clears the highlight and the two can never disagree.
"""
from __future__ import annotations

import random
from typing import Sequence

import streamlit as st

from dashboard import config
from dashboard.components.metric_cards import esc


def select_sample(input_key: str, question: str) -> None:
    """Callback: put ``question`` in the input. Pure state assignment."""
    st.session_state[input_key] = question


def select_random_sample(input_key: str, queries: Sequence[config.SampleQuery] = config.SAMPLE_QUERIES) -> None:
    """Callback: pick one of the samples at random (different from the current text when possible)."""
    current = (st.session_state.get(input_key) or "").strip()
    pool = [q for q in queries if q.question != current] or list(queries)
    st.session_state[input_key] = random.choice(pool).question


def selected_key(input_key: str, queries: Sequence[config.SampleQuery] = config.SAMPLE_QUERIES) -> str | None:
    """Key of the sample whose question the input currently holds, if any."""
    current = (st.session_state.get(input_key) or "").strip()
    return next((q.key for q in queries if q.question == current), None)


def render_sample_queries(input_key: str, *, columns: int = 4, queries: Sequence[config.SampleQuery] = config.SAMPLE_QUERIES,
                          ns: str | None = None) -> None:
    """Draw the heading, the card grid and the 'Random Sample' button. ``ns`` namespaces widget keys when a page shows two grids."""
    ns = ns or input_key
    head, rnd = st.columns([4, 1])
    head.markdown("#### Explore RAGForge with Sample Queries")
    head.caption("Pick a question to load it into the input below. Nothing runs until you press the run button yourself.")
    rnd.button("Random sample", key=f"{ns}__random", on_click=select_random_sample, args=(input_key, queries), width="stretch")

    chosen = selected_key(input_key, queries)
    for start in range(0, len(queries), columns):
        row = queries[start:start + columns]
        cols = st.columns(columns)
        for col, q in zip(cols, row):
            is_sel = q.key == chosen
            badge = '<span class="rf-pill rf-pill-purple">Selected</span>' if is_sel else ""
            col.markdown(
                f'<div class="rf-sample{" rf-selected" if is_sel else ""}"><div class="rf-sample-topic">{esc(q.topic)} {badge}</div>'
                f'<div class="rf-sample-q">{esc(q.question)}</div><div class="rf-sample-d">{esc(q.explores)}</div></div>',
                unsafe_allow_html=True)
            col.button("Try This", key=f"{ns}__try_{q.key}", on_click=select_sample, args=(input_key, q.question),
                       type="primary" if is_sel else "secondary", width="stretch")
