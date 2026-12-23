"""Streamlit caching and session-state helpers.

Caching rules
  * ``RagService`` (and through it the BM25 index, the embedding matrix and both models) lives in ``st.cache_resource``: built once per
    server process, shared by every session, never rebuilt on a rerun. The ``src`` retrievers additionally invalidate their own caches
    when the underlying files change on disk.
  * The corpus view, benchmark results and project facts are keyed on the (mtime, size) of the files they read, so replacing a file
    changes the cache key and the next run re-reads it.
  * Session state holds only small things: widget values, the last result object and a short history. Index objects never go there.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import streamlit as st

from dashboard import config
from dashboard.services import evaluation_service as ev
from dashboard.services import knowledge_service as ks
from dashboard.services.rag_service import RagService

HISTORY_KEY = "assistant_history"
HISTORY_LIMIT = 10
DUPLICATE_WINDOW_S = 3.0


def file_signature(*paths: Path) -> tuple:
    out = []
    for p in paths:
        try:
            s = Path(p).stat()
            out.append((str(p), s.st_mtime_ns, s.st_size))
        except OSError:
            out.append((str(p), None, None))
    return tuple(out)


@st.cache_resource(show_spinner=False)
def _service() -> RagService:
    return RagService()


def get_rag_service() -> RagService:
    return _service()


def reload_service() -> None:
    """Drop the cached service (re-reads .env and re-checks component availability on the next use)."""
    _service.clear()


@st.cache_resource(show_spinner="Loading the research corpus...")
def _knowledge(_sig: tuple) -> ks.KnowledgeBase:
    return ks.load_knowledge()


def get_knowledge() -> ks.KnowledgeBase:
    return _knowledge(file_signature(config.CHUNKS_PATH, config.PAPERS_METADATA_PATH))


@st.cache_data(show_spinner=False)
def _benchmark(_sig: tuple) -> ev.BenchmarkData:
    return ev.load_benchmark()


def get_benchmark() -> ev.BenchmarkData:
    return _benchmark(file_signature(config.AGGREGATE_METRICS_PATH, config.FINAL_METRICS_PATH, config.FINAL_VERIFICATION_PATH,
                                     config.LOCKED_MANIFEST_PATH))


@st.cache_data(show_spinner=False)
def _facts(_sig: tuple) -> dict[str, Any]:
    return ks.load_project_facts()


def get_project_facts() -> dict[str, Any]:
    return _facts(file_signature(config.EMBEDDING_MANIFEST_PATH, config.LOCKED_MANIFEST_PATH,
                                 config.ROOT / "data" / "processed" / "chunking_report.json"))


@st.cache_data(show_spinner=False)
def _tests(_sig: tuple) -> int | None:
    return ev.project_test_count()


def get_recorded_test_count() -> int | None:
    return _tests(file_signature(config.ROOT / "docs" / "final_project_report.md"))


# --------------------------------------------------------------------------------------------------------------------------- #
# Session helpers
# --------------------------------------------------------------------------------------------------------------------------- #
def is_duplicate_request(signature: tuple, last: tuple | None, last_time: float | None, now: float, window: float = DUPLICATE_WINDOW_S) -> bool:
    """True when the same request was just started: a double click, or a Streamlit rerun replaying a click, must not call the API twice."""
    return last is not None and last == signature and last_time is not None and (now - last_time) < window


def claim_request(key: str, signature: tuple, clock: Callable[[], float] = time.monotonic) -> bool:
    """Register a request in session state; returns False if it duplicates one started within the last few seconds."""
    now = clock()
    last = st.session_state.get(f"{key}__last")
    if last and is_duplicate_request(signature, last[0], last[1], now):
        return False
    st.session_state[f"{key}__last"] = (signature, now)
    return True


def push_history(entry: dict[str, Any]) -> None:
    hist = list(st.session_state.get(HISTORY_KEY, []))
    hist.insert(0, entry)
    st.session_state[HISTORY_KEY] = hist[:HISTORY_LIMIT]
