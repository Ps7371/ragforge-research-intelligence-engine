"""RAG service adapter: strategy selection, reranking toggle, provider selection, missing keys, empty results, error hygiene."""
from __future__ import annotations

import pytest

from dashboard import config
from dashboard.services import rag_service as rs
from src import hybrid_retrieval as hy
from src import llm_providers as lp
from tests.dashboard.fakes import SENTINEL_KEY, FakeBM25, FakeDense, StubProvider, make_service


# ------------------------------------------------------------------------------------------------------------------ validation
@pytest.mark.parametrize("bad", ["", "   ", None, 5])
def test_empty_or_invalid_query_is_rejected_with_a_friendly_message(bad):
    with pytest.raises(rs.DashboardError) as e:
        make_service().search(bad, "hybrid", 5)
    assert e.value.kind == "input" and "question" in str(e.value).lower()


def test_overlong_query_is_rejected():
    with pytest.raises(rs.DashboardError, match="characters"):
        make_service().search("x" * (rs.MAX_QUERY_CHARS + 1), "hybrid", 5)


@pytest.mark.parametrize("top_k", [0, -1, config.MAX_TOP_K + 1, True, "5", 2.5])
def test_top_k_is_validated(top_k):
    with pytest.raises(rs.DashboardError, match="Top-K"):
        make_service().search("retrieval", "hybrid", top_k)


def test_unknown_strategy_is_rejected():
    with pytest.raises(rs.DashboardError, match="strategy"):
        make_service().search("retrieval", "magic", 5)


# ------------------------------------------------------------------------------------------------------------------ strategies
@pytest.mark.parametrize("strategy, method, kind", [("bm25", "BM25", "bm25"), ("dense", "Dense", "dense"), ("hybrid", "Hybrid RRF", "hybrid")])
def test_each_strategy_calls_its_own_retriever_and_labels_the_score(strategy, method, kind):
    svc = make_service()
    out = svc.search("retrieval augmented generation", strategy, 4)
    assert [h.rank for h in out.hits] == [1, 2, 3, 4] and not out.reranked
    assert {h.method for h in out.hits} == {method} and {h.score_kind for h in out.hits} == {kind}
    bm25, dense = svc.index_obj.bm25, svc.index_obj.dense
    assert (bm25.calls, dense.calls) == {"bm25": (1, 0), "dense": (0, 1), "hybrid": (1, 1)}[strategy]
    assert svc.backend.score_calls == 0  # no reranking unless asked
    assert out.timings_ms["rerank_ms"] == 0.0 and out.timings_ms["retrieval_ms"] >= 0


def test_hybrid_results_come_from_the_real_rrf_fusion_with_k_60():
    out = make_service().search("retrieval", "hybrid", 3)
    top = out.hits[0]
    expected = (1 / (60 + top.bm25_rank) if top.bm25_rank else 0) + (1 / (60 + top.dense_rank) if top.dense_rank else 0)
    assert top.rrf_score == pytest.approx(expected) and hy.DEFAULT_RRF_K == 60


def test_scores_of_different_methods_carry_different_labels():
    svc = make_service()
    labels = {s: svc.search("retrieval", s, 2).hits[0].score_label for s in config.STRATEGIES}
    assert len(set(labels.values())) == 3 and labels["dense"] == "Cosine similarity"


# ------------------------------------------------------------------------------------------------------------------ reranking
def test_reranking_toggle_calls_the_cross_encoder_only_when_enabled():
    svc = make_service()
    off = svc.search("retrieval augmented generation", "hybrid", 5, rerank=False)
    assert svc.backend.score_calls == 0 and not off.reranked and off.candidates == ()
    on = svc.search("retrieval augmented generation", "hybrid", 5, rerank=True, rerank_candidates=10)
    assert svc.backend.score_calls >= 1 and on.reranked
    assert {h.score_kind for h in on.hits} == {"cross_encoder"} and all(h.method == "Hybrid RRF + reranker" for h in on.hits)
    assert len(on.candidates) == 10  # the reranker received exactly the requested pool
    assert all(h.hybrid_rank is not None for h in on.hits)
    assert on.timings_ms["rerank_ms"] >= 0
    scores = [h.rerank_score for h in on.hits]
    assert scores == sorted(scores, reverse=True)  # ordered by the cross-encoder, not by RRF


def test_rerank_works_on_top_of_any_first_stage_strategy():
    for s in config.STRATEGIES:
        out = make_service().search("retrieval", s, 3, rerank=True, rerank_candidates=8)
        assert out.reranked and len(out.hits) == 3 and out.hits[0].method.endswith("+ reranker")


def test_rank_change_reports_movement():
    out = make_service().search("retrieval", "hybrid", 5, rerank=True, rerank_candidates=12)
    assert all(h.rank_change == h.hybrid_rank - h.rank for h in out.hits)


def test_overlength_pairs_fall_back_to_truncation_with_a_note():
    calls = []

    class Fake:
        def rerank_detailed(self, q, cands, top_k):
            raise AssertionError  # replaced below

    from src import reranker as rk

    real = make_service()
    inner = real._reranker_provider("error")

    class Flaky:
        def rerank_detailed(self, q, cands, top_k, **kw):
            calls.append("error")
            raise rk.OverlengthError("too long")

    def provider(overlength):
        return Flaky() if overlength == "error" else inner

    real._reranker_provider = provider
    out = real.search("retrieval", "hybrid", 3, rerank=True, rerank_candidates=6)
    assert calls == ["error"] and any("truncated" in n for n in out.notes) and len(out.hits) == 3


def test_reranker_failure_is_a_friendly_error():
    from src import reranker as rk

    svc = make_service()

    class Broken:
        def rerank_detailed(self, *a, **k):
            raise rk.RerankerModelError("secret-path C:/models/x not found")

    svc._reranker_provider = lambda overlength: Broken()
    with pytest.raises(rs.DashboardError) as e:
        svc.search("retrieval", "hybrid", 3, rerank=True)
    assert e.value.kind == "model" and "secret-path" not in str(e.value)


# ------------------------------------------------------------------------------------------------------------------ empty results
def test_empty_retrieval_returns_an_empty_outcome_not_an_error():
    out = make_service().search("nomatch zzz", "bm25", 5)
    assert out.empty and out.hits == () and any("No passages" in n for n in out.notes)


def test_empty_index_gives_empty_outcome():
    svc = make_service(index=hy.HybridIndex(FakeBM25([]), FakeDense([])))
    assert svc.search("retrieval", "hybrid", 5).empty


# ------------------------------------------------------------------------------------------------------------------ compare / demo
def test_compare_runs_all_three_methods_with_separate_latency():
    out = make_service().compare("retrieval augmented generation", 4)
    assert set(out.results) == set(config.STRATEGIES) and set(out.latency_ms) == set(config.STRATEGIES)
    assert all(len(v) == 4 for v in out.results.values()) and out.rrf_k == 60


def test_overlap_helper_counts_shared_items():
    out = make_service().compare("retrieval", 6)
    ov = rs.overlap(out.results, "chunk_id")
    assert set(ov) == {("bm25", "dense"), ("bm25", "hybrid"), ("dense", "hybrid")}
    assert all(0 <= v["jaccard"] <= 1 for v in ov.values())
    docs = rs.overlap(out.results, "doc_id")
    assert docs[("bm25", "hybrid")]["shared"] >= 1


def test_rerank_demo_returns_candidates_and_reordered_top_k():
    d = make_service().rerank_demo("retrieval", 10, 5)
    assert len(d.candidates) == 10 and len(d.reranked) == 5 and d.timings_ms["rerank_ms"] >= 0
    assert [h.rank for h in d.reranked] == [1, 2, 3, 4, 5]
    with pytest.raises(rs.DashboardError):
        make_service().rerank_demo("retrieval", 3, 5)  # pool smaller than top-k


# ------------------------------------------------------------------------------------------------------------------ providers / keys
def test_missing_api_key_blocks_generation_before_any_retrieval_or_call():
    svc = make_service(env={})
    with pytest.raises(rs.DashboardError) as e:
        svc.generate("retrieval", "hybrid", 3, rerank=False, provider="groq")
    assert e.value.kind == "config" and "GROQ_API_KEY" in str(e.value)
    assert svc.provider.requests == [] and svc.index_obj.bm25.calls == 0  # nothing ran


def test_placeholder_key_is_treated_as_not_configured():
    svc = make_service(env={"GROQ_API_KEY": "your-key-here"})
    assert not svc.provider_states()["groq"].available


def test_provider_states_reflect_the_environment_per_provider():
    st = make_service(env={"GEMINI_API_KEY": SENTINEL_KEY}).provider_states()
    assert st["gemini"].available and not st["groq"].available
    assert SENTINEL_KEY not in st["gemini"].detail and SENTINEL_KEY not in st["groq"].detail  # never echoes a key


def test_component_status_without_embedding_files_marks_every_search_method_unavailable(monkeypatch, tmp_path):
    """The dashboard searches through one shared index that loads the embeddings, so BM25 must not read 'available' without them."""
    monkeypatch.setattr(config, "EMBEDDINGS_DIR", tmp_path)
    rows = {c.key: c for c in make_service(env={}).component_status()}
    assert not rows["bm25"].available and "embedding files" in rows["bm25"].detail
    assert not rows["dense"].available and not rows["hybrid"].available


def test_component_status_never_reports_an_unconfigured_provider_as_available():
    rows = {c.key: c for c in make_service(env={}).component_status()}
    assert not rows["groq"].available and not rows["gemini"].available
    assert {"bm25", "dense", "hybrid", "reranker"} <= set(rows)


def test_unknown_provider_rejected():
    with pytest.raises(rs.DashboardError, match="provider"):
        make_service().generate("retrieval", "hybrid", 3, rerank=False, provider="openai")


# ------------------------------------------------------------------------------------------------------------------ generation
def test_generate_makes_exactly_one_provider_call_and_matches_evidence_to_context():
    svc = make_service()
    out = svc.generate("How does reranking work?", "hybrid", 3, rerank=True, provider="groq", rerank_candidates=8)
    assert len(svc.provider.requests) == 1
    assert out.result.status == "answered" and out.result.cited_labels == ("S1", "S2")
    assert out.search.hits and out.result.sources
    assert {s.chunk_id for s in out.result.sources} <= {h.chunk_id for h in out.search.hits} | {h.chunk_id for h in out.search.candidates}
    assert set(out.timings_ms) == {"retrieval_ms", "rerank_ms", "generation_ms", "generation_total_ms"}
    assert out.timings_ms["generation_ms"] == pytest.approx(250.0)  # the provider-reported call latency, kept apart from retrieval
    assert out.provider == "groq" and svc.index_obj.bm25.calls == 1  # retrieval ran once; the generator did not search again


def test_llm_model_for_another_provider_is_not_sent_to_the_selected_provider():
    """LLM_MODEL=<groq model> with LLM_PROVIDER=groq must not be sent to Gemini (that produced an HTTP 404 in the UI)."""
    env = {"GEMINI_API_KEY": SENTINEL_KEY, "LLM_PROVIDER": "groq", "LLM_MODEL": "openai/gpt-oss-20b"}
    svc = make_service(env=env)
    svc.generate("How does reranking work?", "hybrid", 3, rerank=False, provider="gemini")
    assert svc.provider.requests[0].model == lp.DEFAULT_MODELS["gemini"]


def test_llm_model_is_still_honoured_for_its_own_provider():
    env = {"GROQ_API_KEY": SENTINEL_KEY, "LLM_PROVIDER": "groq", "LLM_MODEL": "my-custom-model"}
    svc = make_service(env=env)
    svc.generate("How does reranking work?", "hybrid", 3, rerank=False, provider="groq")
    assert svc.provider.requests[0].model == "my-custom-model"


def test_generation_uses_the_stored_retrieval_not_a_second_search():
    svc = make_service()
    svc.generate("How does reranking work?", "bm25", 3, rerank=False, provider="groq")
    assert svc.index_obj.bm25.calls == 1 and svc.index_obj.dense.calls == 0  # BM25 was honoured; nothing searched twice


def test_bibliography_chunks_are_filtered_from_the_context():
    svc = make_service()
    out = svc.generate("How does reranking work?", "bm25", 5, rerank=False, provider="groq")
    assert out.result.filter_applied
    assert all(not s.chunk_text.startswith("[") for s in out.result.sources)


def test_empty_retrieval_does_not_call_the_provider():
    svc = make_service()
    with pytest.raises(rs.DashboardError, match="No passages"):
        svc.generate("nomatch zzz", "bm25", 3, rerank=False, provider="groq")
    assert svc.provider.requests == []


@pytest.mark.parametrize("error, fragment", [
    (lp.ProviderAuthError("Invalid key " + SENTINEL_KEY), "rejected the API key"),
    (lp.ProviderRateLimitError("quota " + SENTINEL_KEY), "rate limit"),
    (lp.ProviderTimeoutError("slow " + SENTINEL_KEY), "timeout"),
    (lp.ProviderServerError("boom " + SENTINEL_KEY), "error"),
])
def test_provider_failures_become_safe_messages_without_the_key(error, fragment):
    svc = make_service(provider=StubProvider(error=error))
    svc._provider_factory = lambda name, e=None: svc.provider
    with pytest.raises(rs.DashboardError) as e:
        svc.generate("How does reranking work?", "hybrid", 3, rerank=False, provider="groq")
    assert fragment in str(e.value) and SENTINEL_KEY not in str(e.value) and e.value.kind == "provider"


def test_index_load_failure_is_a_friendly_error():
    svc = make_service()

    def boom():
        raise FileNotFoundError("C:/private/path/chunks.jsonl")

    svc._index_provider = boom
    with pytest.raises(rs.DashboardError) as e:
        svc.search("retrieval", "hybrid", 3)
    assert e.value.kind == "data" and "private" not in str(e.value) and "Traceback" not in str(e.value)


def test_friendly_provider_error_never_includes_exception_text():
    assert "secret" not in rs.friendly_provider_error(RuntimeError("secret"))
    assert "secret" not in rs.friendly_provider_error(lp.ProviderAPIError("secret"))


def test_dashboard_never_prints_or_stores_keys_in_outcomes():
    svc = make_service()
    out = svc.generate("How does reranking work?", "hybrid", 3, rerank=False, provider="groq")
    assert SENTINEL_KEY not in repr(out.result.to_dict(include_prompt=True))


def test_log_formatter_redacts_key_values(monkeypatch, tmp_path):
    import logging

    monkeypatch.setenv("GROQ_API_KEY", SENTINEL_KEY)
    rec = logging.LogRecord("ragforge", logging.ERROR, __file__, 1, "failed: %s", (SENTINEL_KEY,), None)
    out = rs._RedactingFormatter("%(message)s").format(rec)
    assert SENTINEL_KEY not in out and "***" in out
    assert rs.redact("x " + SENTINEL_KEY, {"GROQ_API_KEY": SENTINEL_KEY}) == "x ***"
    assert rs.redact("short", {"GROQ_API_KEY": "abc"}) == "short"  # trivial values are not treated as secrets


def test_logger_file_handler_uses_the_redacting_formatter():
    rs._setup_logging()
    assert any(isinstance(h.formatter, rs._RedactingFormatter) or isinstance(h, __import__("logging").NullHandler) for h in rs.log.handlers)
