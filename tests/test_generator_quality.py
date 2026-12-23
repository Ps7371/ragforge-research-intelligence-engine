"""Phase 10B generator tests: bibliography filtering in the pipeline, rate-limit handling and pacing, claim checks,
new configuration and CLI options. Everything is mocked: no API call, no key, no retrieval model."""

import json
from pathlib import Path
from types import SimpleNamespace

import groq
import pytest

from src import context_quality as cq
from src import generator as gen
from src import llm_providers as lp
from src import rag_prompt as rp

FIX = {f["chunk_id"][:18]: f for f in json.loads((Path(__file__).parent / "fixtures" / "bibliography_samples.json").read_text(encoding="utf-8"))}
REF_A = FIX["2610.29722v1-c0034"]  # reference lists that polluted the Phase 10 RAG answer
REF_B = FIX["2610.29722v1-c0036"]
Q = "What is retrieval augmented generation?"


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for name in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_PROVIDER", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)

    def boom(*a, **k):
        raise AssertionError("a real SDK client was constructed in a unit test")

    monkeypatch.setattr(groq, "Groq", boom)


def real(i, text=None, **kw):
    base = dict(rank=i, chunk_id=f"2401.0000{i}v1-c000{i}-abcd123{i}", doc_id=f"2401.0000{i}", title=f"Paper {i}", category="RAG",
                chunk_index=i, page_start=i, page_end=i, rerank_score=10.0 - i, hybrid_rank=20 + i, rrf_score=0.03,
                chunk_text=text or f"Chunk {i} explains that retrieval augments generation with external documents. " * 6)
    base.update(kw)
    return SimpleNamespace(**base)


def bib(i, fixture):
    return real(i, fixture["chunk_text"], chunk_id=fixture["chunk_id"], doc_id="2610.29722", title="Compositionality")


class Retriever:
    def __init__(self, chunks):
        self.chunks, self.calls = chunks, []

    def __call__(self, query, top_k, candidates):
        self.calls.append((query, top_k, candidates))
        return self.chunks[:top_k]


def reply(text="RAG retrieves documents and conditions generation on them [S1]. Chunk two says the same [S2].", **kw):
    d = dict(text=text, provider="fake", model="m", finish_reason="stop", truncated=False, prompt_tokens=900, completion_tokens=50,
             total_tokens=950, reasoning_tokens=None, latency_s=1.5, request_id="r")
    d.update(kw)
    return lp.LLMResponse(**d)


class Provider:
    name = "fake"

    def __init__(self, *outcomes):
        self.outcomes, self.requests = list(outcomes) or [reply()], []

    def generate(self, request):
        self.requests.append(request)
        out = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(out, BaseException):
            raise out
        return out


class Clock:
    def __init__(self):
        self.now, self.sleeps = 500.0, []

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s


def make(provider=None, chunks=None, clock=None, **cfg):
    clock = clock or Clock()
    g = gen.Generator(gen.GeneratorConfig(**cfg), provider=provider or Provider(), retriever=Retriever(chunks or [real(i) for i in range(1, 9)]),
                      detector=cq.BibliographyDetector(), sleep=clock.sleep, clock=clock)
    g.clock = clock
    return g


# --------------------------------------------------------------------------- #
# Bibliography filter inside the pipeline
# --------------------------------------------------------------------------- #
def polluted_pool():
    """The Phase 10 failure: two reference-list chunks at reranked ranks 3 and 4."""
    return [real(1), real(2), bib(3, REF_A), bib(4, REF_B), real(5), real(6), real(7), real(8)]


def test_reference_chunks_are_removed_from_the_context_and_replaced_by_the_next_real_content():
    provider = Provider()
    g = make(provider, polluted_pool())
    r = g.answer(Q)
    ids = [s.chunk_id for s in r.sources]
    assert len(ids) == 5 and REF_A["chunk_id"] not in ids and REF_B["chunk_id"] not in ids
    assert [s.rerank_rank for s in r.sources] == [1, 2, 5, 6, 7]  # rank order kept; ranks 3-4 gave way to 6-7
    assert [s.label for s in r.sources] == ["S1", "S2", "S3", "S4", "S5"]  # labels are renumbered, still S1..Sn
    assert REF_A["chunk_text"].strip()[:60] not in provider.requests[0].user  # never sent to the model
    assert [d.chunk_id for d in r.filtered_chunks] == [REF_A["chunk_id"], REF_B["chunk_id"]]
    assert [d.rank for d in r.filtered_chunks] == [3, 4] and all(d.reason == "strong_text_evidence" for d in r.filtered_chunks)
    assert r.context_before_filter == tuple(c.chunk_id for c in polluted_pool()[:5])  # what an unfiltered run would have sent
    assert r.filter_applied and r.filter_skipped_reason is None


def test_the_retriever_is_asked_for_a_pool_larger_than_the_context_so_removals_can_be_backfilled():
    g = make(chunks=polluted_pool())
    g.answer(Q)
    assert g._retriever.calls == [(Q, 15, 20)]
    g = make(chunks=polluted_pool(), context_pool=9)
    g.answer(Q)
    assert g._retriever.calls == [(Q, 9, 20)]
    g = make(chunks=polluted_pool(), bibliography_filter=False)
    g.answer(Q)
    assert g._retriever.calls == [(Q, 5, 20)]  # no filter: no overfetch


def test_with_the_filter_off_the_references_stay_and_nothing_is_reported_removed():
    r = make(chunks=polluted_pool(), bibliography_filter=False).answer(Q)
    assert REF_A["chunk_id"] in [s.chunk_id for s in r.sources] and r.filtered_chunks == ()
    assert not r.filter_applied and r.filter_skipped_reason == "disabled"


def test_questions_about_references_keep_the_reference_chunks():
    r = make(chunks=polluted_pool()).answer("Which papers does the RAG compositionality paper cite in its references?")
    assert REF_A["chunk_id"] in [s.chunk_id for s in r.sources]
    assert r.filter_skipped_reason == "query_asks_for_references" and r.filtered_chunks == ()


def test_legitimate_content_is_not_removed_even_when_full_of_years_and_venues():
    pool = [real(1, FIX["2504.03524v2-c0005"]["chunk_text"], chunk_id="related-work"), real(2, FIX["2402.11035v3-c0002"]["chunk_text"], chunk_id="intro"),
            real(3, FIX["2312.03815v2-c0008"]["chunk_text"], chunk_id="urls"), real(4, FIX["1908.04211v4-c0004"]["chunk_text"], chunk_id="maths"),
            real(5, FIX["2107.02192v3-c0025"]["chunk_text"], chunk_id="table")]
    r = make(chunks=pool).answer(Q)
    assert [s.chunk_id for s in r.sources] == ["related-work", "intro", "urls", "maths", "table"] and r.filtered_chunks == ()


def test_when_the_pool_holds_only_reference_lists_no_api_call_is_made():
    provider = Provider()
    r = make(provider, [bib(1, REF_A), bib(2, REF_B)]).answer(Q)
    assert r.status == "no_context" and r.answer == gen.ONLY_BIBLIOGRAPHY_ANSWER and r.sources == ()
    assert provider.requests == [] and len(r.filtered_chunks) == 2 and r.usage == {"api_called": False}


def test_fewer_real_chunks_than_requested_means_a_smaller_context_not_references():
    r = make(chunks=[real(1), bib(2, REF_A), bib(3, REF_B)]).answer(Q)
    assert [s.chunk_id for s in r.sources] == [real(1).chunk_id] and len(r.filtered_chunks) == 2


def test_prepare_exposes_the_before_and_after_context_for_a_dry_run():
    p = make(chunks=polluted_pool()).prepare(Q)
    assert [getattr(c, "chunk_id") for c in p.before_filter] == [c.chunk_id for c in polluted_pool()[:5]]
    assert len(p.selection.removed) == 2 and len(p.context.sources) == 5 and p.status == "ready"


def test_filter_threshold_comes_from_the_configuration(monkeypatch):
    seen = []
    monkeypatch.setattr(cq, "get_default_detector", lambda *a, **k: seen.append(k.get("threshold")) or cq.BibliographyDetector(threshold=k["threshold"]))
    g = gen.Generator(gen.GeneratorConfig(bibliography_threshold=0.7), provider=Provider(), retriever=Retriever(polluted_pool()))
    g.answer(Q)
    assert seen == [0.7]


def test_result_serialisation_includes_the_filter_report():
    r = make(chunks=polluted_pool()).answer(Q)
    d = json.loads(json.dumps(r.to_dict()))
    bf = d["bibliography_filter"]
    assert bf["applied"] and len(bf["removed"]) == 2 and len(bf["context_before_filter"]) == 5
    assert bf["removed"][0]["chunk_id"] == REF_A["chunk_id"] and bf["removed"][0]["assessment"]["is_bibliography"]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_new_defaults_and_environment_variables():
    c = gen.GeneratorConfig()
    assert (c.bibliography_filter, c.bibliography_threshold, c.context_pool, c.effective_pool) == (True, 0.55, None, 15)
    assert (c.max_retries, c.max_retry_wait_s, c.min_request_interval_s, c.tokens_per_minute) == (3, 60.0, 0.0, None)
    assert gen.GeneratorConfig(context_chunks=2).effective_pool == 6 and gen.GeneratorConfig(rerank_candidates=8).effective_pool == 8
    e = gen.GeneratorConfig.from_env({"LLM_BIBLIOGRAPHY_FILTER": "off", "LLM_BIBLIOGRAPHY_THRESHOLD": "0.7", "LLM_CONTEXT_POOL": "12",
                                      "LLM_MAX_RETRY_WAIT_SECONDS": "30", "LLM_MIN_REQUEST_INTERVAL_SECONDS": "2.5", "LLM_TOKENS_PER_MINUTE": "8000"})
    assert (e.bibliography_filter, e.bibliography_threshold, e.context_pool, e.effective_pool) == (False, 0.7, 12, 12)
    assert (e.max_retry_wait_s, e.min_request_interval_s, e.tokens_per_minute) == (30.0, 2.5, 8000)
    assert gen.GeneratorConfig.from_env({}, bibliography_filter=True, tokens_per_minute=100).tokens_per_minute == 100
    for raw in ("1", "true", "YES", "on"):
        assert gen.GeneratorConfig.from_env({"LLM_BIBLIOGRAPHY_FILTER": raw}).bibliography_filter is True


@pytest.mark.parametrize("env", [{"LLM_BIBLIOGRAPHY_FILTER": "maybe"}, {"LLM_BIBLIOGRAPHY_THRESHOLD": "high"}, {"LLM_CONTEXT_POOL": "x"},
                                 {"LLM_TOKENS_PER_MINUTE": "1.5"}])
def test_invalid_new_environment_values(env):
    with pytest.raises(lp.ProviderConfigError, match="LLM_"):
        gen.GeneratorConfig.from_env(env)


@pytest.mark.parametrize("kw", [{"bibliography_threshold": 0}, {"bibliography_threshold": 1.2}, {"bibliography_threshold": float("nan")},
                                {"bibliography_filter": "yes"}, {"context_pool": 3}, {"context_pool": 60}, {"context_pool": 0},
                                {"max_retry_wait_s": -1}, {"min_request_interval_s": -1}, {"min_request_interval_s": float("inf")},
                                {"tokens_per_minute": 0}, {"tokens_per_minute": True}, {"max_retries": 9}])
def test_invalid_new_settings_are_rejected(kw):
    with pytest.raises(lp.ProviderConfigError):
        gen.GeneratorConfig(**kw)


# --------------------------------------------------------------------------- #
# Rate limits: honouring Retry-After, giving up on long waits, pacing
# --------------------------------------------------------------------------- #
def test_a_rate_limit_is_waited_out_for_as_long_as_the_service_asked():
    provider = Provider(lp.ProviderRateLimitError("429", retry_after=7.5), reply())
    g = make(provider)
    r = g.answer(Q)
    assert g.clock.sleeps == [7.5] and r.timings["attempts"] == 2 and r.timings["retry_wait_s"] == 7.5 and r.status == "answered"


def test_the_backoff_is_used_when_it_is_longer_than_the_hint_or_there_is_no_hint():
    provider = Provider(lp.ProviderRateLimitError("429", retry_after=0.1), lp.ProviderRateLimitError("429"), reply())
    g = make(provider)
    g.answer(Q)
    assert g.clock.sleeps == [1.0, 2.0]


def test_a_wait_longer_than_the_limit_is_not_slept_through():
    provider = Provider(lp.ProviderRateLimitError("daily token quota used up", retry_after=3600.0), reply())
    g = make(provider, max_retry_wait_s=60)
    with pytest.raises(lp.ProviderRateLimitError, match="daily token quota"):
        g.answer(Q)
    assert g.clock.sleeps == [] and len(provider.requests) == 1
    g = make(Provider(lp.ProviderRateLimitError("x", retry_after=90.0), reply()), max_retry_wait_s=120)
    assert g.answer(Q).status == "answered" and g.clock.sleeps == [90.0]  # raising the limit allows the long wait


def test_rate_limit_retries_are_still_bounded():
    provider = Provider(lp.ProviderRateLimitError("429", retry_after=2.0))
    g = make(provider, max_retries=2)
    with pytest.raises(lp.ProviderRateLimitError):
        g.answer(Q)
    assert len(provider.requests) == 3 and g.clock.sleeps == [2.0, 2.0]


def test_pacing_spaces_consecutive_questions_by_the_minimum_interval():
    g = make(min_request_interval_s=10.0)
    first = g.answer(Q)
    g.clock.now += 3.0
    second = g.answer("How do transformer models use self-attention?")
    assert first.timings["paced_wait_s"] == 0.0 and second.timings["paced_wait_s"] == pytest.approx(7.0)
    assert g.clock.sleeps == [pytest.approx(7.0)]


def test_token_pacing_waits_for_the_window_and_uses_reported_usage():
    g = make(tokens_per_minute=3000, max_output_tokens=500)  # a call is estimated at about 2,200 tokens (prompt + 500)
    first = g.answer(Q)
    assert first.timings["paced_wait_s"] == 0.0  # empty window: goes straight away
    g.clock.now += 20.0
    second = g.answer(Q)  # the first call's REAL usage (950 tokens) is what sits in the window, not its estimate
    assert 3000 - 950 < second.usage["estimated_prompt_tokens"] + 500  # so 950 + ~2,200 does not fit ...
    assert second.timings["paced_wait_s"] == pytest.approx(40.0)  # ... and it waits for the first call to leave the minute


def test_every_retry_attempt_is_paced_too():
    provider = Provider(lp.ProviderServerError("503"), reply())
    g = make(provider, min_request_interval_s=5.0)
    r = g.answer(Q)
    assert r.timings["attempts"] == 2 and r.timings["retry_wait_s"] == 1.0
    assert r.timings["paced_wait_s"] == pytest.approx(4.0)  # 5 s between starts minus the 1 s retry wait


def test_pacing_is_off_by_default_and_costs_nothing():
    g = make()
    r = g.answer(Q)
    assert r.timings["paced_wait_s"] == 0.0 and r.timings["retry_wait_s"] == 0.0 and g.clock.sleeps == []


def test_call_with_retries_returns_a_complete_outcome():
    provider = Provider(lp.ProviderTimeoutError("t"), reply())
    clock = Clock()
    out = gen.call_with_retries(provider, lp.LLMRequest("s", "u", "m", 0.0, 10, 5), 3, sleep=clock.sleep)
    assert (out.attempts, out.retry_wait_s, out.paced_wait_s) == (2, 1.0, 0.0) and out.response.text.startswith("RAG")


# --------------------------------------------------------------------------- #
# Citation quality in the generator result
# --------------------------------------------------------------------------- #
def test_an_answer_cited_to_the_wrong_source_is_flagged_and_the_better_source_named():
    chunks = [real(1, "Attention lets each token weigh every other token in the sequence when computing its representation, " * 3),
              real(2, "Retrieval-augmented generation combines a retriever with a language model; the retriever fetches relevant "
                      "documents and the generator conditions on them to produce the answer. " * 2)]
    text = "RAG combines a retriever with a language model, which fetches relevant documents for the generator [S1]."
    r = make(Provider(reply(text)), chunks).answer(Q)
    (c,) = r.flagged_claims
    assert c.status == "weak_support" and c.better_label == "S2" and r.cited_labels == ("S1",)
    assert any("match an uncited source much better" in w and "S2" in w for w in r.warnings)
    assert any("weak lexical support" in w for w in r.warnings)


def test_supported_answers_produce_no_claim_warnings_and_sources_need_not_all_be_cited():
    chunks = [real(1, "Retrieval-augmented generation combines a retriever with a language model; the retriever fetches relevant "
                      "documents and the generator conditions on them to produce the answer. " * 2)] + [real(i) for i in range(2, 6)]
    text = "RAG combines a retriever with a language model, which fetches relevant documents for the generator [S1]."
    r = make(Provider(reply(text)), chunks).answer(Q)
    assert r.warnings == () and r.flagged_claims == () and r.cited_labels == ("S1",) and len(r.uncited_sources) == 4


def test_uncited_substantive_sentences_and_invalid_labels_are_reported():
    chunks = [real(1, "Retrieval-augmented generation combines a retriever with a language model; the retriever fetches relevant "
                      "documents and the generator conditions on them to produce the answer. " * 2)]
    text = ("RAG combines a retriever with a language model, which fetches relevant documents for the generator [S1]. "
            "The retriever fetches relevant documents that the generator conditions on to produce answers. "
            "It also reaches state of the art on every benchmark ever published by anyone [S4].")
    r = make(Provider(reply(text)), chunks).answer(Q)
    assert [c.status for c in r.claim_checks] == ["supported", "uncited", "invalid_citation"]
    assert r.invalid_citations == ("S4",)
    assert any("carry no citation" in w for w in r.warnings) and any("not in the context: S4" in w for w in r.warnings)


def test_an_abstention_is_not_claim_checked():
    r = make(Provider(reply(rp.NO_ANSWER_SENTENCE + " The sources only describe tokenizers."))).answer(Q)
    assert r.status == "abstained" and r.claim_checks == () and r.warnings == ()


def test_claim_checks_are_in_the_serialised_result():
    chunks = [real(1, "Attention lets each token weigh every other token in the sequence when computing its representation. " * 3)]
    r = make(Provider(reply("RAG combines a retriever with a language model, which fetches relevant documents for the generator [S1].")), chunks).answer(Q)
    d = json.loads(json.dumps(r.to_dict()))
    assert d["claim_checks"][0]["status"] == "weak_support" and d["claim_checks"][0]["labels"] == ["S1"]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
@pytest.fixture
def cli(monkeypatch):
    state = SimpleNamespace(retr=Retriever(polluted_pool()), provider=Provider())
    monkeypatch.setattr(gen, "_default_retriever", lambda q, k, c: state.retr(q, k, c))
    monkeypatch.setattr(lp, "create_provider", lambda name, env=None, **kw: state.provider)
    monkeypatch.setattr(cq, "get_default_detector", lambda *a, **k: cq.BibliographyDetector(threshold=k.get("threshold", 0.55)))
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    return state


def test_cli_shows_the_filter_report_and_sends_the_filtered_context(cli, capsys):
    assert gen.main([Q]) == 0
    out = capsys.readouterr().out
    assert "Bibliography filter: 2 chunk(s) removed" in out and "removed rerank #3" in out and "context before:" in out
    assert REF_A["chunk_id"] not in cli.provider.requests[0].user


def test_cli_dry_run_reports_before_and_after_without_calling_the_api(cli, capsys, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    assert gen.main([Q, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "removed rerank #4" in out and "context after:" in out and cli.provider.requests == []


def test_cli_option_flags(cli, capsys):
    assert gen.main([Q, "--no-bibliography-filter", "--min-interval", "0", "--max-retry-wait", "5", "--tokens-per-minute", "9000",
                     "--context-pool", "8", "--bibliography-threshold", "0.6"]) == 0
    out = capsys.readouterr().out
    assert "not applied (disabled)" in out and cli.retr.calls[-1] == (Q, 5, 20) and REF_A["chunk_id"] in cli.provider.requests[0].user
    assert gen.main([Q, "--context-pool", "8"]) == 0
    assert cli.retr.calls[-1] == (Q, 8, 20)
    with pytest.raises(SystemExit):
        gen.main([Q, "--bibliography-filter", "--no-bibliography-filter"])


def test_cli_json_has_filter_and_claim_sections(cli, capsys):
    assert gen.main([Q, "--json"]) == 0
    d = json.loads(capsys.readouterr().out)[Q]
    assert len(d["bibliography_filter"]["removed"]) == 2 and "claim_checks" in d and d["timings"]["paced_wait_s"] == 0.0


def test_cli_rate_limit_that_cannot_be_waited_out_exits_4(cli, capsys):
    cli.provider = Provider(lp.ProviderRateLimitError("tokens per day exhausted", retry_after=7200.0))
    assert gen.main([Q]) == 4 and "ProviderRateLimitError" in capsys.readouterr().err
