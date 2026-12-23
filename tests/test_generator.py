"""Tests for src/generator.py. A fake retriever and fake providers/SDK clients stand in for everything external:
no API call, no key, no tokens, and no retrieval models are needed."""

import json
from types import SimpleNamespace

import groq
import pytest

from src import context_quality as cq
from src import dense_retrieval as dr
from src import generator as gen
from src import llm_providers as lp
from src import rag_prompt as rp

KEY_VARS = ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_PROVIDER", "LLM_MODEL", "LLM_TEMPERATURE",
            "LLM_MAX_OUTPUT_TOKENS", "LLM_CONTEXT_CHUNKS", "LLM_CONTEXT_TOKEN_BUDGET", "LLM_RERANK_CANDIDATES",
            "LLM_TIMEOUT_SECONDS", "LLM_MAX_RETRIES", "GEMINI_THINKING_BUDGET")


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """Nothing from the developer's environment or .env may reach these tests, and no real SDK client may be built."""
    for name in KEY_VARS:
        monkeypatch.delenv(name, raising=False)
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)

    def boom(*a, **k):
        raise AssertionError("a real SDK client was constructed in a unit test")

    monkeypatch.setattr(groq, "Groq", boom)
    from google import genai
    monkeypatch.setattr(genai, "Client", boom)


def chunk(i, text=None, **kw):
    base = dict(rank=i, chunk_id=f"2401.0000{i}v1-c000{i}-abcd123{i}", doc_id=f"2401.0000{i}",
                chunk_text=text if text is not None else f"Chunk {i} says that retrieval augments generation. " * 6,
                title=f"Paper {i}", category="RAG", chunk_index=i, page_start=i, page_end=i + 1,
                rerank_score=10.0 - i, hybrid_rank=20 + i, rrf_score=0.03)
    base.update(kw)
    return SimpleNamespace(**base)


POOL = [chunk(i) for i in range(1, 8)]


class FakeRetriever:
    def __init__(self, chunks=POOL):
        self.chunks, self.calls = chunks, []

    def __call__(self, query, top_k, candidates):
        self.calls.append((query, top_k, candidates))
        return self.chunks[:top_k]


def reply(text="Retrieval augments generation [S1]. Another paper says so too [S2].", **kw):
    d = dict(text=text, provider="fake", model="fake-model-v2", finish_reason="stop", truncated=False, prompt_tokens=1500,
             completion_tokens=40, total_tokens=1540, reasoning_tokens=None, latency_s=0.8, request_id="req-1")
    d.update(kw)
    return lp.LLMResponse(**d)


class FakeProvider:
    name = "fake"

    def __init__(self, *outcomes):
        self.outcomes, self.requests = list(outcomes) or [reply()], []

    def generate(self, request):
        self.requests.append(request)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def make(llm=None, retriever=None, **cfg):
    sleeps = []
    g = gen.Generator(gen.GeneratorConfig(**cfg), provider=llm or FakeProvider(), retriever=retriever or FakeRetriever(),
                      detector=cq.BibliographyDetector(), sleep=sleeps.append)  # empty detector: no corpus file is read
    g.sleeps = sleeps
    return g


Q = "What is retrieval augmented generation?"


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_defaults():
    c = gen.GeneratorConfig()
    assert (c.provider, c.model, c.temperature, c.max_output_tokens) == ("groq", None, 0.0, 1024)
    assert (c.context_chunks, c.context_token_budget, c.rerank_candidates, c.timeout_s, c.max_retries) == (5, 6000, 20, 60.0, 3)
    assert c.resolved_model == lp.DEFAULT_MODELS["groq"] and gen.GeneratorConfig(provider="gemini").resolved_model == lp.DEFAULT_MODELS["gemini"]
    assert gen.GeneratorConfig(model="  custom-1 ").resolved_model == "custom-1"


def test_config_from_environment_and_overrides():
    env = {"LLM_PROVIDER": " Gemini ", "LLM_MODEL": "gemini-x", "LLM_TEMPERATURE": "0.4", "LLM_MAX_OUTPUT_TOKENS": "256",
           "LLM_CONTEXT_CHUNKS": "3", "LLM_CONTEXT_TOKEN_BUDGET": "2500", "LLM_RERANK_CANDIDATES": "20",
           "LLM_TIMEOUT_SECONDS": "30.5", "LLM_MAX_RETRIES": "0"}
    c = gen.GeneratorConfig.from_env(env)
    assert (c.provider, c.model, c.temperature, c.max_output_tokens, c.context_chunks) == ("gemini", "gemini-x", 0.4, 256, 3)
    assert (c.context_token_budget, c.rerank_candidates, c.timeout_s, c.max_retries) == (2500, 20, 30.5, 0)
    o = gen.GeneratorConfig.from_env(env, provider="groq", model=None, temperature=0.9, context_chunks=2)
    assert (o.provider, o.model, o.temperature, o.context_chunks) == ("groq", "gemini-x", 0.9, 2)  # None = "not given"
    assert gen.GeneratorConfig.from_env({}) == gen.GeneratorConfig()
    assert gen.GeneratorConfig.from_env({"LLM_MODEL": "  ", "LLM_PROVIDER": ""}) == gen.GeneratorConfig()


@pytest.mark.parametrize("env, name", [({"LLM_TEMPERATURE": "hot"}, "LLM_TEMPERATURE"), ({"LLM_MAX_OUTPUT_TOKENS": "1.5"}, "LLM_MAX_OUTPUT_TOKENS"),
                                       ({"LLM_CONTEXT_CHUNKS": "five"}, "LLM_CONTEXT_CHUNKS"), ({"LLM_MAX_RETRIES": "-1"}, "max_retries"),
                                       ({"LLM_PROVIDER": "openai"}, "unknown LLM provider")])
def test_invalid_environment_values_name_the_problem(env, name):
    with pytest.raises(lp.ProviderConfigError, match=name):
        gen.GeneratorConfig.from_env(env)


@pytest.mark.parametrize("kw", [
    {"provider": "openai"}, {"provider": None}, {"model": ""}, {"model": 5}, {"temperature": -0.1}, {"temperature": 2.5},
    {"temperature": float("nan")}, {"temperature": True}, {"temperature": "0.5"}, {"max_output_tokens": 0},
    {"max_output_tokens": 1.5}, {"max_output_tokens": True}, {"context_chunks": 0}, {"context_chunks": 51},
    {"context_token_budget": 0}, {"rerank_candidates": 0}, {"rerank_candidates": 3, "context_chunks": 5},
    {"timeout_s": 0}, {"timeout_s": float("inf")}, {"timeout_s": -3}, {"max_retries": -1}, {"max_retries": 99},
    {"max_retries": 1.5}])
def test_invalid_config_is_rejected(kw):
    with pytest.raises(lp.ProviderConfigError):
        gen.GeneratorConfig(**kw)


def test_unknown_override_is_rejected_and_config_holds_no_secret():
    with pytest.raises(lp.ProviderConfigError, match="unknown configuration option"):
        gen.GeneratorConfig.from_env({}, api_key="x")
    assert not any("key" in f for f in gen.GeneratorConfig.__dataclass_fields__)


# --------------------------------------------------------------------------- #
# Answering
# --------------------------------------------------------------------------- #
def test_end_to_end_with_a_mocked_provider():
    provider, retr = FakeProvider(), FakeRetriever()
    g = make(provider, retr, model="m-x", temperature=0.3, max_output_tokens=222, timeout_s=9)
    r = g.answer(f"  {Q}  ")
    assert r.query == Q and r.status == "answered" and r.answer == "Retrieval augments generation [S1]. Another paper says so too [S2]."
    assert retr.calls == [(Q, 15, 20)]  # pool of 15 reranked chunks examined by the filter, best 5 kept; 20 candidates reranked (locked configuration)
    (req,) = provider.requests
    assert (req.model, req.temperature, req.max_output_tokens, req.timeout_s) == ("m-x", 0.3, 222, 9)
    assert req.system == rp.SYSTEM_PROMPT and Q in req.user
    assert [s.chunk_id for s in r.sources] == [c.chunk_id for c in POOL[:5]]
    for s in r.sources:
        assert s.chunk_id in req.user and s.chunk_text.strip() in req.user  # every returned source really was sent
    assert r.cited_labels == ("S1", "S2") and [s.chunk_id for s in r.cited_sources] == [POOL[0].chunk_id, POOL[1].chunk_id]
    assert [s.label for s in r.uncited_sources] == ["S3", "S4", "S5"]
    assert r.invalid_citations == () and r.dropped_chunks == () and r.warnings == ()
    assert (r.provider, r.model, r.finish_reason, r.truncated, r.request_id) == ("fake", "fake-model-v2", "stop", False, "req-1")
    assert r.usage["prompt_tokens"] == 1500 and r.usage["completion_tokens"] == 40 and r.usage["api_called"] is True
    assert r.usage["estimated_prompt_tokens"] == r.prompt.estimated_tokens > 0
    assert r.timings["attempts"] == 1 and r.timings["llm_s"] == 0.8 and r.timings["retrieval_s"] >= 0
    s1 = r.sources[0]
    assert (s1.title, s1.doc_id, s1.arxiv_id, s1.page_start, s1.url) == ("Paper 1", "2401.00001", "2401.00001v1", 1, "https://arxiv.org/abs/2401.00001v1")


def test_context_chunk_count_and_candidate_count_are_configurable():
    retr = FakeRetriever()
    r = make(retriever=retr, context_chunks=2, rerank_candidates=10).answer(Q)
    assert retr.calls == [(Q, 6, 10)] and len(r.sources) == 2  # pool = 3 x context chunks, capped by the candidates and 'label="S3"' not in r.prompt.user


def test_the_answer_text_is_returned_exactly_as_the_model_wrote_it():
    text = "Line one [S1].\n\n  - bullet [S2]\n\nWrong cite [S9]."
    r = make(FakeProvider(reply(text))).answer(Q)
    assert r.answer == text and r.invalid_citations == ("S9",) and r.cited_labels == ("S1", "S2")


def test_abstention_is_recognised():
    r = make(FakeProvider(reply(rp.NO_ANSWER_SENTENCE + " The sources only discuss tokenizers."))).answer(Q)
    assert r.status == "abstained" and r.cited_labels == () and r.warnings == ()  # no citation warning for an abstention


@pytest.mark.parametrize("text, fragment", [
    ("Retrieval helps [S1] and also [S12].", "not in the context: S12"),
    ("Retrieval augments generation with documents.", "no valid citation"),
    ("See arXiv:2999.12345 for details [S1].", "2999.12345"),
])
def test_answer_problems_are_reported_as_warnings_without_altering_the_answer(text, fragment):
    r = make(FakeProvider(reply(text))).answer(Q)
    assert r.answer == text and r.status == "answered" and any(fragment in w for w in r.warnings)


def test_truncated_and_unusual_finishes_are_warned_about():
    r = make(FakeProvider(reply(finish_reason="length", truncated=True))).answer(Q)
    assert r.truncated and any("cut off by the output token limit" in w for w in r.warnings)
    r = make(FakeProvider(reply(finish_reason="RECITATION"))).answer(Q)
    assert not r.truncated and any("unusual finish reason: RECITATION" in w for w in r.warnings)
    assert make(FakeProvider(reply(finish_reason="STOP"))).answer(Q).warnings == ()


def test_missing_usage_is_passed_on_as_none():
    r = make(FakeProvider(reply(prompt_tokens=None, completion_tokens=None, total_tokens=None))).answer(Q)
    assert r.usage["prompt_tokens"] is None and r.usage["estimated_prompt_tokens"] > 0


# --------------------------------------------------------------------------- #
# Empty queries, empty retrieval, bad input
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("query", ["", "   ", "\n\t "])
def test_empty_query_returns_a_result_without_retrieval_or_api_call(query):
    provider, retr = FakeProvider(), FakeRetriever()
    r = make(provider, retr).answer(query)
    assert r.status == "empty_query" and r.sources == () and r.usage == {"api_called": False} and r.answer == gen.EMPTY_QUERY_ANSWER
    assert provider.requests == [] and retr.calls == []


def test_an_empty_query_does_not_even_need_an_api_key():
    g = gen.Generator(gen.GeneratorConfig(), retriever=FakeRetriever(), env={})
    assert g.answer("   ").status == "empty_query"


def test_non_string_and_overlong_queries():
    g = make()
    for bad in (None, 5, ["q"], b"q"):
        with pytest.raises(TypeError):
            g.answer(bad)
    with pytest.raises(ValueError, match="characters"):
        g.answer("x" * (rp.MAX_QUERY_CHARS + 1))


@pytest.mark.parametrize("empty", [[], (), None])
def test_empty_retrieval_means_no_api_call_and_no_guessing(empty):
    provider = FakeProvider()
    r = make(provider, FakeRetriever(empty if empty is not None else [])).answer(Q)
    assert r.status == "no_context" and r.sources == () and r.answer == gen.NO_CONTEXT_ANSWER
    assert provider.requests == [] and r.usage == {"api_called": False} and r.timings["attempts"] == 0


def test_a_retriever_that_returns_none_is_treated_as_empty():
    g = make(retriever=lambda q, k, c: None)
    assert g.answer(Q).status == "no_context"


def test_retriever_failures_propagate():
    def broken(q, k, c):
        raise dr.AlignmentError("stale embeddings")

    with pytest.raises(dr.AlignmentError):
        make(retriever=broken).answer(Q)


# --------------------------------------------------------------------------- #
# Token budget
# --------------------------------------------------------------------------- #
def test_context_over_budget_drops_the_lowest_ranked_chunks_and_says_so():
    one = rp.build_context(POOL[:1]).estimated_tokens
    provider = FakeProvider()
    r = make(provider, context_token_budget=int(one * 2.5)).answer(Q)
    assert [s.label for s in r.sources] == ["S1", "S2"]
    assert [d.chunk_id for d in r.dropped_chunks] == [c.chunk_id for c in POOL[2:5]]
    assert any("3 lower-ranked chunk(s) were left out" in w for w in r.warnings)
    assert POOL[2].chunk_id not in provider.requests[0].user  # what is reported dropped was really not sent


def test_a_budget_too_small_for_the_best_chunk_fails_before_any_api_call():
    provider = FakeProvider()
    with pytest.raises(rp.ContextBudgetError):
        make(provider, context_token_budget=20).answer(Q)
    assert provider.requests == []


def test_malformed_chunks_from_the_retriever_fail_before_any_api_call():
    provider = FakeProvider()
    with pytest.raises(rp.ContextError):
        make(provider, FakeRetriever([chunk(1), chunk(2, text="   ")])).answer(Q)
    assert provider.requests == []


# --------------------------------------------------------------------------- #
# Provider problems
# --------------------------------------------------------------------------- #
def test_missing_api_key_fails_fast_before_retrieval():
    retr = FakeRetriever()
    g = gen.Generator(gen.GeneratorConfig(), retriever=retr, env={})
    with pytest.raises(lp.ProviderConfigError, match="GROQ_API_KEY"):
        g.answer(Q)
    assert retr.calls == []  # no slow retrieval was wasted on a run that cannot finish
    g = gen.Generator(gen.GeneratorConfig(provider="gemini"), retriever=retr, env={"GROQ_API_KEY": "only-groq"})
    with pytest.raises(lp.ProviderConfigError, match="GEMINI_API_KEY"):
        g.answer(Q)


def test_provider_is_created_from_the_configured_environment():
    g = gen.Generator(gen.GeneratorConfig.from_env({"LLM_PROVIDER": "gemini"}), retriever=FakeRetriever(),
                      env={"GEMINI_API_KEY": "k"})
    assert isinstance(g.provider, lp.GeminiProvider) and g.provider is g.provider
    g = gen.Generator(gen.GeneratorConfig(), env={"GROQ_API_KEY": "k"})
    assert isinstance(g.provider, lp.GroqProvider)


def test_prepare_needs_no_key_and_makes_no_api_call():
    retr = FakeRetriever()
    p = gen.Generator(gen.GeneratorConfig(), retriever=retr, env={}).prepare(Q)
    assert p.status == "ready" and len(p.context.sources) == 5 and Q in p.prompt.user and retr.calls
    assert gen.Generator(gen.GeneratorConfig(), retriever=FakeRetriever([]), env={}).prepare(Q).status == "no_context"
    assert gen.Generator(gen.GeneratorConfig(), retriever=retr, env={}).prepare("  ").status == "empty_query"


def test_retryable_errors_are_retried_with_exponential_backoff_then_succeed():
    provider = FakeProvider(lp.ProviderRateLimitError("429"), lp.ProviderTimeoutError("slow"), reply())
    g = make(provider)
    r = g.answer(Q)
    assert r.status == "answered" and r.timings["attempts"] == 3 and len(provider.requests) == 3
    assert g.sleeps == [1.0, 2.0] and r.timings["llm_total_s"] >= 0 and r.timings["llm_s"] == 0.8  # llm_s: the successful call


def test_retries_are_bounded_and_the_last_error_is_raised():
    provider = FakeProvider(lp.ProviderServerError("503"))
    g = make(provider, max_retries=2)
    with pytest.raises(lp.ProviderServerError):
        g.answer(Q)
    assert len(provider.requests) == 3 and g.sleeps == [1.0, 2.0]
    provider = FakeProvider(lp.ProviderConnectionError("down"))
    with pytest.raises(lp.ProviderConnectionError):
        make(provider, max_retries=0).answer(Q)
    assert len(provider.requests) == 1


@pytest.mark.parametrize("error", [lp.ProviderAuthError("401"), lp.ProviderRequestError("bad model"),
                                   lp.MalformedResponseError("empty"), lp.ProviderBlockedError("safety"),
                                   lp.ProviderAPIError("???")])
def test_non_retryable_errors_are_raised_immediately(error):
    provider = FakeProvider(error)
    g = make(provider)
    with pytest.raises(type(error)):
        g.answer(Q)
    assert len(provider.requests) == 1 and g.sleeps == []


def test_backoff_is_capped():
    provider = FakeProvider(*([lp.ProviderTimeoutError("t")] * 5), reply())
    g = make(provider, max_retries=5)
    g.answer(Q)
    assert g.sleeps == [1.0, 2.0, 4.0, 8.0, 8.0]


def test_a_provider_returning_the_wrong_type_is_a_malformed_response():
    class Wrong:
        name = "wrong"

        def generate(self, request):
            return {"text": "hello"}

    with pytest.raises(lp.MalformedResponseError, match="not an LLMResponse"):
        make(Wrong()).answer(Q)


def test_unexpected_exceptions_from_a_provider_are_not_swallowed_or_retried():
    provider = FakeProvider(RuntimeError("bug"))
    with pytest.raises(RuntimeError):
        make(provider).answer(Q)
    assert len(provider.requests) == 1


# --------------------------------------------------------------------------- #
# The two real providers behind the generator, with fake SDK clients
# --------------------------------------------------------------------------- #
def test_groq_provider_end_to_end_with_a_fake_sdk_client():
    calls = []

    def create(**kw):
        calls.append(kw)
        return SimpleNamespace(id="g-1", model="llama-x", usage=SimpleNamespace(prompt_tokens=1700, completion_tokens=55, total_tokens=1755),
                               choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="RAG grounds answers in documents [S1]."))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    provider = lp.GroqProvider("k", client=client)
    r = make(provider, model="llama-x").answer(Q)
    assert r.answer == "RAG grounds answers in documents [S1]." and r.provider == "groq" and r.usage["total_tokens"] == 1755
    assert calls[0]["model"] == "llama-x" and calls[0]["messages"][0]["content"] == rp.SYSTEM_PROMPT


def test_gemini_provider_end_to_end_with_a_fake_sdk_client():
    from google.genai import types
    calls = []

    def generate_content(**kw):
        calls.append(kw)
        return SimpleNamespace(
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP, content=SimpleNamespace(
                parts=[SimpleNamespace(text="Self-attention weighs tokens [S2].", thought=None)]))],
            prompt_feedback=None, model_version="gemini-x-001", response_id="r",
            usage_metadata=SimpleNamespace(prompt_token_count=1650, candidates_token_count=12, thoughts_token_count=0, total_token_count=1662))

    provider = lp.GeminiProvider("k", client=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    r = make(provider, provider="gemini", model="gemini-x").answer("How do transformers use self-attention?")
    assert r.cited_labels == ("S2",) and r.provider == "gemini" and r.usage["prompt_tokens"] == 1650 and r.finish_reason == "STOP"
    assert calls[0]["config"].system_instruction == rp.SYSTEM_PROMPT and "self-attention" in calls[0]["contents"]


# --------------------------------------------------------------------------- #
# Result serialisation
# --------------------------------------------------------------------------- #
def test_result_is_json_serialisable_and_keeps_every_source_with_its_metadata():
    r = make().answer(Q)
    d = json.loads(json.dumps(r.to_dict()))
    assert d["status"] == "answered" and d["cited_labels"] == ["S1", "S2"] and "prompt" not in d
    assert len(d["sources"]) == 5
    s = d["sources"][0]
    assert {"label", "chunk_id", "doc_id", "arxiv_id", "title", "pages", "url", "chunk_text", "rerank_score", "hybrid_rank"} <= set(s)
    assert "chunk_text" not in r.to_dict(include_text=False)["sources"][0]
    assert json.loads(json.dumps(r.to_dict(include_prompt=True)))["prompt"]["system"] == rp.SYSTEM_PROMPT
    assert make(retriever=FakeRetriever([])).answer(Q).to_dict()["sources"] == []


def test_generate_answer_helper_uses_the_given_generator():
    g = make()
    assert gen.generate_answer(Q, generator=g).status == "answered"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
@pytest.fixture
def cli(monkeypatch):
    """CLI with the default retriever and provider factory replaced by fakes."""
    state = SimpleNamespace(retr=FakeRetriever(), provider=FakeProvider())
    monkeypatch.setattr(gen, "_default_retriever", lambda q, k, c: state.retr(q, k, c))
    monkeypatch.setattr(lp, "create_provider", lambda name, env=None, **kw: state.provider)
    monkeypatch.setattr(cq, "get_default_detector", lambda *a, **k: cq.BibliographyDetector())
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    return state


def test_cli_answers_the_sample_questions_and_prints_answer_sources_and_usage(cli, capsys):
    assert gen.main([]) == 0
    out = capsys.readouterr().out
    assert [c[0] for c in cli.retr.calls] == gen.SAMPLE_QUERIES and len(cli.provider.requests) == 3
    assert "-- Answer" in out and "-- Citations" in out and "Paper 1" in out and "[cited]" in out and "[not cited]" in out
    assert "tokens: prompt 1500" in out and "https://arxiv.org/abs/2401.00001v1" in out and "test-key-not-real" not in out


def test_cli_dry_run_needs_no_key_and_calls_no_api(cli, monkeypatch, capsys):
    monkeypatch.delenv("GROQ_API_KEY")
    assert gen.main([Q, "--dry-run", "--show-prompt"]) == 0
    out = capsys.readouterr().out
    assert cli.provider.requests == [] and "dry run" in out and "--- SYSTEM ---" in out and "Question: " + Q in out


def test_cli_missing_key_exits_2_before_retrieval(monkeypatch, capsys):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    calls = []
    monkeypatch.setattr(gen, "_default_retriever", lambda q, k, c: calls.append(q) or POOL)
    monkeypatch.setattr(cq, "get_default_detector", lambda *a, **k: cq.BibliographyDetector())
    assert gen.main([Q]) == 2
    assert "GROQ_API_KEY" in capsys.readouterr().err and calls == []


def test_cli_passes_options_through_to_the_config_and_request(cli):
    assert gen.main([Q, "--provider", "groq", "--model", "m-9", "--temperature", "0.7", "--max-output-tokens", "99",
                     "--context-chunks", "2", "--candidates", "7", "--timeout", "5", "--max-retries", "1"]) == 0
    req = cli.provider.requests[0]
    assert (req.model, req.temperature, req.max_output_tokens, req.timeout_s) == ("m-9", 0.7, 99, 5)
    assert cli.retr.calls == [(Q, 6, 7)]


@pytest.mark.parametrize("args", [["--temperature", "5"], ["--context-chunks", "0"], ["--candidates", "2"],
                                  ["--max-retries", "50"], ["--timeout", "0"], ["--context-token-budget", "10"]])
def test_cli_invalid_settings_exit_2(cli, args, capsys):
    assert gen.main([Q, *args]) == 2
    assert capsys.readouterr().err.strip()


def test_cli_invalid_provider_choice_is_rejected_by_argparse(cli):
    with pytest.raises(SystemExit) as e:
        gen.main([Q, "--provider", "openai"])
    assert e.value.code == 2


def test_cli_api_error_exits_4_and_continues_with_the_other_questions(cli, capsys):
    cli.provider = FakeProvider(lp.ProviderAuthError("bad key"), reply(), reply())
    assert gen.main(["q one", "q two", "q three"]) == 4
    cap = capsys.readouterr()
    assert "ProviderAuthError" in cap.err and cap.out.count("-- Answer") == 2


def test_cli_alignment_failure_exits_3(cli, monkeypatch, capsys):
    def stale(q, k, c):
        raise dr.AlignmentError("chunks changed since embedding")

    monkeypatch.setattr(gen, "_default_retriever", stale)
    assert gen.main([Q]) == 3 and "ALIGNMENT FAILURE" in capsys.readouterr().err


def test_cli_json_output_is_valid_json(cli, capsys):
    assert gen.main([Q, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data[Q]["status"] == "answered" and len(data[Q]["sources"]) == 5


def test_cli_context_budget_error_exits_2(cli, capsys):
    assert gen.main([Q, "--context-token-budget", "20"]) == 2 and "ContextBudgetError" in capsys.readouterr().err
