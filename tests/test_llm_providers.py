"""Tests for src/llm_providers.py. Fake SDK clients only: no network, no API key, no tokens spent."""

from types import SimpleNamespace

import groq
import httpx
import pytest
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from src import llm_providers as lp

REQ = lp.LLMRequest(system="SYS", user="USER question", model="m-1", temperature=0.2, max_output_tokens=300, timeout_s=12.5)
KEY = "sk-super-secret-key-123"


@pytest.fixture(autouse=True)
def no_real_clients(monkeypatch):
    """Safety net: constructing a real SDK client in these tests is a bug."""
    def boom(*a, **k):
        raise AssertionError("a real SDK client was constructed in a unit test")

    monkeypatch.setattr(groq, "Groq", boom)
    from google import genai
    monkeypatch.setattr(genai, "Client", boom)


# --------------------------------------------------------------------------- #
# Keys and factory
# --------------------------------------------------------------------------- #
def test_missing_key_message_names_the_variable_and_never_a_value():
    with pytest.raises(lp.ProviderConfigError, match="GROQ_API_KEY") as e:
        lp.resolve_api_key("groq", {})
    assert "LLM_PROVIDER" in str(e.value)  # points at the alternative
    with pytest.raises(lp.ProviderConfigError, match="GEMINI_API_KEY or GOOGLE_API_KEY"):
        lp.resolve_api_key("gemini", {"GROQ_API_KEY": KEY})  # the other provider's key is not used
    assert isinstance(e.value, ValueError) and isinstance(e.value, lp.ProviderError)


@pytest.mark.parametrize("value", ["", "   ", "\n"])
def test_blank_key_counts_as_missing(value):
    with pytest.raises(lp.ProviderConfigError, match="no API key"):
        lp.resolve_api_key("groq", {"GROQ_API_KEY": value})


@pytest.mark.parametrize("value", ["your-groq-api-key-here", "your_key", "<your key>", "changeme", "xxxxxxxx"])
def test_placeholder_key_is_refused(value):
    with pytest.raises(lp.ProviderConfigError, match="placeholder") as e:
        lp.resolve_api_key("groq", {"GROQ_API_KEY": value})
    assert value not in str(e.value)


def test_key_lookup_strips_whitespace_and_gemini_accepts_either_variable():
    assert lp.resolve_api_key("groq", {"GROQ_API_KEY": f"  {KEY}\n"}) == KEY
    assert lp.resolve_api_key("gemini", {"GOOGLE_API_KEY": "g-key"}) == "g-key"
    assert lp.resolve_api_key("gemini", {"GEMINI_API_KEY": "primary", "GOOGLE_API_KEY": "fallback"}) == "primary"
    assert lp.resolve_api_key(" GROQ ", {"GROQ_API_KEY": KEY}) == KEY


@pytest.mark.parametrize("name", ["openai", "", None, 5, "groq2"])
def test_unknown_provider(name):
    with pytest.raises(lp.ProviderConfigError, match="unknown LLM provider"):
        lp.normalise_provider(name)
    with pytest.raises(lp.ProviderConfigError):
        lp.create_provider(name, {"GROQ_API_KEY": KEY})


def test_create_provider_builds_the_right_class_without_touching_the_network_or_leaking_the_key():
    g = lp.create_provider("groq", {"GROQ_API_KEY": KEY})
    m = lp.create_provider("Gemini", {"GEMINI_API_KEY": KEY, "GEMINI_THINKING_BUDGET": "0"})
    assert isinstance(g, lp.GroqProvider) and isinstance(m, lp.GeminiProvider) and (g.name, m.name) == ("groq", "gemini")
    assert KEY not in repr(g) and KEY not in repr(m)
    assert m._thinking_budget == 0 and lp.create_provider("gemini", {"GEMINI_API_KEY": KEY})._thinking_budget is None
    with pytest.raises(lp.ProviderConfigError, match="GEMINI_THINKING_BUDGET"):
        lp.create_provider("gemini", {"GEMINI_API_KEY": KEY, "GEMINI_THINKING_BUDGET": "lots"})
    with pytest.raises(lp.ProviderConfigError):
        lp.GeminiProvider(KEY, thinking_budget=-5)
    with pytest.raises(lp.ProviderConfigError):
        lp.GroqProvider("")


def test_error_classification_flags():
    retryable = [lp.ProviderRateLimitError, lp.ProviderTimeoutError, lp.ProviderConnectionError, lp.ProviderServerError]
    final = [lp.ProviderConfigError, lp.ProviderAuthError, lp.ProviderRequestError, lp.ProviderAPIError,
             lp.ProviderBlockedError, lp.MalformedResponseError]
    assert all(c.retryable for c in retryable) and not any(c.retryable for c in final)
    assert all(issubclass(c, lp.ProviderError) for c in retryable + final)


def test_request_validation():
    for bad in (lp.LLMRequest("s", "u", "m", 0.0, 10, 0), lp.LLMRequest("s", "u", "m", 0.0, 10, float("nan")),
                lp.LLMRequest("s", "u", "m", 0.0, 10, -1)):
        with pytest.raises(lp.ProviderConfigError, match="timeout"):
            lp.GroqProvider(KEY, client=object()).generate(bad)
    with pytest.raises(lp.ProviderRequestError):
        lp.GroqProvider(KEY, client=object()).generate(lp.LLMRequest("s", "   ", "m", 0.0, 10, 5))
    with pytest.raises(lp.ProviderRequestError):
        lp.GroqProvider(KEY, client=object()).generate(lp.LLMRequest("s", "u", "", 0.0, 10, 5))
    with pytest.raises(TypeError):
        lp.GroqProvider(KEY, client=object()).generate("a plain string")


# --------------------------------------------------------------------------- #
# Groq
# --------------------------------------------------------------------------- #
def groq_reply(content=" The answer [S1]. ", finish="stop", usage=True, model="llama-served", choices=None):
    ch = [SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content))] if choices is None else choices
    return SimpleNamespace(id="req-1", model=model, choices=ch, usage=SimpleNamespace(
        prompt_tokens=1200, completion_tokens=80, total_tokens=1280) if usage else None)


class FakeGroq:
    def __init__(self, outcome):
        self.outcome, self.calls = outcome, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def test_groq_sends_the_configured_request_and_parses_the_reply():
    client = FakeGroq(groq_reply())
    r = lp.GroqProvider(KEY, client=client).generate(REQ)
    assert client.calls == [dict(model="m-1", temperature=0.2, max_completion_tokens=300, timeout=12.5, messages=[
        {"role": "system", "content": "SYS"}, {"role": "user", "content": "USER question"}])]
    assert (r.text, r.provider, r.model, r.finish_reason, r.truncated) == ("The answer [S1].", "groq", "llama-served", "stop", False)
    assert (r.prompt_tokens, r.completion_tokens, r.total_tokens, r.reasoning_tokens) == (1200, 80, 1280, None)
    assert r.request_id == "req-1" and r.latency_s >= 0


def test_groq_flags_a_reply_cut_by_the_token_limit_and_tolerates_missing_usage():
    r = lp.GroqProvider(KEY, client=FakeGroq(groq_reply(finish="length", usage=False, model=None))).generate(REQ)
    assert r.truncated and r.finish_reason == "length" and r.prompt_tokens is None and r.model == "m-1"


@pytest.mark.parametrize("reply, match", [
    (groq_reply(choices=[]), "no choices"),
    (SimpleNamespace(choices=None, usage=None), "no choices"), (SimpleNamespace(), "no choices"),
    (groq_reply(content=None), "empty or non-text"), (groq_reply(content="   \n"), "empty or non-text"),
    (groq_reply(content=["a", "b"]), "empty or non-text"), (groq_reply(content=42), "empty or non-text"),
    (groq_reply(content="", finish="length"), "raise max_output_tokens"),
    (SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=None)], usage=None), "empty or non-text")])
def test_groq_malformed_replies_raise(reply, match):
    with pytest.raises(lp.MalformedResponseError, match=match):
        lp.GroqProvider(KEY, client=FakeGroq(reply)).generate(REQ)


def test_groq_content_filter_is_a_blocked_error():
    with pytest.raises(lp.ProviderBlockedError):
        lp.GroqProvider(KEY, client=FakeGroq(groq_reply(content="x", finish="content_filter"))).generate(REQ)


def _status_error(cls, code, msg="boom"):
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return cls(msg, response=httpx.Response(code, request=req), body=None)


_REQ = httpx.Request("POST", "https://api.groq.com/x")


@pytest.mark.parametrize("exc, expected, retryable", [
    (groq.APITimeoutError(request=_REQ), lp.ProviderTimeoutError, True),
    (groq.APIConnectionError(message="dns failure", request=_REQ), lp.ProviderConnectionError, True),
    (_status_error(groq.RateLimitError, 429), lp.ProviderRateLimitError, True),
    (_status_error(groq.InternalServerError, 503), lp.ProviderServerError, True),
    (_status_error(groq.InternalServerError, 500), lp.ProviderServerError, True),
    (_status_error(groq.AuthenticationError, 401), lp.ProviderAuthError, False),
    (_status_error(groq.PermissionDeniedError, 403), lp.ProviderAuthError, False),
    (_status_error(groq.NotFoundError, 404), lp.ProviderRequestError, False),
    (_status_error(groq.BadRequestError, 400), lp.ProviderRequestError, False),
    (_status_error(groq.UnprocessableEntityError, 422), lp.ProviderRequestError, False),
    (httpx.ReadTimeout("slow"), lp.ProviderTimeoutError, True),
    (httpx.ConnectError("refused"), lp.ProviderConnectionError, True),
    (RuntimeError("weird"), lp.ProviderAPIError, False)])
def test_groq_errors_are_translated_with_the_right_retry_flag(exc, expected, retryable):
    with pytest.raises(expected) as e:
        lp.GroqProvider(KEY, client=FakeGroq(exc)).generate(REQ)
    assert type(e.value) is expected and e.value.retryable is retryable


def test_groq_404_points_at_the_model_setting_and_the_key_is_scrubbed_from_errors():
    with pytest.raises(lp.ProviderRequestError, match="LLM_MODEL"):
        lp.GroqProvider(KEY, client=FakeGroq(_status_error(groq.NotFoundError, 404, "model_decommissioned"))).generate(REQ)
    with pytest.raises(lp.ProviderAuthError) as e:
        lp.GroqProvider(KEY, client=FakeGroq(_status_error(groq.AuthenticationError, 401, f"Invalid key {KEY}"))).generate(REQ)
    assert KEY not in str(e.value) and "***" in str(e.value)


def test_groq_client_is_built_lazily_with_sdk_retries_off(monkeypatch):
    built = {}

    class Fake(FakeGroq):
        def __init__(self, **kw):
            built.update(kw)
            super().__init__(groq_reply())

    monkeypatch.setattr(groq, "Groq", Fake)
    p = lp.GroqProvider(KEY)
    assert built == {}  # nothing created at construction
    p.generate(REQ)
    p.generate(REQ)
    assert built == {"api_key": KEY, "max_retries": 0}  # created once; our own loop does the retrying


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #
def gem_reply(text="Answer [S1]", finish=genai_types.FinishReason.STOP, parts=None, usage=True, block=None, candidates=...):
    parts = parts if parts is not None else [SimpleNamespace(text=text, thought=None)]
    cands = [SimpleNamespace(finish_reason=finish, content=SimpleNamespace(parts=parts))] if candidates is ... else candidates
    return SimpleNamespace(
        candidates=cands, prompt_feedback=SimpleNamespace(block_reason=block) if block else None,
        usage_metadata=SimpleNamespace(prompt_token_count=900, candidates_token_count=60, thoughts_token_count=25,
                                       total_token_count=985) if usage else None,
        model_version="gemini-2.5-flash-001", response_id="resp-9")


class FakeGemini:
    def __init__(self, outcome):
        self.outcome, self.calls = outcome, []
        self.models = SimpleNamespace(generate_content=self._gen)

    def _gen(self, **kw):
        self.calls.append(kw)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def test_gemini_sends_the_configured_request_and_parses_the_reply():
    client = FakeGemini(gem_reply())
    r = lp.GeminiProvider(KEY, client=client).generate(REQ)
    call = client.calls[0]
    cfg = call["config"]
    assert call["model"] == "m-1" and call["contents"] == "USER question"
    assert (cfg.system_instruction, cfg.temperature, cfg.max_output_tokens, cfg.candidate_count) == ("SYS", 0.2, 300, 1)
    assert cfg.http_options.timeout == 12500 and cfg.thinking_config is None  # SDK timeout is in milliseconds
    assert (r.text, r.provider, r.model, r.finish_reason, r.truncated) == ("Answer [S1]", "gemini", "gemini-2.5-flash-001", "STOP", False)
    assert (r.prompt_tokens, r.completion_tokens, r.total_tokens, r.reasoning_tokens) == (900, 60, 985, 25)
    assert r.request_id == "resp-9"


def test_gemini_thinking_budget_is_passed_through_when_configured():
    client = FakeGemini(gem_reply())
    lp.GeminiProvider(KEY, client=client, thinking_budget=0).generate(REQ)
    assert client.calls[0]["config"].thinking_config.thinking_budget == 0


def test_gemini_joins_text_parts_and_leaves_out_thought_parts():
    parts = [SimpleNamespace(text="hidden reasoning", thought=True), SimpleNamespace(text="Part one. ", thought=None),
             SimpleNamespace(text=None, thought=None), SimpleNamespace(text="Part two.", thought=False)]
    r = lp.GeminiProvider(KEY, client=FakeGemini(gem_reply(parts=parts))).generate(REQ)
    assert r.text == "Part one. Part two."


def test_gemini_truncated_reply_with_text_is_returned_but_flagged():
    r = lp.GeminiProvider(KEY, client=FakeGemini(gem_reply(finish=genai_types.FinishReason.MAX_TOKENS, usage=False))).generate(REQ)
    assert r.truncated and r.finish_reason == "MAX_TOKENS" and r.prompt_tokens is None and r.reasoning_tokens is None


def test_gemini_empty_reply_at_the_token_limit_explains_the_thinking_budget():
    with pytest.raises(lp.MalformedResponseError, match="thinking tokens count against max_output_tokens.*25"):
        lp.GeminiProvider(KEY, client=FakeGemini(gem_reply(text="", finish=genai_types.FinishReason.MAX_TOKENS))).generate(REQ)


@pytest.mark.parametrize("reply, expected, match", [
    (gem_reply(text="", finish=genai_types.FinishReason.SAFETY), lp.ProviderBlockedError, "SAFETY"),
    (gem_reply(text="", finish=genai_types.FinishReason.PROHIBITED_CONTENT), lp.ProviderBlockedError, "PROHIBITED"),
    (gem_reply(candidates=[], block="PROHIBITED_CONTENT"), lp.ProviderBlockedError, "blocked the prompt"),
    (gem_reply(candidates=[]), lp.MalformedResponseError, "no candidates"),
    (gem_reply(candidates=None), lp.MalformedResponseError, "no candidates"),
    (SimpleNamespace(), lp.MalformedResponseError, "no candidates"),
    (gem_reply(text="   "), lp.MalformedResponseError, "empty reply"),
    (gem_reply(parts=[]), lp.MalformedResponseError, "empty reply"),
    (gem_reply(parts=[SimpleNamespace(text="only thoughts", thought=True)]), lp.MalformedResponseError, "empty reply"),
    (SimpleNamespace(candidates=[SimpleNamespace(finish_reason=None, content=None)]), lp.MalformedResponseError, "empty reply")])
def test_gemini_unusable_replies_raise(reply, expected, match):
    with pytest.raises(expected, match=match):
        lp.GeminiProvider(KEY, client=FakeGemini(reply)).generate(REQ)


@pytest.mark.parametrize("exc, expected, retryable", [
    (genai_errors.ClientError(429, {"error": {"message": "quota exceeded", "status": "RESOURCE_EXHAUSTED"}}), lp.ProviderRateLimitError, True),
    (genai_errors.ServerError(503, {"error": {"message": "overloaded", "status": "UNAVAILABLE"}}), lp.ProviderServerError, True),
    (genai_errors.ServerError(504, {"error": {"message": "deadline", "status": "DEADLINE_EXCEEDED"}}), lp.ProviderTimeoutError, True),
    (genai_errors.ClientError(403, {"error": {"message": "denied", "status": "PERMISSION_DENIED"}}), lp.ProviderAuthError, False),
    (genai_errors.ClientError(401, {"error": {"message": "nope", "status": "UNAUTHENTICATED"}}), lp.ProviderAuthError, False),
    (genai_errors.ClientError(400, {"error": {"message": "API key not valid. Please pass a valid API key.",
                                              "status": "INVALID_ARGUMENT"}}), lp.ProviderAuthError, False),
    (genai_errors.ClientError(400, {"error": {"message": "bad param", "status": "INVALID_ARGUMENT"}}), lp.ProviderRequestError, False),
    (genai_errors.ClientError(404, {"error": {"message": "model not found", "status": "NOT_FOUND"}}), lp.ProviderRequestError, False),
    (httpx.ReadTimeout("slow"), lp.ProviderTimeoutError, True),
    (httpx.ConnectError("refused"), lp.ProviderConnectionError, True),
    (RuntimeError("weird"), lp.ProviderAPIError, False)])
def test_gemini_errors_are_translated_with_the_right_retry_flag(exc, expected, retryable):
    with pytest.raises(expected) as e:
        lp.GeminiProvider(KEY, client=FakeGemini(exc)).generate(REQ)
    assert type(e.value) is expected and e.value.retryable is retryable


def test_gemini_404_mentions_the_model_setting_and_the_key_is_scrubbed():
    with pytest.raises(lp.ProviderRequestError, match="LLM_MODEL"):
        lp.GeminiProvider(KEY, client=FakeGemini(genai_errors.ClientError(404, {"error": {"message": "x", "status": "NOT_FOUND"}}))).generate(REQ)
    with pytest.raises(lp.ProviderAPIError) as e:
        lp.GeminiProvider(KEY, client=FakeGemini(RuntimeError(f"request failed for key={KEY}"))).generate(REQ)
    assert KEY not in str(e.value)


def test_gemini_client_is_built_lazily(monkeypatch):
    from google import genai
    built = {}

    class Fake(FakeGemini):
        def __init__(self, **kw):
            built.update(kw)
            super().__init__(gem_reply())

    monkeypatch.setattr(genai, "Client", Fake)
    p = lp.GeminiProvider(KEY)
    assert built == {}
    p.generate(REQ)
    assert built == {"api_key": KEY}


# --------------------------------------------------------------------------- #
# Phase 10B: rate limits (Retry-After), reasoning tokens, request pacing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("message, headers, expected", [
    ("Rate limit reached ... Please try again in 7.5s. Need more tokens?", None, 7.5),
    ("Please try again in 1m3.2s.", None, 63.2), ("Please retry in 250ms", None, 0.25), ("try again in 2h1m", None, 7260.0),
    ("Please retry in 12.345s.", None, 12.345), ("{'retryDelay': '34s'}", None, 34.0), ('"retryDelay": "5s"', None, 5.0),
    ("no hint in here", None, None), ("", None, None), (None, None, None),
    ("whatever", {"retry-after": "12"}, 12.0), ("whatever", {"Retry-After": "0.5"}, 0.5),
    ("try again in 9s", {"retry-after": "3"}, 3.0),  # the header wins over the text
    ("try again in 9s", {"retry-after": "soon"}, 9.0), ("x", {"retry-after": "-4"}, None), ("x", {"retry-after": "nan"}, None)])
def test_parse_retry_after(message, headers, expected):
    assert lp.parse_retry_after(message, headers) == expected


def test_groq_429_carries_the_wait_the_service_asked_for_from_the_header_or_the_message():
    req = httpx.Request("POST", "https://api.groq.com/x")
    with_header = groq.RateLimitError("Rate limit reached", response=httpx.Response(429, request=req, headers={"retry-after": "9"}), body=None)
    with pytest.raises(lp.ProviderRateLimitError) as e:
        lp.GroqProvider(KEY, client=FakeGroq(with_header)).generate(REQ)
    assert e.value.retry_after == 9.0 and e.value.retryable and "asks for 9s" in str(e.value)
    in_text = groq.RateLimitError("Limit 8000 TPM. Please try again in 4.2s.", response=httpx.Response(429, request=req), body=None)
    with pytest.raises(lp.ProviderRateLimitError) as e:
        lp.GroqProvider(KEY, client=FakeGroq(in_text)).generate(REQ)
    assert e.value.retry_after == 4.2
    silent = groq.RateLimitError("Too many requests", response=httpx.Response(429, request=req), body=None)
    with pytest.raises(lp.ProviderRateLimitError) as e:
        lp.GroqProvider(KEY, client=FakeGroq(silent)).generate(REQ)
    assert e.value.retry_after is None


def test_gemini_429_reads_the_retry_delay_from_the_error_text():
    exc = genai_errors.ClientError(429, {"error": {"message": "Quota exceeded. Please retry in 21.5s.", "status": "RESOURCE_EXHAUSTED"}})
    with pytest.raises(lp.ProviderRateLimitError) as e:
        lp.GeminiProvider(KEY, client=FakeGemini(exc)).generate(REQ)
    assert e.value.retry_after == 21.5


def test_plain_rate_limit_error_has_no_retry_after_by_default():
    assert lp.ProviderRateLimitError("x").retry_after is None and lp.ProviderRateLimitError("x", 3).retry_after == 3


def test_groq_reports_reasoning_tokens_when_the_model_exposes_them():
    reply = groq_reply()
    reply.usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=310)
    assert lp.GroqProvider(KEY, client=FakeGroq(reply)).generate(REQ).reasoning_tokens == 310
    assert lp.GroqProvider(KEY, client=FakeGroq(groq_reply())).generate(REQ).reasoning_tokens is None


def test_default_models_include_the_verified_groq_model():
    assert lp.DEFAULT_MODELS["groq"] == "openai/gpt-oss-20b"


class FakeClock:
    """A clock whose ``sleep`` advances it, so pacing can be tested without waiting."""

    def __init__(self):
        self.now, self.sleeps = 1000.0, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def pacer(clock, **kw):
    return lp.RequestPacer(clock=clock, sleep=clock.sleep, **kw)


def test_pacer_is_a_no_op_by_default():
    clock = FakeClock()
    p = pacer(clock)
    assert not p.active and p.before_call(10_000) == 0.0 and p.before_call(10_000) == 0.0 and clock.sleeps == []


def test_pacer_enforces_a_minimum_interval_between_call_starts():
    clock = FakeClock()
    p = pacer(clock, min_interval_s=5.0)
    assert p.before_call() == 0.0  # the first call goes straight away
    clock.now += 2.0
    assert p.before_call() == pytest.approx(3.0) and clock.sleeps == [pytest.approx(3.0)]
    clock.now += 10.0  # long enough ago: no wait
    assert p.before_call() == 0.0 and p.total_wait_s == pytest.approx(3.0)


def test_pacer_keeps_a_sliding_minute_under_the_token_limit():
    clock = FakeClock()
    p = pacer(clock, tokens_per_minute=8000)
    assert p.before_call(5000) == 0.0
    clock.now += 10.0
    waited = p.before_call(4000)  # 5000 + 4000 > 8000: wait for the first call to leave the window (50 s more)
    assert waited == pytest.approx(50.0)
    clock.now += 1.0
    assert p.before_call(2000) == 0.0  # 4000 + 2000 fits


def test_pacer_uses_the_real_token_count_instead_of_the_estimate_afterwards():
    clock = FakeClock()
    p = pacer(clock, tokens_per_minute=8000)
    p.before_call(7000)  # estimate was pessimistic
    p.after_call(2000)  # the provider reported far fewer
    assert p.before_call(5000) == 0.0 and clock.sleeps == []
    p.after_call(None)  # missing usage leaves the estimate alone


def test_pacer_never_deadlocks_on_a_single_call_larger_than_the_limit():
    clock = FakeClock()
    p = pacer(clock, tokens_per_minute=1000)
    assert p.before_call(5000) == 0.0  # empty window: goes ahead
    clock.now += 5.0
    assert p.before_call(5000) == pytest.approx(55.0)  # waits for the window to empty, then goes


def test_pacer_combines_both_limits_by_waiting_for_the_longer_one():
    clock = FakeClock()
    p = pacer(clock, min_interval_s=30.0, tokens_per_minute=3000)
    p.before_call(2500)
    assert p.before_call(2500) == pytest.approx(60.0)  # token window (60 s) beats the interval (30 s)


@pytest.mark.parametrize("kw", [{"min_interval_s": -1}, {"min_interval_s": float("nan")}, {"min_interval_s": True},
                                {"min_interval_s": "5"}, {"tokens_per_minute": 0}, {"tokens_per_minute": 1.5},
                                {"tokens_per_minute": True}])
def test_pacer_rejects_invalid_settings(kw):
    with pytest.raises(lp.ProviderConfigError):
        lp.RequestPacer(**kw)
