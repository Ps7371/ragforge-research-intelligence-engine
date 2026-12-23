"""LLM provider clients for answer generation: Groq and Gemini (Phase 10).

Only this module talks to an external API, and only through the providers' official Python SDKs (``groq``,
``google-genai``). It knows nothing about retrieval, prompts or citations: a provider receives a finished
``LLMRequest`` (system text + user text + model + sampling limits) and returns an ``LLMResponse`` or raises a
``ProviderError`` subclass. Both providers are interchangeable behind the ``LLMProvider`` protocol.

Configuration comes from environment variables (see ``.env.example``); no key is ever stored in code, in a repr, or in
an error message (every message is scrubbed of the key before it is raised).

Errors (all ``ProviderError``)
------------------------------
``ProviderConfigError``   missing/placeholder API key, unknown provider, invalid setting (also a ``ValueError``); never retried
``ProviderAuthError``     the service rejected the key / permissions; never retried
``ProviderRequestError``  the service rejected the request (bad model name, invalid parameter, 4xx); never retried
``ProviderRateLimitError``  HTTP 429; retryable
``ProviderTimeoutError``  the call exceeded its time limit; retryable
``ProviderConnectionError`` network failure; retryable
``ProviderServerError``   5xx from the service; retryable
``ProviderAPIError``      anything else the SDK raised; never retried
``ProviderBlockedError``  the model refused / the safety filter blocked the reply; never retried
``MalformedResponseError`` the reply has no usable text (no choices, empty text, wrong shape); never retried

The SDKs' own retries are switched off: retrying is done once, visibly, by ``generator.call_with_retries``.
"""

from __future__ import annotations

import math
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Mapping, Protocol

PROVIDER_NAMES = ("groq", "gemini")
DEFAULT_PROVIDER = "groq"
# Groq: openai/gpt-oss-20b is confirmed working by the project owner. Gemini: gemini-2.5-flash returned HTTP 404 (retired), so the
# project owner chose Gemini 3.7 Flash. Google's docs list gemini-3.7-flash as deprecated and routed to gemini-3.8-flash; it has not been
# exercised here. Override with LLM_MODEL / --model if a provider renames or retires a model.
DEFAULT_MODELS = {"groq": "openai/gpt-oss-20b", "gemini": "gemini-3.7-flash"}
API_KEY_ENV = {"groq": ("GROQ_API_KEY",), "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY")}

NORMAL_FINISH_REASONS = frozenset({"stop", "STOP"})
_PLACEHOLDER_HINTS = ("your-", "your_", "<your", "changeme", "xxxx", "paste-")


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class ProviderError(Exception):
    retryable = False


class ProviderConfigError(ProviderError, ValueError):
    """Invalid or missing configuration (key, provider name, numeric setting)."""


class ProviderAuthError(ProviderError):
    pass


class ProviderRequestError(ProviderError):
    pass


class ProviderRateLimitError(ProviderError):
    """HTTP 429. ``retry_after`` is the wait (seconds) the service asked for, when it said so."""

    retryable = True

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class ProviderTimeoutError(ProviderError):
    retryable = True


class ProviderConnectionError(ProviderError):
    retryable = True


class ProviderServerError(ProviderError):
    retryable = True


class ProviderAPIError(ProviderError):
    pass


class ProviderBlockedError(ProviderError):
    pass


class MalformedResponseError(ProviderError):
    pass


# --------------------------------------------------------------------------- #
# Request / response
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LLMRequest:
    system: str
    user: str
    model: str
    temperature: float
    max_output_tokens: int
    timeout_s: float


@dataclass(frozen=True)
class LLMResponse:
    text: str
    provider: str
    model: str  # the model name the service reports (may carry a version suffix)
    finish_reason: str | None
    truncated: bool  # the reply was cut by the output-token limit
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    reasoning_tokens: int | None  # hidden "thinking" tokens, when the service reports them
    latency_s: float  # wall time of the successful API call
    request_id: str | None = None


class LLMProvider(Protocol):
    name: str

    def generate(self, request: LLMRequest) -> LLMResponse: ...


# --------------------------------------------------------------------------- #
# Configuration helpers
# --------------------------------------------------------------------------- #
def normalise_provider(name: Any) -> str:
    if not isinstance(name, str) or name.strip().casefold() not in PROVIDER_NAMES:
        raise ProviderConfigError(f"unknown LLM provider {name!r}; choose one of: {', '.join(PROVIDER_NAMES)} "
                                  f"(set LLM_PROVIDER or pass --provider)")
    return name.strip().casefold()


def resolve_api_key(provider: str, env: Mapping[str, str] | None = None) -> str:
    """Read the provider's key from the environment. Raises ``ProviderConfigError`` without ever echoing a value."""
    provider = normalise_provider(provider)
    env = os.environ if env is None else env
    names = API_KEY_ENV[provider]
    for name in names:
        value = (env.get(name) or "").strip()
        if value:
            if value.casefold().startswith(_PLACEHOLDER_HINTS):
                raise ProviderConfigError(f"{name} still holds a placeholder value; put your real {provider} API key "
                                          f"in the environment or in .env")
            return value
    raise ProviderConfigError(f"no API key for provider {provider!r}: set {' or '.join(names)} in the environment "
                              f"or in .env" + ("" if provider != DEFAULT_PROVIDER else
                                                 " (or choose another provider with LLM_PROVIDER)"))


def _scrub(message: str, secret: str | None) -> str:
    return message.replace(secret, "***") if secret else message


def _opt_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _check_request(request: LLMRequest) -> None:
    if not isinstance(request, LLMRequest):
        raise TypeError(f"request must be an LLMRequest, got {type(request).__name__}")
    if not request.model or not request.user.strip():
        raise ProviderRequestError("request needs a model name and a non-empty user message")
    if not (isinstance(request.timeout_s, (int, float)) and request.timeout_s > 0 and math.isfinite(request.timeout_s)):
        raise ProviderConfigError(f"timeout must be a positive number of seconds, got {request.timeout_s!r}")


def _is_timeout(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.casefold()


def _is_connection(exc: BaseException) -> bool:
    name = type(exc).__name__.casefold()
    return isinstance(exc, ConnectionError) or "connect" in name or "transport" in name or "network" in name


_RETRY_IN = re.compile(r"(?:try again|retry) in\s+(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?"
                       r"(?:(\d+(?:\.\d+)?)ms)?", re.IGNORECASE)
_RETRY_DELAY = re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s")


def parse_retry_after(message: str = "", headers: Mapping[str, Any] | None = None) -> float | None:
    """Seconds the service asked us to wait: a ``Retry-After`` header, or text such as "try again in 1m3.5s",
    "retry in 12.3s", "retry in 250ms" or ``retryDelay: 12s``. None when it did not say."""
    if headers is not None:
        try:
            raw = headers.get("retry-after") or headers.get("Retry-After")
            if raw is not None and math.isfinite(float(raw)) and float(raw) >= 0:
                return float(raw)
        except (TypeError, ValueError, AttributeError):
            pass
    text = message or ""
    m = _RETRY_IN.search(text)
    if m and any(g is not None for g in m.groups()):
        h, mi, s, ms = (float(g) if g else 0.0 for g in m.groups())
        return h * 3600 + mi * 60 + s + ms / 1000
    m = _RETRY_DELAY.search(text)
    return float(m.group(1)) if m else None


def _http_error(status: int | None, message: str, retry_after: float | None = None) -> ProviderError:
    """Map an HTTP status to the matching error class."""
    detail = f"HTTP {status}: {message}" if status else message
    if status in (401, 403):
        return ProviderAuthError(f"the service rejected the API key or its permissions ({detail})")
    if status == 429:
        wait = f"; the service asks for {retry_after:g}s" if retry_after is not None else ""
        return ProviderRateLimitError(f"rate limit or quota exceeded ({detail}){wait}", retry_after)
    if status in (408, 504):
        return ProviderTimeoutError(f"the service timed out ({detail})")
    if status is not None and status >= 500:
        return ProviderServerError(f"the service had an internal error ({detail})")
    if status == 404:
        return ProviderRequestError(f"not found, usually a wrong or retired model name ({detail}); "
                                    f"set LLM_MODEL / --model")
    if status is not None and 400 <= status < 500:
        return ProviderRequestError(f"the service rejected the request ({detail})")
    return ProviderAPIError(detail)


# --------------------------------------------------------------------------- #
# Groq
# --------------------------------------------------------------------------- #
class GroqProvider:
    """Groq chat completions (OpenAI-style) through the official ``groq`` SDK."""

    name = "groq"

    def __init__(self, api_key: str, *, client: Any | None = None) -> None:
        if not api_key:
            raise ProviderConfigError("GroqProvider needs an API key")
        self._api_key = api_key
        self._client = client

    def __repr__(self) -> str:
        return "GroqProvider(api_key=***)"

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import groq
            except ImportError as exc:  # pragma: no cover - groq is a declared dependency
                raise ProviderConfigError("the 'groq' package is not installed (uv add groq)") from exc
            self._client = groq.Groq(api_key=self._api_key, max_retries=0)
        return self._client

    def generate(self, request: LLMRequest) -> LLMResponse:
        _check_request(request)
        client = self._get_client()
        started = time.perf_counter()
        try:
            raw = client.chat.completions.create(
                model=request.model,
                messages=[{"role": "system", "content": request.system}, {"role": "user", "content": request.user}],
                temperature=request.temperature, max_completion_tokens=request.max_output_tokens,
                timeout=request.timeout_s)
        except Exception as exc:
            raise self._translate(exc) from None
        return self._parse(raw, request, time.perf_counter() - started)

    def _translate(self, exc: Exception) -> ProviderError:
        import groq

        message = _scrub(str(exc) or type(exc).__name__, self._api_key)
        if isinstance(exc, groq.APITimeoutError) or _is_timeout(exc):
            return ProviderTimeoutError(f"the Groq request timed out ({message})")
        if isinstance(exc, groq.APIConnectionError) or _is_connection(exc):
            return ProviderConnectionError(f"could not reach Groq ({message})")
        if isinstance(exc, groq.APIStatusError):
            headers = getattr(getattr(exc, "response", None), "headers", None)
            return _http_error(exc.status_code, message, parse_retry_after(message, headers))
        return ProviderAPIError(f"unexpected Groq SDK failure: {type(exc).__name__}: {message}")

    def _parse(self, raw: Any, request: LLMRequest, latency: float) -> LLMResponse:
        choices = getattr(raw, "choices", None)
        if not isinstance(choices, (list, tuple)) or not choices:
            raise MalformedResponseError("Groq returned no choices")
        choice = choices[0]
        finish = getattr(choice, "finish_reason", None)
        finish = finish if isinstance(finish, str) else None
        text = getattr(getattr(choice, "message", None), "content", None)
        if finish == "content_filter":
            raise ProviderBlockedError("Groq blocked the reply (finish_reason=content_filter)")
        if not isinstance(text, str) or not text.strip():
            hint = " (output token limit reached before any text; raise max_output_tokens)" if finish == "length" else ""
            raise MalformedResponseError(f"Groq returned an empty or non-text reply, finish_reason={finish!r}{hint}")
        usage = getattr(raw, "usage", None)
        model = getattr(raw, "model", None)
        request_id = getattr(raw, "id", None)
        return LLMResponse(
            text=text.strip(), provider=self.name, model=model if isinstance(model, str) and model else request.model,
            finish_reason=finish, truncated=finish == "length",
            prompt_tokens=_opt_int(getattr(usage, "prompt_tokens", None)),
            completion_tokens=_opt_int(getattr(usage, "completion_tokens", None)),
            total_tokens=_opt_int(getattr(usage, "total_tokens", None)),
            reasoning_tokens=_opt_int(getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None)),
            latency_s=latency, request_id=request_id if isinstance(request_id, str) else None)


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #
class GeminiProvider:
    """Gemini ``generateContent`` through the official ``google-genai`` SDK.

    Gemini 2.5 models "think" before answering and thinking tokens count against ``max_output_tokens``; if a reply
    comes back empty with finish reason MAX_TOKENS, raise ``max_output_tokens`` or set ``thinking_budget``
    (``GEMINI_THINKING_BUDGET``; 0 switches thinking off on models that allow it). Left unset, the service default is used.
    """

    name = "gemini"

    def __init__(self, api_key: str, *, client: Any | None = None, thinking_budget: int | None = None) -> None:
        if not api_key:
            raise ProviderConfigError("GeminiProvider needs an API key")
        if thinking_budget is not None and (isinstance(thinking_budget, bool) or not isinstance(thinking_budget, int)
                                            or thinking_budget < -1):
            raise ProviderConfigError(f"thinking_budget must be an integer >= -1, got {thinking_budget!r}")
        self._api_key = api_key
        self._client = client
        self._thinking_budget = thinking_budget

    def __repr__(self) -> str:
        return "GeminiProvider(api_key=***)"

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:  # pragma: no cover - google-genai is a declared dependency
                raise ProviderConfigError("the 'google-genai' package is not installed (uv add google-genai)") from exc
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def generate(self, request: LLMRequest) -> LLMResponse:
        _check_request(request)
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=request.system, temperature=request.temperature,
            max_output_tokens=request.max_output_tokens, candidate_count=1,
            http_options=types.HttpOptions(timeout=max(1, int(request.timeout_s * 1000))),
            thinking_config=(types.ThinkingConfig(thinking_budget=self._thinking_budget)
                             if self._thinking_budget is not None else None))
        client = self._get_client()
        started = time.perf_counter()
        try:
            raw = client.models.generate_content(model=request.model, contents=request.user, config=config)
        except Exception as exc:
            raise self._translate(exc) from None
        return self._parse(raw, request, time.perf_counter() - started)

    def _translate(self, exc: Exception) -> ProviderError:
        from google.genai import errors

        message = _scrub(str(exc) or type(exc).__name__, self._api_key)
        if isinstance(exc, errors.APIError):
            code = exc.code if isinstance(exc.code, int) else None
            if code == 400 and "api key" in message.casefold():  # Gemini reports a bad key as 400 INVALID_ARGUMENT
                return ProviderAuthError(f"the service rejected the API key (HTTP 400: {message})")
            headers = getattr(getattr(exc, "response", None), "headers", None)
            return _http_error(code, message, parse_retry_after(message, headers))
        if _is_timeout(exc):
            return ProviderTimeoutError(f"the Gemini request timed out ({message})")
        if _is_connection(exc):
            return ProviderConnectionError(f"could not reach Gemini ({message})")
        return ProviderAPIError(f"unexpected Gemini SDK failure: {type(exc).__name__}: {message}")

    def _parse(self, raw: Any, request: LLMRequest, latency: float) -> LLMResponse:
        block = getattr(getattr(raw, "prompt_feedback", None), "block_reason", None)
        candidates = getattr(raw, "candidates", None)
        if not isinstance(candidates, (list, tuple)) or not candidates:
            if block:
                raise ProviderBlockedError(f"Gemini blocked the prompt (block_reason={_name(block)})")
            raise MalformedResponseError("Gemini returned no candidates")
        candidate = candidates[0]
        finish = _name(getattr(candidate, "finish_reason", None))
        parts = getattr(getattr(candidate, "content", None), "parts", None) or []
        text = "".join(p.text for p in parts if isinstance(getattr(p, "text", None), str) and not getattr(p, "thought", False))
        truncated = finish == "MAX_TOKENS"
        usage = getattr(raw, "usage_metadata", None)
        reasoning = _opt_int(getattr(usage, "thoughts_token_count", None))
        if not text.strip():
            if finish and finish not in NORMAL_FINISH_REASONS and not truncated:
                raise ProviderBlockedError(f"Gemini returned no text (finish_reason={finish})")
            hint = (" The output limit was reached before any answer text: thinking tokens count against "
                    f"max_output_tokens (thinking used {reasoning}); raise max_output_tokens or set "
                    "GEMINI_THINKING_BUDGET." if truncated else "")
            raise MalformedResponseError(f"Gemini returned an empty reply, finish_reason={finish!r}.{hint}")
        version = getattr(raw, "model_version", None)
        request_id = getattr(raw, "response_id", None)
        return LLMResponse(
            text=text.strip(), provider=self.name, model=version if isinstance(version, str) and version else request.model,
            finish_reason=finish, truncated=truncated, prompt_tokens=_opt_int(getattr(usage, "prompt_token_count", None)),
            completion_tokens=_opt_int(getattr(usage, "candidates_token_count", None)),
            total_tokens=_opt_int(getattr(usage, "total_token_count", None)), reasoning_tokens=reasoning,
            latency_s=latency, request_id=request_id if isinstance(request_id, str) else None)


def _name(value: Any) -> str | None:
    """Enum member or plain string -> its name; None stays None."""
    if value is None:
        return None
    return str(getattr(value, "name", value))


# --------------------------------------------------------------------------- #
# Request pacing
# --------------------------------------------------------------------------- #
class RequestPacer:
    """Spaces API calls so a free-tier rate limit is not hit in the first place.

    * ``min_interval_s``: minimum seconds between the starts of two calls.
    * ``tokens_per_minute``: a sliding 60-second window of tokens. Before a call the pacer waits until the tokens already
      spent in the last minute plus this call's estimate fit under the limit. A single call larger than the whole limit
      is never blocked forever: it waits only for the window to empty, then goes.

    Both default to off. ``clock`` and ``sleep`` are injectable (tests use a fake clock). Thread-safe.
    """

    WINDOW_S = 60.0

    def __init__(self, min_interval_s: float = 0.0, tokens_per_minute: int | None = None, *,
                 clock=time.monotonic, sleep=time.sleep) -> None:
        if (isinstance(min_interval_s, bool) or not isinstance(min_interval_s, (int, float))
                or not math.isfinite(min_interval_s) or min_interval_s < 0):
            raise ProviderConfigError(f"min_interval_s must be a number >= 0, got {min_interval_s!r}")
        if tokens_per_minute is not None and (isinstance(tokens_per_minute, bool) or not isinstance(tokens_per_minute, int)
                                              or tokens_per_minute < 1):
            raise ProviderConfigError(f"tokens_per_minute must be a positive integer or None, got {tokens_per_minute!r}")
        self.min_interval_s, self.tokens_per_minute = float(min_interval_s), tokens_per_minute
        self._clock, self._sleep = clock, sleep
        self._last_start: float | None = None
        self._window: list[list[float]] = []  # [start time, tokens]
        self.total_wait_s = 0.0
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self.min_interval_s > 0 or self.tokens_per_minute is not None

    def before_call(self, estimated_tokens: int = 0) -> float:
        """Block until a call costing about ``estimated_tokens`` may start; returns the seconds waited."""
        if not self.active:
            return 0.0
        waited = 0.0
        with self._lock:
            while True:
                now = self._clock()
                self._window = [e for e in self._window if now - e[0] < self.WINDOW_S]
                wait = 0.0
                if self._last_start is not None and self.min_interval_s:
                    wait = max(wait, self._last_start + self.min_interval_s - now)
                if self.tokens_per_minute is not None and self._window:
                    spent = sum(e[1] for e in self._window)
                    if spent + estimated_tokens > self.tokens_per_minute:
                        wait = max(wait, self._window[0][0] + self.WINDOW_S - now)
                if wait <= 1e-9:
                    break
                self._sleep(wait)
                waited += wait
            start = self._clock()
            self._last_start = start
            self._window.append([start, float(max(estimated_tokens, 0))])
            self.total_wait_s += waited
        return waited

    def after_call(self, actual_tokens: int | None) -> None:
        """Replace the latest call's estimate with the real token count, when the provider reported one."""
        if actual_tokens is None or not self.active:
            return
        with self._lock:
            if self._window:
                self._window[-1][1] = float(actual_tokens)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def create_provider(name: str, env: Mapping[str, str] | None = None, *, api_key: str | None = None,
                    client: Any | None = None) -> LLMProvider:
    """Build the named provider, reading its key from ``env`` (default: the process environment)."""
    name = normalise_provider(name)
    env = os.environ if env is None else env
    key = api_key if api_key is not None else resolve_api_key(name, env)
    if name == "groq":
        return GroqProvider(key, client=client)
    raw_budget = (env.get("GEMINI_THINKING_BUDGET") or "").strip()
    try:
        budget = int(raw_budget) if raw_budget else None
    except ValueError:
        raise ProviderConfigError(f"GEMINI_THINKING_BUDGET must be an integer, got {raw_budget!r}") from None
    return GeminiProvider(key, client=client, thinking_budget=budget)
