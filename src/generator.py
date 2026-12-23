"""Grounded answer generation over the local retrieval pipeline (Phase 10, 10B).

Pipeline: hybrid retrieval (BM25 + dense + RRF) -> cross-encoder rerank -> bibliography filter -> top chunks become
numbered sources -> grounded prompt -> Groq or Gemini -> answer + citation checks. Retrieval, reranking and filtering
stay local; ONLY the final generation call uses an external API.

Layout
------
``src/context_quality.py``  bibliography detection and context selection (pure, read-only on the chunk file)
``src/rag_prompt.py``       context construction, the prompt, citation / claim checks (pure, no network)
``src/llm_providers.py``    Groq and Gemini clients, error mapping, request pacing (the only code that touches an API)
``src/generator.py``        this file: configuration, orchestration, retries, result type, CLI

Usage
-----
    export GROQ_API_KEY=...            # or GEMINI_API_KEY with LLM_PROVIDER=gemini  (or a .env file)
    from src.generator import generate_answer
    result = generate_answer("What is retrieval augmented generation?")
    print(result.answer)
    for s in result.cited_sources: print(s.label, s.citation_text(), s.url)

    uv run python -m src.generator                       # the three sample questions
    uv run python -m src.generator "my question" --provider gemini --model gemini-3.7-flash
    uv run python -m src.generator --dry-run             # retrieval + filter + prompt only, NO API call, no key needed

Configuration (environment variable -> default; CLI flags override)
-------------------------------------------------------------------
LLM_PROVIDER groq | gemini (groq) · LLM_MODEL (provider default; Groq: openai/gpt-oss-20b) · LLM_TEMPERATURE (0.0)
LLM_MAX_OUTPUT_TOKENS (1024) · LLM_CONTEXT_CHUNKS (5) · LLM_CONTEXT_TOKEN_BUDGET (6000, estimated tokens)
LLM_RERANK_CANDIDATES (20) · LLM_CONTEXT_POOL (3 x context chunks, at most the candidates)
LLM_BIBLIOGRAPHY_FILTER (true) · LLM_BIBLIOGRAPHY_THRESHOLD (0.55)
LLM_TIMEOUT_SECONDS (60) · LLM_MAX_RETRIES (3) · LLM_MAX_RETRY_WAIT_SECONDS (60)
LLM_MIN_REQUEST_INTERVAL_SECONDS (0) · LLM_TOKENS_PER_MINUTE (off)
GROQ_API_KEY · GEMINI_API_KEY (or GOOGLE_API_KEY) · GEMINI_THINKING_BUDGET

Behaviour on bad input
----------------------
* blank query                -> result with status "empty_query"; nothing is retrieved, no API call
* retrieval returns nothing  -> status "no_context", fixed message, no API call (the model is never asked to guess)
* only bibliography found    -> status "no_context" as well, with the removed chunks listed in ``filtered_chunks``
* missing key / bad setting  -> ``ProviderConfigError`` BEFORE any retrieval work is done
* bibliography chunks        -> removed from the context (see context_quality); the pool examined is
                                ``context_pool`` reranked chunks, so the context is still filled with real content
* context over the budget    -> lowest-ranked whole chunks are dropped and listed in ``dropped_chunks`` + a warning;
                                ``ContextBudgetError`` if even the best chunk does not fit
* rate limits                -> calls are paced (optional), and a 429 is retried after the wait the service asked for
                                (``Retry-After``), unless that wait exceeds ``max_retry_wait_s`` (e.g. a daily quota)
* API error / timeout        -> retryable ones (timeout, 429, 5xx, network) are retried ``max_retries`` times with
                                exponential backoff, then the ``ProviderError`` subclass is raised
* empty / malformed reply    -> ``MalformedResponseError``
* the model's answer is never altered; problems are reported in ``warnings`` and ``claim_checks`` (invented citation
  labels, uncited or weakly supported sentences, output cut off by the token limit, unknown arXiv ids).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from src import context_quality as cq
from src import llm_providers as lp
from src import rag_prompt as rp
from src.llm_providers import (DEFAULT_MODELS, DEFAULT_PROVIDER, NORMAL_FINISH_REASONS, LLMProvider, LLMRequest,
                               LLMResponse, MalformedResponseError, ProviderConfigError, ProviderError,
                               ProviderRateLimitError, RequestPacer)
from src.rag_prompt import ClaimCheck, ContextBudgetError, ContextError, DroppedChunk, Prompt, Source

if TYPE_CHECKING:  # the reranker (torch, sentence-transformers) is imported only when retrieval actually runs
    from src.reranker import RerankedResult

log = logging.getLogger(__name__)

DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_OUTPUT_TOKENS = 1024
DEFAULT_RERANK_CANDIDATES = 20  # Phase 13 Stage 4 locked configuration (was 50); LLM_RERANK_CANDIDATES overrides
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_RETRY_WAIT_S = 60.0
BACKOFF_BASE_S, BACKOFF_CAP_S = 1.0, 8.0
MAX_RETRIES_LIMIT = 8
POOL_FACTOR = 3  # default pool = 3 x context chunks, so a few bibliography chunks can be replaced by real content

STATUSES = ("answered", "abstained", "no_context", "empty_query")
NO_CONTEXT_ANSWER = "No relevant context was retrieved for this question, so no answer was generated."
ONLY_BIBLIOGRAPHY_ANSWER = ("The only passages retrieved were reference lists, which cannot answer the question, so no "
                            "answer was generated.")
EMPTY_QUERY_ANSWER = "The question is empty, so no answer was generated."

SAMPLE_QUERIES = ["What is retrieval augmented generation?", "How do transformer models use self-attention?",
                  "How do AI agents interact with external tools?"]

Retriever = Callable[[str, int, int], "Sequence[RerankedResult]"]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def _int(name: str, value: Any, lo: int, hi: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < lo or (hi is not None and value > hi):
        bound = f"between {lo} and {hi}" if hi is not None else f">= {lo}"
        raise ProviderConfigError(f"{name} must be an integer {bound}, got {value!r}")
    return value


def _number(name: str, value: Any, lo: float, hi: float | None = None, *, strict_low: bool = False) -> float:
    ok = (not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
          and (value > lo if strict_low else value >= lo) and (hi is None or value <= hi))
    if not ok:
        raise ProviderConfigError(f"{name} must be a number {'>' if strict_low else '>='} {lo}"
                                  f"{'' if hi is None else f' and <= {hi}'}, got {value!r}")
    return float(value)


def _bool(raw: str) -> bool:
    low = raw.strip().casefold()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(raw)


@dataclass(frozen=True)
class GeneratorConfig:
    """Everything configurable about a generation run. API keys are deliberately NOT part of it."""

    provider: str = DEFAULT_PROVIDER
    model: str | None = None  # None -> the provider's default model
    temperature: float = DEFAULT_TEMPERATURE
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    context_chunks: int = rp.DEFAULT_CONTEXT_CHUNKS
    context_token_budget: int = rp.DEFAULT_CONTEXT_TOKEN_BUDGET
    rerank_candidates: int = DEFAULT_RERANK_CANDIDATES
    context_pool: int | None = None  # reranked chunks examined by the bibliography filter; None -> automatic
    bibliography_filter: bool = True
    bibliography_threshold: float = cq.DEFAULT_THRESHOLD
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_retries: int = DEFAULT_MAX_RETRIES
    max_retry_wait_s: float = DEFAULT_MAX_RETRY_WAIT_S
    min_request_interval_s: float = 0.0
    tokens_per_minute: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "provider", lp.normalise_provider(self.provider))
        if self.model is not None and (not isinstance(self.model, str) or not self.model.strip()):
            raise ProviderConfigError(f"model must be a non-empty string, got {self.model!r}")
        if self.model is not None:
            object.__setattr__(self, "model", self.model.strip())
        _number("temperature", self.temperature, 0.0, 2.0)
        _int("max_output_tokens", self.max_output_tokens, 1, 65536)
        _int("context_chunks", self.context_chunks, 1, 50)
        _int("context_token_budget", self.context_token_budget, 1)
        _int("rerank_candidates", self.rerank_candidates, 1, 500)
        _int("max_retries", self.max_retries, 0, MAX_RETRIES_LIMIT)
        _number("timeout_s", self.timeout_s, 0.0, strict_low=True)
        _number("max_retry_wait_s", self.max_retry_wait_s, 0.0)
        _number("min_request_interval_s", self.min_request_interval_s, 0.0)
        if self.tokens_per_minute is not None:
            _int("tokens_per_minute", self.tokens_per_minute, 1)
        if not isinstance(self.bibliography_filter, bool):
            raise ProviderConfigError(f"bibliography_filter must be true or false, got {self.bibliography_filter!r}")
        _number("bibliography_threshold", self.bibliography_threshold, 0.0, 1.0, strict_low=True)
        if self.rerank_candidates < self.context_chunks:
            raise ProviderConfigError(f"rerank_candidates ({self.rerank_candidates}) must be at least context_chunks "
                                      f"({self.context_chunks})")
        if self.context_pool is not None:
            _int("context_pool", self.context_pool, 1)
            if not self.context_chunks <= self.context_pool <= self.rerank_candidates:
                raise ProviderConfigError(f"context_pool ({self.context_pool}) must be between context_chunks "
                                          f"({self.context_chunks}) and rerank_candidates ({self.rerank_candidates})")

    @property
    def resolved_model(self) -> str:
        return self.model or DEFAULT_MODELS[self.provider]

    @property
    def effective_pool(self) -> int:
        """Reranked chunks examined when the bibliography filter is on."""
        if self.context_pool is not None:
            return self.context_pool
        return min(self.rerank_candidates, POOL_FACTOR * self.context_chunks)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **overrides: Any) -> "GeneratorConfig":
        """Build from environment variables; any non-None keyword override wins over the environment."""
        import os

        env = os.environ if env is None else env

        def get(name: str, convert: Callable[[str], Any], default: Any) -> Any:
            raw = (env.get(name) or "").strip()
            if not raw:
                return default
            try:
                return convert(raw)
            except ValueError:
                raise ProviderConfigError(f"{name} has an invalid value {raw!r}") from None

        values: dict[str, Any] = {
            "provider": get("LLM_PROVIDER", str, DEFAULT_PROVIDER), "model": get("LLM_MODEL", str, None),
            "temperature": get("LLM_TEMPERATURE", float, DEFAULT_TEMPERATURE),
            "max_output_tokens": get("LLM_MAX_OUTPUT_TOKENS", int, DEFAULT_MAX_OUTPUT_TOKENS),
            "context_chunks": get("LLM_CONTEXT_CHUNKS", int, rp.DEFAULT_CONTEXT_CHUNKS),
            "context_token_budget": get("LLM_CONTEXT_TOKEN_BUDGET", int, rp.DEFAULT_CONTEXT_TOKEN_BUDGET),
            "rerank_candidates": get("LLM_RERANK_CANDIDATES", int, DEFAULT_RERANK_CANDIDATES),
            "context_pool": get("LLM_CONTEXT_POOL", int, None),
            "bibliography_filter": get("LLM_BIBLIOGRAPHY_FILTER", _bool, True),
            "bibliography_threshold": get("LLM_BIBLIOGRAPHY_THRESHOLD", float, cq.DEFAULT_THRESHOLD),
            "timeout_s": get("LLM_TIMEOUT_SECONDS", float, DEFAULT_TIMEOUT_S),
            "max_retries": get("LLM_MAX_RETRIES", int, DEFAULT_MAX_RETRIES),
            "max_retry_wait_s": get("LLM_MAX_RETRY_WAIT_SECONDS", float, DEFAULT_MAX_RETRY_WAIT_S),
            "min_request_interval_s": get("LLM_MIN_REQUEST_INTERVAL_SECONDS", float, 0.0),
            "tokens_per_minute": get("LLM_TOKENS_PER_MINUTE", int, None)}
        values.update({k: v for k, v in overrides.items() if v is not None})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ProviderConfigError(f"unknown configuration option(s): {sorted(unknown)}")
        return cls(**values)


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GenerationResult:
    query: str
    answer: str
    status: str  # one of STATUSES
    sources: tuple[Source, ...]  # every chunk that was put in the context, best first (S1..Sn)
    cited_labels: tuple[str, ...]  # labels the model cited that exist in the context
    invalid_citations: tuple[str, ...]  # labels the model cited that do NOT exist in the context
    dropped_chunks: tuple[DroppedChunk, ...]  # cut for the token budget
    warnings: tuple[str, ...]
    provider: str | None
    model: str | None
    finish_reason: str | None
    truncated: bool
    usage: dict[str, Any]  # prompt/completion/total/reasoning tokens as reported + estimated_prompt_tokens
    timings: dict[str, Any]  # retrieval_s, llm_s (successful call), llm_total_s, attempts, paced_wait_s, retry_wait_s
    request_id: str | None = None
    prompt: Prompt | None = None
    filtered_chunks: tuple[cq.Decision, ...] = ()  # bibliography chunks removed from the context
    context_before_filter: tuple[str, ...] = ()  # chunk ids of the top-n reranked chunks BEFORE filtering
    filter_applied: bool = False
    filter_skipped_reason: str | None = None
    claim_checks: tuple[ClaimCheck, ...] = ()

    @property
    def cited_sources(self) -> tuple[Source, ...]:
        wanted = set(self.cited_labels)
        return tuple(s for s in self.sources if s.label in wanted)

    @property
    def uncited_sources(self) -> tuple[Source, ...]:
        wanted = set(self.cited_labels)
        return tuple(s for s in self.sources if s.label not in wanted)

    @property
    def flagged_claims(self) -> tuple[ClaimCheck, ...]:
        return tuple(c for c in self.claim_checks if c.problem)

    def to_dict(self, include_prompt: bool = False, include_text: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "query": self.query, "answer": self.answer, "status": self.status, "provider": self.provider,
            "model": self.model, "finish_reason": self.finish_reason, "truncated": self.truncated,
            "cited_labels": list(self.cited_labels), "invalid_citations": list(self.invalid_citations),
            "warnings": list(self.warnings), "usage": self.usage, "timings": self.timings,
            "request_id": self.request_id,
            "sources": [s.to_dict(include_text) for s in self.sources],
            "dropped_chunks": [vars(x) for x in self.dropped_chunks],
            "bibliography_filter": {"applied": self.filter_applied, "skipped_reason": self.filter_skipped_reason,
                                    "context_before_filter": list(self.context_before_filter),
                                    "removed": [x.to_dict() for x in self.filtered_chunks]},
            "claim_checks": [{**{k: v for k, v in vars(c).items() if k != "labels"}, "labels": list(c.labels)}
                             for c in self.claim_checks]}
        if include_prompt and self.prompt is not None:
            d["prompt"] = self.prompt.to_dict()
        return d


@dataclass(frozen=True)
class Prepared:
    """Retrieval + filter + context + prompt, ready to send (``Generator.prepare``; what ``--dry-run`` shows)."""

    query: str
    status: str  # "ready", "no_context" or "empty_query"
    context: rp.Context | None
    prompt: Prompt | None
    retrieval_s: float
    selection: cq.Selection | None = None
    before_filter: tuple[Any, ...] = ()  # the top-n reranked chunks an unfiltered pipeline would have used


# --------------------------------------------------------------------------- #
# Retries
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CallOutcome:
    response: LLMResponse
    attempts: int
    total_s: float  # wall time including pacing and retry waits
    retry_wait_s: float
    paced_wait_s: float


def call_with_retries(provider: LLMProvider, request: LLMRequest, max_retries: int, *,
                      sleep: Callable[[float], None] = time.sleep, pacer: RequestPacer | None = None,
                      estimated_tokens: int = 0, max_retry_wait_s: float = DEFAULT_MAX_RETRY_WAIT_S) -> CallOutcome:
    """Call ``provider.generate``; retry only retryable ``ProviderError``s.

    * Every attempt first passes through ``pacer`` (if given), which may wait to stay under the configured limits.
    * The retry delay is exponential backoff (1s, 2s, 4s, capped at 8s), but a 429 that says how long to wait
      (``retry_after``) is waited out exactly that long when it is longer.
    * If the required wait exceeds ``max_retry_wait_s`` (a daily quota, say) the error is raised at once instead of
      sleeping for minutes. Non-retryable errors (auth, bad request, malformed reply, ...) are raised at once too.
    """
    started = time.perf_counter()
    attempt = 0
    retry_wait = paced = 0.0
    while True:
        attempt += 1
        if pacer is not None:
            paced += pacer.before_call(estimated_tokens)
        try:
            response = provider.generate(request)
        except ProviderError as exc:
            if not exc.retryable or attempt > max_retries:
                raise
            delay = min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2 ** (attempt - 1))
            hinted = exc.retry_after if isinstance(exc, ProviderRateLimitError) else None
            if hinted is not None:
                delay = max(delay, hinted)
            if delay > max_retry_wait_s:
                log.warning("%s call failed (%s); the required wait of %.1fs exceeds max_retry_wait_s=%.1fs, giving up",
                            provider.name, type(exc).__name__, delay, max_retry_wait_s)
                raise
            log.warning("%s call failed (%s); retry %d/%d in %.1fs", provider.name, type(exc).__name__, attempt,
                        max_retries, delay)
            sleep(delay)
            retry_wait += delay
            continue
        if not isinstance(response, LLMResponse):
            raise MalformedResponseError(f"provider returned {type(response).__name__}, not an LLMResponse")
        if pacer is not None:
            pacer.after_call(response.total_tokens)
        return CallOutcome(response, attempt, time.perf_counter() - started, retry_wait, paced)


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #
def _default_retriever(query: str, top_k: int, candidates: int) -> Sequence[Any]:
    from src import reranker  # lazy: loads torch + models only when a real retrieval is requested

    return reranker.rerank_search(query, top_k=top_k, candidates=candidates)


class Generator:
    """Retrieve, filter, build the grounded prompt, call the LLM, check the answer.

    ``provider`` / ``retriever`` / ``detector`` / ``sleep`` / ``clock`` can be injected (tests do); by default the
    provider is created lazily from the environment, the retriever is ``reranker.rerank_search`` (cached hybrid index +
    cross-encoder) and the detector reads the canonical chunk file (read-only).
    """

    def __init__(self, config: GeneratorConfig | None = None, *, provider: LLMProvider | None = None,
                 retriever: Retriever | None = None, detector: cq.BibliographyDetector | None = None,
                 env: Mapping[str, str] | None = None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 token_counter: Callable[[str], int] = rp.estimate_tokens) -> None:
        self.config = config if config is not None else GeneratorConfig.from_env(env)
        self._provider = provider
        self._retriever = retriever if retriever is not None else _default_retriever
        self._detector = detector
        self._env = env
        self._sleep = sleep
        self._count = token_counter
        self.pacer = RequestPacer(self.config.min_request_interval_s, self.config.tokens_per_minute,
                                  clock=clock, sleep=sleep)

    @property
    def provider(self) -> LLMProvider:
        if self._provider is None:  # raises ProviderConfigError for a missing key, before any retrieval
            self._provider = lp.create_provider(self.config.provider, self._env)
        return self._provider

    @property
    def detector(self) -> cq.BibliographyDetector:
        if self._detector is None:
            self._detector = cq.get_default_detector(threshold=self.config.bibliography_threshold)
        return self._detector

    def prepare(self, query: str) -> Prepared:
        """Retrieval, reranking, bibliography filter, context and prompt for ``query``. No API call, no key needed."""
        query = rp.clean_query(query)
        if not query:
            return Prepared(query, "empty_query", None, None, 0.0)
        cfg = self.config
        filtering = cfg.bibliography_filter and not cq.query_wants_references(query)
        started = time.perf_counter()
        chunks = self._retriever(query, cfg.effective_pool if filtering else cfg.context_chunks, cfg.rerank_candidates)
        retrieval_s = time.perf_counter() - started
        if chunks is None or len(chunks) == 0:
            return Prepared(query, "no_context", None, None, retrieval_s)
        chunks = list(chunks)
        selection = cq.select_context_chunks(chunks, cfg.context_chunks, enabled=cfg.bibliography_filter, query=query,
                                             detector=self.detector if filtering else cq.BibliographyDetector())
        before = tuple(chunks[:cfg.context_chunks])
        if not selection.kept:
            return Prepared(query, "no_context", None, None, retrieval_s, selection, before)
        context = rp.build_context(list(selection.kept), max_chunks=cfg.context_chunks,
                                   token_budget=cfg.context_token_budget, token_counter=self._count)
        return Prepared(query, "ready", context, rp.build_prompt(query, context, self._count), retrieval_s,
                        selection, before)

    def answer(self, query: str) -> GenerationResult:
        query = rp.clean_query(query)
        cfg = self.config
        if not query:
            return self._no_call(query, "empty_query", EMPTY_QUERY_ANSWER, 0.0, None, ())
        provider = self.provider  # fail fast on a missing key / bad provider, before the slow retrieval
        prep = self.prepare(query)
        if prep.status != "ready":
            only_refs = prep.selection is not None and bool(prep.selection.removed)
            return self._no_call(query, prep.status, ONLY_BIBLIOGRAPHY_ANSWER if only_refs else NO_CONTEXT_ANSWER,
                                 prep.retrieval_s, prep.selection, prep.before_filter)
        context, prompt = prep.context, prep.prompt
        assert context is not None and prompt is not None
        request = LLMRequest(prompt.system, prompt.user, cfg.resolved_model, cfg.temperature, cfg.max_output_tokens,
                             cfg.timeout_s)
        outcome = call_with_retries(provider, request, cfg.max_retries, sleep=self._sleep, pacer=self.pacer,
                                    estimated_tokens=prompt.estimated_tokens + cfg.max_output_tokens,
                                    max_retry_wait_s=cfg.max_retry_wait_s)
        return self._assemble(query, context, prompt, outcome, prep)

    # -- internals --------------------------------------------------------------------------------------------
    def _no_call(self, query: str, status: str, message: str, retrieval_s: float, selection: cq.Selection | None,
                 before: Sequence[Any]) -> GenerationResult:
        return GenerationResult(
            query=query, answer=message, status=status, sources=(), cited_labels=(), invalid_citations=(),
            dropped_chunks=(), warnings=(), provider=None, model=None, finish_reason=None, truncated=False,
            usage={"api_called": False},
            timings={"retrieval_s": round(retrieval_s, 3), "llm_s": 0.0, "llm_total_s": 0.0, "attempts": 0,
                     "paced_wait_s": 0.0, "retry_wait_s": 0.0},
            filtered_chunks=selection.removed if selection else (),
            context_before_filter=tuple(getattr(c, "chunk_id", "?") for c in before),
            filter_applied=bool(selection and selection.filter_applied),
            filter_skipped_reason=selection.filter_skipped_reason if selection else None)

    def _assemble(self, query: str, context: rp.Context, prompt: Prompt, outcome: CallOutcome,
                  prep: Prepared) -> GenerationResult:
        response = outcome.response
        selection = prep.selection
        answer = response.text
        labels = [s.label for s in context.sources]
        report = rp.extract_citations(answer, labels)
        abstained = rp.detect_abstention(answer)
        claims = () if abstained else rp.check_claims(answer, context.sources)
        warnings: list[str] = []
        if report.invalid:
            warnings.append(f"the answer cites label(s) that are not in the context: {', '.join(report.invalid)}")
        if not abstained and not report.cited:
            warnings.append("the answer contains no valid citation to the supplied sources")
        weak = [c for c in claims if c.status == "weak_support"]
        uncited = [c for c in claims if c.status == "uncited"]
        better = [c for c in claims if c.better_label]
        if weak:
            warnings.append(f"{len(weak)} sentence(s) have weak lexical support in the source(s) they cite "
                            f"(heuristic; check claim_checks)")
        if uncited:
            warnings.append(f"{len(uncited)} substantive sentence(s) carry no citation")
        if better:
            warnings.append(f"{len(better)} sentence(s) match an uncited source much better than the one cited: "
                            + ", ".join(sorted({f"{c.better_label}" for c in better})))
        if response.truncated:
            warnings.append("the answer was cut off by the output token limit; raise max_output_tokens "
                            "(citations at the end may be missing)")
        elif response.finish_reason and response.finish_reason not in NORMAL_FINISH_REASONS:
            warnings.append(f"unusual finish reason: {response.finish_reason}")
        unknown = rp.find_unknown_arxiv_ids(answer, context.sources)
        if unknown:
            warnings.append(f"the answer names arXiv id(s) that are neither context papers nor in the context text: "
                            f"{', '.join(unknown)}")
        if context.dropped:
            warnings.append(f"{len(context.dropped)} lower-ranked chunk(s) were left out to fit the context token "
                            f"budget ({context.token_budget} estimated tokens)")
        for w in warnings:
            log.warning("%s: %s", query, w)
        usage = {"api_called": True, "prompt_tokens": response.prompt_tokens,
                 "completion_tokens": response.completion_tokens, "total_tokens": response.total_tokens,
                 "reasoning_tokens": response.reasoning_tokens, "estimated_prompt_tokens": prompt.estimated_tokens,
                 "estimated_context_tokens": context.estimated_tokens}
        timings = {"retrieval_s": round(prep.retrieval_s, 3), "llm_s": round(response.latency_s, 3),
                   "llm_total_s": round(outcome.total_s, 3), "attempts": outcome.attempts,
                   "paced_wait_s": round(outcome.paced_wait_s, 3), "retry_wait_s": round(outcome.retry_wait_s, 3)}
        return GenerationResult(
            query=query, answer=answer, status="abstained" if abstained else "answered", sources=context.sources,
            cited_labels=report.cited, invalid_citations=report.invalid, dropped_chunks=context.dropped,
            warnings=tuple(warnings), provider=response.provider, model=response.model,
            finish_reason=response.finish_reason, truncated=response.truncated, usage=usage, timings=timings,
            request_id=response.request_id, prompt=prompt,
            filtered_chunks=selection.removed if selection else (),
            context_before_filter=tuple(getattr(c, "chunk_id", "?") for c in prep.before_filter),
            filter_applied=bool(selection and selection.filter_applied),
            filter_skipped_reason=selection.filter_skipped_reason if selection else None, claim_checks=claims)


def generate_answer(query: str, config: GeneratorConfig | None = None, *, generator: Generator | None = None,
                    ) -> GenerationResult:
    """Answer ``query`` from the corpus. Reads the configuration from the environment unless ``config`` is given."""
    if generator is None:
        generator = Generator(config)
    return generator.answer(query)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _one_line(text: str, n: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def print_sources(sources: Sequence[Source], cited: Sequence[str] = ()) -> None:
    for s in sources:
        mark = "" if not cited else ("  [cited]" if s.label in cited else "  [not cited]")
        move = "" if s.hybrid_rank is None else f", hybrid #{s.hybrid_rank}"
        score = "" if s.rerank_score is None else f"rerank {s.rerank_score:.3f}{move}"
        print(f"  [{s.label}] {s.citation_text()}{mark}\n        {score}  est {s.estimated_tokens} tok  {s.url or ''}"
              f"\n        {_one_line(s.chunk_text)}")


def print_filter(removed: Sequence[cq.Decision], before: Sequence[str], sources: Sequence[Source],
                 applied: bool, skipped: str | None) -> None:
    after = [s.chunk_id for s in sources]
    if not applied:
        print(f"\n  -- Bibliography filter: not applied ({skipped})")
        return
    print(f"\n  -- Bibliography filter: {len(removed)} chunk(s) removed")
    for d in removed:
        print(f"     removed rerank #{d.rank}  {d.chunk_id}  score {d.score:.2f}  ({d.reason})")
    if before:
        print(f"     context before: {[c[:19] for c in before]}\n     context after:  {[c[:19] for c in after]}")


def print_result(r: GenerationResult) -> None:
    print(f"\n{'=' * 100}\nQuestion: {r.query!r}\n{'=' * 100}")
    if r.status in ("no_context", "empty_query"):
        print(f"\n  status: {r.status}  (no API call made)\n  {r.answer}")
        if r.filtered_chunks:
            print_filter(r.filtered_chunks, r.context_before_filter, r.sources, r.filter_applied, r.filter_skipped_reason)
        return
    print(f"\n  provider {r.provider} · model {r.model} · status {r.status} · finish {r.finish_reason}")
    print_filter(r.filtered_chunks, r.context_before_filter, r.sources, r.filter_applied, r.filter_skipped_reason)
    print(f"\n  -- Context sent ({len(r.sources)} sources)")
    print_sources(r.sources, r.cited_labels)
    print("\n  -- Answer\n")
    print("    " + r.answer.replace("\n", "\n    "))
    if r.cited_sources:
        print("\n  -- Citations")
        for s in r.cited_sources:
            print(f"    [{s.label}] {s.citation_text()}\n          {s.url or ''}")
    if r.flagged_claims:
        print("\n  -- Claim checks (lexical heuristic, flagged sentences only)")
        for c in r.flagged_claims:
            extra = f", numbers not in source: {list(c.unsupported_numbers)}" if c.unsupported_numbers else ""
            hint = f", better match: {c.better_label}" if c.better_label else ""
            ov = "" if c.overlap is None else f" overlap {c.overlap:.2f}"
            print(f"    {c.status}{ov}{extra}{hint}: {_one_line(c.sentence, 110)}")
    u, t = r.usage, r.timings
    print(f"\n  -- API: {t['llm_s']}s (total {t['llm_total_s']}s incl. {t['paced_wait_s']}s pacing + {t['retry_wait_s']}s "
          f"retry waits, {t['attempts']} attempt(s)); retrieval+rerank {t['retrieval_s']}s\n     tokens: prompt "
          f"{u.get('prompt_tokens')} · completion {u.get('completion_tokens')} · total {u.get('total_tokens')} · "
          f"reasoning {u.get('reasoning_tokens')}  (estimated prompt {u.get('estimated_prompt_tokens')})")
    for w in r.warnings:
        print(f"  WARNING: {w}")


def print_prepared(p: Prepared, show_prompt: bool) -> None:
    print(f"\n{'=' * 100}\nQuestion: {p.query!r}   [dry run: no API call]\n{'=' * 100}")
    if p.selection is not None:
        sel = p.selection
        print_filter(sel.removed, [getattr(c, "chunk_id", "?") for c in p.before_filter],
                     p.context.sources if p.context else (), sel.filter_applied, sel.filter_skipped_reason)
    if p.context is None or p.prompt is None:
        print(f"  status: {p.status}")
        return
    print(f"\n  -- Context that would be sent ({len(p.context.sources)} sources, ~{p.context.estimated_tokens} est. tokens "
          f"of {p.context.token_budget}; retrieval+rerank {p.retrieval_s:.2f}s)")
    print_sources(p.context.sources)
    if p.context.dropped:
        print(f"  dropped for budget: {[d.chunk_id for d in p.context.dropped]}")
    print(f"\n  prompt ~{p.prompt.estimated_tokens} est. tokens")
    if show_prompt:
        print(f"\n--- SYSTEM ---\n{p.prompt.system}\n--- USER ---\n{p.prompt.user}\n--- END ---")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Grounded RAG answers: hybrid retrieval + rerank + Groq/Gemini.")
    parser.add_argument("queries", nargs="*", help="questions (default: the three sample questions)")
    parser.add_argument("--provider", choices=lp.PROVIDER_NAMES, default=None, help="default: $LLM_PROVIDER or groq")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--context-chunks", type=int, default=None)
    parser.add_argument("--context-token-budget", type=int, default=None)
    parser.add_argument("--candidates", type=int, default=None, help="hybrid candidates to rerank")
    parser.add_argument("--context-pool", type=int, default=None, help="reranked chunks the bibliography filter examines")
    bib = parser.add_mutually_exclusive_group()
    bib.add_argument("--no-bibliography-filter", dest="bibliography_filter", action="store_false", default=None,
                     help="keep reference-list chunks in the context")
    bib.add_argument("--bibliography-filter", dest="bibliography_filter", action="store_true", default=None)
    parser.add_argument("--bibliography-threshold", type=float, default=None)
    parser.add_argument("--timeout", type=float, default=None, help="seconds per API call")
    parser.add_argument("--max-retries", type=int, default=None)
    parser.add_argument("--max-retry-wait", type=float, default=None, help="longest single retry wait, seconds")
    parser.add_argument("--min-interval", type=float, default=None, help="minimum seconds between API calls")
    parser.add_argument("--tokens-per-minute", type=int, default=None, help="pace calls to stay under this token rate")
    parser.add_argument("--dry-run", action="store_true", help="retrieve and build the prompt only; no API call, no key")
    parser.add_argument("--show-prompt", action="store_true", help="print the full prompt (with --dry-run)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except ImportError:  # pragma: no cover - python-dotenv is a declared dependency
        pass
    from src import dense_retrieval as dr
    from src import hybrid_retrieval as hy
    from src.embed_chunks import ChunkFileError, EmbeddingError
    from src.reranker import CandidateError, OverlengthError, QueryTooLongError, RerankerModelError

    try:
        config = GeneratorConfig.from_env(
            provider=args.provider, model=args.model, temperature=args.temperature,
            max_output_tokens=args.max_output_tokens, context_chunks=args.context_chunks,
            context_token_budget=args.context_token_budget, rerank_candidates=args.candidates,
            context_pool=args.context_pool, bibliography_filter=args.bibliography_filter,
            bibliography_threshold=args.bibliography_threshold, timeout_s=args.timeout,
            max_retries=args.max_retries, max_retry_wait_s=args.max_retry_wait,
            min_request_interval_s=args.min_interval, tokens_per_minute=args.tokens_per_minute)
        generator = Generator(config)
        if not args.dry_run:
            generator.provider  # noqa: B018 - validate the key before the slow retrieval starts
    except ProviderConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    queries = args.queries or SAMPLE_QUERIES
    exit_code, payload = 0, {}
    for q in queries:
        try:
            if args.dry_run:
                p = generator.prepare(q)
                payload[q] = {"status": p.status, "sources": [s.to_dict() for s in p.context.sources] if p.context else [],
                              "bibliography_filter": p.selection and {
                                  "applied": p.selection.filter_applied, "skipped_reason": p.selection.filter_skipped_reason,
                                  "removed": [d.to_dict() for d in p.selection.removed],
                                  "context_before_filter": [getattr(c, "chunk_id", "?") for c in p.before_filter]},
                              "prompt": p.prompt.to_dict() if p.prompt else None}
                if not args.json:
                    print_prepared(p, args.show_prompt)
            else:
                r = generator.answer(q)
                payload[q] = r.to_dict(include_prompt=args.show_prompt)
                if not args.json:
                    print_result(r)
        except (hy.HybridAlignmentError, dr.AlignmentError) as exc:
            print(f"ALIGNMENT FAILURE: {exc}", file=sys.stderr)
            return 3
        except ProviderConfigError as exc:
            print(f"configuration error: {exc}", file=sys.stderr)
            return 2
        except ProviderError as exc:
            print(f"error: {type(exc).__name__}: {exc}  (question: {q!r})", file=sys.stderr)
            payload[q] = {"error": f"{type(exc).__name__}: {exc}"}
            exit_code = 4
        except (ContextBudgetError, ContextError, CandidateError, OverlengthError, QueryTooLongError, RerankerModelError,
                hy.HybridRetrievalError, EmbeddingError, ChunkFileError, ValueError, TypeError) as exc:
            print(f"error: {type(exc).__name__}: {exc}  (question: {q!r})", file=sys.stderr)
            return 2
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
