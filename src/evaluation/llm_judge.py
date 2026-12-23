"""OPTIONAL LLM judge for answer correctness, answer relevancy and faithfulness (never used unless explicitly enabled).

Safety properties, all enforced in code and covered by tests:

* Disabled by default. ``build_judge(..., enabled=False)`` raises ``JudgeUnavailable``; nothing in this module touches the
  network at import time or when constructing prompts/parsers.
* A missing API key raises ``JudgeUnavailable`` with a message that never contains a key value.
* The judge model is configured separately from the generator model (``JudgeConfig.model`` / ``EVAL_JUDGE_MODEL``). If it is
  the same model that wrote the answers the result is flagged ``same_model_as_generator`` (self-preference bias).
* Temperature is 0 by default. Replies must be ONE JSON object; anything else is a ``JudgeOutputError`` that is recorded
  as a failed judgment (score None) and never turned into a number.
* A budget caps the number of questions judged and the number of API calls (``JudgeBudget``); exceeding it stops judging.
* Every verdict stores the judge's evidence and rationale, plus token usage, latency and model name. Prices are not
  hard-coded, so cost is reported as token counts.

Two calls per answered question: (A) correctness + relevancy, which sees the question, reference answer, key points and
answer but NO retrieved context; (B) faithfulness, which sees the answer and the numbered sources it was given.
Judge results are reported separately from the deterministic proxies, never blended with them.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from src import llm_providers as lp
from src.generator import call_with_retries

log = logging.getLogger("llm_judge")

JUDGE_ENV_MODEL = "EVAL_JUDGE_MODEL"
JUDGE_ENV_PROVIDER = "EVAL_JUDGE_PROVIDER"
KEYPOINT_VERDICTS = {"covered": 1.0, "partial": 0.5, "missing": 0.0}
CLAIM_VERDICTS = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0}
RELEVANCY_SCORES = (0.0, 0.5, 1.0)
MAX_SOURCE_CHARS = 2500


class JudgeUnavailable(RuntimeError):
    """The judge is not enabled, or its provider cannot be created (missing key, unknown provider, ...)."""


class JudgeBudgetExceeded(RuntimeError):
    """The configured question or API-call budget is used up."""


class JudgeOutputError(ValueError):
    """The judge's reply was not valid JSON of the requested shape."""


@dataclass(frozen=True)
class JudgeConfig:
    provider: str = "groq"
    model: str | None = None
    temperature: float = 0.0
    max_output_tokens: int = 1800
    timeout_s: float = 90.0
    max_questions: int = 10
    max_calls: int = 20
    max_retries: int = 2

    def __post_init__(self) -> None:
        object.__setattr__(self, "provider", lp.normalise_provider(self.provider))
        for name in ("max_questions", "max_calls", "max_output_tokens", "max_retries"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < (0 if name == "max_retries" else 1):
                raise ValueError(f"{name} must be a positive integer, got {v!r}")
        if not isinstance(self.temperature, (int, float)) or isinstance(self.temperature, bool) or not 0 <= self.temperature <= 2:
            raise ValueError(f"temperature must be between 0 and 2, got {self.temperature!r}")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")

    @property
    def resolved_model(self) -> str:
        return self.model or lp.DEFAULT_MODELS[self.provider]

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **overrides: Any) -> "JudgeConfig":
        import os
        env = os.environ if env is None else env
        values: dict[str, Any] = {}
        if (env.get(JUDGE_ENV_PROVIDER) or "").strip():
            values["provider"] = env[JUDGE_ENV_PROVIDER].strip()
        if (env.get(JUDGE_ENV_MODEL) or "").strip():
            values["model"] = env[JUDGE_ENV_MODEL].strip()
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)


@dataclass
class JudgeBudget:
    max_questions: int
    max_calls: int
    questions: int = 0
    calls: int = 0

    def start_question(self) -> None:
        if self.questions >= self.max_questions:
            raise JudgeBudgetExceeded(f"judge question budget of {self.max_questions} used up")
        self.questions += 1

    def spend_call(self) -> None:
        if self.calls >= self.max_calls:
            raise JudgeBudgetExceeded(f"judge API-call budget of {self.max_calls} used up")
        self.calls += 1


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = ("You are a strict, impartial evaluator of question-answering systems. Judge ONLY from the material given in the "
                 "user message; use no outside knowledge. Reply with ONE JSON object and nothing else: no prose before or "
                 "after it, no markdown fences. Quote short pieces of the given text as evidence.")

CORRECTNESS_TEMPLATE = """Question: {question}

Reference answer: {reference}

Expected key points:
{key_points}

Answer to evaluate:
\"\"\"
{answer}
\"\"\"

Evaluate two things.
1. relevancy: does the answer address the question that was asked? score 1 = directly answers it, 0.5 = partly or indirectly, 0 = does not answer it.
2. correctness: for EACH expected key point, in the given order, say whether the answer states it: "covered" (stated and consistent with the reference), "partial", or "missing". List "contradictions": statements in the answer that contradict the reference answer (empty list if none).

Return exactly this JSON shape:
{{"relevancy": {{"score": 0 | 0.5 | 1, "rationale": "<one sentence>"}},
  "correctness": {{"key_points": [{{"point": "<key point text>", "verdict": "covered" | "partial" | "missing", "evidence": "<short quote from the answer, or empty>"}}],
                   "contradictions": [{{"answer_statement": "<quote>", "reference_fact": "<quote>"}}],
                   "rationale": "<one sentence>"}}}}"""

FAITHFULNESS_TEMPLATE = """Sources the answer was written from (each has a label):
{sources}

Answer to evaluate:
\"\"\"
{answer}
\"\"\"

List every substantive factual claim in the answer (skip greetings, hedges and statements that the sources lack information). For EACH claim decide whether ANY of the sources supports it: "supported" (a source states it), "partial" (a source supports only part of it, or only loosely), or "unsupported" (no source states it). Judge support by meaning, not by citation markers: a citation does not make a claim supported, and a missing citation does not make it unsupported.

Return exactly this JSON shape:
{{"claims": [{{"claim": "<claim>", "verdict": "supported" | "partial" | "unsupported", "source_label": "<label such as S2, or null>", "evidence": "<short quote from the source, or empty>"}}],
  "rationale": "<one sentence>"}}"""


def _bullets(items: Sequence[str]) -> str:
    return "\n".join(f"- {x}" for x in items) or "- (none)"


def build_correctness_prompt(question: str, reference: str, key_points: Sequence[str], answer: str) -> str:
    return CORRECTNESS_TEMPLATE.format(question=question, reference=reference, key_points=_bullets(key_points), answer=answer)


def build_faithfulness_prompt(answer: str, sources: Sequence[Mapping[str, Any]]) -> str:
    blocks = [f"[{s['label']}] {' '.join(str(s['chunk_text']).split())[:MAX_SOURCE_CHARS]}" for s in sources]
    return FAITHFULNESS_TEMPLATE.format(sources="\n\n".join(blocks) or "(no sources)", answer=answer)


# --------------------------------------------------------------------------- #
# Parsing and validation
# --------------------------------------------------------------------------- #
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _first_object(body: str) -> Any | None:
    """The first balanced ``{...}`` in ``body`` that parses as JSON (string contents and escapes are respected)."""
    start = body.find("{")
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(body)):
            ch = body[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(body[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = body.find("{", start + 1)
    return None


def extract_json(text: str) -> dict[str, Any]:
    """The first JSON object in ``text`` (markdown fences and surrounding prose tolerated). Else ``JudgeOutputError``."""
    if not isinstance(text, str) or not text.strip():
        raise JudgeOutputError("the judge returned an empty reply")
    body = _FENCE.sub("", text.strip())
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        obj = _first_object(body)
        if obj is None:
            raise JudgeOutputError("the judge reply contains no valid JSON object") from None
    if not isinstance(obj, dict):
        raise JudgeOutputError("the judge reply is JSON but not an object")
    return obj

def _text(v: Any, field_name: str, allow_empty: bool = True) -> str:
    if v is None and allow_empty:
        return ""
    if not isinstance(v, str) or (not allow_empty and not v.strip()):
        raise JudgeOutputError(f"{field_name} must be a string")
    return v


def parse_correctness(obj: Mapping[str, Any], key_points: Sequence[str]) -> dict[str, Any]:
    rel, cor = obj.get("relevancy"), obj.get("correctness")
    if not isinstance(rel, Mapping) or not isinstance(cor, Mapping):
        raise JudgeOutputError("reply needs 'relevancy' and 'correctness' objects")
    score = rel.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or float(score) not in RELEVANCY_SCORES:
        raise JudgeOutputError(f"relevancy.score must be one of {RELEVANCY_SCORES}, got {score!r}")
    kps = cor.get("key_points")
    if not isinstance(kps, list) or len(kps) != len(key_points):
        raise JudgeOutputError(f"correctness.key_points must list all {len(key_points)} key points in order")
    rows = []
    for given, expected in zip(kps, key_points):
        if not isinstance(given, Mapping) or given.get("verdict") not in KEYPOINT_VERDICTS:
            raise JudgeOutputError(f"key point verdict must be one of {sorted(KEYPOINT_VERDICTS)}")
        rows.append({"point": expected, "verdict": given["verdict"], "evidence": _text(given.get("evidence"), "evidence")})
    contradictions = cor.get("contradictions", [])
    if not isinstance(contradictions, list) or not all(isinstance(c, Mapping) for c in contradictions):
        raise JudgeOutputError("correctness.contradictions must be a list of objects")
    coverage = sum(KEYPOINT_VERDICTS[r["verdict"]] for r in rows) / len(rows)
    return {"relevancy": {"score": float(score), "rationale": _text(rel.get("rationale"), "rationale")},
            "correctness": {"key_point_coverage": round(coverage, 6), "key_points": rows,
                            "contradictions": [dict(c) for c in contradictions],
                            "fully_correct": coverage == 1.0 and not contradictions,
                            "rationale": _text(cor.get("rationale"), "rationale")}}


def parse_faithfulness(obj: Mapping[str, Any]) -> dict[str, Any]:
    claims = obj.get("claims")
    if not isinstance(claims, list):
        raise JudgeOutputError("reply needs a 'claims' list")
    rows = []
    for c in claims:
        if not isinstance(c, Mapping) or c.get("verdict") not in CLAIM_VERDICTS:
            raise JudgeOutputError(f"claim verdict must be one of {sorted(CLAIM_VERDICTS)}")
        rows.append({"claim": _text(c.get("claim"), "claim", allow_empty=False), "verdict": c["verdict"],
                     "source_label": c.get("source_label") if isinstance(c.get("source_label"), str) else None,
                     "evidence": _text(c.get("evidence"), "evidence")})
    score = (sum(CLAIM_VERDICTS[r["verdict"]] for r in rows) / len(rows)) if rows else None  # no claims: no score, not 1.0
    return {"score": None if score is None else round(score, 6), "claims": rows,
            "unsupported_claims": sum(r["verdict"] == "unsupported" for r in rows),
            "rationale": _text(obj.get("rationale"), "rationale")}


# --------------------------------------------------------------------------- #
# The judge
# --------------------------------------------------------------------------- #
@dataclass
class LLMJudge:
    config: JudgeConfig
    provider: Any
    budget: JudgeBudget = field(init=False)
    sleep: Callable[[float], None] = time.sleep
    usage: dict[str, Any] = field(default_factory=lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                                           "total_tokens": 0, "latency_s": 0.0, "failed_calls": 0})

    def __post_init__(self) -> None:
        self.budget = JudgeBudget(self.config.max_questions, self.config.max_calls)

    def _call(self, user: str) -> tuple[dict[str, Any], dict[str, Any]]:
        self.budget.spend_call()
        request = lp.LLMRequest(SYSTEM_PROMPT, user, self.config.resolved_model, self.config.temperature,
                                self.config.max_output_tokens, self.config.timeout_s)
        outcome = call_with_retries(self.provider, request, self.config.max_retries, sleep=self.sleep)
        r = outcome.response
        self.usage["calls"] += 1
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            self.usage[k] += getattr(r, k) or 0
        self.usage["latency_s"] = round(self.usage["latency_s"] + outcome.total_s, 6)
        call_usage = {"prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                      "total_tokens": r.total_tokens, "latency_s": round(outcome.total_s, 6), "attempts": outcome.attempts,
                      "truncated": r.truncated}
        if r.truncated:
            raise JudgeOutputError("the judge reply was cut off by the output-token limit")
        return extract_json(r.text), call_usage

    def judge_answer(self, *, question: str, answer: str, sources: Sequence[Mapping[str, Any]], reference: str | None,
                     key_points: Sequence[str], answerable: bool, abstained: bool, generator_model: str | None = None) -> dict[str, Any]:
        """Judge one answer. Returns verdict sections (each possibly ``None`` with an ``error``), usage and flags."""
        self.budget.start_question()
        out: dict[str, Any] = {"judge_model": self.config.resolved_model, "judge_provider": self.config.provider,
                               "same_model_as_generator": bool(generator_model) and generator_model == self.config.resolved_model,
                               "relevancy": None, "correctness": None, "faithfulness": None, "errors": [], "calls": []}
        if not abstained and answerable and reference:
            try:
                obj, u = self._call(build_correctness_prompt(question, reference, key_points, answer))
                out["calls"].append(u)
                parsed = parse_correctness(obj, key_points)
                out["relevancy"], out["correctness"] = parsed["relevancy"], parsed["correctness"]
            except JudgeBudgetExceeded:
                raise
            except (JudgeOutputError, lp.ProviderError) as exc:
                self.usage["failed_calls"] += 1
                out["errors"].append({"call": "correctness_relevancy", "type": type(exc).__name__, "message": str(exc)[:300]})
        if not abstained and sources:
            try:
                obj, u = self._call(build_faithfulness_prompt(answer, sources))
                out["calls"].append(u)
                out["faithfulness"] = parse_faithfulness(obj)
            except JudgeBudgetExceeded:
                raise
            except (JudgeOutputError, lp.ProviderError) as exc:
                self.usage["failed_calls"] += 1
                out["errors"].append({"call": "faithfulness", "type": type(exc).__name__, "message": str(exc)[:300]})
        return out


def build_judge(config: JudgeConfig, *, enabled: bool, env: Mapping[str, str] | None = None,
                provider: Any | None = None) -> LLMJudge:
    """Create the judge. ``enabled`` must be True (the explicit user opt-in); ``provider`` is for tests."""
    if not enabled:
        raise JudgeUnavailable("the LLM judge is disabled; enable it explicitly (--llm-judge)")
    if provider is None:
        try:
            provider = lp.create_provider(config.provider, env)
        except lp.ProviderError as exc:  # ProviderConfigError: missing key / bad provider; its message never holds a key
            raise JudgeUnavailable(f"cannot create the {config.provider} judge provider: {exc}") from None
    return LLMJudge(config, provider)

