"""Latency and token-usage measurement helpers (``time.perf_counter`` only; no I/O, no network).

Latency statistics are computed over seconds. The 95th percentile uses the NEAREST-RANK method (the smallest value such
that at least 95% of the samples are <= it), which always returns an observed value and is stable for small samples.

Cold-start cost (loading indexes and models, first-call warm-up) is measured separately from warm per-query latency, and
LLM API latency is never mixed into retrieval latency: stages are recorded under separate names and summarised separately.
"""

from __future__ import annotations

import math
import statistics
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

DECIMALS = 6


def percentile_nearest_rank(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile: the value at 1-based position ceil(pct/100 * n) of the sorted samples."""
    if not values:
        raise ValueError("cannot take a percentile of an empty sample")
    if isinstance(pct, bool) or not isinstance(pct, (int, float)) or not 0 < pct <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {pct!r}")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


def _clean(values: Iterable[float]) -> list[float]:
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v) or v < 0:
            raise ValueError(f"invalid latency sample: {v!r}")
        out.append(float(v))
    return out


def summarize_latency(values: Iterable[float]) -> dict[str, Any]:
    """n, mean, median, p95, min, max (seconds). An empty sample gives n=0 and None statistics (no fake zeros)."""
    vals = _clean(values)
    if not vals:
        return {"n": 0, "mean": None, "median": None, "p95": None, "min": None, "max": None}
    r = lambda x: round(x, DECIMALS)  # noqa: E731
    return {"n": len(vals), "mean": r(statistics.fmean(vals)), "median": r(statistics.median(vals)),
            "p95": r(percentile_nearest_rank(vals, 95)), "min": r(min(vals)), "max": r(max(vals))}


def time_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, float]:
    """``(result, seconds)`` of one call, measured with ``time.perf_counter``."""
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - t0


def measure(fn: Callable[[], Any], iterations: int = 3) -> tuple[Any, list[float]]:
    """Call ``fn`` ``iterations`` times; return the FIRST result and every call's seconds.

    The caller is responsible for warming up beforehand so that these are warm latencies. Later results are discarded, but
    callers that care can compare them with the first via ``stable`` checks of their own.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError(f"iterations must be a positive integer, got {iterations!r}")
    first, t = time_call(fn)
    times = [t]
    for _ in range(iterations - 1):
        times.append(time_call(fn)[1])
    return first, times


def summarize_usage(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Totals and per-answer means of LLM token usage, retries and pacing waits.

    Each record looks like ``GenerationResult.to_dict()``: ``usage`` {prompt_tokens, completion_tokens, total_tokens}
    and ``timings`` {llm_s, llm_total_s, attempts, paced_wait_s, retry_wait_s}. Missing or None counts are skipped, not
    treated as 0, and ``n_with_usage`` says how many answers reported tokens at all.
    """
    def num(rec: Mapping[str, Any], section: str, key: str) -> float | None:
        v = (rec.get(section) or {}).get(key)
        return None if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) else float(v)

    def total(section: str, key: str) -> float:
        return sum(v for v in (num(r, section, key) for r in records) if v is not None)

    with_usage = [r for r in records if num(r, "usage", "total_tokens") is not None]
    n = len(records)
    retries = [max(0.0, a - 1) for a in (num(r, "timings", "attempts") for r in records) if a is not None]
    return {
        "answers": n, "n_with_usage": len(with_usage),
        "prompt_tokens": int(total("usage", "prompt_tokens")), "completion_tokens": int(total("usage", "completion_tokens")),
        "total_tokens": int(total("usage", "total_tokens")),
        "mean_total_tokens": round(total("usage", "total_tokens") / len(with_usage), 2) if with_usage else None,
        "retries": int(sum(retries)), "paced_wait_s": round(total("timings", "paced_wait_s"), DECIMALS),
        "retry_wait_s": round(total("timings", "retry_wait_s"), DECIMALS),
        "llm_api_latency": summarize_latency(v for v in (num(r, "timings", "llm_s") for r in records) if v is not None),
    }
