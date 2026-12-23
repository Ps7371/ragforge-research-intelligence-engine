"""Tests for src/evaluation/performance_metrics.py (no models, no network; clocks are real but only ordering is asserted)."""

import time

import pytest

from src.evaluation import performance_metrics as pm


def test_percentile_nearest_rank_returns_observed_values():
    v = [10, 20, 30, 40, 50]
    assert pm.percentile_nearest_rank(v, 50) == 30
    assert pm.percentile_nearest_rank(v, 95) == 50
    assert pm.percentile_nearest_rank(v, 20) == 10
    assert pm.percentile_nearest_rank([7], 95) == 7
    assert pm.percentile_nearest_rank([3, 1, 2], 100) == 3  # unsorted input


@pytest.mark.parametrize("pct", [0, -5, 101, True, "95", None])
def test_percentile_rejects_bad_percentiles(pct):
    with pytest.raises(ValueError):
        pm.percentile_nearest_rank([1, 2], pct)


def test_percentile_of_empty_is_an_error():
    with pytest.raises(ValueError):
        pm.percentile_nearest_rank([], 95)


def test_summarize_latency_statistics():
    s = pm.summarize_latency([0.1, 0.2, 0.3, 0.4, 1.0])
    assert s["n"] == 5
    assert s["mean"] == pytest.approx(0.4)
    assert s["median"] == pytest.approx(0.3)
    assert s["p95"] == pytest.approx(1.0)
    assert s["min"] == pytest.approx(0.1) and s["max"] == pytest.approx(1.0)


def test_summarize_latency_even_count_median_interpolates():
    assert pm.summarize_latency([1, 2, 3, 4])["median"] == pytest.approx(2.5)


def test_summarize_latency_single_sample():
    s = pm.summarize_latency([0.25])
    assert s["median"] == s["p95"] == s["min"] == s["max"] == s["mean"] == 0.25


def test_summarize_latency_empty_gives_none_not_zero():
    s = pm.summarize_latency([])
    assert s == {"n": 0, "mean": None, "median": None, "p95": None, "min": None, "max": None}


@pytest.mark.parametrize("bad", [[-0.1], [float("nan")], ["1"], [None], [True]])
def test_summarize_latency_rejects_invalid_samples(bad):
    with pytest.raises(ValueError):
        pm.summarize_latency(bad)


def test_stages_are_aggregated_independently():
    """Retrieval and LLM latency must never be pooled: each stage has its own summary."""
    retrieval, llm = pm.summarize_latency([0.05, 0.06, 0.07]), pm.summarize_latency([2.0, 3.0])
    assert retrieval["median"] == pytest.approx(0.06) and llm["median"] == pytest.approx(2.5)


def test_time_call_returns_result_and_elapsed_seconds():
    result, seconds = pm.time_call(lambda a, b=2: a + b, 1, b=4)
    assert result == 5 and seconds >= 0.0
    _, slept = pm.time_call(time.sleep, 0.02)
    assert slept >= 0.015


def test_time_call_propagates_exceptions():
    def boom():
        raise RuntimeError("x")
    with pytest.raises(RuntimeError):
        pm.time_call(boom)


def test_measure_runs_n_times_and_returns_the_first_result():
    calls = []

    def fn():
        calls.append(1)
        return len(calls)

    first, times = pm.measure(fn, 3)
    assert first == 1 and len(times) == 3 and len(calls) == 3


@pytest.mark.parametrize("n", [0, -1, 1.5, True, None])
def test_measure_rejects_bad_iteration_counts(n):
    with pytest.raises(ValueError):
        pm.measure(lambda: 1, n)


def rec(prompt=100, completion=20, llm_s=1.0, attempts=1, paced=0.0, retry=0.0):
    return {"usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion},
            "timings": {"llm_s": llm_s, "attempts": attempts, "paced_wait_s": paced, "retry_wait_s": retry}}


def test_summarize_usage_totals_retries_and_waits():
    s = pm.summarize_usage([rec(100, 20, 1.0), rec(200, 40, 3.0, attempts=3, paced=0.5, retry=2.0)])
    assert (s["answers"], s["n_with_usage"]) == (2, 2)
    assert (s["prompt_tokens"], s["completion_tokens"], s["total_tokens"]) == (300, 60, 360)
    assert s["mean_total_tokens"] == 180.0
    assert s["retries"] == 2  # attempts - 1, summed
    assert s["paced_wait_s"] == pytest.approx(0.5) and s["retry_wait_s"] == pytest.approx(2.0)
    assert s["llm_api_latency"]["median"] == pytest.approx(2.0) and s["llm_api_latency"]["n"] == 2


def test_summarize_usage_skips_missing_counts_instead_of_counting_zero():
    s = pm.summarize_usage([rec(100, 20), {"usage": {"prompt_tokens": None, "total_tokens": None}, "timings": {}}, {}])
    assert s["answers"] == 3 and s["n_with_usage"] == 1
    assert s["total_tokens"] == 120 and s["mean_total_tokens"] == 120.0
    assert s["llm_api_latency"]["n"] == 1


def test_summarize_usage_of_nothing():
    s = pm.summarize_usage([])
    assert s["answers"] == 0 and s["total_tokens"] == 0 and s["mean_total_tokens"] is None
    assert s["llm_api_latency"]["n"] == 0
