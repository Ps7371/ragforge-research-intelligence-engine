"""Tests for src/evaluation/generation_metrics.py (deterministic baselines) and llm_judge.py (optional judge, fake provider only).

No API is ever called: the judge gets a scripted fake provider, and every test clears the API-key variables.
"""

import json

import pytest

from src import llm_providers as lp
from src import rag_prompt as rp
from src.evaluation import generation_metrics as gm
from src.evaluation import llm_judge as lj
from src.evaluation.dataset import EvalQuery, Judgment

KEY_VARS = ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "EVAL_JUDGE_MODEL", "EVAL_JUDGE_PROVIDER")


@pytest.fixture(autouse=True)
def no_keys_no_network(monkeypatch):
    for name in KEY_VARS:
        monkeypatch.delenv(name, raising=False)
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)


KEY_POINTS = ("retrieval improves factual accuracy", "reranking reorders candidate passages")


def query(answerable=True, key_points=KEY_POINTS):
    cid = "2401.00001v1-c0001-aaaa1111"
    js = (Judgment(cid, "2401.00001", 3, "r", "pooled_review", "0" * 64),) if answerable else ()
    return EvalQuery("q1", "How does retrieval improve factual accuracy?", "Retrieval-Augmented Generation",
                     "factual" if answerable else "unanswerable", "easy", answerable, None if answerable else "not in corpus",
                     "Retrieval improves factual accuracy and reranking reorders passages." if answerable else None,
                     tuple(key_points) if answerable else (), js, (cid,) if answerable else (),
                     ("2401.00001",) if answerable else ())


SOURCE = {"label": "S1", "context_rank": 1, "chunk_id": "2401.00001v1-c0001-aaaa1111", "doc_id": "2401.00001",
          "arxiv_version": "v1", "title": "T", "category": "RAG", "chunk_index": 1, "page_start": 1, "page_end": 1, "url": None,
          "chunk_text": "Retrieval improves the factual accuracy of language model answers. Reranking reorders candidate passages.",
          "rerank_rank": 1, "rerank_score": 1.0, "hybrid_rank": 1, "rrf_score": 0.1, "estimated_tokens": 20}

GOOD = ("Retrieval improves the factual accuracy of language model answers [S1]. "
        "Reranking reorders the candidate passages [S1].")


def record(answer=GOOD, status="ok", **kw):
    return {"answer": answer, "status": status, "sources": [SOURCE], "model": "gen-model", **kw}


# --------------------------------------------------------------------------- #
# Deterministic baselines
# --------------------------------------------------------------------------- #
def test_keypoint_coverage_full_partial_none_and_empty():
    assert gm.keypoint_coverage(GOOD, KEY_POINTS)["coverage"] == 1.0
    assert gm.keypoint_coverage("Retrieval improves factual accuracy.", KEY_POINTS)["coverage"] == 0.5
    assert gm.keypoint_coverage("Bananas are yellow fruit.", KEY_POINTS)["coverage"] == 0.0
    assert gm.keypoint_coverage("", KEY_POINTS)["coverage"] == 0.0
    assert gm.keypoint_coverage(GOOD, [])["coverage"] is None


def test_question_coverage_measures_overlap_with_the_question():
    assert gm.question_coverage("Retrieval improves factual accuracy.", "How does retrieval improve factual accuracy?") > 0.5
    assert gm.question_coverage("Bananas.", "How does retrieval improve factual accuracy?") == 0.0
    assert gm.question_coverage("anything", "") is None


def test_lexical_support_rate_uses_the_claim_checker_and_gives_none_without_checkable_sentences():
    srcs = gm.sources_from_dicts([SOURCE])
    r = gm.lexical_support_rate(GOOD, srcs)
    # the second sentence has fewer than five content words, so it is not a checkable claim
    assert r["checked_sentences"] == 1 and r["rate"] == 1.0
    assert gm.lexical_support_rate("Hello there.", srcs)["rate"] is None  # nothing to check: never 1.0
    assert gm.lexical_support_rate("", srcs)["rate"] is None


def test_unsupported_sentence_lowers_the_support_rate():
    answer = GOOD + " Quantum annealing hardware accelerates stochastic gradient descent training enormously [S1]."
    r = gm.lexical_support_rate(answer, gm.sources_from_dicts([SOURCE]))
    assert r["rate"] is not None and r["rate"] < 1.0


def test_is_abstention_by_status_and_by_text():
    assert gm.is_abstention({"status": "abstained", "answer": "x"})
    assert gm.is_abstention({"status": "no_context", "answer": ""})
    assert gm.is_abstention({"status": "ok", "answer": rp.NO_ANSWER_SENTENCE})
    assert not gm.is_abstention(record())


def test_evaluate_answer_good_answer():
    m = gm.evaluate_answer(query(), record())
    assert m["abstained"] is False and m["keypoint_coverage"] == 1.0
    assert m["lexical_support_rate"] == 1.0 and m["false_abstention"] is False and m["correct_abstention"] is None
    assert "llm_judge" not in m


def test_evaluate_answer_empty_answer_is_scored_zero_coverage():
    m = gm.evaluate_answer(query(), record(answer=""))
    assert m["keypoint_coverage"] == 0.0 and m["answer_chars"] == 0
    assert m["lexical_support_rate"] is None


def test_evaluate_answer_false_abstention_counts_as_zero_coverage():
    m = gm.evaluate_answer(query(), record(answer=rp.NO_ANSWER_SENTENCE, status="abstained"))
    assert m["abstained"] is True and m["false_abstention"] is True and m["keypoint_coverage"] == 0.0


def test_unanswerable_question_correct_abstention_and_wrong_answer():
    good = gm.evaluate_answer(query(False), record(answer=rp.NO_ANSWER_SENTENCE, status="abstained"))
    assert good["correct_abstention"] is True and "keypoint_coverage" not in good
    bad = gm.evaluate_answer(query(False), record())
    assert bad["correct_abstention"] is False and "keypoint_coverage" not in bad
    assert "lexical_support_rate" in bad  # an answer given anyway is still checked for grounding


def test_aggregate_keeps_proxies_and_judge_separate():
    per = {"q1": gm.evaluate_answer(query(), record()),
           "q2": gm.evaluate_answer(query(False), record(answer=rp.NO_ANSWER_SENTENCE, status="abstained")),
           "q3": gm.evaluate_answer(query(), record(answer=rp.NO_ANSWER_SENTENCE, status="abstained"))}
    agg = gm.aggregate_generation(per)
    det = agg["deterministic_proxies"]
    assert det["answerable"] == 2 and det["unanswerable"] == 1
    assert det["correct_abstentions"] == 1 and det["false_abstentions"] == 1 and det["answered_unanswerable"] == 0
    assert det["keypoint_coverage_proxy"] == 0.5
    assert agg["llm_judge"] is None  # judge not run: no numbers, not zeros


def test_metric_kinds_label_proxies_as_proxies():
    assert gm.METRIC_KINDS["keypoint_coverage"] == "lexical_proxy"
    assert gm.METRIC_KINDS["llm_faithfulness"] == "llm_judge"


def test_generate_answers_calls_only_the_function_it_is_given():
    seen = []

    class R:
        def to_dict(self):
            return {"answer": "a"}

    def fake(q):
        seen.append(q)
        return R()

    out = gm.generate_answers([query()], fake)
    assert out == {"q1": {"answer": "a"}} and seen == [query().question]
    assert gm.generate_answers([query(), query(False)], fake, limit=1).keys() == {"q1"}


# --------------------------------------------------------------------------- #
# Judge: parsing
# --------------------------------------------------------------------------- #
CORRECTNESS_OK = {"relevancy": {"score": 1, "rationale": "on topic"},
                  "correctness": {"key_points": [{"point": "x", "verdict": "covered", "evidence": "q"},
                                                 {"point": "y", "verdict": "partial", "evidence": ""}],
                                  "contradictions": [], "rationale": "ok"}}
FAITH_OK = {"claims": [{"claim": "A", "verdict": "supported", "source_label": "S1", "evidence": "e"},
                       {"claim": "B", "verdict": "unsupported", "source_label": None, "evidence": ""}], "rationale": "r"}


def test_extract_json_tolerates_fences_and_prose():
    assert lj.extract_json('{"a": 1}') == {"a": 1}
    assert lj.extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert lj.extract_json('Here is my verdict: {"a": {"b": "}"}} hope it helps') == {"a": {"b": "}"}}
    assert lj.extract_json('{"quote": "she said \\"hi {\\""} trailing') == {"quote": 'she said "hi {"'}


@pytest.mark.parametrize("text", ["", "   ", "no json here", "{broken", "[1, 2]", '"just a string"'])
def test_extract_json_rejects_malformed_replies(text):
    with pytest.raises(lj.JudgeOutputError):
        lj.extract_json(text)


def test_parse_correctness_computes_coverage_from_verdicts():
    p = lj.parse_correctness(CORRECTNESS_OK, ["x", "y"])
    assert p["correctness"]["key_point_coverage"] == 0.75 and p["relevancy"]["score"] == 1.0
    assert p["correctness"]["fully_correct"] is False


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("relevancy"),
    lambda d: d["relevancy"].update(score=0.7),
    lambda d: d["relevancy"].update(score="1"),
    lambda d: d["correctness"].update(key_points=[]),
    lambda d: d["correctness"]["key_points"][0].update(verdict="great"),
    lambda d: d["correctness"].update(contradictions="none"),
])
def test_parse_correctness_rejects_malformed_structure(mutate):
    d = json.loads(json.dumps(CORRECTNESS_OK))
    mutate(d)
    with pytest.raises(lj.JudgeOutputError):
        lj.parse_correctness(d, ["x", "y"])


def test_parse_faithfulness_scores_claims_and_gives_none_without_claims():
    p = lj.parse_faithfulness(FAITH_OK)
    assert p["score"] == 0.5 and p["unsupported_claims"] == 1
    assert lj.parse_faithfulness({"claims": []})["score"] is None
    for bad in ({}, {"claims": "x"}, {"claims": [{"claim": "A", "verdict": "maybe"}]}, {"claims": [{"claim": "", "verdict": "supported"}]}):
        with pytest.raises(lj.JudgeOutputError):
            lj.parse_faithfulness(bad)


# --------------------------------------------------------------------------- #
# Judge: construction, opt-in, budgets, fake provider
# --------------------------------------------------------------------------- #
class ScriptedProvider:
    name = "scripted"

    def __init__(self, *texts, **usage):
        self.texts, self.requests = list(texts), []
        self.usage = {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130, **usage}

    def generate(self, request):
        self.requests.append(request)
        item = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        if isinstance(item, BaseException):
            raise item
        return lp.LLMResponse(text=item, provider="scripted", model="judge-model", finish_reason="stop", truncated=False,
                              reasoning_tokens=None, latency_s=0.5, **self.usage)


def make_judge(*texts, **cfg):
    config = lj.JudgeConfig(model="judge-model", **cfg)
    judge = lj.build_judge(config, enabled=True, provider=ScriptedProvider(*texts))
    judge.sleep = lambda s: None
    return judge


def judge_args(**kw):
    return dict(question="Q?", answer=GOOD, sources=[SOURCE], reference="ref", key_points=["x", "y"], answerable=True,
                abstained=False, generator_model="gen-model", **kw)


def test_judge_is_disabled_unless_explicitly_enabled():
    with pytest.raises(lj.JudgeUnavailable, match="disabled"):
        lj.build_judge(lj.JudgeConfig(), enabled=False)


def test_judge_without_an_api_key_is_unavailable_and_never_reaches_the_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a real provider client was created")

    import groq
    monkeypatch.setattr(groq, "Groq", boom)
    with pytest.raises(lj.JudgeUnavailable) as e:
        lj.build_judge(lj.JudgeConfig(), enabled=True, env={})
    assert "GROQ_API_KEY" in str(e.value)  # names the variable, never a value


def test_judge_config_defaults_and_validation(monkeypatch):
    c = lj.JudgeConfig()
    assert c.temperature == 0.0 and c.provider == "groq" and c.max_questions == 10 and c.max_calls == 20
    assert lj.JudgeConfig(model=" m ").model == " m "  # model strings are passed through untouched
    for bad in ({"max_questions": 0}, {"max_calls": -1}, {"temperature": 3}, {"timeout_s": 0}, {"provider": "openai"}):
        with pytest.raises(ValueError):
            lj.JudgeConfig(**bad)
    e = lj.JudgeConfig.from_env({"EVAL_JUDGE_MODEL": "m1", "EVAL_JUDGE_PROVIDER": "gemini"}, max_questions=3)
    assert (e.provider, e.model, e.max_questions) == ("gemini", "m1", 3)
    assert lj.JudgeConfig.from_env({}, model=None).model is None


def test_judge_scores_an_answer_with_two_calls_and_records_usage():
    j = make_judge(json.dumps(CORRECTNESS_OK), json.dumps(FAITH_OK))
    out = j.judge_answer(**judge_args())
    assert out["relevancy"]["score"] == 1.0 and out["correctness"]["key_point_coverage"] == 0.75
    assert out["faithfulness"]["score"] == 0.5 and out["errors"] == []
    assert j.usage["calls"] == 2 and j.usage["total_tokens"] == 260 and j.usage["prompt_tokens"] == 200
    req = j.provider.requests[0]
    assert req.temperature == 0.0 and req.model == "judge-model"
    assert out["same_model_as_generator"] is False and len(out["calls"]) == 2


def test_judge_flags_when_it_is_the_same_model_as_the_generator():
    j = make_judge(json.dumps(CORRECTNESS_OK), json.dumps(FAITH_OK))
    out = j.judge_answer(**{**judge_args(), "generator_model": "judge-model"})
    assert out["same_model_as_generator"] is True


def test_malformed_judge_output_is_recorded_as_an_error_not_a_score():
    j = make_judge("this is not json", json.dumps(FAITH_OK))
    out = j.judge_answer(**judge_args())
    assert out["correctness"] is None and out["relevancy"] is None
    assert out["errors"][0]["call"] == "correctness_relevancy" and out["errors"][0]["type"] == "JudgeOutputError"
    assert out["faithfulness"]["score"] == 0.5  # the other call is unaffected
    assert j.usage["failed_calls"] == 1


def test_truncated_judge_reply_is_an_error():
    j = make_judge(json.dumps(CORRECTNESS_OK))
    j.provider.generate = lambda request: lp.LLMResponse("{", "s", "m", "length", True, 1, 1, 2, None, 0.1)
    out = j.judge_answer(**judge_args())
    assert out["errors"] and "cut off" in out["errors"][0]["message"]


def test_provider_errors_are_recorded_and_do_not_abort_the_judge():
    j = make_judge(lp.ProviderAuthError("bad credentials"))
    out = j.judge_answer(**judge_args())
    assert [e["type"] for e in out["errors"]] == ["ProviderAuthError", "ProviderAuthError"]
    assert out["correctness"] is None and out["faithfulness"] is None


def test_abstained_and_unanswerable_answers_skip_the_calls_they_do_not_need():
    j = make_judge(json.dumps(FAITH_OK))
    out = j.judge_answer(**{**judge_args(), "abstained": True})
    assert j.usage["calls"] == 0 and out["faithfulness"] is None
    out = j.judge_answer(**{**judge_args(), "answerable": False, "reference": None})
    assert j.usage["calls"] == 1 and out["correctness"] is None and out["faithfulness"]["score"] == 0.5


def test_question_budget_is_enforced():
    j = make_judge(json.dumps(CORRECTNESS_OK), json.dumps(FAITH_OK), max_questions=1, max_calls=10)
    j.judge_answer(**judge_args())
    with pytest.raises(lj.JudgeBudgetExceeded, match="question budget"):
        j.judge_answer(**judge_args())


def test_call_budget_is_enforced_before_any_extra_request():
    j = make_judge(json.dumps(CORRECTNESS_OK), json.dumps(FAITH_OK), max_questions=5, max_calls=1)
    with pytest.raises(lj.JudgeBudgetExceeded, match="call budget"):
        j.judge_answer(**judge_args())
    assert len(j.provider.requests) == 1  # the second call was never sent


def test_evaluate_answer_attaches_judge_verdicts_beside_the_deterministic_metrics():
    j = make_judge(json.dumps(CORRECTNESS_OK), json.dumps(FAITH_OK))
    m = gm.evaluate_answer(query(), record(), judge=j)
    assert m["keypoint_coverage"] == 1.0  # the deterministic proxy is unchanged by the judge
    assert m["llm_judge"]["correctness"]["key_point_coverage"] == 0.75
    agg = gm.aggregate_generation({"q1": m})
    assert agg["deterministic_proxies"]["keypoint_coverage_proxy"] == 1.0
    assert agg["llm_judge"]["correctness_key_point_coverage"] == 0.75 and agg["llm_judge"]["faithfulness"] == 0.5
