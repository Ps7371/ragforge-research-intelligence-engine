"""CLI / integration tests for src/evaluation/run_evaluation.py and report.py.

Everything external is faked: retrieval backends, the LLM provider and the generator. The real dataset and the real canonical
chunk file are READ (never written). A socket guard and SDK guards make any accidental network or API use fail the test.
"""

import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import llm_providers as lp
from src.evaluation import dataset as ds
from src.evaluation import evaluate_retrieval as er
from src.evaluation import report
from src.evaluation import run_evaluation as run

pytestmark = pytest.mark.skipif(not ds.DATASET_PATH.is_file() or not ds.CHUNKS_PATH.is_file(),
                                reason="evaluation dataset or canonical chunks not present")

KEY_VARS = ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "EVAL_JUDGE_MODEL", "EVAL_JUDGE_PROVIDER", "LLM_PROVIDER",
            "LLM_MODEL")
FAKE_KEY = "gsk_" + "A1b2C3d4" * 5  # looks like a key; only ever used in this test module


@pytest.fixture(autouse=True)
def hermetic(monkeypatch):
    for name in KEY_VARS:
        monkeypatch.delenv(name, raising=False)
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)

    def no_network(*a, **k):
        raise AssertionError("network access attempted in a unit test")

    monkeypatch.setattr(socket.socket, "connect", no_network)

    def boom(*a, **k):
        raise AssertionError("a real SDK client was constructed in a unit test")

    import groq
    monkeypatch.setattr(groq, "Groq", boom)
    from google import genai
    monkeypatch.setattr(genai, "Client", boom)
    monkeypatch.setattr("src.embed_chunks.resolve_cached_revision", lambda name: "testrevision0000")


@pytest.fixture(scope="module")
def dataset():
    return ds.load_dataset()


@pytest.fixture(scope="module")
def chunk_store():
    return ds.load_chunk_store()


class Backends:
    """Rankings derived from the dataset's own judgments (relevant chunks first), so metrics are predictable."""

    def __init__(self, dataset, store):
        self.by_q = {q.question: q for q in dataset.queries}
        self.store = store
        self.calls = []

    def ids(self, q, worse=False):
        ranked = sorted(q.judgments, key=lambda j: -j.grade)
        ids = [j.chunk_id for j in ranked]
        if worse:
            ids = ids[::-1]
        return ids

    def results(self, name, query, k, attr, worse=False):
        self.calls.append(name)
        q = self.by_q[query]
        return [SimpleNamespace(chunk_id=c, doc_id=c.split("v")[0], chunk_text=self.store[c]["chunk_text"], **{attr: 10.0 - i})
                for i, c in enumerate(self.ids(q, worse)[:k])]

    def make(self):
        def select(chunks, n, detector=None, enabled=True, query=None):
            return SimpleNamespace(kept=list(chunks)[:n], removed=[], filter_applied=False)

        return er.Backends(
            bm25=lambda q, k: self.results("bm25", q, k, "score", worse=True),
            dense=lambda q, k: self.results("dense", q, k, "score"),
            hybrid=lambda q, k: self.results("hybrid", q, k, "rrf_score"),
            rerank=lambda q, k, c: self.results("rerank", q, k, "rerank_score"),
            select=select, detector=lambda: None, rerank_only=lambda q, pool, k: list(pool)[:k])


@pytest.fixture
def backends(dataset, chunk_store):
    return Backends(dataset, chunk_store)


def main(args, backends, tmp_path, **kw):
    out = tmp_path / "results"
    code = run.main([*args, "--output-dir", str(out), "--repeats", "1", "--iterations", "1"], backends=backends.make(), **kw)
    return code, out


def load(out, name):
    return json.loads((out / name).read_text(encoding="utf-8"))


QS = ["--queries", "q001,q002,q030"]  # two answerable queries and one unanswerable query


def protected_hashes():
    paths = [ds.DATASET_PATH, ds.CHUNKS_PATH, ds.PROJECT_ROOT / "storage" / "embeddings" / "embedding_manifest.json"]
    return {str(p): ds.sha256_file(p) for p in paths if p.is_file()}


# --------------------------------------------------------------------------- #
# Retrieval mode: offline by default
# --------------------------------------------------------------------------- #
def test_retrieval_mode_writes_the_documented_outputs_and_needs_no_api(backends, tmp_path):
    before = protected_hashes()
    code, out = main(["--mode", "retrieval", *QS, "--k", "1,3,5"], backends, tmp_path, env={})
    assert code == 0
    for name in ("retrieval_results.json", "retrieval_summary.csv", "evaluation_report.md"):
        assert (out / name).is_file(), name
    assert protected_hashes() == before  # dataset and canonical chunks untouched


@pytest.mark.skipif(not (ds.CHUNKS_PATH.parents[2] / "storage" / "embeddings" / "embedding_manifest.json").is_file(),
                    reason="embeddings are not published; run `python -m src.embed_chunks` to create them")
def test_retrieval_results_contain_provenance_metrics_and_per_query_records(backends, tmp_path):
    _, out = main(["--mode", "retrieval", *QS, "--k", "1,3,5"], backends, tmp_path, env={})
    doc = load(out, "retrieval_results.json")
    prov = doc["provenance"]
    assert prov["dataset"]["sha256"] == ds.sha256_file(ds.DATASET_PATH)
    assert prov["chunks"]["sha256"] == ds.sha256_file(ds.CHUNKS_PATH) and prov["chunks"]["matches_embedding_manifest"] in (True, False)
    assert prov["embeddings"]["model"] and prov["reranker"]["model"] and prov["reranker"]["revision"] == "testrevision0000"
    assert prov["settings"]["ks"] == [1, 3, 5] and prov["generated_at"].endswith("Z")
    assert set(doc["configurations"]) == set(er.CONFIGS)
    assert doc["queries"]["included_in_metrics"] == ["q001", "q002"]
    assert doc["queries"]["excluded"] == [{"query_id": "q030", "reason": "unanswerable"}]
    rec = doc["per_query_retrievals"]["bm25"][0]
    assert {"query_id", "query", "chunk_ids", "document_ids", "ranks", "scores", "relevance_labels", "latency_s",
            "configuration"} <= set(rec)
    # the dataset-ordered fakes rank relevant chunks first for dense/hybrid and last for bm25
    agg = {c: v["metrics"]["aggregate"] for c, v in doc["configurations"].items()}
    assert agg["hybrid"]["ndcg@5"] > agg["bm25"]["ndcg@5"] and agg["hybrid"]["hit_rate@1"] == 1.0


def test_summary_csv_has_one_row_per_configuration(backends, tmp_path):
    _, out = main(["--mode", "retrieval", *QS, "--k", "1,5"], backends, tmp_path, env={})
    lines = (out / "retrieval_summary.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("configuration,label,queries_included,precision@1") and len(lines) == 1 + len(er.CONFIGS)
    assert "mrr" in lines[0] and "median_latency_s" in lines[0]


def test_config_subset_and_limit_options(backends, tmp_path):
    code, out = main(["--mode", "retrieval", "--limit", "2", "--configs", "bm25,hybrid", "--k", "1,5"], backends, tmp_path, env={})
    doc = load(out, "retrieval_results.json")
    assert code == 0 and set(doc["configurations"]) == {"bm25", "hybrid"}
    assert len(doc["queries"]["evaluated"]) == 2
    assert "Per-query comparisons need" in (out / "evaluation_report.md").read_text(encoding="utf-8")


def test_bad_arguments_are_usage_errors(backends, tmp_path, capsys):
    for args in (["--queries", "q999"], ["--configs", "magic"], ["--limit", "0"], ["--top-k", "3", "--k", "5"]):
        code, _ = main(["--mode", "retrieval", *args], backends, tmp_path, env={})
        assert code == 2, args
    for args in (["--iterations", "0"], ["--repeats", "0"], ["--judge-limit", "0"]):  # the helper would override these flags
        code = run.main(["--mode", "retrieval", *args, "--output-dir", str(tmp_path / "x")], backends=backends.make(), env={})
        assert code == 2, args
    assert "unknown query id" in capsys.readouterr().err


def test_a_changed_chunk_file_or_label_is_an_integrity_error_not_a_silent_run(backends, tmp_path, dataset, monkeypatch, capsys):
    monkeypatch.setattr(ds, "verify_against_chunks", lambda d, *a, **k: ["q001: chunk X text changed since it was judged"])
    code, out = main(["--mode", "retrieval", *QS], backends, tmp_path, env={})
    assert code == 3 and not out.exists()
    assert "integrity" in capsys.readouterr().err


def test_results_are_reproducible_apart_from_timing_fields(dataset, chunk_store, tmp_path):
    docs = []
    for name in ("a", "b"):
        b = Backends(dataset, chunk_store)
        code = run.main(["--mode", "retrieval", *QS, "--repeats", "1", "--output-dir", str(tmp_path / name)], backends=b.make(), env={})
        assert code == 0
        docs.append(run.strip_volatile(load(tmp_path / name, "retrieval_results.json")))
    assert docs[0] == docs[1]
    assert json.dumps(docs[0], sort_keys=True) == json.dumps(docs[1], sort_keys=True)


def test_strip_volatile_removes_timing_and_platform_fields_recursively():
    doc = {"generated_at": "t", "a": {"latency_s": [1], "keep": 1, "cold_start_s": {"x": 1}}, "l": [{"python": "3", "k": 2}]}
    assert run.strip_volatile(doc) == {"a": {"keep": 1}, "l": [{"k": 2}]}


# --------------------------------------------------------------------------- #
# Context and performance modes
# --------------------------------------------------------------------------- #
def test_context_mode_uses_manual_labels_and_no_api(backends, tmp_path):
    code, out = main(["--mode", "context", *QS], backends, tmp_path, env={})
    assert code == 0
    doc = load(out, "context_results.json")
    assert set(doc["configurations"]) == {"hybrid", "hybrid_rerank", "hybrid_rerank_filter"}
    agg = doc["configurations"]["hybrid"]["aggregate"]
    assert agg["queries"] == 2 and agg["contextual_recall"] > 0 and 0 <= agg["context_relevancy"] <= 1
    assert "context_results.json" and not (out / "retrieval_results.json").exists()
    assert "Context metrics" in (out / "evaluation_report.md").read_text(encoding="utf-8")


def test_performance_mode_reports_stages_cold_start_and_no_llm_numbers(backends, tmp_path):
    code, out = main(["--mode", "performance", *QS], backends, tmp_path, env={})
    assert code == 0
    doc = load(out, "performance_results.json")
    stages = doc["warm_latency_s"]
    assert set(stages) == {"bm25", "dense", "hybrid_candidates", "rerank", "bibliography_filter", "total_retrieval_pipeline"}
    assert all(v["n"] == 3 for v in stages.values())  # 3 queries x 1 iteration
    assert set(doc["cold_start_s"]) == {"bm25", "dense", "hybrid", "rerank", "filter"}
    assert doc["llm"]["measured"] is False  # nothing was generated, so there is no LLM latency or token number
    for v in stages.values():
        assert v["min"] <= v["median"] <= v["max"] and v["median"] <= v["p95"] <= v["max"]


def test_run_performance_requires_a_rerank_backend_and_queries(dataset):
    bad = er.Backends(bm25=lambda q, k: [], dense=lambda q, k: [], hybrid=lambda q, k: [], rerank=lambda q, k, c: [],
                      select=lambda *a, **k: None)
    with pytest.raises(ValueError, match="rerank_only"):
        run.run_performance(dataset.queries[:1], bad, er.RetrievalSettings(), 1)


# --------------------------------------------------------------------------- #
# Generation / citation / judge: opt-in only
# --------------------------------------------------------------------------- #
def make_answers(dataset, tmp_path, ids=("q001", "q002", "q030")):
    answers = {}
    by = dataset.by_id()
    for qid in ids:
        q = by[qid]
        j = max(q.judgments, key=lambda x: x.grade)
        store = ds.load_chunk_store()
        text = store[j.chunk_id]["chunk_text"]
        src = {"label": "S1", "context_rank": 1, "chunk_id": j.chunk_id, "doc_id": j.document_id, "arxiv_version": "v1", "title": "T",
               "category": q.category, "chunk_index": 1, "page_start": 1, "page_end": 1, "url": None, "chunk_text": text,
               "rerank_rank": 1, "rerank_score": 1.0, "hybrid_rank": 1, "rrf_score": 0.1, "estimated_tokens": 50}
        if q.answerable:
            answer = " ".join(f"{kp} [S1]." for kp in q.expected_key_points)
            status = "ok"
        else:
            answer, status = "The provided sources do not contain enough information to answer this question.", "abstained"
        answers[qid] = {"answer": answer, "status": status, "sources": [src] if q.answerable else [], "model": "gen-model",
                        "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1050},
                        "timings": {"llm_s": 0.9, "attempts": 2, "paced_wait_s": 0.1, "retry_wait_s": 0.5}}
    p = tmp_path / "answers.json"
    p.write_text(json.dumps({"answers": answers}), encoding="utf-8")
    return p


def test_generation_and_citation_are_skipped_without_answers_and_make_no_api_call(backends, tmp_path):
    code, out = main(["--mode", "generation", *QS], backends, tmp_path, env={})
    assert code == 0
    gen = load(out, "generation_results.json")
    assert gen["status"] == "skipped" and "no API calls are made by default" in gen["reason"]
    code, out = main(["--mode", "citation", *QS], backends, tmp_path, env={})
    assert load(out, "citation_results.json")["status"] == "skipped"
    text = (out / "evaluation_report.md").read_text(encoding="utf-8")
    assert "**Skipped.**" in text


def test_full_mode_without_answers_runs_everything_offline(backends, tmp_path):
    code, out = main(["--mode", "full", "--queries", "q001,q030"], backends, tmp_path, env={})
    assert code == 0
    for name in ("retrieval_results.json", "context_results.json", "performance_results.json", "generation_results.json",
                 "citation_results.json", "evaluation_report.md"):
        assert (out / name).is_file(), name
    assert backends.calls  # retrieval really ran, through the fakes


def test_saved_answers_are_evaluated_deterministically_without_the_judge(backends, dataset, tmp_path):
    answers = make_answers(dataset, tmp_path)
    code, out = main(["--mode", "full", *QS, "--answers", str(answers)], backends, tmp_path, env={})
    assert code == 0
    gen = load(out, "generation_results.json")
    det = gen["aggregate"]["deterministic_proxies"]
    assert gen["aggregate"]["llm_judge"] is None and gen["llm_judge_usage"] is None
    assert det["correct_abstentions"] == 1 and det["keypoint_coverage_proxy"] == 1.0
    cit = load(out, "citation_results.json")
    assert cit["answers_evaluated"] == 2 and cit["aggregate"]["review_complete"] is False  # no reviews supplied
    assert cit["aggregate"]["citation_precision"]["strict_reviewed_only"] is None
    template = (out / "citation_review_template.jsonl").read_text(encoding="utf-8").splitlines()
    assert template and all(json.loads(line)["verdict"] is None for line in template)
    perf = load(out, "performance_results.json")
    assert perf["llm"]["total_tokens"] == 3150 and perf["llm"]["retries"] == 3  # LLM usage reported apart from retrieval latency
    assert "llm_api_latency" in perf["llm"] and "llm_api_latency" not in perf["warm_latency_s"]


def test_citation_reviews_file_is_used_for_support(backends, dataset, tmp_path):
    answers = make_answers(dataset, tmp_path, ids=("q001",))
    _, out = main(["--mode", "citation", "--queries", "q001", "--answers", str(answers)], backends, tmp_path, env={})
    rows = [json.loads(x) for x in (out / "citation_review_template.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in rows:
        r["verdict"], r["reviewer"] = "supported", "tester"
    reviews = tmp_path / "reviews.jsonl"
    reviews.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    _, out2 = main(["--mode", "citation", "--queries", "q001", "--answers", str(answers), "--citation-reviews", str(reviews)],
                   backends, tmp_path / "second", env={})
    agg = load(out2, "citation_results.json")["aggregate"]
    assert agg["review_complete"] is True and agg["citation_precision"]["strict_reviewed_only"] == 1.0


def test_llm_judge_without_answers_is_a_usage_error(backends, tmp_path, capsys):
    code, _ = main(["--mode", "generation", *QS, "--llm-judge"], backends, tmp_path, env={})
    assert code == 2 and "--llm-judge needs answers" in capsys.readouterr().err


def test_llm_judge_without_an_api_key_fails_cleanly_and_never_prints_a_key(backends, dataset, tmp_path, capsys):
    answers = make_answers(dataset, tmp_path)
    code, out = main(["--mode", "generation", *QS, "--answers", str(answers), "--llm-judge"], backends, tmp_path, env={})
    captured = capsys.readouterr()
    assert code == 4 and "unavailable" in captured.err and "GROQ_API_KEY" in captured.err
    assert not (out / "generation_results.json").exists()


class JudgeProvider:
    """Answers both judge prompts with well-formed JSON sized to the question's key points."""

    name = "scripted"

    def __init__(self, n_key_points):
        self.n, self.requests = n_key_points, []

    def generate(self, request):
        self.requests.append(request)
        if "Expected key points" in request.user:
            body = {"relevancy": {"score": 1, "rationale": "r"},
                    "correctness": {"key_points": [{"point": "p", "verdict": "covered", "evidence": ""}] * self.n,
                                    "contradictions": [], "rationale": "r"}}
        else:
            body = {"claims": [{"claim": "c", "verdict": "supported", "source_label": "S1", "evidence": "e"}], "rationale": "r"}
        return lp.LLMResponse(json.dumps(body), "scripted", "judge-model", "stop", False, 200, 20, 220, None, 0.3)


def test_llm_judge_runs_only_when_enabled_and_respects_the_question_limit(backends, dataset, tmp_path):
    answers = make_answers(dataset, tmp_path, ids=("q001",))
    n = len(dataset.by_id()["q001"].expected_key_points)
    provider = JudgeProvider(n)
    code, out = main(["--mode", "generation", "--queries", "q001", "--answers", str(answers), "--llm-judge", "--judge-limit", "1",
                      "--judge-model", "judge-model"], backends, tmp_path, env={}, provider_factory=lambda cfg: provider)
    assert code == 0
    gen = load(out, "generation_results.json")
    assert gen["llm_judge_config"]["temperature"] == 0.0 and gen["llm_judge_config"]["model"] == "judge-model"
    assert gen["llm_judge_usage"]["calls"] == 2 and gen["llm_judge_usage"]["total_tokens"] == 440
    assert gen["aggregate"]["llm_judge"]["faithfulness"] == 1.0
    # reported separately: the deterministic proxy block is still present and unchanged by the judge
    assert gen["aggregate"]["deterministic_proxies"]["keypoint_coverage_proxy"] == 1.0
    assert len(provider.requests) == 2 and all(r.temperature == 0.0 for r in provider.requests)


def test_judge_limit_caps_how_many_answers_are_judged(backends, dataset, tmp_path):
    answers = make_answers(dataset, tmp_path, ids=("q001", "q002"))
    provider = JudgeProvider(len(dataset.by_id()["q001"].expected_key_points))
    code, out = main(["--mode", "generation", "--queries", "q001,q002", "--answers", str(answers), "--llm-judge", "--judge-limit", "1"],
                     backends, tmp_path, env={}, provider_factory=lambda cfg: provider)
    gen = load(out, "generation_results.json")
    assert code == 0 and gen["aggregate"]["llm_judge"]["questions_judged"] == 1
    assert sum("llm_judge" in v for v in gen["per_query"].values()) == 1
    assert len(provider.requests) <= 2


def test_generate_flag_is_the_only_way_to_call_the_generator(backends, tmp_path, dataset):
    calls = []

    class FakeGen:
        def answer(self, question):
            calls.append(question)
            return SimpleNamespace(to_dict=lambda: {"answer": "x", "status": "ok", "sources": []})

    code, out = main(["--mode", "generation", "--queries", "q001"], backends, tmp_path, env={}, generator_factory=lambda cfg: FakeGen())
    assert code == 0 and calls == []  # without --generate the factory is never used
    code, out = main(["--mode", "generation", "--queries", "q001", "--generate"], backends, tmp_path / "g", env={},
                     generator_factory=lambda cfg: FakeGen())
    assert code == 0 and calls == [dataset.by_id()["q001"].question]
    assert (out / "generation_answers.json").is_file()


def test_generate_with_a_missing_key_exits_cleanly(backends, tmp_path, capsys):
    code, _ = main(["--mode", "generation", "--queries", "q001", "--generate"], backends, tmp_path, env={})
    err = capsys.readouterr().err
    assert code == 4 and "cannot generate answers" in err and "GROQ_API_KEY" in err


# --------------------------------------------------------------------------- #
# Output safety
# --------------------------------------------------------------------------- #
def test_outputs_never_overwrite_the_dataset_or_canonical_data(tmp_path):
    for bad in (ds.DATASET_PATH, ds.CHUNKS_PATH, ds.PROJECT_ROOT / "storage" / "embeddings" / "x.json",
                ds.PROJECT_ROOT / "data" / "processed" / "new.json"):
        with pytest.raises(run.OutputGuardError):
            run.guard_output_path(bad)
    assert run.guard_output_path(ds.EVAL_DIR / "results" / "retrieval_results.json").name == "retrieval_results.json"
    assert run.guard_output_path(tmp_path / "x.json") == (tmp_path / "x.json").resolve()


def test_the_cli_refuses_to_write_into_the_dataset_directory_files(backends, dataset, tmp_path):
    out = ds.PROJECT_ROOT / "data" / "processed"
    with pytest.raises(run.OutputGuardError):
        run.main(["--mode", "retrieval", *QS, "--repeats", "1", "--output-dir", str(out)], backends=backends.make(), env={})


def test_secrets_are_blocked_from_outputs(tmp_path):
    env = {"GROQ_API_KEY": FAKE_KEY, "HOME": "x"}
    with pytest.raises(run.SecretLeakError, match="GROQ_API_KEY"):
        run.write_text(tmp_path / "o.json", f'{{"note": "{FAKE_KEY}"}}', env=env)
    with pytest.raises(run.SecretLeakError):
        run.write_text(tmp_path / "o.json", "token gsk_" + "Z9y8X7w6" * 4, env={})
    with pytest.raises(run.SecretLeakError):
        run.write_text(tmp_path / "o.json", "AIza" + "B" * 35, env={})
    assert not (tmp_path / "o.json").exists()
    run.write_text(tmp_path / "ok.json", '{"a": 1}', env=env)
    assert (tmp_path / "ok.json").read_text(encoding="utf-8") == '{"a": 1}'


def test_a_key_in_the_environment_never_reaches_any_output(backends, dataset, tmp_path):
    answers = make_answers(dataset, tmp_path)
    env = {"GROQ_API_KEY": FAKE_KEY}
    code, out = main(["--mode", "full", *QS, "--answers", str(answers)], backends, tmp_path, env=env)
    assert code == 0
    for p in out.iterdir():
        text = p.read_text(encoding="utf-8")
        assert FAKE_KEY not in text and "gsk_" not in text and "API_KEY" not in text, p.name
        assert "prajjwal" not in text.lower() and "hcltech" not in text.lower(), p.name


def test_provenance_records_no_environment_values(dataset, tmp_path):
    prov = run.build_provenance(dataset, er.RetrievalSettings(), {"mode": "x"}, resolve_revision=lambda n: "rev")
    text = json.dumps(prov)
    assert "KEY" not in text and "SECRET" not in text and prov["reranker"]["revision"] == "rev"
    assert prov["dataset"]["sha256"] == dataset.sha256 and prov["dataset"]["version"] == "1.0.0"


def test_atomic_write_leaves_no_temp_file(tmp_path):
    run.write_text(tmp_path / "sub" / "a.json", "{}", env={})
    assert [p.name for p in (tmp_path / "sub").iterdir()] == ["a.json"]


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def test_report_states_the_dataset_is_small_and_unreviewed_and_names_the_comparisons(backends, tmp_path):
    _, out = main(["--mode", "retrieval", *QS], backends, tmp_path, env={})
    text = (out / "evaluation_report.md").read_text(encoding="utf-8")
    assert "too small for firm conclusions" in text
    assert "No label has been reviewed by a human" in text
    assert "| Configuration | P@5 | R@5 | Hit@5 | MRR | nDCG@5 | Median latency (ms) |" in text
    assert "Best configuration per metric" in text and "Paired bootstrap" in text
    assert "Unanswerable questions" in text and "Error examples" in text
    assert "No improvement is claimed from a single metric" in text


def test_report_regenerates_from_existing_files_and_handles_an_empty_directory(tmp_path):
    text = report.build_report(tmp_path)
    assert "Not run" in text and text.startswith("# RAG Evaluation Report")


def test_report_table_helper_and_formatters():
    assert report.table(["a", "b"], [[1, 2]]) == "| a | b |\n|---|---|\n| 1 | 2 |"
    assert report._f(None) == "n/a" and report._f(0.12345) == "0.123" and report._f(3) == "3"
    assert report._ms(0.0123) == "12.3" and report._ms(None) == "n/a"


def test_main_does_not_construct_real_backends_when_given_fakes(backends, tmp_path, monkeypatch):
    monkeypatch.setattr(er, "default_backends", lambda: (_ for _ in ()).throw(AssertionError("real backends were loaded")))
    code, _ = main(["--mode", "retrieval", "--queries", "q001"], backends, tmp_path, env={})
    assert code == 0


def test_no_phase_12_artifacts_exist():
    """Scope guard: Phase 11 adds evaluation only, no retrieval optimisation module."""
    root = Path(ds.PROJECT_ROOT) / "src"
    assert not list(root.glob("*optimi*")) and not list(root.glob("*query_rewrit*"))
