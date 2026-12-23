"""Page-level tests with Streamlit's headless AppTest. The RAG service is the real adapter over fake retrievers/reranker/provider,
so no model is loaded and no API is called."""
from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from dashboard import config, state
from dashboard.components import sample_queries as sq
from dashboard.services import knowledge_service as ks
from tests.dashboard.fakes import SENTINEL_KEY, StubProvider, make_service

ROOT = config.ROOT
PAGES = {name: str(ROOT / "pages" / f) for name, f in {
    "overview": "01_Overview.py", "assistant": "02_AI_Research_Assistant.py", "playground": "03_Retrieval_Playground.py",
    "evaluation": "04_Evaluation_Lab.py", "knowledge": "05_Knowledge_Explorer.py", "architecture": "06_Pipeline_Architecture.py"}.items()}
EXPECTED_SAMPLES = [
    "How does Retrieval-Augmented Generation reduce hallucinations in large language models?",
    "How does combining BM25 and dense retrieval improve information retrieval performance?",
    "What is the role of cross-encoder reranking in improving retrieval quality?",
    "How do dense vector embeddings capture semantic relationships between text passages?",
    "How do chunk size and overlap affect retrieval quality in RAG systems?",
    "Which evaluation metrics are commonly used to measure retrieval performance in RAG pipelines?",
    "What are the major limitations of large language models when answering knowledge-intensive questions?",
    "How can retrieval-augmented generation be integrated into autonomous AI agent systems?",
]


@pytest.fixture
def svc(monkeypatch):
    service = make_service()
    monkeypatch.setattr(state, "get_rag_service", lambda: service)
    return service


def run(page: str, timeout: int = 60) -> AppTest:
    return AppTest.from_file(PAGES[page], default_timeout=timeout).run()


def assert_clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


def markdown_text(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


# ----------------------------------------------------------------------------------------------------------------- imports / structure
@pytest.mark.parametrize("module", [
    "dashboard.config", "dashboard.state", "dashboard.services.rag_service", "dashboard.services.evaluation_service",
    "dashboard.services.knowledge_service", "dashboard.components.charts", "dashboard.components.metric_cards",
    "dashboard.components.result_cards", "dashboard.components.source_viewer", "dashboard.components.sample_queries"])
def test_dashboard_modules_import(module):
    importlib.import_module(module)


def test_all_six_page_files_and_the_entry_point_exist():
    assert (ROOT / "app.py").is_file() and all(Path(p).is_file() for p in PAGES.values())
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    for page in ("Overview", "AI Research Assistant", "Retrieval Playground", "Evaluation Lab", "Knowledge Explorer", "Pipeline Architecture"):
        assert f'title="{page}"' in app_src
    assert (config.THEME_CSS_PATH).is_file() and (ROOT / ".streamlit" / "config.toml").is_file()


def test_entry_point_runs_and_shows_the_overview():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert_clean(at)
    assert "RAGForge" in markdown_text(at)


@pytest.mark.parametrize("name", list(PAGES))
def test_every_page_renders_without_an_exception(name, svc):
    at = run(name)
    assert_clean(at)


@pytest.mark.skipif(not config.EMBEDDING_MANIFEST_PATH.is_file(),
                    reason="embeddings are not published; run `python -m src.embed_chunks` to create them")
def test_overview_shows_verified_numbers(svc):
    at = run("overview")
    cards = " ".join(m.value for m in at.markdown if "rf-kpi-value" in m.value)
    for expected in (">50<", ">4,161<", ">384<"):
        assert expected in cards
    assert re.search(r">1,2\d\d<", cards)  # the test count recorded in the final report (read from the file, not typed in)


def test_overview_marks_unconfigured_providers_unavailable(monkeypatch):
    service = make_service(env={})
    monkeypatch.setattr(state, "get_rag_service", lambda: service)
    at = run("overview")
    text = markdown_text(at)
    assert text.count("Unavailable") >= 2 and any("No LLM provider is configured" in m.value for m in at.markdown)


# ----------------------------------------------------------------------------------------------------------------- sample queries
def test_sample_query_configuration_is_the_specified_eight():
    assert [q.question for q in config.SAMPLE_QUERIES] == EXPECTED_SAMPLES
    assert len({q.key for q in config.SAMPLE_QUERIES}) == 8 and all(q.topic and q.explores for q in config.SAMPLE_QUERIES)


@pytest.mark.parametrize("page, input_key, ns", [("assistant", "assistant_query", "assistant"), ("playground", "playground_query", "playground")])
@pytest.mark.parametrize("index", range(8))
def test_try_this_populates_the_input_without_running_anything(page, input_key, ns, index, svc):
    at = run(page)
    sample = config.SAMPLE_QUERIES[index]
    at.button(key=f"{ns}__try_{sample.key}").click().run()
    assert_clean(at)
    assert at.text_area(key=input_key).value == sample.question  # the real input widget now holds the exact question
    assert at.session_state[input_key] == sample.question
    # nothing executed: no search, no provider request, no result on screen
    assert svc.index_obj.bm25.calls == 0 and svc.index_obj.dense.calls == 0 and svc.provider.requests == [] and svc.backend.score_calls == 0
    assert "assistant_result" not in at.session_state and "playground_compare" not in at.session_state


def test_selected_card_is_highlighted_and_switching_replaces_it(svc):
    at = run("assistant")
    assert "rf-selected" not in markdown_text(at)
    at.button(key="assistant__try_rag").click().run()
    selected = [m.value for m in at.markdown if "rf-selected" in m.value]
    assert len(selected) == 1 and EXPECTED_SAMPLES[0] in selected[0] and "Selected" in selected[0]
    at.button(key="assistant__try_agents").click().run()
    selected = [m.value for m in at.markdown if "rf-selected" in m.value]
    assert len(selected) == 1 and EXPECTED_SAMPLES[7] in selected[0]
    assert at.text_area(key="assistant_query").value == EXPECTED_SAMPLES[7]


def test_editing_the_text_clears_the_selection_highlight(svc):
    at = run("assistant")
    at.button(key="assistant__try_hybrid").click().run()
    at.text_area(key="assistant_query").set_value(EXPECTED_SAMPLES[1] + " (edited)").run()
    assert "rf-selected" not in markdown_text(at) and at.text_area(key="assistant_query").value.endswith("(edited)")


def test_random_sample_selects_one_of_the_eight_and_does_not_execute(svc):
    at = run("assistant")
    at.button(key="assistant__random").click().run()
    assert at.text_area(key="assistant_query").value in EXPECTED_SAMPLES
    assert svc.index_obj.bm25.calls == 0 and svc.provider.requests == []


def test_select_callbacks_only_assign_state():
    # the callbacks never call retrieval or generation: they are tiny and import nothing from the service layer
    src = Path(sq.__file__).read_text(encoding="utf-8")
    assert "rag_service" not in src and "generate" not in src.split("def render_sample_queries")[0].replace("select_random_sample", "")


# ----------------------------------------------------------------------------------------------------------------- assistant
def ask(at: AppTest, question: str = "How does cross-encoder reranking help?") -> AppTest:
    at.text_area(key="assistant_query").set_value(question)
    return at


def test_retrieve_only_runs_local_retrieval_and_never_the_provider(svc):
    at = run("assistant")
    ask(at)
    at.radio(key="assistant_strategy").set_value("bm25")
    at.slider(key="assistant_top_k").set_value(3)
    at.toggle(key="assistant_rerank").set_value(False)
    at.button(key="assistant_retrieve").click().run()
    assert_clean(at)
    assert svc.index_obj.bm25.calls == 1 and svc.index_obj.dense.calls == 0 and svc.provider.requests == [] and svc.backend.score_calls == 0
    stored = at.session_state["assistant_result"]
    assert stored["kind"] == "retrieval" and len(stored["outcome"].hits) == 3
    assert any("BM25" in str(df.value) for df in at.dataframe)  # the results table shows the method


def test_reranking_toggle_reaches_the_cross_encoder(svc):
    at = run("assistant")
    ask(at)
    at.toggle(key="assistant_rerank").set_value(True)
    at.button(key="assistant_retrieve").click().run()
    assert svc.backend.score_calls >= 1
    assert at.session_state["assistant_result"]["outcome"].reranked


def test_generate_calls_the_selected_provider_exactly_once_even_if_clicked_twice(svc):
    at = run("assistant")
    ask(at)
    at.toggle(key="assistant_rerank").set_value(False)
    at.button(key="assistant_generate").click().run()
    assert_clean(at)
    assert len(svc.provider.requests) == 1
    stored = at.session_state["assistant_result"]
    assert stored["kind"] == "answer" and stored["outcome"].result.status == "answered"
    texts = markdown_text(at)
    assert "Reranking re-scores candidates" in texts and "has not been checked for faithfulness" in texts
    at.button(key="assistant_generate").click().run()  # an immediate repeat of the identical request
    assert len(svc.provider.requests) == 1 and any("duplicate" in i.value for i in at.info)


def test_changing_settings_is_a_new_request_not_a_duplicate(svc):
    at = run("assistant")
    ask(at)
    at.toggle(key="assistant_rerank").set_value(False)
    at.button(key="assistant_generate").click().run()
    at.slider(key="assistant_top_k").set_value(4)
    at.button(key="assistant_generate").click().run()
    assert len(svc.provider.requests) == 2


def test_unconfigured_provider_shows_guidance_and_does_not_crash(monkeypatch):
    service = make_service(env={})
    monkeypatch.setattr(state, "get_rag_service", lambda: service)
    at = run("assistant")
    assert any("not configured" in m.value for m in at.markdown)
    ask(at)
    at.button(key="assistant_generate").click().run()
    assert_clean(at)
    assert service.provider.requests == [] and service.index_obj.bm25.calls == 0
    assert any("is not configured" in m.value for m in at.markdown)
    at.button(key="assistant_retrieve").click().run()  # retrieval still works without any key
    assert_clean(at)
    assert at.session_state["assistant_result"]["kind"] == "retrieval"


def test_empty_question_gives_a_friendly_message(svc):
    at = run("assistant")
    at.button(key="assistant_retrieve").click().run()
    assert_clean(at)
    assert any("Enter a research question" in m.value for m in at.markdown)


def test_no_results_message(svc):
    at = run("assistant")
    ask(at, "nomatch zzz")
    at.radio(key="assistant_strategy").set_value("bm25")
    at.toggle(key="assistant_rerank").set_value(False)
    at.button(key="assistant_retrieve").click().run()
    assert_clean(at)
    assert any("No passages matched" in m.value for m in at.markdown)


def test_provider_failure_message_is_shown_without_the_key(monkeypatch):
    from src import llm_providers as lp

    service = make_service(provider=StubProvider(error=lp.ProviderAuthError("bad key " + SENTINEL_KEY)))
    monkeypatch.setattr(state, "get_rag_service", lambda: service)
    at = run("assistant")
    ask(at)
    at.toggle(key="assistant_rerank").set_value(False)
    at.button(key="assistant_generate").click().run()
    assert_clean(at)
    page_text = markdown_text(at) + " ".join(str(e.value) for e in [*at.info, *at.warning, *at.error])
    assert "rejected the API key" in page_text and SENTINEL_KEY not in page_text


def test_evidence_cards_show_title_chunk_text_method_score_and_pages(svc):
    at = run("assistant")
    ask(at)
    at.radio(key="assistant_strategy").set_value("dense")
    at.slider(key="assistant_top_k").set_value(2)
    at.toggle(key="assistant_rerank").set_value(False)
    at.button(key="assistant_retrieve").click().run()
    assert_clean(at)
    hit = at.session_state["assistant_result"]["outcome"].hits[0]
    assert len(at.expander) >= 2
    page = markdown_text(at)
    assert hit.chunk_id in " ".join(e.label for e in at.expander)
    assert "Cosine similarity" in page and "page " in page and hit.chunk_text[:40] in page and "Dense" in page


def test_answer_page_separates_evidence_answer_and_heuristics(svc):
    at = run("assistant")
    ask(at)
    at.toggle(key="assistant_rerank").set_value(False)
    at.button(key="assistant_generate").click().run()
    labels = [t.label for t in at.tabs]
    assert labels[:5] == ["Answer", "Retrieved evidence", "Context sent to the model", "Claim checks (heuristic)", "Timing"]
    assert "not an evaluation" in markdown_text(at) or "lexical heuristic" in markdown_text(at).lower()


def test_history_is_bounded_and_light(svc):
    at = run("assistant")
    at.toggle(key="assistant_rerank").set_value(False)
    for i in range(state.HISTORY_LIMIT + 3):
        ask(at, f"question number {i} about retrieval")
        at.button(key="assistant_retrieve").click().run()
    hist = at.session_state[state.HISTORY_KEY]
    assert len(hist) == state.HISTORY_LIMIT and all(set(h) == {"time", "query", "mode", "strategy", "status"} for h in hist)


# ----------------------------------------------------------------------------------------------------------------- playground
def test_playground_compares_three_methods_and_the_rerank_demo(svc):
    at = run("playground")
    at.text_area(key="playground_query").set_value("retrieval augmented generation")
    at.button(key="playground_run").click().run()
    assert_clean(at)
    cmp = at.session_state["playground_compare"]
    assert set(cmp.results) == {"bm25", "dense", "hybrid"} and svc.provider.requests == []
    assert svc.index_obj.bm25.calls >= 2 and svc.index_obj.dense.calls >= 2  # each method was executed on its own (and inside hybrid)
    assert [t.label for t in at.tabs][:5] == ["Side by side", "Overlap and ranking", "Scores and latency", "RRF fusion", "Reranking demonstration"]
    assert svc.backend.score_calls == 0  # the demo only runs when its own button is pressed
    at.button(key="playground_rr_run").click().run()
    assert_clean(at)
    assert svc.backend.score_calls >= 1 and at.session_state["playground_rerank"].reranked
    assert any("k = 60" in m.value for m in at.markdown)


def test_playground_empty_query_is_a_friendly_error(svc):
    at = run("playground")
    at.button(key="playground_run").click().run()
    assert_clean(at)
    assert any("Enter a research question" in m.value for m in at.markdown)


# ----------------------------------------------------------------------------------------------------------------- explorer / evaluation
def test_knowledge_explorer_filters_and_search(svc):
    at = run("knowledge")
    assert_clean(at)
    at.multiselect(key="kx_paper_cats").set_value(["Machine Learning"]).run()
    assert_clean(at)
    assert any("papers" in c.value for c in at.caption)
    at.text_input(key="kx_paper_search").set_value("zzzz-no-such-paper").run()
    assert any("No paper matches" in i.value for i in at.info)
    at.text_input(key="kx_passage_q").set_value("reciprocal rank fusion").run()
    assert_clean(at)
    assert any("matching passage" in c.value for c in at.caption)


def test_evaluation_lab_reads_saved_results_and_states_the_caveats(svc):
    at = run("evaluation")
    assert_clean(at)
    page = markdown_text(at)
    assert "AI-annotated, seed-anchored evaluation; no human validation." in page
    assert "BM25 outperformed the locked reranked pipeline" in page and "not to improve accuracy" in page
    assert "End-to-end generation, citation quality and faithfulness were not evaluated" in page
    at.radio(key="eval_view").set_value("no_seed").run()
    assert_clean(at)


def test_evaluation_lab_survives_missing_results(svc, monkeypatch):
    from dashboard.services import evaluation_service as ev

    monkeypatch.setattr(state, "get_benchmark", lambda: ev.load_benchmark(ROOT / "does-not-exist"))
    at = run("evaluation")
    assert_clean(at)
    assert any("could not be loaded" in m.value for m in at.markdown)


# ----------------------------------------------------------------------------------------------------------------- caching / session
def test_corpus_is_loaded_once_across_page_runs(monkeypatch, svc):
    calls = []
    real = ks.load_knowledge
    monkeypatch.setattr(ks, "load_knowledge", lambda *a, **k: calls.append(1) or real(*a, **k))
    state._knowledge.clear()
    run("knowledge")
    run("knowledge")
    run("overview")
    assert len(calls) == 1


def test_cache_key_changes_when_a_data_file_changes(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("a", encoding="utf-8")
    before = state.file_signature(f)
    f.write_text("longer content", encoding="utf-8")
    assert state.file_signature(f) != before and state.file_signature(tmp_path / "missing") == ((str(tmp_path / "missing"), None, None),)


def test_duplicate_request_rule():
    sig = ("q", "hybrid", 5)
    assert state.is_duplicate_request(sig, sig, 100.0, 101.0)
    assert not state.is_duplicate_request(sig, sig, 100.0, 104.0)  # window elapsed
    assert not state.is_duplicate_request(sig, ("q2", "hybrid", 5), 100.0, 100.5)
    assert not state.is_duplicate_request(sig, None, None, 100.0)


# ----------------------------------------------------------------------------------------------------------------- hygiene
def test_no_credentials_or_secret_printing_in_dashboard_sources():
    pattern = re.compile(r"gsk_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_\-]{30,}|sk-[A-Za-z0-9_\-]{20,}")
    files = list((ROOT / "dashboard").rglob("*.py")) + list((ROOT / "pages").glob("*.py")) + [ROOT / "app.py"]
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert not pattern.search(text), p
        assert "os.environ[" not in text and "print(" not in text, p  # keys are only ever read through src.llm_providers


def test_dashboard_never_writes_files_or_touches_the_sealed_set():
    for p in list((ROOT / "dashboard").rglob("*.py")) + list((ROOT / "pages").glob("*.py")):
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"open\([^)]*[\"'](w|a|wb)[\"']", text) and ".write_text(" not in text and ".write_bytes(" not in text, p
        assert not re.search(r"sealed_test|load_sealed|SEALED_DATASET|import sealed|evaluation\.sealed", text), p
