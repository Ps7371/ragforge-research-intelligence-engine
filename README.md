<div align="center">

# RAGForge

### Research Intelligence Engine

**From Research Papers to Grounded AI Answers.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](docs/dashboard_guide.md)
[![Retrieval](https://img.shields.io/badge/Retrieval-BM25%20%2B%20Dense%20%2B%20RRF-8B5CF6)](#how-retrieval-works)
[![No frameworks](https://img.shields.io/badge/No-LangChain%20%2F%20LlamaIndex-555555)](#technology-stack)
[![Evaluation](https://img.shields.io/badge/Labels-AI--annotated%2C%20not%20human--validated-F59E0B)](#evaluation)

<img src="docs/screenshots/dashboard-overview.png" alt="RAGForge dashboard overview" width="860">

</div>

RAGForge is a Retrieval-Augmented Generation system over **50 arXiv papers**, built without LangChain or LlamaIndex. It combines BM25 and dense
retrieval with Reciprocal Rank Fusion, a cross-encoder reranker, a bibliography filter and a citing generator. Every stage is a small module that
can be tested and swapped on its own, and retrieval is measured on a **sealed 72-question held-out benchmark**. A Streamlit dashboard lets you
explore the pipeline, compare retrieval methods, read the evaluation results and ask questions.

> **Read this first.** All relevance numbers come from an **AI-annotated, seed-anchored evaluation; no human validated the labels.**
> On the held-out set **BM25 outperformed the locked reranked pipeline**, and the reranker pool was reduced to 20 for **latency, not accuracy**.
> **Generation quality, faithfulness and citation accuracy were not evaluated.** The dashboard shows all of this next to the numbers.

## Contents

[Features](#features) · [Dashboard](#dashboard) · [Architecture](#architecture) · [How retrieval works](#how-retrieval-works) · [Quick start](#quick-start) ·
[Configuration](#configuration) · [Sample queries](#sample-queries) · [Evaluation](#evaluation) · [Project structure](#project-structure) ·
[Testing](#testing) · [Limitations](#limitations-and-future-work) · [Documentation](#documentation)

## Features

- **Hybrid retrieval from scratch:** BM25 (`rank-bm25`) and dense BGE embeddings, fused with Reciprocal Rank Fusion (k = 60).
- **Cross-encoder reranking** (`ms-marco-MiniLM-L-6-v2`) over a locked pool of 20 candidates, plus a **bibliography filter** that drops reference-list chunks before prompting.
- **Grounded generation** with `[S1]`-style citations, a lexical claim checker, retries and pacing, on **Groq** or **Gemini**. It runs only when you ask for it.
- **RAGForge dashboard** with six pages: Overview, AI Research Assistant, Retrieval Playground, Evaluation Lab, Knowledge Explorer and Pipeline Architecture.
- **Honest evaluation:** frozen development sets, a sealed held-out set read once with every access logged, paired bootstrap confidence intervals, and a locked configuration hash.
- **Local first:** retrieval, reranking, the dashboard and the test suite need no API key. Only the explicit "Generate Answer" action calls an LLM.
- **Hardened by tests:** more than a thousand tests, with providers, models and the network mocked.

## Dashboard

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/assistant-sample-queries.png" alt="AI Research Assistant with sample queries"><br><sub><b>AI Research Assistant.</b> Eight one-click sample questions fill the input; nothing runs until you press a button.</sub></td>
    <td width="50%"><img src="docs/screenshots/assistant-retrieval-evidence.png" alt="Retrieved evidence with scores and rank movement"><br><sub><b>Retrieved evidence.</b> Real passages with scores, source paper, page and the rank change caused by reranking.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/retrieval-playground.png" alt="Retrieval Playground comparing BM25, dense and hybrid"><br><sub><b>Retrieval Playground.</b> BM25, dense and hybrid RRF side by side, with live latencies.</sub></td>
    <td><img src="docs/screenshots/evaluation-lab.png" alt="Evaluation Lab with held-out metrics and confidence intervals"><br><sub><b>Evaluation Lab.</b> Saved held-out results with confidence intervals and the unsoftened findings.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/knowledge-explorer.png" alt="Knowledge Explorer listing the 50 papers"><br><sub><b>Knowledge Explorer.</b> Browse the 50 papers, their metadata and chunks. Raw PDFs are not exposed.</sub></td>
    <td><img src="docs/screenshots/pipeline-architecture.png" alt="Pipeline Architecture page"><br><sub><b>Pipeline Architecture.</b> The pipeline with parameters read from the manifests.</sub></td>
  </tr>
</table>

Screenshots were captured from the running app. Benchmark figures (saved, from the sealed run) and live query latencies are kept visibly separate.
The dashboard is a presentation layer: it calls the modules in `src/` and never re-runs or modifies the benchmark. See [docs/dashboard_guide.md](docs/dashboard_guide.md).

## Architecture

```mermaid
flowchart LR
    A["arXiv PDFs<br/>50 papers"] --> B["Text extraction<br/>pypdf"]
    B --> C["Chunking<br/>450 tokens, 50 overlap<br/>4,161 chunks"]
    C --> D["BGE embeddings<br/>bge-small-en-v1.5, 384-d"]
    C --> E["BM25 index<br/>rank-bm25"]
    Q["Research question"] --> E
    Q --> F["Dense retrieval<br/>cosine similarity"]
    D --> F
    E --> G["Reciprocal Rank Fusion<br/>k = 60"]
    F --> G
    G --> H["Cross-encoder reranker<br/>top 20 candidates"]
    H --> I["Bibliography filter<br/>and context builder"]
    I --> J["Grounded prompt<br/>with [S1] citations"]
    J --> K["LLM: Groq or Gemini<br/>only on Generate Answer"]
    K --> L["Answer, cited sources<br/>and heuristic claim checks"]
```

More diagrams (ingestion, retrieval and reranking, generation) and the module map are in [docs/final_architecture.md](docs/final_architecture.md).

## How retrieval works

1. **Ingest.** PDFs are extracted with `pypdf` and split into **4,161 chunks** of 450 tokens with 50 tokens of overlap, measured with the BGE tokenizer.
2. **Sparse and dense search.** BM25Okapi (k1 1.5, b 0.75) and cosine search over L2-normalised `BAAI/bge-small-en-v1.5` vectors (384-d) each return 100 candidates.
3. **Fusion.** Reciprocal Rank Fusion with k = 60 merges the two ranked lists. Scores from different methods are on different scales, so only ranks are compared.
4. **Rerank.** A cross-encoder re-scores the top **20** fused candidates. Pool 20 is the locked production setting; pool 50 was the original design.
5. **Filter and build context.** Reference-list chunks are removed (threshold 0.55) and the remaining passages are packed within a token budget.
6. **Generate (optional).** A grounded prompt asks the model to cite `[S1]`, `[S2]`... The answer is checked sentence by sentence with a lexical heuristic. This check is not a faithfulness evaluation.

| Stage | Module | Notes |
|---|---|---|
| Collection | `src/collect_papers.py` | 50 papers, 6 categories |
| Extraction | `src/extract_text.py` | `pypdf` |
| Chunking | `src/chunk_documents.py` | 450 tokens, 50 overlap |
| Embeddings | `src/embed_chunks.py` | local BGE, manifest with hashes |
| Sparse / dense / hybrid | `src/bm25_retrieval.py`, `dense_retrieval.py`, `hybrid_retrieval.py` | 100 candidates each, RRF k = 60 |
| Reranking | `src/reranker.py` | cross-encoder, 20 candidates (locked) |
| Context quality | `src/context_quality.py` | bibliography filter |
| Prompt and claim checks | `src/rag_prompt.py` | `[S1]` citations, lexical checker |
| Providers and generation | `src/llm_providers.py`, `src/generator.py` | Groq verified earlier; Gemini wired up, **not verified** |
| Evaluation | `src/evaluation/` | datasets, label layers, metrics, sealed benchmark, reports |

Models: embeddings `BAAI/bge-small-en-v1.5` (revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`), reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`
(revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`). `BAAI/bge-reranker-base` was piloted and rejected (about 21.6 s per question on CPU).

## Technology stack

Python 3.11+ · `rank-bm25` · `sentence-transformers` and CPU PyTorch · NumPy · `pypdf` · `arxiv` · Groq SDK · `google-genai` · `python-dotenv` ·
Streamlit · Plotly · `pytest` · `uv`. There is no LangChain or LlamaIndex: every retrieval, fusion, reranking, prompting and citation step is project code.

## Quick start

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/). The first run downloads two small Hugging Face models (embeddings and reranker).
Everything below was run against a clean copy of this repository's files.

```powershell
git clone https://github.com/Ps7371/ragforge-research-intelligence-engine.git
cd ragforge-research-intelligence-engine

uv sync                              # install dependencies (CPU PyTorch)
uv run python -m src.embed_chunks    # build the 384-d embeddings into storage/embeddings (not committed; about 9 min on CPU)
uv run streamlit run app.py          # open http://localhost:8501
```

Without `uv`: `py -3.13 -m venv .venv`, `.\.venv\Scripts\pip install -r requirements.txt`, then run the same commands with `.\.venv\Scripts\python.exe`.

The repository ships the extracted chunks (`data/processed/chunks.jsonl`) and metadata but **not** the raw PDFs, the embeddings, the sealed
benchmark questions or any logs. The BM25 command-line search works as soon as dependencies are installed; the dashboard, dense search, hybrid search and reranking need the embedding step above.
The first query in a fresh process takes about 15 s on CPU while the index and models load.

Command-line retrieval without the dashboard:

```powershell
uv run python -m src.hybrid_retrieval "How does retrieval-augmented generation reduce hallucination?"
```

## Configuration

Retrieval, reranking, the Evaluation Lab and the tests need **no key** and make no network call after the models are cached. Answer generation needs one:

```powershell
Copy-Item .env.example .env     # then edit .env; it is git-ignored and must never be committed
```

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` / `GEMINI_API_KEY` | key for the provider you use; leave the other empty |
| `LLM_PROVIDER` | `groq` (default) or `gemini` |
| `LLM_MODEL` | optional override for the provider named in `LLM_PROVIDER` (defaults: `openai/gpt-oss-20b` for Groq, `gemini-3.7-flash` for Gemini) |
| `LLM_RERANK_CANDIDATES` | reranker pool, default is the locked **20** |
| other `LLM_*` | temperature, token limits, retries, pacing: see [.env.example](.env.example) |

Keys are never shown in the UI, written to logs or included in error messages. In the dashboard, a paid API call happens **only** when you press **Generate Answer**.
Gemini support is wired up but has not been verified against the live API, and Google lists `gemini-3.7-flash` as deprecated and routed to a newer model.

## Sample queries

The dashboard has eight "Try This" cards that load a question into the input (they run nothing by themselves):

1. How does Retrieval-Augmented Generation reduce hallucinations in large language models?
2. How does combining BM25 and dense retrieval improve information retrieval performance?
3. What is the role of cross-encoder reranking in improving retrieval quality?
4. How do dense vector embeddings capture semantic relationships between text passages?
5. How do chunk size and overlap affect retrieval quality in RAG systems?
6. Which evaluation metrics are commonly used to measure retrieval performance in RAG pipelines?
7. What are the major limitations of large language models when answering knowledge-intensive questions?
8. How can retrieval-augmented generation be integrated into autonomous AI agent systems?

## Evaluation

**Method.** Development sets v1 (36 questions), v2 (104) and v3 (120: 99 answerable, 21 unanswerable) are frozen and hash-recorded. A **sealed held-out set** of
72 questions (56 answerable, 16 unanswerable, 6 categories) was written once and every read is logged. The configuration was **locked by hash before it was scored**
and the sealed set was never used for tuning. Relevance comes from 65 seed labels plus 1,262 blind AI grades and **no human grades**. Metrics are macro-averaged over
answerable questions with 95% bootstrap confidence intervals (2,000 resamples), paired for comparisons. Definitions: [docs/final_evaluation_report.md](docs/final_evaluation_report.md).

**Held-out results** (72 questions, 56 answerable, primary view; the sealed questions are not published, only these aggregates):

| Configuration | Hit@1 | Hit@5 | MRR | nDCG@10 | Latency mean (ms) |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.786 | 0.982 | 0.884 | 0.829 | 21 |
| Dense | 0.643 | 0.911 | 0.762 | 0.684 | 29 |
| Hybrid RRF | 0.786 | 0.982 | 0.859 | 0.788 | 58 |
| Hybrid + reranker, pool 50 (frozen baseline) | 0.661 | 0.911 | 0.783 | 0.764 | 4,364 |
| **Locked production: hybrid + reranker + filter, pool 20** | 0.661 | 0.911 | 0.784 | 0.756 | 1,550 |

Latency is the retrieval pipeline only (no LLM), on CPU. The pool-20 and pool-50 timings come from one session over all 72 questions; the other rows are from
an earlier single-repeat run and are descriptive. The full table (P@5, R@5, nDCG@5, MAP@10) and confidence intervals are in the report and the Evaluation Lab.

**What the results say.**

- **BM25 beat the locked reranked pipeline** on MRR (paired difference -0.100, 95% CI [-0.186, -0.017]) and on nDCG@5 and nDCG@10. The reranking gain seen on development data did not replicate.
- **Hybrid RRF showed no statistically significant difference** from the locked pipeline.
- **Pool 20 was chosen for latency, not accuracy:** mean latency fell from 3,709 ms to 1,550 ms (about 58% lower) with quality inside the registered tolerance.
- The right paper is nearly always found (document Hit@5 0.982, Recall@10 0.897); ranking the exact answer chunk first is the weak point (Hit@1 0.661).
- Abstention on unanswerable questions is weak (AUROC 0.610).
- The configuration stayed locked. The result is reported, not tuned away.

**Not evaluated.** There are no stored LLM answers, so faithfulness, answer correctness, citation precision and end-to-end quality have **no results**.
The generation code is unit-tested with mocked providers, and Groq was verified in an earlier phase.

Machine-readable results are in [data/evaluation/results/final/](data/evaluation/results/final/). Integrity check: `uv run python -m src.evaluation.verify_final`
(it expects the local sealed set and embeddings, so it is meant for the original working copy).

## Project structure

```
app.py                      Streamlit entry point (navigation, theme)
pages/                      the six dashboard pages
dashboard/                  presentation layer
  components/               cards, charts, evidence viewer, sample-query cards
  services/                 adapters over src/ (RAG, evaluation results, corpus)
  styles/, assets/          dark theme CSS, logo and icon
  config.py, state.py       settings, caching and session state
src/                        the RAG engine
  evaluation/               datasets, metrics, sealed benchmark, reports, verifiers
data/processed/             chunks.jsonl, paper metadata, extracted text
data/evaluation/            development sets, review queues, results/final (sealed set excluded)
docs/                       reports, architecture, dashboard guide, screenshots
tests/                      core tests, plus tests/dashboard for the UI (AppTest, mocks)
storage/                    generated embeddings (git-ignored)
```

## Testing

```powershell
uv run pytest -q                  # full suite
uv run pytest tests/dashboard -q  # dashboard only
```

Providers, models and the network are mocked, so the suite makes **no API call**. At Phase 13 closure the suite had **1,223 passing tests**; with the dashboard
added it has **1,352** in the original working copy. On a fresh clone, tests that need the unpublished embeddings or sealed set are **skipped with a stated reason**
(after `src.embed_chunks`, the embedding-dependent ones run). The dashboard sources are also checked to never reference the sealed-benchmark loaders.

## Limitations and future work

**Limitations**

- **No human validation:** seed labels and blind AI grades only; 12 of the 65 seed labels differ in grade from the AI grade and one flips relevance.
- **Small benchmark:** 50 papers and 56 answerable held-out questions; most slices are descriptive only, and the sealed set is spent for tuning purposes.
- **The reranker underperformed BM25** on the held-out set.
- **Generation, citations and faithfulness are not evaluated.** Gemini is unverified.
- Judged coverage at K = 10 is 0.955 for pool 20, so recall is slightly understated.
- CPU-only timings from one machine; cold and warm queries differ (cold start about 14-15 s).
- Not implemented: query rewriting, multi-hop retrieval, GPU or approximate-NN indexes, a serving layer. The dashboard is run locally; no hosted deployment is claimed.

**Possible next steps (not started)**

- Human validation of a sample of the relevance labels.
- An end-to-end generation and citation evaluation with a real answer budget.
- Revisiting the reranker, for example a domain-tuned model or a BM25-weighted blend, evaluated on a fresh held-out set.
- Continuous integration and a published license (none has been chosen yet).

## Data and attribution

The corpus is 50 arXiv papers. Their text and metadata remain the work of their authors under each paper's own terms; this repository includes extracted chunks for
research and demonstration. The `collect_papers` step can re-download the PDFs from arXiv.

## Documentation

| Document | Content |
|---|---|
| [docs/dashboard_guide.md](docs/dashboard_guide.md) | dashboard pages, configuration, caching, troubleshooting |
| [docs/final_project_report.md](docs/final_project_report.md) | project summary, honest conclusions, claim check, integrity results |
| [docs/final_evaluation_report.md](docs/final_evaluation_report.md) | held-out methodology, metric definitions, tables, CIs, abstention, latency |
| [docs/final_architecture.md](docs/final_architecture.md) | four Mermaid diagrams, module and artefact maps |
| `docs/phase13_stage*.md` | stage-by-stage audit, error analysis and optimisation records |

Built in phases: scaffolding, collection, extraction, chunking, embeddings, BM25, dense, hybrid RRF, reranking and generation (1-10), the evaluation framework and
review workflow (11-12), and the sealed held-out benchmark with its documentation (13). The RAGForge dashboard was added after the benchmark closed.
