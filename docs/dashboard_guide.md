# RAGForge dashboard guide

RAGForge, the Research Intelligence Engine, is a local Streamlit app that presents the existing RAG pipeline in `src/`. It adds no retrieval logic of its own and is not
deployed anywhere; it runs on your machine.

## Launch

```powershell
uv sync
uv run python -m src.embed_chunks    # once: builds storage/embeddings from the committed chunks (not in the repository; about 9 minutes on CPU)
uv run streamlit run app.py
```

Without the embedding step the Overview page shows dense retrieval, hybrid retrieval and reranking as unavailable and says what is missing.
The two models (`BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2`) download from Hugging Face on first use.

Open http://localhost:8501. To use another port: `uv run streamlit run app.py --server.port 8600`.

The first retrieval loads the index and the embedding model and takes about 15 s on CPU. After that, hybrid search takes tens of
milliseconds and reranking about 1.4 s (20 candidates). The service is cached for the life of the server process.

## Configuration

Retrieval, reranking and the Evaluation Lab need no key and make no network call (models come from the local Hugging Face cache).

Answer generation needs a provider key, set in the environment or in a `.env` file (copy `.env.example`):

| Variable | Meaning |
|---|---|
| `GROQ_API_KEY` / `GEMINI_API_KEY` | key for the provider you select; leave the other empty |
| `LLM_PROVIDER` | `groq` (default) or `gemini` |
| `LLM_*` | optional overrides documented in `.env.example` |

After editing `.env`, restart the app, or click **Re-check** on the Overview page (it re-reads the environment and re-checks components).
Keys are never displayed, logged or included in error messages; the UI only shows whether a provider is configured.

## Pages

**Overview.** Corpus and pipeline facts (papers, chunks, embedding dimensions, recorded test count) and a status card per component
(BM25, dense, hybrid, reranker, generation). A component shows as available only when its files, packages and cached models are actually
present; otherwise the card says what is missing.

**AI Research Assistant.** Type a question or use one of eight sample cards ("Try This" fills the input and nothing else: it runs no
retrieval and no generation; choosing another card replaces the selection). Choose the strategy (BM25, dense, hybrid), top-K, whether to
rerank, and the provider.
- **Retrieve evidence only** runs local retrieval and shows passages with scores, source paper, chunk id, page range when the chunk has
  one, and rank movement from reranking. Free.
- **Generate Answer** retrieves once, then makes one call to the selected provider. It is the only action that can cost money. It fails
  before retrieval if the provider is not configured. Rapid repeat clicks with the same inputs are ignored.
- The answer is shown with its cited sources. The claim checks are a lexical heuristic, not a faithfulness verdict. Citations point to
  retrieved chunks only; nothing is invented.
- The last ten questions are kept in the session.

**Retrieval Playground.** One question through BM25, dense and hybrid at once: side-by-side tables, overlap between methods, scores
(each method's score is on its own scale), latency, the RRF fusion detail, and a reranking demonstration with a chosen candidate pool.
All numbers on this page are live measurements from your machine, not benchmark results. No API call.

**Evaluation Lab.** Read-only view of the saved held-out results in `data/evaluation/results/final/`: locked-configuration metrics with
95% confidence intervals, comparison across configurations, pool 20 vs pool 50, slices and answerability, methodology and limitations. A
toggle switches between the primary judgment view and a no-seed sensitivity view. The page never re-runs the benchmark, never reads the
sealed question file and never writes results. A missing or corrupt result file produces a message, not made-up numbers.

**Knowledge Explorer.** Filter the 50 papers by text or category, inspect metadata, abstract and chunks, search passages by keyword
(a plain text filter, not retrieval), and see corpus statistics. Raw PDFs are not exposed.

**Pipeline Architecture.** The pipeline from PDFs to a grounded answer, with parameters read from the manifests (chunking, embeddings,
BM25, RRF, reranker, bibliography filter), the technologies, and the Mermaid sources from `docs/final_architecture.md`.

## What the results do and do not say

The dashboard states these findings wherever they matter:

- BM25 outperformed the locked reranked pipeline on held-out MRR and nDCG@10 (paired confidence intervals exclude zero).
- Hybrid RRF showed no statistically significant difference from the locked pipeline.
- A reranker pool of 20 was chosen to cut latency, not to improve accuracy.
- Relevance labels are AI-generated (seed labels plus blind AI grading); no human validated them.
- Generation quality, faithfulness and citation accuracy were not evaluated.

Benchmark figures (saved, from the sealed held-out run) and live latencies (measured when you run a query) are never mixed in one chart.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| First query takes ~15 s | index and model loading; later queries are fast |
| A component shows "unavailable" | the card names the missing file, package or model; the embedding and reranker models must be in the local Hugging Face cache |
| "Generate Answer" says the provider is not configured | set the key for the selected provider (see Configuration), then **Re-check** or restart |
| Provider error (rate limit, quota, timeout) | shown as a friendly message with no key or raw response; retry later or switch provider (Gemini is wired up but has not been verified) |
| "Page not found" or blank page | run from the repository root: `uv run streamlit run app.py` |
| Port in use | pass `--server.port <n>` |
| Evaluation Lab shows a warning | a file in `data/evaluation/results/final/` is missing or unreadable; the page shows what it could load |

Logs go to `logs/dashboard.log` with key values redacted.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests\dashboard -q   # dashboard tests only
.\.venv\Scripts\python.exe -m pytest -q                   # full suite
```

Dashboard tests use Streamlit's headless `AppTest`, fake retrievers, a stub cross-encoder and a stub LLM provider. They make no network
call and no paid API call. One test also scans the dashboard sources to confirm they never reference the sealed benchmark loaders.
