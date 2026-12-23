"""RAGForge dashboard configuration: paths, palette, labels and the sample-query list.

Nothing here reads a secret. Figures that describe the project (paper count, test count, benchmark numbers) are NOT hard-coded: the
services read them from the repository's own files. The only literal descriptions below are labels and explanatory text.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
PAPERS_METADATA_PATH = ROOT / "data" / "processed" / "papers_metadata.json"
EMBEDDINGS_DIR = ROOT / "storage" / "embeddings"
EMBEDDING_MANIFEST_PATH = EMBEDDINGS_DIR / "embedding_manifest.json"
FINAL_RESULTS_DIR = ROOT / "data" / "evaluation" / "results" / "final"
FINAL_METRICS_PATH = FINAL_RESULTS_DIR / "final_metrics.json"
AGGREGATE_METRICS_PATH = FINAL_RESULTS_DIR / "aggregate_metrics.csv"
PAIRED_COMPARISONS_PATH = FINAL_RESULTS_DIR / "paired_comparisons.json"
FINAL_VERIFICATION_PATH = FINAL_RESULTS_DIR / "final_verification.json"
LOCKED_MANIFEST_PATH = FINAL_RESULTS_DIR / "locked_config_manifest.json"
THEME_CSS_PATH = Path(__file__).resolve().parent / "styles" / "theme.css"
LOG_DIR = ROOT / "logs"
LOG_FILE = LOG_DIR / "dashboard.log"

APP_NAME = "RAGForge"
APP_FULL_NAME = "RAGForge \u2014 Research Intelligence Engine"
TAGLINE = "From Research Papers to Grounded AI Answers."
DESCRIPTION = ("A framework-free Retrieval-Augmented Generation engine for intelligent research-paper search and grounded question "
               "answering: BM25, dense retrieval, hybrid Reciprocal Rank Fusion, cross-encoder reranking and LLM generation.")
EVAL_QUALIFIER = "AI-annotated, seed-anchored evaluation; no human validation."

# --- palette (dark AI-studio theme; also mirrored in .streamlit/config.toml and styles/theme.css) ---------------------------------
BG = "#0b1020"
PANEL = "#131a2e"
PANEL_2 = "#1a2340"
BORDER = "#26304f"
TEXT = "#e6e9f5"
MUTED = "#8f9bb8"
PURPLE = "#8b5cf6"
CYAN = "#22d3ee"
GREEN = "#34d399"
AMBER = "#fbbf24"
RED = "#f87171"
SERIES_COLORS = {"bm25": CYAN, "dense": "#60a5fa", "hybrid": PURPLE, "rerank": "#f472b6", "pool50": AMBER, "pool20": GREEN}

# --- retrieval strategies -----------------------------------------------------------------------------------------------------
STRATEGIES = ("bm25", "dense", "hybrid")
STRATEGY_LABELS = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid RRF"}
SCORE_KINDS = {"bm25": "BM25 score", "dense": "Cosine similarity", "hybrid": "RRF score", "cross_encoder": "Cross-encoder logit"}
DEFAULT_STRATEGY = "hybrid"
DEFAULT_TOP_K = 5
MAX_TOP_K = 20
LOCKED_RERANK_CANDIDATES = 20  # the Phase 13 locked production setting (generator.DEFAULT_RERANK_CANDIDATES)
PROVIDERS = ("groq", "gemini")
PROVIDER_LABELS = {"groq": "Groq", "gemini": "Gemini"}

# --- benchmark configurations (names as they appear in final/aggregate_metrics.csv) -------------------------------------------
BENCHMARK_CONFIGS = {
    "bm25": "BM25",
    "dense": "Dense",
    "hybrid": "Hybrid RRF",
    "hybrid_rerank_filter": "Hybrid + reranker + filter (pool 50, frozen baseline)",
    "locked_pool20": "Locked production (pool 20)",
}
BENCHMARK_SHORT = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid RRF", "hybrid_rerank_filter": "Pool 50", "locked_pool20": "Locked (pool 20)"}
BENCHMARK_COLORS = {"bm25": SERIES_COLORS["bm25"], "dense": SERIES_COLORS["dense"], "hybrid": SERIES_COLORS["hybrid"],
                    "hybrid_rerank_filter": SERIES_COLORS["pool50"], "locked_pool20": SERIES_COLORS["pool20"]}


@dataclass(frozen=True)
class SampleQuery:
    key: str
    topic: str
    question: str
    explores: str


# Eight one-click demonstration questions. Maintained as data: the UI loops over this tuple, there is no per-button logic.
SAMPLE_QUERIES: tuple[SampleQuery, ...] = (
    SampleQuery("rag", "Retrieval-Augmented Generation",
                "How does Retrieval-Augmented Generation reduce hallucinations in large language models?",
                "How grounding an answer in retrieved passages limits unsupported claims."),
    SampleQuery("hybrid", "Hybrid Retrieval",
                "How does combining BM25 and dense retrieval improve information retrieval performance?",
                "Why lexical and semantic signals complement each other, and how they are fused."),
    SampleQuery("rerank", "Reranking",
                "What is the role of cross-encoder reranking in improving retrieval quality?",
                "What a cross-encoder adds after first-stage retrieval, and what it costs."),
    SampleQuery("embeddings", "Vector Embeddings",
                "How do dense vector embeddings capture semantic relationships between text passages?",
                "How embedding models place related text close together in vector space."),
    SampleQuery("chunking", "Chunking Strategies",
                "How do chunk size and overlap affect retrieval quality in RAG systems?",
                "Trade-offs between passage granularity, context and index size."),
    SampleQuery("evaluation", "RAG Evaluation",
                "Which evaluation metrics are commonly used to measure retrieval performance in RAG pipelines?",
                "Ranking and relevance metrics used to judge a retriever."),
    SampleQuery("llm_limits", "Large Language Models",
                "What are the major limitations of large language models when answering knowledge-intensive questions?",
                "Where parametric knowledge falls short and retrieval helps."),
    SampleQuery("agents", "AI Agents",
                "How can retrieval-augmented generation be integrated into autonomous AI agent systems?",
                "Retrieval as memory and tool use inside agent loops."),
)
