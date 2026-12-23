"""Test doubles for the dashboard tests: a tiny in-memory corpus, real ``HybridIndex`` fusion over fake retrievers, a stub cross-encoder
backend and a stub LLM provider. No model is loaded, no network is used, no API is called."""
from __future__ import annotations

import numpy as np

from src import bm25_retrieval as br
from src import dense_retrieval as dr
from src import hybrid_retrieval as hy
from src import llm_providers as lp
from src import reranker as rk
from dashboard.services.rag_service import RagService

N = 12
SENTINEL_KEY = "gsk_TESTONLY_not_a_real_key_0123456789abcdef"


def make_records(n: int = N) -> list[br.ChunkRecord]:
    out = []
    for i in range(n):
        doc = f"2001.{i // 3:05d}"
        text = (f"Passage {i} about retrieval augmented generation and cross-encoder reranking. " + ("Detailed explanation of the method. " * 8)
                if i % 4 else f"[{i}] Smith, J. Reference list entry. 2019. Proceedings of NeurIPS. [{i + 1}] Doe, A. 2020. arXiv preprint. " * 6)
        out.append(br.ChunkRecord(chunk_id=f"{doc}v1-c{i:04d}-abcd{i:04d}", doc_id=doc, text=text, category="Retrieval-Augmented Generation",
                                  title=f"Paper {i // 3}", chunk_index=i, page_start=i + 1, page_end=i + 1))
    return out


class FakeBM25:
    source_sha256 = "x" * 64

    def __init__(self, records):
        self.records = records
        self.chunk_ids = [r.chunk_id for r in records]
        self.calls = 0

    def search(self, query, top_k):
        self.calls += 1
        zero = "nomatch" in query
        return [br.SearchResult(rank=i + 1, chunk_id=r.chunk_id, doc_id=r.doc_id, chunk_text=r.text, category=r.category,
                                score=0.0 if zero else round(20.0 - i, 3), position=i, title=r.title, chunk_index=r.chunk_index,
                                page_start=r.page_start, page_end=r.page_end) for i, r in enumerate(self.records[:top_k])]


class FakeDense:
    def __init__(self, records):
        self.records = records
        self.chunk_ids = [r.chunk_id for r in records]
        self.chunks_sha256 = "x" * 64
        self.calls = 0

    def search(self, query, top_k):
        self.calls += 1
        order = list(reversed(range(len(self.records))))[:top_k]  # deliberately a different order than BM25
        return [dr.DenseResult(rank=k + 1, chunk_id=self.records[i].chunk_id, doc_id=self.records[i].doc_id, chunk_text=self.records[i].text,
                               category=self.records[i].category, score=round(0.9 - 0.01 * k, 4), position=i, title=self.records[i].title,
                               chunk_index=self.records[i].chunk_index, page_start=self.records[i].page_start,
                               page_end=self.records[i].page_end) for k, i in enumerate(order)]


def make_index(n: int = N) -> hy.HybridIndex:
    records = make_records(n)
    return hy.HybridIndex(FakeBM25(records), FakeDense(records))  # the REAL RRF fusion runs over the fake retrievers


class StubBackend:
    """Cross-encoder stand-in: scores a passage by its number, so reranking visibly reorders the hybrid candidates."""

    model_name, revision, max_length, pair_special_tokens = "stub-cross-encoder", None, 512, 3

    def __init__(self):
        self.score_calls = 0

    def token_count(self, text):
        return len(text.split())

    def truncate_text(self, text, max_tokens):
        return " ".join(text.split()[:max_tokens])

    def score(self, pairs):
        self.score_calls += 1
        out = []
        for _q, text in pairs:
            n = int(text.split()[1]) if text.startswith("Passage") else -1
            out.append(float(n))
        return np.asarray(out, dtype=np.float64)

    def describe(self):
        return {"model": self.model_name}


class StubProvider:
    name = "groq"

    def __init__(self, text="Reranking re-scores candidates with a cross-encoder [S1]. It is slower than first-stage retrieval [S2].", error=None):
        self.requests, self.text, self.error = [], text, error

    def generate(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return lp.LLMResponse(text=self.text, provider="groq", model=request.model, finish_reason="stop", truncated=False, prompt_tokens=100,
                              completion_tokens=20, total_tokens=120, reasoning_tokens=None, latency_s=0.25, request_id="req-1")


def make_service(*, env=None, provider=None, backend=None, index=None):
    backend = backend or StubBackend()
    index = index if index is not None else make_index()
    provider = provider or StubProvider()
    reranker = rk.Reranker(backend_factory=lambda: backend)
    service = RagService(index_provider=lambda: index, reranker_provider=lambda overlength: reranker,
                         provider_factory=lambda name, e=None: provider,
                         env={"GROQ_API_KEY": SENTINEL_KEY} if env is None else env, sleep=lambda _s: None)
    service.backend, service.provider, service.index_obj = backend, provider, index
    return service
