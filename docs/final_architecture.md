# Final architecture

Everything below describes code that exists in `src/` and is exercised by the test suite. Nothing here is a plan. No LangChain or LlamaIndex is used; the only third-party building blocks are `pypdf`, `arxiv`, `rank-bm25`, `sentence-transformers` (local models), NumPy and the Groq / Gemini SDKs for the optional generation call.

Locked retrieval configuration (Phase 13 Stage 4, SHA-256 `e1f4664c9b2fcff1bbd8b56221da3ffffead50c9207495b03dddbe3c6816c0f7`, manifest `data/evaluation/stage4/final_config_manifest.json`): BM25 + dense + RRF (k = 60) -> cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` over the **top 20** hybrid candidates -> bibliography filter -> top 10. The only change in Stage 4 was the candidate count (50 to 20).

## 1. Complete RAG architecture

```mermaid
flowchart LR
    subgraph Ingestion["Offline ingestion (run once, local)"]
        A[arXiv search + PDF download<br/>collect_papers.py] --> B[pypdf text extraction + cleaning<br/>extract_text.py]
        B --> C[Token-aware chunking<br/>chunk_documents.py<br/>450 tokens / 50 overlap]
        C --> D[(chunks.jsonl<br/>4,161 canonical chunks)]
        D --> E[BAAI/bge-small-en-v1.5<br/>embed_chunks.py]
        E --> F[(chunk_embeddings.npy<br/>4161 x 384, L2-normalised)]
    end

    subgraph Retrieval["Online retrieval (local CPU)"]
        Q[User question] --> BM[BM25 top 100<br/>bm25_retrieval.py]
        Q --> DN[Dense cosine top 100<br/>dense_retrieval.py]
        D --> BM
        F --> DN
        BM --> RRF[Reciprocal Rank Fusion k=60<br/>hybrid_retrieval.py]
        DN --> RRF
        RRF -->|top 20 candidates| CE[Cross-encoder rerank<br/>reranker.py MiniLM-L-6]
        CE --> BF[Bibliography filter<br/>context_quality.py]
        BF --> CTX[Top chunks]
    end

    subgraph Generation["Grounded generation (only step that can call an API)"]
        CTX --> P[Numbered sources S1..Sn + grounded prompt<br/>rag_prompt.py]
        P --> L[Groq or Gemini via provider abstraction<br/>llm_providers.py / generator.py]
        L --> V[Citation + claim checks<br/>rag_prompt.py]
        V --> R[Answer with citations + warnings + timings]
    end

    subgraph Eval["Evaluation (offline, src/evaluation/)"]
        EV[Datasets v1 / v2 / v3 + held-out set<br/>labels, pooling, metrics, bootstrap CIs]
    end
    CTX -.-> EV
```

## 2. Ingestion and embedding pipeline

```mermaid
flowchart TD
    S[arXiv API via the arxiv package<br/>3 s polite spacing, topic quotas] --> PDF[50 PDFs in data/raw<br/>metadata in papers_metadata.json]
    PDF --> X[pypdf page-by-page extraction<br/>ligatures, hyphenation, control chars cleaned]
    X --> EX[data/processed/extracted/*.json]
    EX --> CH[Paragraph-aware packing into chunks<br/>BGE WordPiece token counts<br/>target 450, overlap 50<br/>exact char offsets per chunk]
    CH --> CJ[(chunks.jsonl 4,161 chunks<br/>+ chunking_report.json)]
    CJ --> EMB[SentenceTransformer BAAI/bge-small-en-v1.5<br/>passages encoded without instruction<br/>no silent truncation check]
    EMB --> NPY[(chunk_embeddings.npy float32 4161x384)]
    EMB --> MAP[(chunk_embedding_map.jsonl row to chunk_id)]
    EMB --> MAN[(embedding_manifest.json<br/>model revision + SHA-256 of chunks, matrix, map)]
    CJ --> BMI[BM25Okapi index built at load time<br/>k1 1.5, b 0.75, no stemming]
```

Safety properties implemented and tested: inputs are read-only; every chunk is an exact slice of its document; a chunk over the model limit aborts the run; reruns reuse embeddings only when model revision, chunk-file hash and settings match; hashes are re-checked on every load.

## 3. Retrieval and reranking pipeline (locked configuration)

```mermaid
flowchart TD
    Q[Question] --> QB[BM25 tokenise<br/>Lucene IDF] --> B100[BM25 ranks 1..100]
    Q --> QD[Prefix: Represent this sentence for searching relevant passages:<br/>bge-small query embedding] --> D100[Cosine ranks 1..100]
    B100 --> FUSE["RRF: score = sum 1/(60 + rank)<br/>over both lists"]
    D100 --> FUSE
    FUSE --> TOP20["Hybrid top 20<br/>(rerank_candidates = 20)"]
    TOP20 --> PAIRS["(question, chunk) pairs<br/>512-token limit enforced, never silently cut"]
    PAIRS --> SCORE["MiniLM cross-encoder raw logit<br/>rounded to 4 decimals<br/>ties by canonical position"]
    SCORE --> SORT[Reranked list]
    SORT --> FILT["Bibliography filter on the reranked list<br/>text evidence + neighbour chunks, threshold 0.55<br/>skipped if the question asks for references"]
    FILT --> OUT[Top 10 chunks for evaluation / top 5 as generator context]
    SORT -. top-1 logit .-> ABS[Optional retrieval-side answerability score<br/>threshold frozen on development data]
```

## 4. Final answer-generation workflow

```mermaid
sequenceDiagram
    participant U as User / CLI
    participant G as generator.py
    participant R as Retrieval (hybrid + rerank)
    participant F as context_quality.py
    participant P as rag_prompt.py
    participant L as llm_providers.py (Groq / Gemini)
    U->>G: question
    G->>R: retrieve(question, pool, rerank_candidates)
    R-->>G: reranked chunks
    G->>F: select_context_chunks (drop bibliography)
    F-->>G: kept chunks
    alt nothing usable
        G-->>U: fixed no-context answer (no API call)
    else context ready
        G->>P: build_context (S1..Sn, token budget) + build_prompt
        P-->>G: grounded prompt
        G->>L: request (temperature 0, retries, pacing)
        L-->>G: answer text + token usage + latency
        G->>P: extract_citations, detect_abstention, check_claims, find_unknown_arxiv_ids
        P-->>G: citation report + warnings
        G-->>U: answer, cited sources (paper, pages, chunk id), warnings, timings
    end
```

`python -m src.generator --dry-run` runs everything up to the prompt without an API call and without a key. The generator's default candidate count is 20 since the Stage 5 closure (it was 50 before and `LLM_RERANK_CANDIDATES` still overrides it).

## 5. Module map

| Layer | Modules |
|---|---|
| Corpus | `collect_papers.py`, `extract_text.py`, `chunk_documents.py`, `compare_chunking.py` |
| Index | `embed_chunks.py`, `bm25_retrieval.py`, `dense_retrieval.py` |
| Retrieval | `hybrid_retrieval.py`, `reranker.py`, `context_quality.py` |
| Generation | `rag_prompt.py`, `llm_providers.py`, `generator.py` |
| Evaluation | `src/evaluation/`: dataset, versioning, retrieval/context/generation/citation/performance metrics, pooling, benchmark, sealed-set tooling, Stage 3 error analysis, Stage 4 experiments, Stage 5 final report |

## 6. Data and artefact map

| Artefact | Path | Integrity |
|---|---|---|
| Canonical chunks | `data/processed/chunks.jsonl` | SHA-256 in the embedding manifest; protected |
| Embeddings, map, manifest | `storage/embeddings/` | SHA-256 checked on load; protected |
| Dev datasets v1 / v2 / v3 | `data/evaluation/evaluation_dataset*.jsonl` | `dataset_manifest.json`; v2 is a byte prefix of v3 |
| Phase 11 archive | `data/evaluation/archive/phase_11_baseline/` | `MANIFEST.json` |
| Held-out test set | `data/evaluation/sealed_test/` | read-only; `seal_manifest.json`; access log |
| Stage 4 locked configuration | `data/evaluation/stage4/final_config_manifest.json` | read-only; configuration hash |
| Final results | `data/evaluation/results/final/` | `run_manifest.json` lists input hashes |

## 7. Not implemented (so not drawn)

No streaming, no caching layer, no vector database or ANN index (a NumPy matrix is searched exactly), no query rewriting, no multi-turn memory, no web UI, no GPU path. The Gemini provider is implemented but was never verified against the live API.
