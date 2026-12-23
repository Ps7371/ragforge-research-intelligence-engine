# Final Project Report — RAG Pipeline from Scratch

> **AI-annotated, seed-anchored evaluation; no human validation.**

Written for: the project owner (and anyone reviewing the repository), as the closing record of the project.
Details and tables: [final_evaluation_report.md](final_evaluation_report.md); diagrams: [final_architecture.md](final_architecture.md).

## 1. What was built

A Retrieval-Augmented Generation system over **50 arXiv papers (4,161 chunks)** written without LangChain or LlamaIndex:

* PDF collection and extraction (`pypdf`), BGE-tokenizer chunking (450 tokens, 50 overlap), local embeddings (`BAAI/bge-small-en-v1.5`, 384-d, hashed manifest).
* BM25 (`rank-bm25`), dense cosine retrieval and **Reciprocal Rank Fusion** (k = 60, 100 candidates each).
* A **cross-encoder reranker** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and a bibliography-chunk filter.
* A grounded generator with `[S1]`-style citations, a lexical claim checker and Groq/Gemini providers (Groq verified earlier, Gemini not).
* An evaluation framework: versioned frozen datasets, layered relevance judgments (seed, pooled AI, keyword, human-ready), pooled judging, bootstrap CIs, a sealed held-out set with an access log, hash-locked configuration, regression, error and latency analyses.
* **1,223 automated tests** (see §6).

## 2. Final locked configuration

`hybrid_rerank_filter_pool20`: BM25 + dense → RRF → rerank the top **20** → bibliography filter → top 10.
Only one change from the Phase 12 baseline was adopted in Phase 13: `rerank_candidates` 50 → 20.
Configuration hash `e1f4664c9b2fcff1bbd8b56221da3ffffead50c9207495b03dddbe3c6816c0f7`; manifest file SHA-256 `2c29d46c1fbcd05000c19d5d7d7fcb9e21b175ee4cd31986c962b6530fc412be`.
The Stage 5 run recorded that the reranker received 20 candidates for every held-out query. The generator's default now matches (20).

## 3. Headline results (held-out, 72 questions, 56 answerable)

| | Hit@1 | Hit@5 | MRR | nDCG@10 | Recall@10 | Doc Hit@5 | Latency mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Locked pool 20 | 0.661 | 0.911 | 0.784 | 0.756 | 0.897 | 0.982 | 1,550 ms |
| Pool 50 baseline | 0.661 | 0.911 | 0.783 | 0.764 | n/r | 0.982 | 3,709 ms (same session) |
| BM25 | 0.786 | 0.982 | 0.884 | 0.829 | n/r | n/r | 21 ms |
| Hybrid RRF | 0.786 | 0.982 | 0.859 | 0.788 | n/r | n/r | 58 ms |

(n/r: not reproduced in this table; see the evaluation report for every cut-off.)

### Honest conclusions

1. **Pool 20 preserves pool-50 quality at about 58% lower reranking latency** (held-out, same session). Not an accuracy improvement: all quality differences are within ±0.01 and every CI includes 0.
2. **The cross-encoder did not improve ranking on the held-out set.** BM25 has higher MRR (+0.100, paired CI [0.017, 0.186]) and nDCG@5/10 than the locked pipeline; hybrid is not significantly different. The development-set benefit (Hit@1 0.727 → 0.828) did not generalise. Likely contributors (untested): an over-used development set, and a held-out mix with many formula, technical and multi-passage questions where a general web-search reranker is weak.
3. **Retrieval finds the right paper; choosing the exact answer chunk is the weakness.** Document Hit@5 0.982 and Recall@10 0.897, but Hit@1 0.661.
4. **Abstention is weak**: AUROC 0.610 on the reranker score; the dev threshold targeting 90% answerable retention retained only 66% on the held-out set. t036 (labelled unanswerable, but two chunks graded relevant by a blind AI grader) is documented with a sensitivity analysis.
5. **Generation quality was not measured.** No stored LLM answers exist and the API budget was ₹0. Faithfulness, citation precision and end-to-end latency are *not evaluated*.

### What the project did right

* The held-out set was sealed before optimisation, read through a logged API, and scored once for the final configuration; the test suite forbids other modules from touching it.
* Configuration locked by hash before scoring; nothing was tuned on the held-out set after seeing it, even though the result was disappointing.
* Unjudged chunks never counted as grade 0; judged coverage and a condensed-list sensitivity analysis are published; conflicts between label layers are counted (52 agree, 12 differ in grade, 1 relevance flip).
* Negative results (rank blending, front-matter penalty, `bge-reranker-base`, the reranker-vs-BM25 result) are reported rather than hidden.

## 4. Lessons

* A development set that is examined repeatedly overstates gains; the sealed set caught a reranker benefit that was not real.
* For a 50-paper corpus, BM25 is a very strong baseline, and a general cross-encoder is not automatically an upgrade.
* Candidate-pool size dominates reranker cost on CPU; shrinking it recovered most of the latency with no measurable loss.
* Label provenance and judged coverage matter as much as the metric formulas.
* Recording generation outputs during development would have made a ₹0 final evaluation of faithfulness possible.

## 5. Claim check (every resume claim against repository evidence)

| Claim | Evidence | Verdict |
|---|---|---|
| Built a RAG pipeline without LangChain/LlamaIndex | `requirements.txt`, `src/` | supported |
| 50 documents / 4,161 chunks | `data/processed/chunks.jsonl`, embedding manifest | supported |
| Hybrid BM25 + dense with RRF, cross-encoder reranking | `src/*.py` | supported |
| Cut reranking latency about 58% (3.7 s → 1.55 s) at equal quality | `results/final/final_metrics.json` latency, paired CIs | supported (held-out, same session, CPU, retrieval only) |
| Held-out Hit@5 0.911, MRR 0.784, nDCG@10 0.756, Recall@10 0.897, Doc Hit@5 0.982 | `aggregate_metrics.csv` | supported (72 questions, 56 answerable, AI-annotated) |
| 72 held-out questions | seal manifest | supported |
| Sealed, hash-locked evaluation protocol with access log | `sealed.py`, access log, manifests | supported |
| Evaluated end-to-end generation, faithfulness or citations | no outputs, results `skipped` | **not supported; do not claim** |
| Human-validated relevance labels | no human grades | **not supported; do not claim** |
| 500 documents | 50 papers | **false** |
| 300 held-out queries | 72 | **false** |
| "nDCG@10 improved from 0.68 to 0.79" | no such measured improvement exists (the development reranker nDCG@10 is 0.796 on a different judgment set, and on the held-out set the reranked pipeline is below BM25) | **not supported; do not claim** |
| Reranker improved held-out retrieval quality | BM25 is better on MRR/nDCG | **false** |
| Production-deployed | no serving layer | **not supported** |

## 6. Final tests and integrity

Machine-readable record: `data/evaluation/results/final/final_verification.json` (`python -m src.evaluation.verify_final`, all 8 check groups passed). At closure:

* Full suite: **1,223 passed, 0 failed** (56.9 s). An earlier run in the same stage showed 3 failures that were my own bookkeeping, fixed without touching protected files: two source-scan guard tests flagged the new verification script (its held-out check moved into `run_phase13.py`), and one older test asserted that the final evaluation had not yet run (updated to allow its 3 documented reads).
* Protected files 14/14 match the Phase 12 reference snapshot; Phase 11 archive 9/9; v1/v2/v3 hashes match their manifest; v2 is an exact byte prefix of v3.
* Chunks `0447bf5ad312d41ca4c9dc3c175f5d3e1013ff3636994809947f1a379792aac1`, embedding matrix `0962cdf8f7a34ed804e384a6ab05943d23d298cf90b7d97693f2888d2562c65d` (4,161 × 384 float32, unit norm), map `c75ec28399087cadd95d18a3c8fb111b5980944f4a0b19c0f40df8c55534ea35`, manifest `154e3f39e5343b7c2f7f5605c03a274a1c3e0dfe1bf2d5e6b9c58954d06d303a`.
* Held-out dataset `f245b6af0d62206be39cd4406319bbe3693dfea70dffd2dc22ffe368324cfe02` equals the seal manifest and is read-only; seal manifest `97a218f04fbdc731587f1a67602dc4941e72ae119e4ea2169f3083b3fedf5d54`; access log 11 entries (3 for the final evaluation, including one crashed attempt, disclosed).
* Security: no credential-shaped strings in 299 scanned files (one fake sentinel in `tests/test_llm_providers.py`, used to prove key scrubbing, is allow-listed); `.env.example` has empty placeholders; `.env` is ignored by `.gitignore` and does not exist; there is no git repository; no API key variables are set; no API call was made in Stage 5.
* The API keys that appeared in an old Claude transcript during an earlier phase should be **rotated by the account owner** (a user action).

## 7. Resume bullets

**Version A — conservative**
* Built a Retrieval-Augmented Generation pipeline from scratch (no LangChain/LlamaIndex) over 50 arXiv papers (4,161 chunks), combining BM25, local BGE embeddings with Reciprocal Rank Fusion, a cross-encoder reranker and a citation-producing generator; covered by 1,223 automated tests.
* Designed a sealed held-out evaluation (72 questions, AI-annotated labels with seed anchors, no human validation) and reported results honestly, including that the reranker did not outperform BM25 on unseen questions.

**Version B — strong technical**
* Engineered a framework-free RAG stack: hash-manifested chunking and local `bge-small` embeddings, BM25 + dense retrieval fused with RRF, MiniLM cross-encoder reranking with a bibliography-chunk filter, and grounded generation with citation and claim checks.
* Built a rigorous evaluation harness: frozen versioned datasets, layered relevance judgments with provenance, pooled judging, judged-coverage tracking, paired bootstrap CIs, a read-only sealed held-out set with an audited access log and a hash-locked production configuration.
* Used error analysis to cut reranker latency about 58% (3.7 s → 1.55 s per query on CPU) by shrinking the candidate pool from 50 to 20, verified on held-out data with no measurable quality loss; also found, and reported, that the reranker's development-set gains did not generalise.

**Version C — metrics-focused**
* Evaluated a hybrid-search RAG retriever on a sealed 72-question held-out set (56 answerable, AI-annotated labels, no human validation): Hit@5 0.911, MRR 0.784, nDCG@10 0.756, Recall@10 0.897, document-level Hit@5 0.982.
* Reduced reranking latency from 3,709 ms to 1,550 ms mean (−58%, P95 3.9 s → 1.7 s) on CPU by reranking 20 instead of 50 candidates, with paired bootstrap intervals showing no significant quality change (nDCG@10 −0.008, CI [−0.022, +0.007]).
* Showed via paired bootstrap that BM25 (MRR 0.884) beat the cross-encoder pipeline (0.784) on held-out questions, preventing an unsupported claim of reranker improvement.

Retrieval was evaluated; end-to-end generation, citation quality and faithfulness were not.

## 8. Not claimed / out of scope

500 documents, 300 held-out queries, human-validated labels, evaluated generation or citations, production deployment, a retrieval improvement from reranking, and any gain from the pool change beyond latency.
