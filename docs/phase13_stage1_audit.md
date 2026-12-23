# Phase 13, Stage 1: repository audit and security (read-only)

Date of audit: 2026-12-20. Every check below was read-only. Credentials were detected by pattern only; no value was printed or stored.

## 1. Integrity

| Check | Result |
|---|---|
| 14 protected files (hash snapshot taken before Phase 12) | 0 mismatches |
| Canonical chunks | 4,161 chunks, 50 papers, 0 unreadable; `chunks.jsonl` SHA-256 equals the one recorded in the embedding manifest |
| Chunking | 450-token target, 50 overlap, BGE tokenizer; chunk tokens: min 29, median 406, mean 388.7, max 450; 2 chunks under 50 tokens; 0 over the 512 model limit |
| Embeddings | BAAI/bge-small-en-v1.5 revision `5c38ec7c…`, 384 dimensions, float32, normalised, CLS pooling; 1 vector per chunk, 0 missing, 0 duplicate ids |
| Phase 11 baseline | archive and live Phase 11 result files match the archive manifest |
| Dataset v1 | 36 questions, 367 judgments, SHA-256 `02de8c3b…6347dae`, identical to the archive |
| Dataset v2 | 104 questions (88 / 16), 987 judgments, SHA-256 `3de4e27c…ac0340b`; manifest verifies; rebuild from v1 + proposals + AI grades is byte-identical |
| Human review | 0 human-reviewed judgments; ledger holds only its header; 1,793 queue rows pending |
| Tests | last full run (end of Phase 12): 1,126 passed. Not re-run in this audit |

## 2. Security findings

| # | Finding | Status |
|---|---|---|
| S1 | `.env.example` currently holds **placeholders only** (empty `GROQ_API_KEY` / `GEMINI_API_KEY`, no key-shaped strings). It was last modified 2026-12-20 02:01, not by Claude, so it appears to have been cleaned after the Phase 11 warning. | OK, nothing to replace |
| S2 | **No `.env` file exists** in the project. The keys that used to be in `.env.example` are not anywhere in the project tree, so generation currently cannot run until `.env` is recreated. | Action for you |
| S3 | A scan of the whole project tree (excluding `.venv`, `.npy`, `.pdf`), including `logs/`, results, docs and tests, found **0** key-shaped strings (Google `AIza…`, Groq `gsk_…`, OpenAI-style `sk-…`, Hugging Face `hf_…`, GitHub `ghp_…`). | OK |
| S4 | The Claude Code session transcript for this workspace on disk (`C:\Users\<user>\.claude\projects\d--AI-Engineering-PROJECTS\49312f89-….jsonl`) contains **2 key-shaped strings**, from when the earlier `.env.example` was read in an earlier session. They also passed through the model provider as conversation context. | **Rotate both keys** |
| S5 | `.gitignore` ignores `.env` (and `logs/`, `storage/embeddings/*`, `*.npy`). It does not ignore variants such as `.env.local` or `.env.production`. | Hardened in Stage 1 (see section 5) |
| S6 | **The project is not a git repository** (no `.git` here or in parent folders; `git` is not on PATH). "Tracked files" and "git history" therefore cannot be inspected: nothing has ever been committed from here, so there is no history to leak from, but also no version control protecting the baselines. | Recommend `git init` before any publishing; add a pre-commit secret scan |
| S7 | Environment variables `GROQ*`, `GEMINI*`, `GOOGLE_API*`, `LLM_*` are not set in the shell used for this audit. | OK |

**Recommendation:** treat both previously exposed keys as compromised (they sat in a plaintext project file and in a local transcript) and rotate them
in the Groq and Google AI Studio consoles. Then create `.env` (git-ignored) with the new keys. Until then Phase 13 runs fully offline.

## 3. Differences between the Phase 13 brief and the measured state

| Brief says | Measured | Note |
|---|---|---|
| "Reranker improved 52/88 and worsened 36/88" | nDCG@5: **47 improved, 36 worsened, 5 unchanged** | 52 = improved + unchanged. Reports will use the three-way split |
| Hybrid vs BM25 +0.015 | confirmed, but 95% CI is -0.025 to +0.053 | not significant; must not be quoted as an improvement |
| Reranker +0.042 nDCG@5 / +0.084 MRR | confirmed, CIs exclude 0 (AI labels, unreviewed) | label-dependent; q014/q022/q002 analysis shows two of three regressions are label-sensitive |
| 987 AI judgments, 0 human | confirmed | 132 keyword-scan, 795 pooled, 60 seed-chunk |
| Old resume claims (500 documents, 300 held-out queries, nDCG@10 0.68 to 0.79) | **not supported**: 50 papers, 104 questions, no held-out split, nDCG@10 (AI labels) 0.790 hybrid vs 0.832 reranker | must not be retained |
| "Python, NumPy" / PyPDF | `pypdf`, `numpy`, `rank-bm25`, `sentence-transformers` (torch backend for embeddings and the cross-encoder) | the project is framework-free (no LangChain / LlamaIndex) but uses these libraries |
| Cross-encoder latency about 3.45 s per 50 candidates | confirmed (4-query, 2-repeat profile); 97.6% in the forward pass | |

## 4. Constraints that shape the rest of Phase 13

1. **The existing 104 questions are no longer unseen.** Their results, regressions and labels were inspected in Phase 12 (including q014, q022,
   q002 and all 36 reranker regressions). They can serve as the **development** set, but not as a held-out final test. A genuine test set
   must be **new** questions, written and pooled without looking at any system's results on them, and then not used for tuning.
2. **Labels are keyed to chunk ids.** Changing chunking creates new chunks with new ids, so existing judgments do not transfer
   directly. Chunking experiments therefore need label transfer through character-offset overlap with the judged chunks
   (`char_start` / `char_end` exist in `chunks.jsonl`), which is approximate and will be reported as such, or fresh pooling.
   Existing chunks, embeddings and manifests must not be overwritten: experiments write to separate directories.
3. **AI labels are the only labels until you review.** Development decisions made on AI labels are provisional; the final comparison
   will be reported twice if you complete a meaningful part of the human review (human-reviewed subset vs AI labels).
4. **Pools are biased toward the five Phase 12 systems.** A new retriever's novel results will be unjudged; those candidates must be
   pooled and graded before the system is compared (otherwise it is penalised for retrieving unjudged chunks).
5. **No API budget exists yet.** Generation and judge calls stay off until you approve a budget (estimates in section 6).
6. 98% of chunks (4,061 of 4,161) are above 256 tokens, 63% (2,634) above 384, and the mean is 389 tokens, so the 512-token cross-encoder is already near its useful context and
   the forward pass dominates rerank latency (Phase 12 profile).

## 5. Changes made in Stage 1

* `.gitignore`: add `.env.*` (keeping `!.env.example`) so common environment-file variants are never committed.
* No other file was changed. `.env.example` needed no change.

## 6. Plan, runtime and cost estimates for the remaining stages

| Stage | Work | Estimated runtime (this CPU machine) | API cost |
|---|---|---|---|
| 2 Review workflow v2 | Self-contained offline HTML review page + CSV workflow showing question, paper, chunk text, AI grade, retrieval ranks; priority ordering (top-5 pooled, reranker regressions, unanswerable, system disagreement, formula-heavy, multi-passage); adjudication queue for AI/human disagreements; timestamps; resumable | development only, minutes to run | none |
| 2b Benchmark expansion | about 60-90 new questions (target 150-200 total, about 20% unanswerable) split into development vs a sealed test set, with near-duplicate checks; pooled retrieval (about 20 s/query for 5 configurations) + AI grading by sub-agents | retrieval about 25-35 min; grading uses agent tokens, no provider API | none |
| 3 Error analysis | offline from cached runs and chunk text: tokenizer, formula/number queries, title/reference contamination, BM25/dense complementarity, reranker regression taxonomy | minutes | none |
| 4 Development experiments | RRF k and weighted fusion; BM25 tokenizer/parameters; candidate-pool sizes; filter threshold; query-instruction variants (offline, derived from cached scores where possible); chunking and embedding alternatives need re-chunking/re-embedding into separate folders | cheap ones minutes; each extra embedding model about 10-30 min; each chunking variant about 10 min embed + pooling; new cross-encoder download plus about 5 min rerank run | none (model downloads need network but no paid API) |
| 5 Human-review checkpoint | I prepare the queue; **you review**. Pause here only for the decisions that depend on your labels | your time | none |
| 6 Final held-out evaluation | one run of the frozen configuration(s) on the sealed test set; bootstrap CIs with multiple-comparison correction | about 15 min | none |
| 7 Generation and citation evaluation | claim-level support, faithfulness, abstention; pilot on 10 questions first. Rough size: generation about 3-4k input + 400 output tokens per question; claim extraction and verification judge calls about 3-4x that. Full 104-question run is on the order of 1-2 million tokens in total | pilot under 15 min; full run limited by provider rate limits (hours on a free tier) | **needs your explicit budget**; I will give a per-run estimate with the pilot's measured token usage before asking |
| 8 Documentation and final validation | README, architecture and pipeline diagrams, summaries, resume bullets, full test suite | about 1 hour of work | none |

Nothing expensive starts automatically. Stages 2-4 and 6 need no paid API.

## 7. Decisions needed from you

1. Rotate the exposed keys and recreate `.env` when you want Stage 7 (not needed before).
2. Approve downloading additional local models for Stage 4 (suggested: one larger or different embedding model, one alternative cross-encoder), or keep Stage 4 to the existing models.
3. Provide a generation/judge API budget (or say none) before Stage 7.
