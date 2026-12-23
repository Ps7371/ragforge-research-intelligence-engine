# Phase 12 report: evaluation dataset validation and retrieval quality

**Status: framework implemented, benchmark pending human validation.**
Human-reviewed judgments: **0**. Every number below that depends on relevance labels uses **AI-assigned, unreviewed labels** and is
marked "AI labels". Measured results, AI analysis and hypotheses are kept apart (sections 1-8 measured or AI-analysed; section 9
hypotheses and recommendations).

Dataset identity: **v2** `evaluation_dataset_v2.jsonl`, SHA-256 `3de4e27c18e866531063f932e8035959126fb618dc52a450f7cb6baf2ac0340b`
(v1, Phase 11: `02de8c3b776b6f94f9ca753b59aef3cfc2993617ccd8ae586556cd7ba6347dae`, unchanged).

## 1. Dataset before and after

| | v1 (Phase 11) | v2 (Phase 12) |
|---|---|---|
| Questions | 36 | **104** |
| Answerable / unanswerable | 32 / 4 | 88 / 16 |
| Categories | RAG 8, DL 7, LLM 6, NLP 5, ML 5, Agents 5 | RAG 19, LLM 18, DL 18, ML 17, NLP 16, Agents 16 |
| Types | conceptual 12, technical 7, factual 6, comparison 4, multi-passage 3, unanswerable 4 | technical 31, conceptual 24, factual 20, unanswerable 16, comparison 8, multi-passage 5 |
| Difficulty | easy 4, medium 25, hard 7 | easy 8, medium 70, hard 26 |
| Graded judgments | 367 | 987 (keyword scan 132, pooled 795, seed 60) |
| Judged relevant (grade >= 2) | 159 | 315 |
| **Human-reviewed judgments** | **0** | **0** |
| Pending human review | 367 | 987 (review queue: 1,793 rows, including unjudged pooled chunks) |

The target was at least 100 questions and preferably 120; v2 has 104, so the "preferably 120" goal was not reached.
The 68 new questions were proposed first in `proposals/question_proposals.jsonl` (all `proposed_ai_unvalidated`). Easy questions
(8) and multi-passage questions (5) are few. One unanswerable proposal was found ambiguous (the corpus lists a GPT-4 parameter
figure in a different paper) and was replaced by q088 before final grading.

## 2. Pooled judgments and coverage

Top 10 of BM25, dense, hybrid RRF, hybrid + rerank and hybrid + rerank + filter, deduplicated by chunk id: 1,758 candidates over 104
queries, origin and rank kept in `pooling/pooled_candidates.json`. 952 are judged (54.2%), **806 unjudged**. The pooled **top-5** union
is fully judged (928 of 928), so judged@5 = 1.00 for every configuration. judged@10 is 0.67-0.72 (BM25 0.695, dense 0.673, hybrid
0.721, rerank 0.698, rerank+filter 0.689): metrics at K=10 are lower bounds. The unjudged ranks 6-10 are in the review queue with a
blank AI grade; none is treated as grade 0 by the coverage report (the metric code scores unjudged chunks as non-relevant, as in
Phase 11).

## 3. Human review status

`review_progress.json`: status `not_started`; 1,793 queue rows (T1 928, T2 830, T3 35), 1,790 required, 0 reviewed, 1,793 pending;
grade changes and AI/human agreement: **not measurable (n = 0)**. The ledger `relevance_reviewed.csv` contains only its header.
A query counts as fully human-reviewed only when every required row has a person's grade; at the moment that is 0 queries, so the
human-label headline is **`pending_human_validation`** (no numbers are produced for it).

## 4. Retrieval metrics (AI labels, unreviewed; 88 answerable queries scored, 16 unanswerable excluded)

| Config | P@5 | R@5 | Hit@5 | Hit@1 | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|---|---|---|
| BM25 | 0.484 | 0.740 | 0.966 | 0.739 | 0.835 | 0.742 | 0.785 |
| Dense | 0.443 | 0.666 | 0.909 | 0.648 | 0.764 | 0.671 | 0.720 |
| Hybrid RRF | 0.505 | 0.764 | 0.977 | 0.739 | 0.834 | 0.757 | 0.790 |
| Hybrid + reranker | 0.507 | 0.767 | 0.989 | 0.864 | 0.918 | 0.800 | 0.832 |
| Hybrid + reranker + filter | 0.507 | 0.767 | 0.989 | 0.864 | 0.918 | 0.800 | 0.833 |

Per category, nDCG@5 (BM25 / dense / hybrid / rerank / rerank+filter; AI labels): LLM 0.788 / 0.639 / 0.764 / 0.780 / 0.784;
RAG 0.595 / 0.537 / 0.623 / 0.695 / 0.695; ML 0.780 / 0.740 / 0.806 / 0.816 / 0.816; DL 0.753 / 0.579 / 0.713 / 0.815 / 0.815;
NLP 0.795 / 0.766 / 0.844 / 0.860 / 0.860; Agents 0.757 / 0.796 / 0.818 / 0.850 / 0.850. Each category has 16-19 queries; full
tables for human-reviewed, unreviewed, answerable, unanswerable and category groups are in `human_label_evaluation.json`.

Caveats specific to these numbers: the questions were written from seed chunks, the labels come from one AI annotator family,
the pool was built from the same five systems, and the grades are unreviewed. nDCG@10 and recall@10 are lower bounds (section 2).

## 5. Paired comparisons (AI labels, 88 queries, 95% paired bootstrap, 2,000 resamples, seed 0)

| Comparison | Metric | Mean diff | 95% CI | Improved / worsened / unchanged | Reading |
|---|---|---|---|---|---|
| Hybrid vs BM25 | nDCG@5 | +0.015 | -0.025, +0.053 | 45 / 34 / 9 | CI includes 0: no significance claim |
| Hybrid vs BM25 | MRR | -0.002 | -0.064, +0.057 | 16 / 12 / 60 | no claim |
| Hybrid vs Dense | nDCG@5 | +0.087 | +0.055, +0.120 | 58 / 22 / 8 | CI excludes 0 |
| Hybrid vs Dense | MRR | +0.069 | +0.017, +0.124 | 25 / 8 / 55 | CI excludes 0 |
| Reranker vs Hybrid | nDCG@5 | +0.042 | +0.008, +0.080 | 47 / 36 / 5 | CI excludes 0, but 36 queries got worse |
| Reranker vs Hybrid | MRR | +0.084 | +0.034, +0.138 | 19 / 5 / 64 | CI excludes 0 |
| Reranker vs Hybrid | P@5 | +0.002 | -0.034, +0.036 | 20 / 20 / 48 | no claim |
| Filter vs Reranker | nDCG@5 | +0.0007 | 0.000, +0.002 | 1 / 0 / 87 | effectively no change |

Reading: with these labels hybrid is clearly better than dense but **not distinguishable from BM25**; the reranker mainly improves the
position of the first relevant chunk (MRR, Hit@1 0.74 to 0.86) and the nDCG@5 gain is modest; P@5 and R@5 do not move. The
bibliography filter does almost nothing on retrieval metrics (it exists for context quality). These are intervals over these 88
queries and these AI labels; they will move when labels are human-reviewed. Four comparisons and several metrics are examined without
multiple-comparison correction. Phase 11's 14-of-32 "reranker hurt" queries are the same 14 here (q002, q003, q007, q008, q010,
q012, q013, q014, q018, q022, q023, q026, q028, q034), plus 22 of the new queries (36 of 88 overall).

## 6. Reranker regression investigation (q014, q022, q002; AI analysis, labels unreviewed)

Full per-query tables (BM25, dense, hybrid and reranked top 10 with hybrid ranks, cross-encoder scores, grades and metric deltas):
`reranker_regression.md` / `.json`. No reranker parameter was changed.

| Query | nDCG@5 hybrid -> rerank | Cause | Retrieval behaviour or label? |
|---|---|---|---|
| q014 collective self-KD | 0.569 -> 0.262 | relevant chunk demoted | **Retrieval behaviour.** Two relevant chunks (grade 3 and 2, hybrid ranks 4 and 5) fell to cross-encoder ranks 12 and 17; they are formula-heavy mid-document chunks that the MS MARCO cross-encoder scores below prose intro/abstract chunks and a CoRAG chunk (grade 0) that matches on vocabulary. Labels look sound; the rank-1 chunk (grade 1) may deserve a 2. |
| q022 Associative Transformer bottleneck | 0.976 -> 0.849 | weak relevance judgment (plus a marginal reorder) | **Mostly the label.** Only one chunk changed; the chunk that entered the top 5 is graded 0 although it discusses the workspace bottleneck and its size; the relevant chunk that left lost by a 0.13 score gap. |
| q002 OPRO meta-prompt | 0.739 -> 0.638 | other | **Retrieval miss shared by every method.** The chunk that literally states the two parts is hybrid rank 15 / cross-encoder rank 14 and appears in no top 10. The measured drop is a swap of a grade-2 and a grade-3 chunk. |

Across all 36 queries where nDCG@5 fell, the mechanical pattern is: relevant chunk demoted and non-relevant chunk promoted 17,
non-relevant chunk promoted only 13, relevant chunk demoted only 2, reorder within relevant chunks only 4. This is a description of
what moved, not a cause verdict for each query. Of the three priority queries, one is a genuine cross-encoder weakness (q014), one is
mostly a label problem (q022) and one is a first-stage plus cross-encoder miss with a label-granularity effect (q002). Human review
should confirm the q022 and q002 judgments first.

## 7. Unanswerable analysis (16 questions; AI reading of retrieved chunks, not human-validated)

Reranker top-1 score for the 16 unanswerable questions: min -2.50, median 1.61, max 4.95. For the 88 answerable questions: min -0.29,
median 5.32, max 8.69. **The ranges overlap**, so no score separates them, and no rejection threshold is proposed (the logits are
uncalibrated). In none of the 16 did a retrieved chunk answer the question after the q088 replacement. 10 of 16 have partial or related
evidence in the corpus (the topic is covered, the specific fact is not: q030, q047, q057, q058, q066, q067, q076, q077, q089,
q099); 6 have none (q031, q032, q033, q046, q088, q100). The two highest scores are instructive: q099 (4.95) retrieved a latency-vs-BM25 table from a different
paper, and q076 (4.74) retrieved ImageNet top-1 tables from the Long-Short Transformer paper for a DINT question. The cross-encoder rewards
matching wording, so a high score is not evidence of an answer. Details per question: `unanswerable_analysis.md`.

## 8. Performance investigation (measured; shortened run)

The first profile (15 queries, 3 repeats) was stopped by the operator before it finished and produced no output. The shortened profile
(**4 queries, 2 repeats**, 398 s under a 420 s limit) is what is reported; its small sample means timings are indicative. CPU only
(16 logical cores, torch 2.16 with 8 threads), MiniLM-L-6 cross-encoder (22.7M parameters). Source: `performance_profile.json`.

| Stage (warm, 50 candidates, median per call) | Seconds | Share |
|---|---|---|
| Whole `rerank_detailed` call | 3.448 | 100% |
| Cross-encoder `predict` (tokenise again + forward) | 3.364 | 97.6% |
| Per-chunk token counting (over-length guard) | 0.069 | 2.0% |
| Pair tokenisation in `score` (second guard pass) | 0.018 | 0.5% |
| Pair construction, de-duplication, sorting, result building | 0.0007 | 0.02% |

Forward pass alone for 50 pairs: 3.37 s; tokenisation of the same batch: 0.028 s. The 50 pairs hold about 20,500 real tokens (23,750
with padding), around 410 real tokens per chunk, so cost is dominated by transformer compute on long chunks.
Cold start (first use in a process): import torch 3.5 s, import sentence-transformers 6.9 s, first hybrid search including BM25 and
dense index loading 3.1 s, model load 0.2 s (files were in the OS cache), first inference 3.45 s, i.e. no extra cold penalty beyond
loading.

| Experiment | Result |
|---|---|
| Candidates scored: 50 / 30 / 20 / 10 | 3.45 / 2.09 / 1.37 / 0.67 s per call (linear) |
| ...quality, AI labels, 88 queries, derived offline from full-run scores | nDCG@5 0.7996 / 0.8004 / 0.8034 / 0.7960; top-5 overlap with the 50-candidate result 1.00 / 0.98 / 0.95 / 0.85 |
| Batch size 8 / 16 / 32 / 50 | 3.31 / 3.42 / 3.43 / 3.49 s (within 5%) |
| Duplicate-text elimination | 0 duplicates in 200 candidates; production already scores identical texts once |
| Length bucketing (sorted batches) | 3.39 -> 3.18 s (-6%), identical scores |
| torch threads 1 / 2 / 4 / 8 | 13.3 / 9.4 / 6.7 / 3.4 s |
| Dynamic int8 quantisation (measured only) | forward 3.49 -> 1.91 s (-45%), but max |logit change| up to 1.63 and top-5 overlap 0.85 on 4 queries |

The candidate-count quality comparison uses labels pooled from the 50-candidate system, which may slightly favour it; differences of
0.003-0.007 nDCG@5 are well inside the noise of an unreviewed 88-query set.

## 9. Hypotheses and recommendations (not measured conclusions)

* **Latency** is dominated by the cross-encoder forward pass, scaling with candidates x chunk length. Reducing candidates to 20-30 would cut
  rerank latency 1.6-2.5x, and AI-label quality did not change measurably; this should be confirmed on human labels before changing the
  default. Rewriting the tokenisation, changing the batch size or de-duplicating texts would not help (each under 6%). int8 quantisation
  roughly halves forward time but changes rankings and needs its own evaluation.
* **Reranker behaviour:** the cross-encoder favours prose/abstract chunks and vocabulary overlap over formula-heavy answer chunks
  (q014) and was not trained on chunks of about 400 tokens. Human labels for q022 and q002 should be reviewed first, since both
  "regressions" are label-sensitive.
* **Unanswerable handling:** a score threshold is not supported by these data. An answerability check would need either a trained
  classifier on a larger labelled set or a generation-time "insufficient evidence" decision; neither is evaluated here.
* **Next step:** human review of the T1 queue rows (928) is the single most valuable action; the instructions are in
  `review/relevance_review_instructions.md`.

## 10. Limitations

* No human labels exist; all metrics, comparisons and regression conclusions are conditional on unreviewed AI labels. A spot check of 10
  AI pooled grades found several one grade more generous than I would give (so some grade-2/3 labels may be inflated).
* 104 questions from a 50-paper corpus written from seed chunks by the same assistant that labelled them: not a sample of real queries.
* Ranks 6-10 are only partly judged (judged@10 0.67-0.72); unanswerable questions rely on AI reading plus keyword scans.
* The performance profile is a shortened 4-query, 2-repeat run on one machine.
* Generation quality, citations and end-to-end answer quality were out of scope and not evaluated; no API was called.
