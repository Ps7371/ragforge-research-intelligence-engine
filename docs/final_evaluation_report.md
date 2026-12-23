# Final Evaluation Report — Held-out Benchmark

> **AI-annotated, seed-anchored evaluation; no human validation.**
> Every relevance grade in this report comes from 65 seed labels written during dataset construction or from blind AI grading
> (sub-agent graders). No grade was reviewed by a human. Nothing here should be called human-validated.

All numbers are read from `data/evaluation/results/final/` (`final_metrics.json`, `aggregate_metrics.csv`, `per_query_metrics.csv`,
`paired_comparisons.json`). Dates: evaluation run 2026-12-20.

## 1. What was evaluated

| Item | Value |
|---|---|
| Held-out set | 72 questions: 56 answerable, 16 unanswerable |
| Held-out SHA-256 | `f245b6af0d62206be39cd4406319bbe3693dfea70dffd2dc22ffe368324cfe02` (equals the seal manifest) |
| Seal manifest SHA-256 | `97a218f04fbdc731587f1a67602dc4941e72ae119e4ea2169f3083b3fedf5d54` |
| Locked configuration | `hybrid_rerank_filter_pool20` (`rerank_candidates = 20`) |
| Configuration hash | `e1f4664c9b2fcff1bbd8b56221da3ffffead50c9207495b03dddbe3c6816c0f7` |
| Locked manifest file SHA-256 | `2c29d46c1fbcd05000c19d5d7d7fcb9e21b175ee4cd31986c962b6530fc412be` |
| Corpus | 50 arXiv papers, 4,161 chunks (450 tokens, 50 overlap) |
| Embedding model | `BAAI/bge-small-en-v1.5`, revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, 384-d |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2`, revision `233902d25c440f23af6f7d6e94d2946bac0bee0a` |

Before scoring, the pre-flight (`final-preflight`, saved in `preflight.json`) checked: seal manifest and dataset hash, read-only status of the
dataset, the seal manifest and the locked manifest, the access log, the judgment-layer hashes against the Stage 2 export, the full configuration
hash, and that the abstention thresholds were calibrated on the development v3 dataset. All passed. The run wrapper recorded that the reranker
really received 20 candidates in the locked run (and 50 and 30 in the comparison runs).

The held-out data, labels and manifest were never modified or regenerated. The results were not used to tune or select anything.

### Access log (disclosure)

The sealed-access log holds 11 entries: 8 from earlier stages (label creation, seal verification, human-review queue) and 3 for this final
evaluation, all with purpose `stage6_final_evaluation` (the sealed module's legacy purpose name):

1. `final-run` retrieval read, 07:18:46 UTC;
2. a `final-eval` attempt at 07:37:48 UTC that **crashed after loading the sealed set** (a KeyError in my own report code, before any metric was written);
3. the successful `final-eval`.

Two further `final-eval` attempts stopped at the pre-flight (it counted my own earlier reads) before loading anything. Retrieval ran once per
pool size; the crash cost no scoring decisions. Retrieval outputs were not changed between attempts.

## 2. Judgment policy

| Layer | Content | Used in |
|---|---|---|
| seed | 65 labels from dataset construction | primary view (wins where it exists) |
| pooled | 1,262 blind AI grades over the Stage 2 candidate pools | primary view (where no seed label) and no-seed view (all) |
| keyword | 0 | — |
| human | 0 | — |

* **Primary view**: seed label if present, otherwise pooled AI grade. **No-seed view**: pooled AI grades only (sensitivity).
* **Relevant** means grade ≥ 2 (grades 0–3). Grades are never overwritten or deleted.
* **Unjudged chunks are never treated as grade 0.** In binary and nDCG metrics they contribute no relevance (they count as not relevant), and
  Judged@K reports how often that happens, so a reader can see how far a number is a lower bound.
* **Disagreements**: 65 seed-labelled chunks also have a pooled grade. 52 agree exactly, 12 differ in grade but fall on the same side of the
  relevance threshold (seed 3 vs pooled 2), and **1 flips relevance** (t065, chunk `2107.02192v3-c0011-eb6753be`: seed 2, pooled 1).
  `conflicts.csv` lists all of them. In the primary view 156 chunks are relevant: 65 decided by a seed label and 91 by a pooled grade.
* Binary metrics (Precision, Recall, Hit, MRR, MAP) use grade ≥ 2. Only nDCG uses the graded gain 2^g − 1. The two are never mixed in one number.

## 3. Metric definitions

Defined in the docstring of `src/evaluation/final_report.py` and `benchmark.py`. K is the rank cut-off, a "query" is an answerable question.

| Metric | Formula | Denominator | Unjudged handling | Queries | Seed labels |
|---|---|---|---|---|---|
| Precision@K | relevant in top-K / K | K | counted as not relevant | 56 | primary yes, no-seed no |
| Recall@K | relevant in top-K / all judged-relevant chunks for the query | judged-relevant chunks (all pools) | not relevant; only judged chunks can be in the denominator | 56 | as above |
| Hit Rate@K | 1 if any relevant chunk in top-K | queries | not relevant | 56 | as above |
| nDCG@K | DCG/IDCG, gain 2^g−1, discount log2(rank+1); IDCG over all graded chunks | per query ideal | contributes 0 gain | 56 | as above |
| MRR | mean of 1/rank of first relevant chunk in the top 10 | queries | not relevant | 56 | as above |
| MAP@10 | mean of average precision over the top 10, normalised by min(R, 10) | min(R,10) | not relevant | 56 | as above |
| Judged Coverage@K | graded chunks in top-K / K | K | the measure of unjudged | 72 | as above |
| Passage Hit@K | = Hit Rate@K (chunk level) | queries | as Hit | 56 | as above |
| Document Hit@K | any top-K chunk belongs to a paper that holds a relevant chunk | queries | as Hit | 56 | as above |

Aggregates and slices use the 56 answerable questions only; unanswerable questions have no relevant chunk, so retrieval metrics are undefined
for them. Judged coverage is reported over all 72.

**Confidence intervals.** 95% percentile bootstrap over queries, 2,000 resamples, seed 0. Comparisons between configurations use a **paired**
bootstrap on per-query differences (the same resampled queries for both systems). Slices with n < 15 are marked *descriptive only*: their
intervals are shown but must not be used to rank anything.

## 4. Main held-out results (n = 56 answerable)

### 4.1 Comparison table (primary view)

Only values produced from reproducible runs. BM25, Dense, Hybrid and the pool-50 rows are Stage 2 frozen runs re-scored in Stage 5; the pool-20
row is the locked configuration run once on the sealed set. Latency is retrieval-only (no generation), mean / median / p95 in ms; see §8 for how it was measured.

| Configuration | Hit@1 | Hit@5 | P@5 | R@5 | MRR | nDCG@5 | nDCG@10 | MAP@10 | Latency mean / median / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.786 | 0.982 | 0.364 | 0.777 | 0.884 | 0.792 | 0.829 | 0.735 | 21 / 20 / 32 |
| Dense | 0.643 | 0.911 | 0.296 | 0.629 | 0.762 | 0.647 | 0.684 | 0.590 | 29 / 29 / 34 |
| Hybrid RRF | 0.786 | 0.982 | 0.339 | 0.723 | 0.859 | 0.743 | 0.788 | 0.676 | 58 / 57 / 77 |
| Hybrid + reranker (pool 50, no filter) | 0.661 | 0.911 | 0.350 | 0.708 | 0.783 | 0.703 | 0.762 | 0.654 | 3,945 / 3,913 / 4,297 |
| Hybrid + reranker + filter (pool 50, frozen baseline) | 0.661 | 0.911 | 0.350 | 0.708 | 0.783 | 0.705 | 0.764 | 0.653 | 4,364 / 4,293 / 5,111 |
| **Locked production (pool 20)** | 0.661 | 0.911 | 0.343 | 0.703 | 0.784 | 0.703 | 0.756 | 0.647 | 1,550 / 1,543 / 1,652 |

The no-seed view (`comparison_table_no_seed.md`) gives the same picture: locked nDCG@5 0.715 / nDCG@10 0.765; pool-50 baseline 0.717 / 0.773;
BM25 0.801 / 0.835. The latency figures for the first five rows come from the Stage 2 pooling run (one repeat, an earlier session) and are descriptive only;
the pool-20 row was measured in the Stage 5 session (2 repeats per question, 72 questions).

### 4.2 Locked configuration, all cut-offs (primary view)

| K | Hit | Precision | Recall | nDCG | Judged coverage |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.661 | 0.661 | 0.346 | 0.589 | 1.000 |
| 3 | 0.911 | 0.476 | 0.623 | 0.690 | 1.000 |
| 5 | 0.911 | 0.343 | 0.703 | 0.703 | 1.000 |
| 10 | 0.982 | 0.232 | 0.897 | 0.756 | 0.955 |

MRR 0.784, MAP@10 0.647. Document Hit@1/3/5/10 = 0.946 / 0.982 / 0.982 / 1.000 (identical for pool 50 and pool 20).

95% CIs (locked, primary): Hit@1 [0.536, 0.786]; MRR [0.698, 0.863]; nDCG@5 [0.637, 0.760]; nDCG@10 [0.705, 0.803]; MAP@10 [0.568, 0.725];
Recall@10 [0.833, 0.950]. Per-query values and every other CI are in `per_query_metrics.csv` and `aggregate_metrics.csv`.

**Judged-coverage caveat (important).** The grades come from pools built in Stage 2 from the pool-50 candidates and the BM25, dense and hybrid runs.
Judged@10 is 1.000 for the pool-50 baseline but **0.955 for the locked pool-20 run** (43 of the 72 queries have all ten results graded): the top-20
filter changes ranks 6–10 and some of those chunks were never graded. Metrics at K=10 for pool 20 are therefore slightly conservative lower bounds. A sensitivity with
unjudged chunks *removed* from the list gives nDCG@10 0.7563 (locked) vs 0.7639 (baseline), the same ordering. No new sealed-set grades were created,
because no authorisation for further grading of sealed material was given.

### 4.3 The reranker did not beat BM25 or hybrid retrieval on this set

This is the most important finding and it is negative. Paired differences (locked minus system), primary view, 95% paired bootstrap CI:

| Comparison | Hit@1 | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|
| Locked − BM25 | −0.125 [−0.268, +0.018] | −0.100 [−0.186, −0.017] | −0.089 [−0.146, −0.035] | −0.073 [−0.115, −0.030] |
| Locked − Hybrid | −0.125 [−0.268, +0.018] | −0.075 [−0.165, +0.010] | −0.040 [−0.102, +0.019] | −0.032 [−0.077, +0.013] |

BM25 is significantly better than the locked pipeline on MRR and nDCG (the intervals exclude 0); against hybrid the intervals include 0, so
the data neither confirm nor rule out a difference. The development-set gain from reranking (Hit@1 0.727 → 0.828) **did not replicate**: BM25 and
hybrid reach Hit@1 0.786 here and the reranked pipeline 0.661. Top-1 profile (56 answerable): BM25 44 relevant / 11 same-paper distractor / 1 other paper;
hybrid 44 / 9 / 3; reranked 37 / 16 / 3. The reranker more often puts a chunk from the right paper that is not the answer chunk first.

Plausible reasons (untested hypotheses, not findings): the development set had been examined repeatedly in Stages 1–4 and its numbers are optimistic;
this held-out set contains many formula (13), technical (12), multi-passage (7) and hard (17) questions where an MS MARCO MiniLM cross-encoder is weak.
The locked configuration was not and will not be changed in response to this result.

### 4.4 Pool 20 versus pool 50 (the Stage 4 decision)

| Metric (primary, paired, n = 56) | Pool 20 − pool 50 | 95% CI |
|---|---:|---|
| Hit@1 | 0 (0 gains, 0 losses) | [0, 0] |
| MRR | +0.0006 | [−0.006, 0.008] |
| nDCG@5 | −0.0020 | [−0.008, 0.003] |
| nDCG@10 | −0.0078 | [−0.022, 0.007] |
| MAP@10 | −0.0061 | [−0.020, 0.007] |
| Precision@5 | −0.0071 | [−0.018, 0] |
| Recall@5 | −0.0051 | [−0.013, 0] |

No-seed nDCG@10: −0.0088 [−0.024, 0.0066]. All differences stay inside the tolerance registered in Stage 4 (no loss above 0.010) and all intervals include zero. The
correct reading is "no measurable quality loss", **not** an improvement. Reproducibility: the pool-50 re-run's top-10 matched the Stage 2 frozen run for 72/72 questions;
pool-20 top-1 equals pool-50 top-1 for 71/72 questions and the full top-10 for 25/72.

## 5. Slices (locked configuration, primary view)

n is small everywhere; read these as descriptions of where the system struggles, not as rankings. *desc* = n < 15, descriptive only.

| Slice | n | Hit@1 [95% CI] | MRR | nDCG@10 [95% CI] |
|---|---:|---|---:|---|
| **Overall (answerable)** | 56 | 0.661 [0.536, 0.786] | 0.784 | 0.756 [0.705, 0.803] |
| Category: AI Agents and Evaluation (desc) | 10 | 0.400 [0.100, 0.700] | 0.628 | 0.698 [0.569, 0.807] |
| Category: Deep Learning and Transformers (desc) | 9 | 0.778 [0.444, 1.000] | 0.852 | 0.759 [0.630, 0.880] |
| Category: Large Language Models (desc) | 9 | 0.667 [0.333, 1.000] | 0.815 | 0.805 [0.728, 0.874] |
| Category: Machine Learning (desc) | 9 | 0.889 [0.667, 1.000] | 0.944 | 0.851 [0.781, 0.919] |
| Category: NLP and Information Retrieval (desc) | 10 | 0.600 [0.300, 0.900] | 0.714 | 0.728 [0.581, 0.848] |
| Category: Retrieval-Augmented Generation (desc) | 9 | 0.667 [0.333, 0.889] | 0.775 | 0.705 [0.574, 0.826] |
| Difficulty: easy (desc) | 13 | 0.846 [0.615, 1.000] | 0.885 | 0.838 [0.723, 0.910] |
| Difficulty: medium | 26 | 0.654 [0.462, 0.808] | 0.780 | 0.741 [0.675, 0.808] |
| Difficulty: hard | 17 | 0.529 [0.294, 0.765] | 0.712 | 0.716 [0.632, 0.795] |
| Type: factual | 20 | 0.900 [0.750, 1.000] | 0.925 | 0.851 [0.774, 0.903] |
| Type: conceptual (desc) | 9 | 0.667 [0.333, 0.889] | 0.833 | 0.797 [0.678, 0.891] |
| Type: comparison (desc) | 8 | 0.625 [0.250, 0.875] | 0.768 | 0.698 [0.551, 0.837] |
| Type: technical (desc) | 12 | 0.417 [0.167, 0.667] | 0.609 | 0.678 [0.613, 0.756] |
| Type: multi-passage (desc) | 7 | 0.429 [0.143, 0.714] | 0.635 | 0.633 [0.486, 0.754] |
| Tag: numerical | 35 | 0.714 [0.571, 0.857] | 0.818 | 0.778 [0.719, 0.838] |
| Tag: formula (desc) | 13 | 0.462 [0.231, 0.692] | 0.652 | 0.698 [0.633, 0.762] |
| Tag: terminology confusion (desc) | 8 | 1.000 [1.000, 1.000] | 1.000 | 0.885 [0.834, 0.936] |

Consistent but tentative pattern: factual and easy questions work well; technical, formula and multi-passage questions are where top-1 is weakest.
Multi-passage has n = 7, so no statement about it is statistically supported. The unanswerable-specific slice is in §6.

## 6. Answerability and abstention (retrieval-side only)

The abstention rule is "answer if the top-1 reranker logit ≥ τ". The thresholds were **frozen from the development set** (calibration dataset v3, pool-50
scores) and applied unchanged: nothing was recalibrated on sealed data. The files are `results/v3_benchmark/abstention_thresholds_dev.json` (SHA-256
`369e87cf5fabd5dac905c8a7b3d738c35afc813d67daf1ec489663dedaec6310`). The reranker's raw scores for pool 20 were scored with the pool-50 thresholds.

**Scope.** These numbers measure whether the retrieval score separates answerable from unanswerable questions. **They do not measure whether an LLM answer is correct
or faithful**: no LLM answer was generated in this evaluation (see §7).

Definitions. *Correct abstention* = unanswerable questions not answered / unanswerable. *False answer* = unanswerable answered / unanswerable. *False abstention* = answerable abstained / answerable.
*Answered coverage* = answered / all questions. *Unsupported-answer rate* = answered questions whose top-5 holds no chunk graded ≥ 2 / answered questions (so it can include
unanswerable questions and answerable ones whose retrieval missed; t036 counts as supported because its chunks are graded 2). Answer precision/recall: "answer" as positive class
with the answerable label as truth; abstain precision/recall: "abstain" as positive class with the unanswerable label as truth.

AUROC of top-1 score (answerable positive): locked 0.610; hybrid + reranker 0.614; BM25 0.766; dense 0.606; hybrid (RRF) 0.535. (CI on 56 vs 16 is wide; the
reranker logit is the only score tied to the frozen thresholds.)

| Policy (locked, 56 answerable / 16 unanswerable) | Answered | Correct abstention (of 16) | False answer (of 16) | False abstention (of 56) | Unsupported-answer rate | Answer precision | Answer recall | Abstain precision | Abstain recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Never abstain | 72 | 0 | 1.000 | 0 | 0.278 (20/72) | 0.778 | 1.000 | — | 0 |
| τ = 2.377 ("retain 90% of dev answerable") | 45 | 0.500 | 0.500 | 0.339 | 0.200 (9/45) | 0.822 | 0.661 | 0.296 | 0.500 |
| τ = 2.7372 (Youden) | 37 | 0.625 | 0.375 | 0.446 | 0.189 (7/37) | 0.838 | 0.554 | 0.286 | 0.625 |

Answered coverage is the answered fraction of all questions (45/72 = 0.625, 37/72 = 0.514). The dev target "retain 90% of answerable questions" **did not
transfer**: on the held-out set only 66% of answerable questions are answered at τ = 2.377. Abstention here is moderately useful (unsupported-answer rate falls from 0.278
to about 0.19–0.20) but it costs a third to nearly half of the answerable questions. It is not reliable enough to be called solved.

### t036 sensitivity

t036 is labelled **unanswerable** in the sealed dataset, but a blind AI grader later gave two of its candidates grade ≥ 2 (`2412.15246v1-c0010-ce397ece`
and `2412.15246v1-c0011-fc6e485e`, both in the locked top-5). Its label and records were **not changed**. Primary metrics above use the original
label; this table excludes t036 from the answerability-specific metrics only (15 unanswerable questions):

| | Original label (16) | Excluding t036 (15) |
|---|---:|---:|
| AUROC (locked) | 0.610 | 0.645 |
| τ = 2.377 correct abstention / false answer / unsupported | 0.500 / 0.500 / 0.200 | 0.533 / 0.467 / 0.205 |
| τ = 2.7372 correct abstention / false answer / unsupported | 0.625 / 0.375 / 0.189 | 0.667 / 0.333 / 0.194 |

t036's top-1 score (5.4533) is the **highest of all 16 unanswerable questions**, so it is answered at both thresholds: it is among the worst "false answers".
Treating it as answerable (or dropping it) improves abstention conclusions slightly, and changes none of them qualitatively. Its retrieval metrics are not part
of the 56 answerable queries.

## 7. Generation and citation: status of each metric

API budget for this stage was ₹0 (no Groq, no Gemini, no paid or external judge). Phase 10 code was inspected; its stored outputs
(`results/generation_results.json`, `citation_results.json`, and archive copies) have `status: "skipped"` and contain no answers, and no answer text or generation latency is
recorded anywhere in `logs/` or `results/`. Nothing was invented or estimated.

| Metric | Status |
|---|---|
| Retrieval metrics (Precision, Recall, Hit, nDCG, MRR, MAP, Document Hit, Judged Coverage) | **Measured** in this stage |
| Context metrics from labels (contextual precision / recall, context hit, noise share, bibliography chunks) | **Deterministic proxy** over the top-5 context |
| Keypoint lexical coverage | **Deterministic lexical proxy**, not an LLM judge |
| Faithfulness, answer correctness, answer relevancy | **Not evaluated** (needs an LLM judge) |
| Citation precision / recall, claim support | **Not evaluated** |
| LLM answer quality, hallucination rate | **Not evaluated** |
| Generation latency, end-to-end latency | **Not recorded**, so not reported |

Label-based context metrics over the top-5 of the locked configuration (answerable, n = 56): contextual precision 0.738, contextual recall 0.703, context hit 0.911, context relevancy 0.343,
noise share 0.179, bibliography chunks 0, keypoint lexical coverage 0.866 (pool-50 baseline 0.737 / 0.708 / 0.911 / 0.350). The generator, claim checker and citation validator
are implemented and unit-tested (with mocked providers), and the Groq `openai/gpt-oss-20b` call path was verified in an earlier phase, but **no answer-quality result exists**.
That is a limitation of this project.

## 8. Latency and resources

Machine: Windows 11 (10.0.26300), AMD Ryzen 7 7840HS (8 cores / 16 threads), 15.3 GB RAM, Python 3.13.3, torch 2.16.0 CPU, 8 torch threads, no GPU.

**Same-session measurement on the 72 sealed questions, 2 repeats (the median of repeats per question), retrieval pipeline with reranking and filtering, no LLM:**

| Rerank pool | Mean | Median | P95 | Max | First process / first query (cold) |
|---:|---:|---:|---:|---:|---:|
| 50 | 3,709 ms | 3,694 ms | 3,927 ms | 4,073 ms | 3.96 s |
| 30 | 2,247 ms | 2,236 ms | 2,386 ms | 2,497 ms | 2.41 s |
| **20 (locked)** | **1,550 ms** | **1,543 ms** | **1,652 ms** | 1,778 ms | 14.25 s |

Pool 20 is about 58% faster than pool 50 on the held-out questions, independently measured here. The Stage 4 development figure (3,626 → 1,461 ms, about 60%) is a separate
development-set result and is quoted only as such. The 14.25 s cold figure is the first query of a fresh process (model and index loading); the later pools ran in an already warm
process, so cold values are not comparable across rows. Rerank time scales with candidate count (scoring is about 98% of rerank time in the Phase 12 profile).

Not measured separately on the held-out set: per-stage BM25 / dense / fusion / rerank / context-preparation timings. Available only from earlier, development runs: the Phase 12 profile
(4 queries) and Stage 4 (post-processing about 18 ms per question). BM25 alone is about 21 ms, dense about 29 ms and hybrid about 58 ms per query (Stage 2 run, one repeat, different session, descriptive only).
Generation and end-to-end latency are not recorded (§7).

## 9. Development versus held-out (kept separate)

| | Development v3 (99 answerable, different judgment set) | Held-out (56 answerable) |
|---|---:|---:|
| Pool 50 Hit@1 / nDCG@10 | 0.828 / 0.796 | 0.661 / 0.764 |
| Pool 20 Hit@1 / nDCG@10 | 0.828 / 0.802 | 0.661 / 0.756 |
| Rerank latency pool 50 → 20 | 3,626 → 1,461 ms | 3,709 → 1,550 ms |

The two columns use different questions and different judgment sets and **must not be compared as if they were the same benchmark**. What does agree across both is the
Stage 4 conclusion: pool 20 keeps pool-50 quality at about 40% of the latency.

## 10. Limitations

* **No human validation.** Seed labels and blind AI grades only; 12 seed-vs-AI grade differences and 1 relevance flip are disclosed above. Grader agreement was not validated by humans.
* **Small, single-corpus benchmark**: 50 papers, 56 answerable held-out questions; slices have 7–35 questions and most are descriptive only.
* **Judged coverage 0.955 at K=10 for pool 20**, so K=10 metrics are conservative lower bounds; no new grades were created for sealed data.
* **Reranker did not help on the held-out set** (§4.3). The locked configuration stays locked.
* **Abstention** is retrieval-score based and weak (AUROC 0.61); dev thresholds only partly transferred; t036 is a label ambiguity.
* **No end-to-end generation, citation or faithfulness evaluation** (₹0 budget, nothing recorded).
* Latency is CPU-only on one machine; cold and warm values depend on process state.
* The one-shot sealed benchmark cannot be re-used for tuning: it is now spent for that purpose.

## 11. Reproduction

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.run_phase13 final-preflight   # verify seal, hashes, locked config (reads nothing graded)
.\.venv\Scripts\python.exe -m src.evaluation.run_phase13 final-run         # logs a sealed read; retrieval for pools 20/50/30
.\.venv\Scripts\python.exe -m src.evaluation.run_phase13 final-eval        # scores and writes data/evaluation/results/final/
.\.venv\Scripts\python.exe -m src.evaluation.verify_final                  # integrity and credential checks
```

`final-run` and `final-eval` each log a sealed-dataset read and the pre-flight refuses to run them if an unexpected scoring access is already in the log, so a second
full execution is blocked on purpose.
