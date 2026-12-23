# Phase 13, Stage 4: retrieval optimisation (final)

Label for every number: **AI-annotated, seed-anchored evaluation; no human validation.**
Written for: the project owner, to review the experiments and approve the locked configuration before Stage 5.
Data: development set v3 only (99 answerable questions, primary label view). The held-out test set was not read, scored or used.
Pre-registration (variants, thresholds, rules, fixed before any result): `data/evaluation/stage4/preregistration.json`.

## 1. Outcome in one paragraph

Only one change is adopted: **reranking 20 candidates instead of 50**. Quality is unchanged within the pre-registered tolerance (hit@1, hit@5, MRR identical; nDCG@10 +0.006) and latency falls **61%** (model time 3.56 s to 1.40 s; end-to-end 3.63 s to 1.46 s per query). **No experiment improved ranking quality in a way that met the pre-registered rule.** The nearest miss is the CE-leaning rank blend B2 (nDCG@5 +0.018, CI excludes 0), which gained only a net +2 questions at rank 1 against the required +3, so it is reported, not adopted. The alternative cross-encoder was stopped at the pilot (5.8x slower than the stop rule allows).

## 2. What was run

| Experiment | Status | Result |
|---|---|---|
| E1 rank blend (3 fixed variants) | run, full dev | B1 no effect; B2 small nDCG gain, fails the rank-1 rule; B3 not significant. None adopted |
| E2 `BAAI/bge-reranker-base` | **pilot only, stopped** | 21.6 s per 50-candidate question vs 3.5 s; stop rule (20 s) triggered |
| E3 pool 50 / 30 / 20 | run, full dev + measured latency | **pool 20 adopted** (latency only) |
| E4 front-matter adjustment (F1, F2) | run, full dev | not adopted; hypothesis not supported as a reranker effect |
| Skipped by instruction | embedding model, BM25 stemming, fusion variants, chunking, filter redesign | not run |

Baseline reproduction: the cached MiniLM scores rebuild the stored `hybrid_rerank` and `hybrid_rerank_filter` top-10 lists **exactly for all 99 questions** (including 11 questions scored live in this stage), and a recompute of every variant equals the frozen rankings. The 99 hybrid top-50 pools and MiniLM scores are in `results/stage4/candidate_cache.json` (88 from the Phase 12 live dump, 11 computed offline with the existing models; no download, no new corpus embeddings).

## 3. Comparison table (development set, 99 answerable questions)

| Configuration | Hit@1 | Hit@5 | P@5 | R@5 | MRR | nDCG@5 | nDCG@10 | MAP@10 | Latency (ms/query) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.727 | 0.949 | 0.469 | 0.608 | 0.822 | 0.704 | 0.761 | 0.606 | 15 |
| Dense | 0.636 | 0.919 | 0.432 | 0.560 | 0.759 | 0.645 | 0.690 | 0.526 | 27 |
| Hybrid RRF | 0.727 | 0.980 | 0.493 | 0.644 | 0.826 | 0.725 | 0.762 | 0.608 | 46 |
| Hybrid + reranker | 0.828 | 0.980 | 0.487 | 0.620 | 0.892 | 0.755 | 0.793 | 0.639 | 3,471 |
| Hybrid + reranker + filter (**baseline**) | 0.828 | 0.980 | 0.487 | 0.620 | 0.892 | 0.755 | 0.796 | 0.640 | 3,510 (3,626 re-measured) |
| E1 B1: RRF blend 1:1 | 0.808 | 0.970 | 0.501 | 0.636 | 0.883 | 0.756 | 0.797 | 0.641 | 3,625 |
| E1 B2: RRF blend 1:2 | 0.848 | 0.980 | 0.497 | 0.629 | 0.907 | 0.774 | 0.812 | 0.659 | 3,625 |
| E1 B3: min-max blend 0.5 | 0.838 | 0.970 | 0.497 | 0.633 | 0.899 | 0.767 | 0.810 | 0.656 | 3,625 |
| E4 F1: front-matter penalty (F2 is identical) | 0.848 | 0.980 | 0.485 | 0.621 | 0.903 | 0.757 | 0.797 | 0.639 | 3,625 |
| E3: rerank pool 30 | 0.828 | 0.980 | 0.487 | 0.620 | 0.892 | 0.757 | 0.799 | 0.642 | 2,167 |
| **E3: rerank pool 20 (LOCKED)** | 0.828 | 0.980 | 0.487 | 0.624 | 0.892 | 0.760 | 0.802 | 0.642 | **1,461** |
| E2 `bge-reranker-base` | not evaluated on the full set | | | | | | | | about 21,700 (pilot) |
| Best validated configuration | = pool 20 row | | | | | | | | |

Notes. (a) Latency for BM25, Dense, Hybrid and the two stored reranker rows is the stored Phase 13 dev measurement (mean of per-question medians). Rows for new variants are composed from the stored hybrid latency, the model time measured this session on a fixed 20-question subset (pool 50 / 30 / 20 = 3,561 / 2,102 / 1,398 ms), and the measured post-processing cost (about 18 ms, the same for every variant including the baseline). (b) **The 70 new Stage 4 grades lower every configuration's nDCG slightly** (more relevant chunks raise the ideal DCG), so the baseline nDCG@10 is 0.796 here, not the 0.802 of Stage 2. Compare rows within this table only. (c) Judged coverage at 10 is 1.000 for every configuration shown.

## 4. Paired effects against the baseline (95% bootstrap CI, 2,000 resamples, seed 0)

| Variant | Δ hit@1 | Δ MRR | Δ nDCG@5 | Δ nDCG@10 | Rank-1 gains / losses | Verdict |
|---|---|---|---|---|---|---|
| B1 RRF 1:1 | -0.020 [-0.091, 0.051] | -0.009 [-0.049, 0.032] | +0.001 [-0.019, 0.019] | +0.001 [-0.018, 0.020] | 6 / 8 | no benefit; more losses than gains |
| B2 RRF 1:2 | +0.020 [-0.030, 0.071] | +0.015 [-0.010, 0.042] | **+0.018 [0.006, 0.032]** | **+0.016 [0.004, 0.029]** | 4 / 2 | fails: net hit@1 +2 < +3 |
| B3 min-max 0.5 | +0.010 [-0.040, 0.061] | +0.007 [-0.024, 0.039] | +0.012 [-0.006, 0.029] | +0.014 [-0.002, 0.031] | 4 / 3 | CI includes 0; fails |
| F1 front-matter | +0.020 [-0.030, 0.071] | +0.011 [-0.016, 0.038] | +0.002 [-0.014, 0.018] | +0.002 [-0.012, 0.016] | 4 / 2 | fails several checks |
| Pool 30 | 0 [0, 0] | 0 [0, 0] | +0.001 [-0.001, 0.005] | +0.003 [-0.001, 0.008] | 0 / 0 | within tolerance, -41% latency |
| **Pool 20** | 0 [0, 0] | 0 [0, 0] | +0.004 [-0.000, 0.010] | +0.006 [0.000, 0.013] | 0 / 0 | **within tolerance, -61% latency** |

Pre-registered adopt-worthy rule (E1/E2/E4): CI of Δ nDCG@10 or Δ MRR above 0; net hit@1 gain of at least 3 and gains above losses; Δ nDCG@5 not negative and no category (n≥5) losing more than 0.05; judged coverage 1.0; same sign in both halves, in the no-seed view and under three bootstrap seeds; latency within tolerance. Full per-check results are in `results/stage4/stage4_results.json` (`adopt`).

## 5. Experiment details

### E1: cross-encoder / hybrid rank blending
- B1 (equal RRF weights) pulls the hybrid order back in and undoes some of the reranker's rank-1 gains: 6 questions gain the top slot, 8 lose it.
- B2 (cross-encoder counts double) is the only variant with a CI above 0 (nDCG@5, nDCG@10, MAP@10). It also survives a Bonferroni adjustment for the three variants tested (98.3% CI: nDCG@5 [0.004, 0.035], nDCG@10 [0.002, 0.032]), but only just, and MRR and hit@1 CIs include 0. Reproducibility checks pass (both halves +0.020 / +0.017, no-seed view +0.019; the nDCG@5 CI lower bound stays above 0 under bootstrap seeds 0, 1, 2: 0.0059, 0.0060, 0.0047. The seed check in the code compares point estimates, which do not depend on the seed, so the per-seed CIs are the informative part). It fails only the net rank-1 rule: gains q042, q087, q108, q114; losses q050, q104.
- **Rank-1 and same-paper distractors** (what sits at rank 1): baseline 82 relevant / 15 same-paper non-relevant / 2 other-paper. B1 80/17/2, **B2 84/13/2**, B3 83/14/2. So B2 converts two same-paper distractors into relevant top-1 passages: real but small and not enough for the pre-registered bar.
- B2 regressions: 25 of 99 questions lose nDCG@5 (worst q068 -0.180, q104 -0.173, q093 -0.115), 47 gain, 27 unchanged. By category all deltas are between 0.000 and +0.043; by difficulty easy +0.039, medium +0.011, hard +0.030.
- Latency: the blend adds no measurable cost (post-processing about 18 ms for every variant).
- Judgement: **no evidence of benefit under the pre-registered rule.** B2 is a candidate worth noting, not a validated gain. It was one of three comparisons on the same data that suggested the idea (Stage 3), and the rule was fixed before the run, so it was not relaxed afterwards.

### E2: `BAAI/bge-reranker-base` (pilot, stopped)
- Model: revision `2cfc18c9415c912f9d8155881c133215df768a70`, MIT licence, XLM-RoBERTa base (12 layers, hidden 768, 278,044,417 parameters, single logit, 512-token limit); `model.safetensors` 1,112,206,140 bytes, SHA-256 `ced967c45fd1902eb92716c9ceeca7c95a936770ea9db611f5a841b926e33fbd` (matches the file name Hugging Face stores it under). Only the six needed files were downloaded (no ONNX or `.bin` duplicates). (The project's `describe()` reports revision `None` because the cache had no `refs/main` pointer; one was written locally to the same commit.)
- Pilot: 12 questions at sorted-id positions (`q001 ... q120`, list in `e2_pilot.json`), identical 50-candidate pools, one warm-up call excluded, cold-start load reported separately.

| | MiniLM-L-6 (current) | bge-reranker-base |
|---|---:|---:|
| Parameters | 22.7 M | 278 M |
| Warm mean / median per 50-candidate question | 3.71 s / 3.53 s | 21.64 s / 21.64 s (max 22.0 s) |
| Slowdown | 1.0x | **5.8x** |
| Pairs needing explicit truncation | 0 of 600 | **158 of 600** (all 12 questions) |

- **Stop rule triggered** (pre-registered limit 20 s median; 21.6 s). The adopt rule's latency bar (at most 2.0x the baseline) would also fail at 5.8x, so a full 99-question run (about 36 minutes) could not have led to adoption by default. The full evaluation was **not run**.
- Truncation: the model's tokenizer produces longer sequences than the project's chunker assumed, so about a quarter of pairs lose chunk tails under the explicit `truncate` policy. That is a quality confound as well as a cost.
- Descriptive pilot quality only (12 questions, after grading its unjudged chunks; judged coverage 1.0): bge hit@1 0.50 / MRR 0.74 / nDCG@10 0.76 versus MiniLM 1.00 / 1.00 / 0.85 on the same 12. Twelve questions are too few to conclude anything about the model in general, so this is not evidence that bge is worse, only that the pilot gave no reason to continue.

### E3: candidate pool depth
- Scores for a pool of N are the first N hybrid ranks of the same cached scores (a cross-encoder scores each pair independently), so quality compares like with like. Latency was measured **separately and freshly**: 20 questions (every 5th by id), one warm-up, one timed run per question and depth.

| Pool | Model time (mean) | p95 | Reduction | Δ nDCG@5 | Δ nDCG@10 | Hit@1 |
|---|---:|---:|---:|---:|---:|---:|
| 50 | 3,561 ms | 3,667 ms | | | | 0.828 |
| 30 | 2,102 ms | 2,162 ms | 41% | +0.001 | +0.003 | 0.828 |
| 20 | 1,398 ms | 1,444 ms | 61% | +0.004 | +0.006 | 0.828 |

- Tolerance (pre-registered): no loss over 0.010 in nDCG@5, nDCG@10, MRR, P@5; net hit@1 loss at most 1; CI of Δ nDCG@10 not below 0; latency reduction at least 20%; coverage 1.0. Pools 30 and 20 both pass; the rule picks the smallest, **20**.
- Interpretation: the point estimates are slightly positive (10 questions improve, 3 lose at most 0.065), but the claim is "no quality loss", not "improvement". The best relevant chunk of every question lies within the hybrid top 10, so a deeper pool mostly adds distractors. The cached-score diagnostic that suggested this came from Stage 3 on the same dev set, so the result is a development-set finding.
- Not tested: pool depths below 20, and pool depth for bge (E2 stopped).

### E4: front-matter adjustment
- Definition (Stage 3, metadata only): `page_start <= 1` or `chunk_index <= 2`. Penalty -1.0 logit, fixed in advance.
- **Hypothesis check.** Front matter is 3.7% of chunks but 11.5% of the 50-candidate pools, 17.0% of the hybrid top 5, **15.4% of the reranked top 5** and 17.2% of all labelled relevant chunks. The reranker therefore does not promote front matter; it slightly lowers its share, and non-relevant front-matter chunks in the top 5 fall from 15.9% to 12.6%. Front matter is over-retrieved because it is genuinely often relevant: **43 of 99 questions have at least one relevant front-matter chunk**. Stage 3's "5 of 17 top-1 distractors" holds, but it is not a reranker-introduced bias.
- F1 (penalty on every front-matter chunk) changed the top 10 of 63 questions; hit@1 +0.020 but CIs include 0, 4 rank-1 gains (q068, q087, q094, q108) against 2 losses (q004, q010, one of them -0.377 nDCG@5), and **answer-bearing front-matter chunks were pushed out of the top 3 for 10 questions** (q008, q009, q013, q016, q025, q034, q040, q061, q070, q104). Failed checks: reproducibility (first-half Δ nDCG@5 -0.019), net hit@1 +2 < +3, CI includes 0, demotions above 1.
- F2 (skip the penalty for overview questions) is **identical to F1 on this data**: none of the 99 dev questions contains any pre-registered overview term, so the term list could not be validated and protects nothing here. The list was not edited after seeing this.
- Judgement: not adopted. The front-matter signal is a property of where answers live in papers, not a ranking bias a penalty can safely remove.

## 6. AI grading layer (new candidates only)

- Scope: **70 (question, chunk) pairs** that appeared in the top 10 of some configuration and had no judgment (49 from the MiniLM variants, 22 from the bge pilot, one overlap). Rankings were **frozen before any grade existed** (`e134_minilm_rankings_frozen.json`, `e2_pilot_bge_rankings_frozen.json`; both refuse overwriting).
- Blind packets: question, reference answer, key points and chunk text only; no system, score, rank or seed grade; shuffled differently per grader. Brief: the existing `grading_brief_depth10.md`, scale 0-3.
- Two independent graders: A = a sub-agent on the default sub-agent model (same family as the session model, `claude-sonnet-5-5`), B = a sub-agent on the `opus` alias. They agreed exactly on **64 of 70**; the other 6 differed by one grade on the non-relevant side (0 vs 1), so the lower grade was taken. No relevance flips, so no third opinion was needed.
- Resulting grades: 0: 36, 1: 20, 2: 13, 3: 1 (14 new relevant chunks).
- Stored as a separate read-only layer `data/evaluation/stage4/ai_stage4_grades_v3.json` (disjointness with the earlier pooled grades is enforced and tested); raw grader outputs and methodology kept in `stage4/grading/` and `stage4/grading_methodology.json`. No original label was modified; the dev dataset, seed labels and earlier pooled grades are untouched.
- Limits: both graders are AI models that saw the reference answer, so these are AI labels, not human validation.

## 7. Locked configuration

`data/evaluation/stage4/final_config_manifest.json` (read-only), configuration SHA-256 `e1f4664c9b2fcff1bbd8b56221da3ffffead50c9207495b03dddbe3c6816c0f7`.

| Component | Setting |
|---|---|
| BM25 | rank-bm25 BM25Okapi, k1 1.5, b 0.75, no stemming, 100 candidates |
| Dense | `BAAI/bge-small-en-v1.5` revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, 384-d, BGE query instruction, 100 candidates |
| Fusion | RRF, k = 60 |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`, raw logit rounded to 4 decimals, ties by canonical position, no silent truncation |
| **Rerank candidates** | **20** (was 50) |
| Rank blending / front-matter adjustment | none |
| Bibliography filter | enabled, threshold 0.55, margin 0.15, applied to the reranked list (pool 20 at top-k 10), then top 10 |
| Dataset | development v3, SHA-256 recorded in the manifest, with the Stage 4 grade layer's SHA-256 |

The production module `src/reranker.py` is not edited (its default stays 50, and it is one of the protected files). Stage 5 must run with `RetrievalSettings(rerank_candidates=20)`.
Selection reasoning: among the baseline and the adopt-worthy changes, pool 20 is the simplest (one integer), the fastest, fully reproducible from cached scores, and statistically indistinguishable from the baseline in quality. No combination was evaluated because only one change qualified.

## 8. Rejected or not adopted

| Item | Why |
|---|---|
| B1 RRF 1:1 | 6 rank-1 gains vs 8 losses; no gain elsewhere |
| B2 RRF 1:2 | nDCG gain but net rank-1 +2 < +3 required; kept as an unconfirmed idea |
| B3 min-max 0.5 | CI includes 0 |
| F1 / F2 front-matter penalty | no reproducible gain; demotes answer-bearing chunks for 10 questions; F2 untestable on dev (0 overview questions) |
| bge-reranker-base | pilot 5.8x slower than the current model, above the 20 s stop rule; 26% of pairs truncated; not evaluated further |
| Embedding model, BM25 stemming, fusion variants, chunking, filter redesign | excluded by instruction |

## 9. Remaining limitations

1. Everything is AI-annotated; no human validation of any label.
2. The dev set has informed Phase 12, Stage 3 and this stage, so dev numbers are optimistic for all variants, including the adopted one. The held-out test remains unread; Stage 5 is the first unbiased measurement.
3. Differences are small relative to the noise of 99 questions (rank-1 CIs span about ±0.05); many category and difficulty slices have n under 25.
4. The adopt rule was deliberately strict; a different threshold could have adopted B2. That is a policy choice for the owner, not something to settle after seeing results.
5. Pool depth below 20 was not explored; latency is single-machine, CPU-only, 8 threads, and the baseline stored vs re-measured values differ by about 3% (3,510 vs 3,626 ms).
6. bge was judged on a 12-question pilot; a different multilingual or smaller reranker was not tried (one model approved).
7. Judged coverage is 1.0 for all shown configurations, but pooled labelling can only credit what some system retrieved.

## 10. Files

- Code: `src/evaluation/stage4.py`, `src/evaluation/run_stage4.py`; tests `tests/test_phase13_stage4.py`.
- Results (`data/evaluation/results/stage4/`): `stage4_results.json` (all metrics, CIs, regressions, slices, adopt/pool checks, latency), `comparison_table.md`, `per_query_comparison.csv`, `candidate_cache.json`, frozen rankings (2 files), `e2_pilot.json`, `e2_bge_scores.json` (12 pilot questions), `e3_latency.json`, `supplementary.json`.
- Inputs and layers (`data/evaluation/stage4/`): `preregistration.json`, `ai_stage4_grades_v3.json`, `grading_methodology.json`, `grading/`, `final_config_manifest.json`.
