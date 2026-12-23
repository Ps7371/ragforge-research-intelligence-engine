# Phase 13, Stage 3: Retrieval error analysis

**Label for every number in this document: AI-annotated, seed-anchored evaluation; no human validation.**

Written for: the project owner, to decide which Stage 4 experiments are worth running.

## 0. Scope and data policy

| item | value |
|---|---|
| Data | development dataset **v3** only: 120 questions, 99 answerable with at least one relevant chunk (21 unanswerable are out of scope here; abstention was handled in Stage 2) |
| Labels | `primary` view (seed, then pooled AI grades, then keyword-scan grades); relevant = grade >= 2; unjudged chunks are never counted as irrelevant (judged coverage@10 = 1.000 on every configuration) |
| Retrieval runs | cached Phase 12 and Phase 13 development runs (depth 10, 5 configurations); no search or model was executed |
| Deeper candidate data | `results/v2/regression_live.json`: the 50 hybrid candidates and all 50 cross-encoder scores for **q001-q104 only** (88 answerable). The 11 newer dev questions (q105-q120) have depth-10 data only |
| Final test split | not read, not pooled, not measured. No finding below uses it. No paid or generation API call, no model download, no new embedding, no parameter tuning |
| "Final pipeline" | `hybrid_rerank_filter` (BM25 + dense with RRF, MS-MARCO MiniLM cross-encoder over the top 50, bibliography filter) |

Reproduce with `python -m src.evaluation.error_analysis` (about 10 s). Outputs are in `data/evaluation/results/v3_error_analysis/`. Section 9 lists the files.

## 1. Headline findings

1. **The production pipeline fails on 17 of 99 questions at rank 1** (hit@1 = 0.828). In **15 of the 17 the top-1 chunk is from the correct paper**; only 2 are from the wrong paper. Document-level hit@5 is 100% for BM25, hybrid and the reranker (dense: 98%). With a 50-paper corpus, finding the paper is not the problem. Choosing the right *passage inside the paper* is.
2. **Candidate generation is not the bottleneck.** Every one of the 88 questions with a 50-deep dump has a relevant chunk in the hybrid top 10 (100%), and the top 50 holds 99.0% of all known relevant chunks. An oracle that re-ordered the same 50 candidates with the known grades would reach nDCG@5 = 0.999, against 0.765 for the reranker and 0.724 for hybrid. The headroom is almost entirely **ranking**.
3. **Reranker regressions are small and sit in the tail.** The 36 Phase 12 regressions reproduce exactly. In 33 of the 36, the best relevant chunk is still rank 1 after reranking; 30 of the 36 keep hit@1 = 1. The mean loss is -0.091 nDCG@5 (median -0.061), and only 5 queries lose more than 0.2. Net effect on the top slot is positive: **14 questions gain hit@1 and 3 lose it** (88 questions). The damage comes from non-relevant chunks (31 topical grade-1, 20 grade-0) entering ranks 2-5 and relevant chunks leaving them.
4. **The bibliography filter is not a source of error on the dev set.** It changed the ranking on 13 questions, removed 21 chunks, none of them relevant, improved one question (q003) and regressed none. No imperfect query has a bibliography-like distractor.
5. **BM25 is the strongest single retriever, and hybrid fusion adds little over it** (nDCG@10 0.767 vs 0.768; the Stage 2 paired test is not significant). Dense is best used as the complement: it matches or beats BM25 at the top slot only on conceptual questions (hit@1 0.85 vs 0.74, n = 27) and hard ones (tie at 0.75, n = 24).
6. **Two new, evidence-supported weaknesses** (both modest in size, both post-hoc): (a) front-matter chunks (title, abstract, contribution list, section roadmap) are 3.7% of chunks but 5 of the 17 top-1 distractors (29%; exact binomial p = 0.0003, not corrected for multiple looks); (b) the cross-encoder loses numerical, formula and table passages (all 4 questions tagged formula or numerical are hurt by reranking, n = 4).
7. **Several plausible hypotheses were tested and are not supported:** lexical overlap does not explain which retriever wins; two-part ("compound") questions are not harder; rare-term queries do not favour BM25; bibliography contamination does not appear in any failure.

## 2. Query-level comparisons (task A)

Mean metrics over the 99 questions (primary view):

| config | hit@1 | MRR | nDCG@5 | nDCG@10 | recall@10 (normalised) | doc hit@1 | doc hit@5 |
|---|---|---|---|---|---|---|---|
| BM25 | 0.727 | 0.823 | 0.707 | 0.767 | 0.839 | 0.990 | 1.000 |
| Dense | 0.636 | 0.759 | 0.648 | 0.696 | 0.766 | 0.960 | 0.980 |
| Hybrid (RRF) | 0.727 | 0.826 | 0.728 | 0.768 | 0.839 | 0.970 | 1.000 |
| Hybrid + rerank | 0.828 | 0.892 | 0.758 | 0.800 | 0.839 | 0.980 | 1.000 |
| Hybrid + rerank + filter | 0.828 | 0.892 | 0.759 | 0.802 | 0.841 | 0.980 | 1.000 |

"Normalised recall@10" divides by min(number of relevant chunks, 10). Full query lists are in Appendix A.2.

| comparison (nDCG@10 per question) | any difference | by >= 0.10 |
|---|---|---|
| BM25 beats Dense | 63 | 36 |
| Dense beats BM25 | 35 | 17 |
| tied | 1 | |
| Hybrid below BM25 | 42 | 15 |
| Hybrid above BM25 | 57 | |
| Hybrid below Dense | 24 | 4 |
| Hybrid below the better of the two | 60 | 19 |
| Reranker hurts (nDCG@5, q001-q104) | 36 | 5 by more than 0.2 |
| Reranker helps / unchanged | 47 / 5 | |
| Reranker hurts / helps / unchanged (all 99, incl. q105-q120) | 42 / 51 / 6 | |
| Bibliography filter hurts / helps / unchanged (nDCG@5) | **0** / 1 / 98 | |

Notes:
- The reranker's record on the 11 newer dev questions (q105-q120 with relevant chunks) is worse than on the original 88: 6 hurt, 4 help, 1 unchanged. Their largest losses are q115 (-0.49), q108 (-0.34) and q114 (-0.27), all numerical, formula or hyper-parameter questions. Eleven questions are too few to call this a trend.
- "Hybrid below the better single retriever" in 60 questions sounds large, but 41 of the 60 are differences under 0.10. The mean gap to a per-question oracle that picks the better retriever is 0.039 nDCG@10 (Section 5).

**Slices** (all 99 questions; "reranker hurts / helps" counts therefore include q105-q120; every slice is small, so treat differences below about 0.05 as noise):

| slice | n | BM25 nDCG@10 | Dense | Hybrid | Final | final hit@1 | reranker hurts / helps |
|---|---|---|---|---|---|---|---|
| Retrieval-Augmented Generation | 18 | 0.682 | 0.628 | 0.702 | 0.744 | 0.78 | 8 / 10 |
| Deep Learning and Transformers | 17 | 0.788 | 0.642 | 0.744 | 0.783 | 0.77 | 8 / 9 |
| Machine Learning | 17 | 0.778 | 0.734 | 0.801 | 0.801 | 0.77 | 7 / 8 |
| Large Language Models | 17 | 0.750 | 0.671 | 0.733 | 0.793 | 0.88 | 9 / 8 |
| NLP and Information Retrieval | 15 | 0.824 | 0.748 | 0.830 | 0.834 | 0.87 | 6 / 7 |
| AI Agents and Evaluation | 15 | 0.795 | 0.772 | 0.817 | 0.874 | 0.93 | 4 / 9 |
| easy | 11 | 0.703 | 0.578 | 0.668 | 0.733 | 0.73 | 3 / 8 |
| medium | 64 | 0.785 | 0.707 | 0.783 | 0.825 | 0.83 | 24 / 34 |
| hard | 24 | 0.748 | 0.720 | 0.775 | 0.773 | 0.88 | 15 / 9 |
| factual | 24 | 0.766 | 0.652 | 0.729 | 0.778 | 0.83 | 11 / 12 |
| conceptual | 27 | 0.765 | 0.749 | 0.795 | 0.837 | 0.85 | 10 / 14 |
| technical | 35 | 0.765 | 0.690 | 0.778 | 0.797 | 0.77 | 14 / 19 |
| comparison | 8 | 0.820 | 0.725 | 0.804 | 0.807 | 1.00 | 5 / 3 |
| multi_passage | 5 | 0.709 | 0.616 | 0.684 | 0.755 | 0.80 | 2 / 3 |

Observations:
- BM25 is ahead of Dense on nDCG@10 in every category, difficulty and question type. Dense matches or beats BM25 at the top slot only for conceptual questions (0.85 vs 0.74) and hard questions (tie, 0.75); both slices are small.
- The reranker is net negative on **hard** questions (nDCG@10 0.775 -> 0.771; 15 hurt vs 9 helped), and clearly positive on easy and medium ones. This is the only slice with a reversed sign, and it has 24 questions.
- Retrieval-Augmented Generation is the weakest category (final nDCG@10 0.744). Its hybrid hit@1 (0.50) is far below BM25 (0.67) before reranking; the reranker repairs it (0.78).

## 3. Error classification (task B)

### 3.1 How failures were defined

The production pipeline is graded per question. A question is **imperfect** (19 of 99) if hit@1 = 0 (17 questions) or, with a relevant chunk at rank 1, fewer than half of min(R, 10) relevant chunks are in the top 10 (2 questions: q054, q104). Each imperfect question gets one **primary category**, assigned by this priority order (the order and the rules are in `primary_category()`; the properties used are observed, not guessed):

1. *relevant chunk lost by the reranker* / *missing relevant candidates*: no relevant chunk in the final top 10
2. *cross-document confusion*: the top-1 chunk is from a paper with no relevant chunk
3. *multi-passage recall shortfall*: top-1 is relevant but under half of the relevant chunks are retrieved
4. *front-matter overview chunk outranks detail*: top-1 distractor is a page-1 or first-three-chunks chunk and no relevant chunk is front matter
5. *chunk-boundary adjacent confusion*: top-1 distractor is the neighbouring chunk (same paper, index +-1) of a relevant chunk
6. *numerical / formula*: the question is tagged numerical or formula, or has digits or formula words and a formula-heavy relevant chunk
7. *same-document topical distractor*: the top-1 distractor is a grade-0/1 chunk from the correct paper

Separate, **non-exclusive evidence tags** (vocabulary mismatch, semantic mismatch, numerical/formula, chunk boundary, multi-passage, bibliography contamination, query ambiguity) are stored per question in the JSONL file. They are heuristics. Their counts are in `summary.json`; the tag rules were checked against the sampled cases below and the weakest rules are called out in 3.3.

### 3.2 Results

| primary category (imperfect queries) | n | queries | what the evidence shows |
|---|---|---|---|
| same-document topical distractor | 6 | q006, q042, q049, q059, q064, q112 | the answer chunk is rank 2-5; a related chunk from the same paper (grade 0 or 1) is first. q006 and q112 are two-part questions |
| front-matter overview chunk outranks detail | 4 | q068, q087, q094, q108 | top-1 is the title/abstract, contribution list or section roadmap |
| chunk-boundary adjacent confusion | 3 | q014, q035, q114 | the neighbouring chunk (50-token overlap) is ranked above the relevant one; q114's relevant chunk is rank 2 behind the next chunk, which also names the method |
| relevant chunk lost by the reranker | 2 | q081, q115 | hybrid ranked the relevant chunk 5th; the cross-encoder pushed it out of the top 10. **Not** candidate-generation failures. q115's relevant chunk is a hyper-parameter table fragment |
| multi-passage recall shortfall | 2 | q054, q104 | top-1 relevant, but 9 and 7 relevant chunks exist and only 4 and 3 reach the top 10 |
| cross-document confusion | 1 | q071 | a generic ablation-study chunk from another paper outranks the correct chunk (rank 3) |
| numerical / formula | 1 | q105 | a numerical question (share of masked tokens); the first relevant chunk is rank 1 for hybrid and rank 4 after reranking |
| **total** | **19** | | |

Counts by the user's requested categories, with honest evidence strength:

| requested category | evidence in dev data | strength |
|---|---|---|
| **incorrect ranking** | 15 of the 17 top-1 failures are right-paper, wrong-passage; sub-causes above | **strong** (dominant) |
| **missing relevant candidates** | none in the strict sense: every question has a relevant chunk in the hybrid top 10. Two questions lose it at the rerank step. For q105-q120 only depth-10 data exists, so "never in the top 50" cannot be excluded there | strong for q001-q104; limited for q105-q120 |
| **reference / bibliography contamination** | 0 imperfect queries have a bibliography-like distractor; filter removed 21 chunks, 0 relevant | strong (absence) |
| **chunk boundary problems** | 3 primary (q014, q035, q114: adjacent chunk outranks relevant chunk). The loose tag also fires on q054, q081, q104 and q115, which are classified elsewhere. Chunks are up to 450 tokens with a 50-token overlap, so adjacent chunks share text | moderate |
| **multi-passage retrieval** | 2 recall shortfalls. The 5 `multi_passage`-type questions reach final nDCG@10 0.755 (overall 0.802), hit@1 0.80 | weak (n = 5) |
| **numerical / formula** | 4 tagged questions, all hurt by the reranker; q105, q115 and q108 are the large losses | moderate-weak (n = 4) |
| **vocabulary mismatch** (BM25 fails, Dense succeeds) | 5 questions have a first relevant rank <= 3 for Dense only (q011, q045, q064, q065, q105). BM25 has no stemming | weak |
| **semantic mismatch** (Dense fails, BM25 succeeds) | 10 questions (q004, q006, q021, q042, q055, q059, q068, q069, q087, q104); 4 questions are weak for both (q071, q081, q112, q115) | moderate |
| **query ambiguity** | none supported. No imperfect question has 4 or fewer content tokens (minimum 5) | none found |
| **other (new)** | front-matter chunks over-ranked (5 of 17 top-1 distractors vs 3.7% base rate); label boundary: 15 of the 17 failures put a grade-1 chunk above a grade-2 chunk, and the grade 1 / grade 2 line is the most subjective one in an AI-graded set | moderate (front matter, post-hoc); caveat (labels) |

### 3.3 Hypotheses checked and rejected, or weakly supported

- **Lexical overlap does not explain who wins.** Mean share of query terms found in the best relevant chunk: 0.754 when BM25 beats Dense, 0.727 when Dense beats BM25. By coverage bin (below 0.6 / 0.6-0.8 / 0.8+), BM25 nDCG@10 is 0.732 / 0.733 / 0.816 and Dense 0.629 / 0.738 / 0.687. Only the lowest bin looks as expected (BM25 ahead by 0.10), and it is 19 questions. The "vocabulary mismatch" tag is therefore a per-question observation, not a general explanation.
- **Rare terms and acronyms do not favour BM25** (mean count of rare query terms 0.56 when BM25 wins by >= 0.10, 0.59 when Dense wins; acronym share 0.44 vs 0.59).
- **Compound questions are not harder** (41 compound: final hit@1 0.829, imperfect rate 19.5%; 58 others: 0.828 and 19.0%).
- **Plausible reason for BM25's lead, not verified:** the questions were written from the source passages, so the mean query-term coverage of the best relevant chunk is 0.74. This favours lexical matching and may not carry over to real user questions.
- **Front matter** was defined after reading failing cases. Treat the p-value as descriptive.
- **The chunk-boundary tag** (18 questions overall) is loose; it fires when a grade-0/1 chunk next to a missed relevant chunk is retrieved. Only the 3 primary-category cases, where the adjacent chunk is the top-1 distractor, are direct observations.

## 4. Reranker analysis (task C)

Source: 88 questions with a 50-candidate dump (q001-q104). Effect = change in nDCG@5, hybrid to hybrid + rerank.

| group | n | mean delta nDCG@5 | hit@1 hybrid -> rerank |
|---|---|---|---|
| hurts | 36 | -0.091 (median -0.061) | 1->1: 30, 1->0: 2, 0->1: 3, 0->0: 1 |
| helps | 47 | +0.146 (median +0.104) | 0->1: 11, 1->1: 27, 0->0: 8, 1->0: 1 |
| unchanged | 5 | 0 | identical top-5 for 1 (q041); the other 4 (q039, q078, q079, q091) change the order or members without changing nDCG@5 |

**Mechanisms in the 36 regressions** (per-question lists in Appendix A.2):

| mechanism | n |
|---|---|
| a relevant chunk leaves the top 5 and a non-relevant chunk enters | 17 |
| a non-relevant chunk enters the top 5 and displaces another non-relevant chunk or a lower-ranked relevant one (no relevant chunk leaves) | 13 |
| order change inside the same top-5 set | 4 |
| a relevant chunk leaves the top 5 with no non-relevant chunk entering | 2 |

**Recurring causes**
- **Ranking, not candidate generation.** 0 of 88 questions lack a relevant chunk in the reranker's input; in 33 of the 36 hurt questions the best relevant chunk is rank 1 after reranking. The best relevant chunk of one hurt question (q081) falls to rank 11 or worse.
- **What gets promoted.** 51 non-relevant chunks enter the top 5 of hurt questions: 31 grade 1 (topically related), 20 grade 0. By hybrid rank: 34 came from ranks 6-10, 13 from 11-20, 2 from 21-30, 2 from 31-50. 41 of the 51 are from the same paper as the relevant chunk, 6 are adjacent to a relevant chunk, 7.8% are front matter (2x the base rate), 5.9% are formula-heavy.
- **What gets demoted.** 24 relevant chunks leave the top 5 of hurt questions; 16.7% are formula-heavy (vs 5.9% of the promoted chunks). Phase 12's suggestion that the cross-encoder penalises formula-heavy passages is directionally supported, but it rests on 4 demoted chunks. Their mean length (373 tokens) is not unusual.
- **Score margins are not thin.** For the 17 hurt questions in which promoted chunks displaced a relevant one, the strongest promoted chunk's cross-encoder score exceeds the strongest demoted relevant chunk's by 1.57 on average (median 1.08); only 7 of the 17 are within 1.0. The model is confidently preferring the related chunk, so a small score blend would fix only a minority.
- **Reranker net benefit is real but concentrated at rank 1.** Over the 88 questions mean nDCG@5 is 0.724 -> 0.765, hit@1 14 gains vs 3 losses. The Stage 2 test shows significance for nDCG@10 (+0.031, CI +0.003 to +0.060) and MRR but not for nDCG@5 (+0.030, CI -0.003 to +0.064). "36 hurt vs 47 helped" overstates the damage: most of the 36 are tiny.
- **Question types where it loses:** hard questions (15 hurt vs 9 helped) and comparison questions (5 vs 3); the four formula/numerical-tagged questions all lose.
- **Unchanged queries:** 5 of 88 (and q117 among the newer ones). Four change the top-5 order or members without changing nDCG@5.

**Diagnostic: pool depth.** Re-ordering only the first K hybrid candidates with the cached cross-encoder scores (no new inference; **a diagnostic, not a tuned setting**; 88 questions):

| pool | nDCG@5 | nDCG@10 | hit@1 | MRR |
|---|---|---|---|---|
| 10 | 0.767 | 0.807 | 0.864 | 0.920 |
| 20 | 0.769 | 0.811 | 0.864 | 0.918 |
| 30 | 0.766 | 0.810 | 0.864 | 0.918 |
| 50 (current) | 0.765 | 0.809 | 0.864 | 0.918 |

Quality is flat to within 0.005 nDCG; hit@1 is identical. Pool depth is a **latency** lever, not a quality lever. The reranker adds 3.4 s per query (mean 3.47 s vs 0.045 s for hybrid on the cached runs); cost should scale roughly linearly with the pool, which Stage 4 would need to measure.

## 5. BM25 / Dense complementarity (task D)

Relevant chunks (grade >= 2; 446 relevant pairs over 99 questions):

| depth | found by both | BM25 only | Dense only | missed by both | RRF top-k holds from the union |
|---|---|---|---|---|---|
| top 5 | 155 | 77 | 59 | 155 | gains 9 chunks neither retriever had; the union has 291, hybrid holds fewer because it has half as many slots |
| top 10 | 259 | 92 | 49 | 46 | gains 8 chunks neither retriever had in its top 10; union 400 |

- Per question at top 10: both find a relevant chunk in 96 of 99; Dense finds one BM25 misses in 1 question, BM25 finds one Dense misses in 2. At top 5: 5 and 8 questions.
- Dense contributes at least one relevant chunk BM25 lacks in 36 questions (top 10); BM25 does so for Dense in 50. The Dense-only chunks are 12% of the union (49 of 400). Dense is useful but is the minor partner.
- **RRF adds a little.** Hybrid is above both single retrievers on 39 questions and below the better one on 60 (19 by >= 0.10, mostly queries such as q069, q068, q021 where BM25 is excellent and Dense is poor). Mean nDCG@10: BM25 0.767, Dense 0.696, Hybrid 0.768; per-question oracle best-of-two 0.807. The 0.039 gap to the oracle is an upper bound that no fixed fusion can reach.
- **Should fusion be tuned in Stage 4?** Low priority. (a) BM25 -> hybrid is not significant; (b) the reranker repairs most of the fusion's top-of-list errors, and the candidate pool already holds 99% of the relevant chunks; (c) tuning needs the 100-deep BM25 and Dense lists, which were not cached. A BM25-weighted fusion is the only variant with a direct rationale (hybrid is below BM25 by >= 0.10 on 15 questions and below Dense by that margin on 4), and it should be tried only if cheap.

## 6. Prioritised Stage 4 experiments (task E)

Full plan with protocol: `docs/phase13_stage4_plan.md`. Summary, ordered by expected benefit given the evidence:

| rank | experiment | Stage 3 evidence | upper bound on gain (dev) | complexity | runtime | download | regression risk |
|---|---|---|---|---|---|---|---|
| 1 | Reranker score blending with the hybrid rank (existing cross-encoder; 1-2 pre-set weights) | 36 tail regressions, 30 keep hit@1; margins not thin so partial fix | +0.037 nDCG@5 if all 36 losses were recovered and no gains lost; expect a fraction | low | minutes (CE scores cached for q001-q104; 16 questions need CE inference) | none | low-moderate |
| 2 | One alternative cross-encoder (approved) | ranking headroom 0.765 -> 0.999 on the pool; 12 ranking failures after rerank | largest ceiling, not quantifiable beforehand | low | CE over 120 x 50 pairs; slower than MiniLM if larger | yes (one model) | moderate (latency, formula passages) |
| 3 | Rerank pool 50 -> 20 | depth diagnostic flat; relevant chunk always in hybrid top 10 | about 0 quality; large latency cut | very low | minutes | none | very low |
| 4 | Front-matter / overview prior (single pre-set penalty, query-intent aware) | 5 of 17 top-1 distractors, p = 0.0003 (post-hoc) | up to +5 pp hit@1 if all 5 were fixed | low-moderate | seconds | none | moderate (overview questions need the front matter) |
| 5 | One alternative embedding model (approved) | Dense weakest (0.696); 49 Dense-only relevant chunks at top 10 | small for the final pipeline: candidate pool is not the bottleneck | moderate (re-embed 4,161 chunks in a separate folder) | CPU minutes | yes (one model) | low |
| 6 | BM25 stemming; k1/b | BM25 has no stemming; 5 Dense-only wins; BM25 is the strongest single retriever | small | low | minutes | none | low |
| 7 | RRF k / weights | oracle gap 0.039, not significant | small | low, needs 100-deep lists | minutes | none | low |
| 8 | Chunk size / overlap / boundary-aware chunking | 3 adjacent-confusion cases, 2 recall shortfalls | uncertain | high (re-chunk, re-embed, label transfer by character offsets) | hours | none | **high** (breaks Phase 12 comparability) |
| - | Bibliography filter changes | 0 regressions, 0 relevant removed | none | - | - | - | **do not run** |

## 7. Limitations

1. **AI labels, no human validation.** The grade 1 / 2 boundary decides every top-1 "failure" here. Dev seed-vs-blind agreement was 69 of 72 (2 grade differences, 1 relevance flip), but the pooled labels for all other chunks have no second opinion.
2. **Dev set already informed Phase 12 and Stage 3.** Any Stage 4 gain measured on these 99 questions is optimistic. The final test split should be used once, in Stage 6, for the confirmed configuration only.
3. **Depth.** q105-q120 (11 answerable questions) have only top-10 data. The claim "no candidate-generation failures" is for q001-q104; the pool-depth findings use 88 questions.
4. **Sample sizes.** Primary-category counts of 1-6 are descriptive. No slice with n < 30 supports a significance claim.
5. **Question authoring.** Questions derive from source passages, so lexical overlap is high; the BM25 advantage and the weak role of Dense may not generalise.
6. **Corpus.** 50 papers is a small corpus in which locating the paper is trivial. Findings about passage-level ranking are likely to transfer; findings about fusion value may not.
7. **Post-hoc analyses:** front-matter definition, the evidence tags, and the pool-depth diagnostic were defined after seeing failing dev questions. They generate hypotheses; Stage 4 tests them.
8. **Abstention** (unanswerable questions, 21 on dev) is out of scope here; thresholds stay frozen from Stage 2.

## 8. What changed in the repository

- New analysis-only module `src/evaluation/error_analysis.py` (no model calls, does not import or reference the final-test-split code; a test enforces this).
- New tests `tests/test_phase13_error_analysis.py` (7 tests).
- No pipeline code, canonical chunks, datasets, embeddings, Phase 11/12 artifacts or the final-test split were modified.

## 9. Artifacts

| file | content |
|---|---|
| `data/evaluation/results/v3_error_analysis/per_query_error_analysis.jsonl` | 99 records: query features, per-config first relevant rank / nDCG / hit / doc-level hit, pairwise flags, retriever profile, failure stage and locus, distractor descriptions, evidence tags, primary category |
| `data/evaluation/results/v3_error_analysis/reranker_cases.jsonl` | 88 records: effect, mechanism, pool coverage, promoted/demoted chunk features, cross-encoder margins, oracle nDCG |
| `data/evaluation/results/v3_error_analysis/summary.json` | all aggregate tables used in this document |
| `docs/phase13_stage4_plan.md` | experiment plan with protocol and decision rules |

---

## Appendix A: per-query tables

### A.1 The 19 imperfect queries of the production pipeline

`first rel. rank` = rank of the first grade>=2 chunk in the final top 10 (`-` = none). Categories are defined in section 3.

| id | category (dataset) | type / diff | final stage | first rel. rank (BM25 / Dense / Hybrid / Final) | primary category | n rel |
|---|---|---|---|---|---|---|
| q006 | Retrieval-Augmented Generation | technical / medium | incorrect ranking | 2 / 8 / 2 / 2 | same document topical distractor | 7 |
| q014 | NLP and Information Retrieval | conceptual / hard | incorrect ranking | 3 / 1 / 1 / 2 | chunk boundary adjacent confusion | 7 |
| q035 | Machine Learning | factual / medium | incorrect ranking | 1 / 2 / 2 / 2 | chunk boundary adjacent confusion | 6 |
| q042 | AI Agents and Evaluation | multi_passage / hard | incorrect ranking | 1 / 4 / 1 / 2 | same document topical distractor | 3 |
| q049 | Large Language Models | conceptual / medium | incorrect ranking | 2 / 1 / 1 / 2 | same document topical distractor | 5 |
| q054 | Large Language Models | factual / medium | top1 relevant | 1 / 1 / 1 / 1 | multi passage recall shortfall | 9 |
| q059 | Retrieval-Augmented Generation | conceptual / medium | incorrect ranking | 1 / 9 / 7 / 2 | same document topical distractor | 4 |
| q064 | Retrieval-Augmented Generation | technical / medium | incorrect ranking | - / 2 / 8 / 5 | same document topical distractor | 3 |
| q068 | Deep Learning and Transformers | technical / medium | incorrect ranking | 1 / 5 / 3 / 4 | front matter overview chunk outranks detail | 2 |
| q071 | Deep Learning and Transformers | technical / medium | incorrect ranking | 5 / 6 / 4 / 3 | cross document confusion | 1 |
| q081 | Machine Learning | factual / hard | missing relevant candidates | 4 / 7 / 5 / - | relevant chunk lost by reranker | 1 |
| q087 | Machine Learning | conceptual / easy | incorrect ranking | 2 / - / 4 / 2 | front matter overview chunk outranks detail | 1 |
| q094 | NLP and Information Retrieval | technical / medium | incorrect ranking | 3 / 3 / 3 / 2 | front matter overview chunk outranks detail | 5 |
| q104 | Retrieval-Augmented Generation | factual / easy | top1 relevant | 1 / 5 / 3 / 1 | multi passage recall shortfall | 7 |
| q105 | Large Language Models | technical / medium | incorrect ranking | 6 / 2 / 1 / 4 | numerical formula | 4 |
| q108 | Retrieval-Augmented Generation | technical / medium | incorrect ranking | 1 / 1 / 1 / 2 | front matter overview chunk outranks detail | 2 |
| q112 | Machine Learning | factual / easy | incorrect ranking | 4 / 5 / 4 / 4 | same document topical distractor | 1 |
| q114 | Deep Learning and Transformers | technical / medium | incorrect ranking | 1 / 1 / 1 / 2 | chunk boundary adjacent confusion | 3 |
| q115 | Deep Learning and Transformers | factual / easy | missing relevant candidates | 6 / 5 / 5 / - | relevant chunk lost by reranker | 1 |

### A.2 Query lists (answerable dev queries, nDCG@10 unless stated; sorted by size of the difference)

**BM25 beats Dense by >= 0.10** (36): q069 (+0.88), q087 (+0.64), q068 (+0.53), q021 (+0.52), q006 (+0.41), q055 (+0.38), q020 (+0.38), q060 (+0.37), q090 (+0.35), q101 (+0.34), q120 (+0.32), q104 (+0.32), q054 (+0.31), q051 (+0.29), q048 (+0.27), q109 (+0.27), q072 (+0.24), q004 (+0.23), q019 (+0.22), q036 (+0.20), q002 (+0.20), q015 (+0.19), q008 (+0.19), q056 (+0.17), q098 (+0.17), q079 (+0.15), q075 (+0.15), q009 (+0.15), q042 (+0.14), q034 (+0.13), q024 (+0.13), q081 (+0.13), q097 (+0.12), q111 (+0.12), q071 (+0.11), q013 (+0.11)

**Dense beats BM25 by >= 0.10** (17): q065 (+0.34), q043 (+0.28), q074 (+0.25), q049 (+0.24), q010 (+0.24), q061 (+0.23), q073 (+0.21), q078 (+0.18), q105 (+0.17), q016 (+0.16), q108 (+0.14), q080 (+0.14), q025 (+0.11), q103 (+0.11), q011 (+0.11), q029 (+0.10), q028 (+0.10)

**Hybrid below BM25 by >= 0.10** (15): q069 (-0.56), q068 (-0.46), q021 (-0.29), q087 (-0.24), q015 (-0.23), q109 (-0.20), q055 (-0.19), q004 (-0.18), q048 (-0.16), q020 (-0.15), q051 (-0.15), q104 (-0.14), q120 (-0.12), q006 (-0.11), q008 (-0.11)

**Hybrid below the better single retriever by >= 0.10** (19): q069 (-0.56), q068 (-0.46), q021 (-0.29), q087 (-0.24), q015 (-0.23), q043 (-0.22), q109 (-0.20), q055 (-0.19), q004 (-0.18), q049 (-0.16), q048 (-0.16), q074 (-0.16), q020 (-0.15), q051 (-0.15), q104 (-0.14), q120 (-0.12), q006 (-0.11), q008 (-0.11), q018 (-0.10)

**Reranker hurts (nDCG@5, hybrid -> hybrid_rerank), the 36 Phase 12 regressions (q001-q104)** (36): q061 (-0.34), q081 (-0.29), q014 (-0.23), q052 (-0.23), q044 (-0.23), q050 (-0.15), q084 (-0.15), q098 (-0.14), q053 (-0.13), q075 (-0.12), q018 (-0.12), q022 (-0.12), q102 (-0.11), q026 (-0.10), q083 (-0.09), q002 (-0.09), q063 (-0.07), q042 (-0.07), q054 (-0.06), q008 (-0.05), q010 (-0.05), q023 (-0.04), q072 (-0.04), q013 (-0.03), q007 (-0.03), q051 (-0.03), q028 (-0.03), q037 (-0.03), q034 (-0.02), q012 (-0.02), q060 (-0.01), q003 (-0.01), q055 (-0.01), q065 (-0.01), q092 (-0.01), q090 (-0.00)

**Reranker hurts, additional dev queries q105-q120 (depth-10 data only)** (6): q115 (-0.49), q108 (-0.34), q114 (-0.27), q111 (-0.13), q105 (-0.08), q112 (-0.04)

Rerank effect over all 99 answerable dev queries: {'helps': 51, 'hurts': 42, 'unchanged': 6}

**Reranker unchanged**: q039, q041, q078, q079, q091, q117

**Reranker top-1 losses (hit@1 1 -> 0)**: q014, q042, q049, q105, q108, q114

**Reranker top-1 gains (hit@1 0 -> 1)**: q001, q004, q009, q011, q021, q029, q043, q045, q050, q055, q065, q069, q103, q104, q106, q109

**Bibliography filter regressions (nDCG@5 rerank -> rerank+filter)**: none (0). Improvements: q003. Queries whose ranking the filter changed: q003, q018, q034, q035, q050, q070, q073, q078, q085, q087, q097, q104, q117.

**Reranker hurt, per-query mechanism**:

| mechanism | queries |
|---|---|
| relevant demoted and nonrelevant promoted (17) | q008, q012, q014, q018, q022, q044, q050, q051, q052, q054, q055, q061, q075, q081, q084, q098, q102 |
| nonrelevant promoted only (13) | q002, q003, q007, q013, q026, q034, q037, q042, q053, q063, q065, q083, q092 |
| reordering within top5 (4) | q010, q060, q072, q090 |
| relevant demoted only (2) | q023, q028 |

