# Reranker regression investigation

Read-only analysis; reranker parameters were not changed. Scores of different configurations are on different scales.
Grades shown are the dataset's AI grades unless stated; `-` means the chunk was not judged.

## q014: What is collective self-knowledge distillation for passage retrieval label supervision?

Metric change hybrid -> hybrid+rerank: precision@5 0.600 -> 0.200 (-0.400), recall@5 0.750 -> 0.250 (-0.500), mrr 1.000 -> 0.500 (-0.500), ndcg@5 0.569 -> 0.262 (-0.307)

Relevant chunks:

- `2205.03273v2-c0003-901c9297` grade 3; hybrid rank 7; cross-encoder rank 6 (score -0.6455)
- `2205.03273v2-c0005-12c7268a` grade 3; hybrid rank 4; cross-encoder rank 12 (score -2.3369)
- `2205.03273v2-c0000-7e32f6f3` grade 2; hybrid rank 1; cross-encoder rank 2 (score 3.8064)
- `2205.03273v2-c0008-140cc5a1` grade 2; hybrid rank 5; cross-encoder rank 17 (score -2.832)

Hybrid top 10:

| rank | chunk | grade | score |
|---|---|---|---|
| 1 | `2205.03273v2-c0000-7e32f6f3` | 2 | 0.0323 |
| 2 | `2205.03273v2-c0001-27fc2789` | 1 | 0.032 |
| 3 | `2205.03273v2-c0014-f11d89db` | 1 | 0.032 |
| 4 | `2205.03273v2-c0005-12c7268a` | 3 | 0.0315 |
| 5 | `2205.03273v2-c0008-140cc5a1` | 2 | 0.0305 |
| 6 | `2205.03273v2-c0013-f65f6868` | 1 | 0.0301 |
| 7 | `2205.03273v2-c0003-901c9297` | 3 | 0.0299 |
| 8 | `2205.03273v2-c0011-09e49638` | - | 0.0282 |
| 9 | `2205.03273v2-c0007-54ef55d3` | - | 0.028 |
| 10 | `2205.03273v2-c0006-c5502e57` | - | 0.0276 |

Reranked top 10:

| rank | chunk | grade | score | hybrid rank |
|---|---|---|---|---|
| 1 | `2205.03273v2-c0001-27fc2789` | 1 | 4.3355 | 2 |
| 2 | `2205.03273v2-c0000-7e32f6f3` | 2 | 3.8064 | 1 |
| 3 | `2205.03273v2-c0014-f11d89db` | 1 | 2.3786 | 3 |
| 4 | `2205.03273v2-c0013-f65f6868` | 1 | 0.012 | 6 |
| 5 | `2504.01883v1-c0003-92c75201` | 0 | -0.159 | 16 |
| 6 | `2205.03273v2-c0003-901c9297` | 3 | -0.6455 | 7 |
| 7 | `2610.40122v1-c0026-b84c0590` | - | -0.7973 | 26 |
| 8 | `2610.40122v1-c0004-f9c51094` | - | -1.1964 | 11 |
| 9 | `2610.40122v1-c0001-beafdd17` | - | -1.3806 | 15 |
| 10 | `2610.40122v1-c0006-0574703d` | - | -1.629 | 28 |

Signals: relevant chunks demoted out of the top 5: 2; chunks that entered the top 5: 2 (judged not relevant 2, unjudged 0).

Assessment (AI analysis, not human-validated): **relevant_chunk_demoted**; label vs retrieval: retrieval behaviour (labels look sound).

Two relevant chunks left the top 5: c0005 (grade 3, hybrid rank 4, cross-encoder rank 12) and c0008 (grade 2, hybrid 5, cross-encoder 17). c0005 opens with the loss equations (eqs. 4-5) and then defines 'Proposed: Collective Self-KD', c0008 is a short technical note; the MS MARCO cross-encoder scored them below the prose introduction c0001 (4.34), the abstract and two general chunks, and below a chunk from a different paper (CoRAG, grade 0) that matched on 'collective'/'low-resource' vocabulary. Rank-1 c0001 is graded 1 (introduces the incomplete-label problem and has Table 1 naming 'Collective Self-KD'); it could deserve a 2 from a human, which would soften but not remove the drop. The answer-bearing chunks are formula-heavy mid-document chunks, a known weak spot for a cross-encoder trained on short web passages. Not a label error as far as the chunk text shows.

## q022: How does the Associative Transformer use a shared workspace bottleneck?

Metric change hybrid -> hybrid+rerank: precision@5 1.000 -> 0.800 (-0.200), recall@5 1.000 -> 0.800 (-0.200), mrr 1.000 -> 1.000 (+0.000), ndcg@5 0.976 -> 0.849 (-0.127)

Relevant chunks:

- `2309.12862v4-c0000-d5f0a275` grade 3; hybrid rank 4; cross-encoder rank 2 (score 3.8308)
- `2309.12862v4-c0001-348ccd27` grade 3; hybrid rank 1; cross-encoder rank 1 (score 4.8369)
- `2309.12862v4-c0004-2d399e8a` grade 3; hybrid rank 2; cross-encoder rank 3 (score 3.5571)
- `2309.12862v4-c0006-ba7b4d8a` grade 3; hybrid rank 5; cross-encoder rank 6 (score 2.5301)
- `2309.12862v4-c0024-f0914b56` grade 2; hybrid rank 3; cross-encoder rank 4 (score 3.5055)

Hybrid top 10:

| rank | chunk | grade | score |
|---|---|---|---|
| 1 | `2309.12862v4-c0001-348ccd27` | 3 | 0.0328 |
| 2 | `2309.12862v4-c0004-2d399e8a` | 3 | 0.0318 |
| 3 | `2309.12862v4-c0024-f0914b56` | 2 | 0.0313 |
| 4 | `2309.12862v4-c0000-d5f0a275` | 3 | 0.031 |
| 5 | `2309.12862v4-c0006-ba7b4d8a` | 3 | 0.0308 |
| 6 | `2309.12862v4-c0013-95eac88f` | - | 0.0292 |
| 7 | `2309.12862v4-c0032-0ebf9e70` | 0 | 0.0292 |
| 8 | `2309.12862v4-c0034-bbac29b0` | - | 0.0284 |
| 9 | `2309.12862v4-c0003-2ba078b0` | 1 | 0.028 |
| 10 | `2309.12862v4-c0002-2fe013da` | - | 0.0278 |

Reranked top 10:

| rank | chunk | grade | score | hybrid rank |
|---|---|---|---|---|
| 1 | `2309.12862v4-c0001-348ccd27` | 3 | 4.8369 | 1 |
| 2 | `2309.12862v4-c0000-d5f0a275` | 3 | 3.8308 | 4 |
| 3 | `2309.12862v4-c0004-2d399e8a` | 3 | 3.5571 | 2 |
| 4 | `2309.12862v4-c0024-f0914b56` | 2 | 3.5055 | 3 |
| 5 | `2309.12862v4-c0032-0ebf9e70` | 0 | 2.6559 | 7 |
| 6 | `2309.12862v4-c0006-ba7b4d8a` | 3 | 2.5301 | 5 |
| 7 | `2309.12862v4-c0003-2ba078b0` | 1 | 2.2808 | 9 |
| 8 | `2309.12862v4-c0002-2fe013da` | - | 0.7842 | 10 |
| 9 | `2309.12862v4-c0013-95eac88f` | - | 0.7739 | 6 |
| 10 | `2309.12862v4-c0005-73fa0d2b` | - | 0.2775 | 28 |

Signals: relevant chunks demoted out of the top 5: 1; chunks that entered the top 5: 1 (judged not relevant 1, unjudged 0).

Assessment (AI analysis, not human-validated): **weak_relevance_judgment**; label vs retrieval: mostly the label (Phase 11 grade 0 looks too low) plus a marginal reordering.

Only one chunk changed: c0006 (grade 3, a figure-caption chunk) fell from hybrid rank 5 to cross-encoder rank 6 (score 2.53 vs 2.66) and c0032 entered the top 5. c0032 opens with 'we investigate whether the model incorporates a bottleneck with a limited capacity to regulate the information flow passing through the workspace' and lists bottleneck sizes and memory slots; a grade of 0 ('does not address the question') is hard to defend for a question about how the workspace bottleneck is used, 1 or 2 is more plausible. With c0032 at grade 1-2 the reranked list loses little or nothing. The 0.20 P@5 drop therefore rests on a doubtful label and a 0.13 score gap.

## q002: What two essential parts does the meta-prompt in OPRO contain?

Metric change hybrid -> hybrid+rerank: precision@5 0.600 -> 0.600 (+0.000), recall@5 0.750 -> 0.750 (+0.000), mrr 1.000 -> 1.000 (+0.000), ndcg@5 0.739 -> 0.637 (-0.101)

Relevant chunks:

- `2309.03409v3-c0005-89e6071b` grade 3; hybrid rank 1; cross-encoder rank 2 (score 2.8178)
- `2309.03409v3-c0006-f1aa1840` grade 3; hybrid rank 15; cross-encoder rank 14 (score -3.9632)
- `2309.03409v3-c0004-5c460844` grade 2; hybrid rank 3; cross-encoder rank 1 (score 3.3714)
- `2309.03409v3-c0018-47000e18` grade 2; hybrid rank 2; cross-encoder rank 3 (score 0.992)

Hybrid top 10:

| rank | chunk | grade | score |
|---|---|---|---|
| 1 | `2309.03409v3-c0005-89e6071b` | 3 | 0.032 |
| 2 | `2309.03409v3-c0018-47000e18` | 2 | 0.0315 |
| 3 | `2309.03409v3-c0004-5c460844` | 2 | 0.0308 |
| 4 | `2309.03409v3-c0019-888dff50` | 0 | 0.0303 |
| 5 | `2309.03409v3-c0042-05beee14` | 1 | 0.0295 |
| 6 | `2309.03409v3-c0016-e70f2643` | 1 | 0.0291 |
| 7 | `2309.03409v3-c0043-3f161fc1` | - | 0.0284 |
| 8 | `2309.03409v3-c0000-51742f9b` | - | 0.0281 |
| 9 | `2309.03409v3-c0065-4be1eaa5` | - | 0.0275 |
| 10 | `2309.03409v3-c0024-e36547e7` | - | 0.0266 |

Reranked top 10:

| rank | chunk | grade | score | hybrid rank |
|---|---|---|---|---|
| 1 | `2309.03409v3-c0004-5c460844` | 2 | 3.3714 | 3 |
| 2 | `2309.03409v3-c0005-89e6071b` | 3 | 2.8178 | 1 |
| 3 | `2309.03409v3-c0018-47000e18` | 2 | 0.992 | 2 |
| 4 | `2309.03409v3-c0012-e6940b07` | 0 | 0.3268 | 35 |
| 5 | `2309.03409v3-c0042-05beee14` | 1 | 0.2273 | 5 |
| 6 | `2309.03409v3-c0019-888dff50` | 0 | -0.496 | 4 |
| 7 | `2309.03409v3-c0031-198e3d74` | - | -0.8831 | 13 |
| 8 | `2309.03409v3-c0016-e70f2643` | 1 | -0.9496 | 6 |
| 9 | `2309.03409v3-c0025-98ab296a` | - | -1.7568 | 14 |
| 10 | `2309.03409v3-c0035-c7f4858e` | - | -2.1036 | 19 |

Signals: relevant chunks demoted out of the top 5: 0; chunks that entered the top 5: 1 (judged not relevant 1, unjudged 0).

Assessment (AI analysis, not human-validated): **other**; label vs retrieval: retrieval miss shared by every method; the nDCG drop is a 2-vs-3 ordering swap.

The chunk that literally says 'the meta-prompt contains the following two essential parts' (c0006, grade 3) sits at hybrid rank 15 and cross-encoder rank 14 (score -3.96): neither stage surfaces it, because it starts with a section on desirables and the sentence is mid-chunk. Within the top 5 the reranker only swapped c0004 (grade 2: defines the meta-prompt, shows Figure 3) above c0005 (grade 3: overview), and c0012 (a TSP experiment chunk mentioning 'the meta-prompt in Figure 20', hybrid rank 35, grade 0) entered at rank 4 where hybrid had another grade-0 chunk, so P@5 and R@5 are unchanged. The measured loss (nDCG@5 0.739 to 0.637) is a swap between a grade-2 and a grade-3 chunk, i.e. sensitive to a one-level grade difference; the real problem is the missed answer chunk.

