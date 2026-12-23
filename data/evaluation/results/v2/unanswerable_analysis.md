# Unanswerable-question analysis

Score: raw cross-encoder relevance logit (uncalibrated) (hybrid_rerank). Descriptive only: no rejection threshold is proposed.

- unanswerable questions: 16 (assessed by reading retrieved chunks: 16)
- unanswerable top-1 score: {'n': 16, 'min': -2.5002, 'median': 1.6128, 'max': 4.947}
- answerable top-1 score: {'n': 88, 'min': -0.2913, 'median': 5.3201, 'max': 8.6931}
- ranges overlap: True
- questions needing relabel after assessment: none
- questions with partial evidence in the corpus: ['q030', 'q047', 'q057', 'q058', 'q066', 'q067', 'q076', 'q077', 'q089', 'q099']

| query | top-1 | top-5 scores | AI-relevant in top-5 | answers? | partial evidence? | genuinely unanswerable? |
|---|---|---|---|---|---|---|
| q030 | -0.2718 | [-0.2718, -1.0429, -1.2155, -2.0279, -2.2493] | 0 | False | True | True |
| q031 | -0.2381 | [-0.2381, -0.6441, -0.7253, -0.73, -1.8195] | 0 | False | False | True |
| q032 | 0.9113 | [0.9113, 0.8792, -0.3297, -0.7241, -0.7897] | 0 | False | False | True |
| q033 | -2.5002 | [-2.5002, -3.2151, -3.5212, -3.5276, -3.9734] | 0 | False | False | True |
| q046 | 0.5953 | [0.5953, 0.0215, -0.8523, -1.104, -1.7783] | 0 | False | False | True |
| q047 | -1.4457 | [-1.4457, -1.8267, -2.116, -2.5237, -2.6868] | 0 | False | True | True |
| q057 | -0.5808 | [-0.5808, -0.7158, -1.3988, -2.6432, -2.7861] | 0 | False | True | True |
| q058 | 2.6011 | [2.6011, 1.0492, 0.2754, -0.5835, -0.6116] | 0 | False | True | True |
| q066 | 1.6128 | [1.6128, 1.1025, 0.3085, -0.4541, -0.5644] | 0 | False | True | True |
| q067 | 1.6537 | [1.6537, 1.0611, 0.5758, 0.5383, -0.1962] | 0 | False | True | True |
| q076 | 4.7367 | [4.7367, 4.4416, 4.3429, 3.688, 3.2958] | 0 | False | True | True |
| q077 | 0.2553 | [0.2553, -0.8795, -3.5571, -4.5135, -5.6143] | 0 | False | True | True |
| q088 | 1.8658 | [1.8658, 1.6486, 0.6253, -1.1877, -1.4185] | 0 | False | False | True |
| q089 | 2.1861 | [2.1861, 1.1347, 0.9227, 0.9018, 0.5865] | 0 | False | True | True |
| q099 | 4.947 | [4.947, 1.0079, 0.3494, 0.303, -0.1822] | 0 | False | True | True |
| q100 | 2.0857 | [2.0857, 1.6704, 1.2439, 0.4096, -0.8134] | 0 | False | False | True |

Notes per question:

- q030: Corpus gives Llama 3.1 405B's architecture and token count and GPU-hours only for other models (Llama 2 70B); no passage gives the requested figure. Partial evidence: related numbers, not the answer. Top-1 -0.27.
- q031: No passage discusses quantum computing for attention (only an unrelated 'quantum' mention in an agent trace). Top-5 are generic attention-efficiency chunks, all graded 0.
- q032: 'Differential privacy' does not occur in the corpus; CoRAG chunks describe the collaborative store only. Top-1 0.91 comes from topical CoRAG chunks.
- q033: TOOLMAKER is evaluated on TM-BENCH; HumanEval is not in the corpus. Lowest top-1 score of all (-2.50).
- q046: No CACA chunk reports a benchmark success rate. The top-1 chunk (0.60) is from a different paper (retrieval-augmented RL) that defines 'success rate'; it matches on vocabulary, not on the CACA Agent. Distractor retrieved, not evidence.
- q047: Sentinel chunks give detection-experiment, latency and token information but no dollar cost per million messages; the top-1 chunk (-1.45) is the start of the Sentinel experimental-evaluation section. Two top-5 chunks graded 1 (related, not answering).
- q057: The unlearning study has no carbon/emissions figure; the top-1 chunk (-0.58) is a section on how LLM unlearning differs from classical unlearning. Another paper in the corpus (LLMs for Mathematicians) has a generic 'training costs and emissions' section, which is related but not about this study. Four top-5 chunks graded 1.
- q058: OPRO chunks describe the optimizer and scorer LLMs and the experiments but name no hardware accelerators; top-1 (2.60) is the start of the prompt-optimization experiments section (graded 1: it concerns the experiments, not the hardware).
- q066: Parametric RAG reports F1 on 2Wiki, HotpotQA, PopQA and CWQ; no Natural Questions and no recall metric. The top-1 chunk (1.61) is actually from the CoRAG paper (pretraining on Common Crawl), i.e. not even the right paper.
- q067: RALC chunks report calibration changes (ECE, Faithfulness Divergence) but no per-response millisecond cost. Top-1 (1.65) is the calibration-results figure chunk: on topic, no latency.
- q076: The DINT paper reports language-modelling and downstream results; a keyword scan finds no ImageNet result in it. Top-1 (4.74) and all top-5 are ImageNet top-1 accuracy tables from the Long-Short Transformer paper (graded 0 for this question): the score rewards matching 'ImageNet top-1 accuracy', not the right model.
- q077: No kWh figure for Long-Short Transformer. Top-1 (0.26) is the 'Training Costs and Emissions' section of a different paper (LLMs for Mathematicians, graded 1): related topic, wrong subject.
- q088: Replacement for the earlier GPT-4 parameter question (the corpus has a GPT-4 parameter table in lecture notes, so that question was ambiguous and was replaced). Quantum computing has zero keyword matches across the corpus; retrieved chunks are classical kernel methods (graded 0-1).
- q089: POSL chunks describe practical considerations and simulations; no wall-clock time or GPU use. Top-1 (2.19) is the 'practical considerations' section (graded 1).
- q099: xPRT chunks report retrieval quality and ablations; no latency or throughput. The highest unanswerable top-1 (4.95) is a latency-overhead-vs-BM25 table from a different paper (RAG compositionality, graded 0): the cross-encoder rewards the 'latency/BM25' wording, and a generator could mistake it for an answer.
- q100: The math IR study evaluates on NTCIR-12 and ARQMath-2 (English); no other languages. Top-1 (2.09) is the paper's title/abstract chunk (graded 1).

Caveats:

- No rejection threshold is proposed: the score ranges overlap and the scores are not calibrated probabilities.
- Assessments are AI analysis of the retrieved chunks, not human-validated.
- A question that is unanswerable for the corpus can still retrieve topically close chunks; a high score is not evidence of an answer.
