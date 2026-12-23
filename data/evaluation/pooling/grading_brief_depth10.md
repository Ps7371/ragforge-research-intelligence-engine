# Relevance grading brief (AI labels for pooled candidates)

You are grading text passages (chunks from research papers) for relevance to a question, for a retrieval-evaluation dataset.
These are AI labels; be careful, consistent and honest. Grade each candidate on its own merits for THAT question.

## Grades
- 3 = highly relevant: the passage answers the question, or contains the essential fact/number/formula/definition needed.
- 2 = relevant: contains a substantial part of the answer (or most of it); a reader could use it to help answer.
- 1 = related: on the topic, gives background or mentions the entities, but does not give the answer.
- 0 = not relevant: different topic, only a shared word, bibliography, garbled text without usable content.
Rules: judge the passage's text only (what it actually states), not whether it comes from the "right" paper. Several passages may be
2-3 (e.g. the same fact in an abstract and in the body). A passage that only partially covers a multi-part question is a 2 at most.
A comparison/multi-hop question: a passage holding one needed side is a 2; passages are not required to hold everything.
Some questions may have NO passage that answers them in the candidate list, or at all: then grade honestly (0/1) - never grade a
passage 2-3 just because it is the closest. Do not use outside knowledge to fill in what the passage does not say.
Fields "reference_answer"/"expected_key_points" are given only to tell you what a good answer contains; the value "(not provided)" means
no reference answer exists - judge from the question alone. A passage is not relevant merely because it resembles the reference answer's
wording: it must actually contain the information the question asks for.

## Input and output
Input file (JSON list): [{"query_id", "question", "reference_answer", "expected_key_points", "candidates": [{"chunk_id", "chunk_text"}]}].
Read the input file in pieces (it is large): use the Read tool with offset/limit, a few queries at a time. Read EVERY candidate's text
fully before grading it. Do not shortcut by keyword matching.
Output file (UTF-8 JSON object, written with the Write tool, no BOM): {"<query_id>": {"<chunk_id>": {"grade": <0-3 int>, "rationale": "<one short sentence, <=30 words, saying what the passage does or does not contribute>"}}}
Every candidate of every query in your input must appear exactly once; no extra chunk ids. Write the output progressively if you wish (rewrite the whole file as you go), but the final file must be complete.
Validate before finishing: run the check command given in your task (prints missing/extra/bad items) and fix every problem.
You may only read your input file and write your output file. Do not read any other project files, do not run retrieval, do not edit anything else, no network.
Final message: "done: <N> grades" plus one line per problem you could not resolve.
