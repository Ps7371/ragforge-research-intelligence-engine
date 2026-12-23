#!/usr/bin/env python3
"""Independent re-computation of the benchmark metrics from the raw CSV export. Pure standard library; imports nothing from the project.

    python verify_export_standalone.py [export_dir]          (default: the folder this file is in)

AI-annotated, seed-anchored evaluation; no human validation.

Reads  labels_long.csv, retrieval_ranked_long.csv, per_query_metrics.csv
and recomputes, for every (query, configuration, view) row of per_query_metrics.csv, from the raw rankings and grades:

  precision@K = (# relevant in top K) / K                       relevant = grade >= 2
  recall@K    = (# relevant in top K) / R                       R = relevant chunks of the query in that view (all labelled chunks)
  hit_rate@K  = 1 if any relevant in top K else 0
  mrr         = 1 / rank of the first relevant chunk in the returned list (0 if none)
  ndcg@K      = DCG@K / IDCG@K, gain 2**grade - 1, discount log2(rank + 1); IDCG from ALL labelled chunks of the query
  map@10      = (1 / min(R, 10)) * sum_{i<=10} precision@i * rel_i
  judged@K    = (# labelled chunks in top K) / (# chunks in top K)           an unlabelled chunk is UNJUDGED, never grade 0

It prints the number of values compared and every mismatch larger than 1e-6 (exit status 1 if any).
"""
import csv
import math
import os
import sys
from collections import defaultdict

KS = (1, 3, 5, 10)
REL = 2


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    return None if x in ("", None) else float(x)


def dcg(gs):
    return sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(gs, start=1))


def metrics(ranked, grades):
    rel = {c for c, g in grades.items() if g >= REL}
    out = {}
    for k in KS:
        top = ranked[:k]
        hits = sum(1 for c in top if c in rel)
        out[f"precision@{k}"] = hits / k
        out[f"recall@{k}"] = hits / len(rel) if rel else 0.0
        out[f"hit_rate@{k}"] = 1.0 if hits else 0.0
        ideal = dcg(sorted(grades.values(), reverse=True)[:k])
        out[f"ndcg@{k}"] = dcg([grades.get(c, 0) for c in top]) / ideal if ideal else 0.0
        out[f"judged@{k}"] = sum(1 for c in top if c in grades) / len(top) if top else 1.0
    out["mrr"] = next((1.0 / i for i, c in enumerate(ranked, start=1) if c in rel), 0.0)
    hits, total = 0, 0.0
    for i, c in enumerate(ranked[:10], start=1):
        if c in rel:
            hits += 1
            total += hits / i
    out["map@10"] = total / min(len(rel), 10) if rel else 0.0
    return out


def main(d):
    labels = read(os.path.join(d, "labels_long.csv"))
    ranked = read(os.path.join(d, "retrieval_ranked_long.csv"))
    claimed = read(os.path.join(d, "per_query_metrics.csv"))
    grades = {"primary": defaultdict(dict), "no_seed": defaultdict(dict)}
    for r in labels:
        for view in grades:
            g = num(r[f"grade_{view}"])
            if g is not None:
                grades[view][r["query_id"]][r["chunk_id"]] = int(g)
    ranks = defaultdict(list)
    for r in ranked:
        ranks[(r["query_id"], r["config"])].append((int(r["rank"]), r["chunk_id"]))
    compared = bad = skipped = 0
    for row in claimed:
        if row["included"] != "True":
            skipped += 1
            continue
        key = (row["query_id"], row["config"])
        ids = [c for _, c in sorted(ranks[key])]
        mine = metrics(ids, grades[row["view"]][row["query_id"]])
        for name, v in mine.items():
            compared += 1
            theirs = num(row[name])
            if theirs is None or abs(theirs - v) > 1e-6:
                bad += 1
                print(f"MISMATCH {key} {row['view']} {name}: export {theirs} recomputed {round(v, 6)}")
    print(f"rows checked {len(claimed) - skipped} (skipped {skipped} not-included rows) | values compared {compared} | mismatches {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))))
