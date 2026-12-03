#!/usr/bin/env python3
"""Training file of the single-pass decision model (DeFT-RAG v2), step 1: the selected training requests
(select_rows.py), unchanged, with the relevance label of EVERY passage of a request instead of a selection.

The selected file (select_rows.py) keeps a relevance label for every supporting
passage and for 3 other passages drawn at random per request; the remaining passages are shown but carry no label.
That was a cost decision: with one prompt per labelled passage, every extra label was one more prompt to train on.
With the single-pass prompt all 10 decisions are read from the same prompt, so the other labels cost nothing.  They
are in the full build (the merged output of build_ft_data.py, build_2wiki_loop.py and build_realgap.py before
select_rows.py; label = the benchmark's supporting paragraph) for the trigger and subq requests.  The subq_2wiki requests (build_2wiki_loop.py) were only ever built
with 4 labels and stay as they are.  Nothing else changes: same requests, same order, same sufficiency / depth / gap
targets.  A request is matched to the full build by dataset, kind, question id and its exact state; the script stops
unless each one matches exactly once, with identical questions and identical labels where both have one.
usage: build_all_labels.py FULL_TRAIN.jsonl SELECTED_TRAIN.jsonl OUT_DIR      (writes OUT_DIR/train.jsonl and report.json)"""
import os, sys, json, re, collections as C
FULL, SEL, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
key = lambda r: (r["meta"]["dataset"], r["meta"]["kind"], r["meta"]["qid"],
                 r["state"] if isinstance(r["state"], str) else json.dumps(r["state"], sort_keys=True, ensure_ascii=False))
full = C.defaultdict(list)
for l in open(FULL):
    r = json.loads(l); full[key(r)].append(r)
rep = C.Counter(); n = 0
with open(f"{OUT}/train.jsonl", "w", encoding="utf-8") as out:
    for l in open(SEL):
        r = json.loads(l); n += 1
        rel = [q for q in r["questions"] if re.fullmatch(r"rel\d+", q)]
        if rel:
            kind = r["meta"]["kind"]; before = [q for q in rel if q in r["targets"]]
            rep[f"{kind}: requests"] += 1; rep[f"{kind}: labels before"] += len(before)
            rep["yes before"] += sum("true" in r["targets"][q] for q in before); rep["labels before"] += len(before)
            if kind != "subq_2wiki":
                c = full.get(key(r), [])
                if len(c) != 1 or c[0]["questions"] != r["questions"] or any(c[0]["targets"].get(k) != v for k, v in r["targets"].items()):
                    raise SystemExit(f"request {n} ({r['meta']}) does not match the full build exactly once")
                for q in rel:
                    if q in c[0]["targets"]: r["targets"][q] = c[0]["targets"][q]
            after = [q for q in rel if q in r["targets"]]
            rep[f"{kind}: labels after"] += len(after)
            rep["yes after"] += sum("true" in r["targets"][q] for q in after); rep["labels after"] += len(after)
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
rep["requests"] = n
json.dump(dict(rep), open(f"{OUT}/report.json", "w"), indent=1)
for k in sorted(rep): print(f"{k:28s} {rep[k]}")
print(f"share of yes labels: {rep['yes before'] / rep['labels before']:.3f} -> {rep['yes after'] / rep['labels after']:.3f}")
