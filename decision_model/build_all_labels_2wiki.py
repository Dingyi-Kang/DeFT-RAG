#!/usr/bin/env python3
"""Training file of the single-pass decision model (DeFT-RAG v3), step 2: the 2Wiki sub-question requests (kind
subq_2wiki) too. build_2wiki_loop.py wrote, per request, a label for EVERY supporting passage (the page of the triple's
subject) and for 3 random others; so a passage it left without a label is not supporting.  Here those passages get the
label no -- except the ones that mention the sub-question's subject (the title of the supporting passage, without a
bracketed suffix, compared on lower-case letters and digits): such a page can state the answer itself (the mother's
own page for "Who is the mother of X?"), so it stays without a label.  Requests with no supporting passage in the top
10 have no subject to compare with and are left as they are.  Labels that exist are never changed; states, questions
and the order of the requests are those of the input file.
usage: build_all_labels_2wiki.py IN_TRAIN.jsonl OUT_DIR      (IN: the output of build_all_labels.py)"""
import os, sys, json, re, collections
SRC, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
norm = lambda s: " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())
st = collections.Counter(); rows = []
for l in open(SRC):
    r = json.loads(l)
    if r["meta"]["kind"] == "subq_2wiki":
        s = json.loads(r["state"]) if isinstance(r["state"], str) else r["state"]; T = r["targets"]
        rq = sorted((q for q in r["questions"] if q.startswith("rel")), key=lambda q: int(q[3:]))
        if set(T) - set(rq): raise SystemExit(f"{r['meta']}: a target that is not a relevance question")
        yes = [q for q in rq if "true" in T.get(q, {})]
        if sum("false" in T[q] for q in T) != min(3, len(rq) - len(yes)): raise SystemExit(f"{r['meta']}: not supporting + 3 others")
        st["requests"] += 1; st["labels before"] += len(T)
        if len(yes) != 1: st["requests left as they are (no supporting passage in the top 10)"] += 1
        else:
            subj = norm(re.sub(r"\s*\(.*", "", re.match(r"Title: (.*?)\. Content: ", s["p" + yes[0][3:]]).group(1)))
            if not subj: raise SystemExit(f"{r['meta']}: empty subject")
            new = {}
            for q in rq:
                if q in T: new[q] = T[q]
                elif subj in norm(s["p" + q[3:]]): st["left without a label (mentions the subject)"] += 1
                else: new[q] = {"false": 1.0}; st["no labels added"] += 1
            r["targets"] = new
        st["labels after"] += len(r["targets"])
    rows.append(r)
with open(f"{OUT}/train.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
rel = yes = dec = 0
for r in rows:
    for q, t in r["targets"].items():
        dec += 1
        if q.startswith("rel"): rel += 1; yes += t.get("true", 0) >= 0.5
rep = {"source": SRC, **st, "requests_in_file": len(rows), "decisions": dec, "relevance_labels": rel, "relevance_yes": yes, "yes_share": round(yes / rel, 4)}
json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1); print(json.dumps(rep, indent=1))
