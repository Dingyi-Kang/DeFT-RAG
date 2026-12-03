"""[DeFT-RAG v2 copy of the StartLux-Decision release's finetune/calibrate.py for the single-pass relevance test: the
relevance decisions of a request are read from the single-pass prompt (single_pass.py), as the model was trained;
every other question as before.
--rel-weights RUN/rel_weights.json (written by finetune_sp.py --rel-yes-weight): the relevance decisions enter the
temperature fit with the weights of their training loss.  A model trained with weighted yes labels gives yes
probabilities for that weighted mix; fitted without the weights, the yes/no temperature (shared with the sufficiency
and same-question decisions, whose thresholds are 0.7 and 0.8) would be bent to undo the weighting.]

Fit one temperature per question type (choice, noul, score) on your own held-out decisions and write them into
decision_config.json.  Temperature never changes which option wins; it only sharpens or flattens the probabilities.

    python finetune/calibrate.py --model runs/mine/merged --dev dev.jsonl [--dry-run]

dev.jsonl uses the fine-tuning format (docs/finetuning.md).  Use data the model was not trained on, ideally from more
than one source, and check the result on a second held-out set: a temperature that fits one source can over- or
under-correct on another.  A type with fewer than 200 dev questions gets the pooled temperature.
"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.expanduser(os.environ.get("SP_PKG", "StartLux-Decision")))      # the StartLux package
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dm_serving"))   # single_pass.py
import single_pass as SP  # noqa: E402
from startlux_decision import StartLuxDecision  # noqa: E402
from startlux_decision import jevfmt as J  # noqa: E402

GRID = [math.exp(math.log(0.2) + i * (math.log(5.0) - math.log(0.2)) / 800) for i in range(801)]


def nll(pairs, temp):
    total = 0.0
    for z, t, w in pairs:
        logp = torch.log_softmax(z / temp, -1)
        total -= w * float((t * logp).sum())
    return total / max(1e-9, sum(w for _, _, w in pairs))


def ece(pairs, temp, bins=10):
    conf, ok = [], []
    for z, t, _ in pairs:
        p = torch.softmax(z / temp, -1)
        conf.append(float(p.max()))
        ok.append(float(int(p.argmax()) == int(t.argmax())))
    tot = 0.0
    for b in range(bins):
        sel = [i for i, c in enumerate(conf) if b / bins < c <= (b + 1) / bins]
        if sel:
            tot += len(sel) / len(conf) * abs(sum(conf[i] for i in sel) / len(sel) - sum(ok[i] for i in sel) / len(sel))
    return round(tot, 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rel-weights", help="rel_weights.json of the training run (weights of the yes / no relevance labels)")
    a = ap.parse_args()
    rw = json.load(open(a.rel_weights)) if a.rel_weights else {"weight_yes": 1.0, "weight_no": 1.0}
    m = StartLuxDecision(a.model, device=a.device)
    by_type = {"choice": [], "noul": [], "score": []}
    with open(a.dev, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rows, targets = [], []
            rel = SP.relevance_keys(rec["questions"])
            labelled = sorted((i, key) for key, i in rel.items() if (rec.get("targets") or {}).get(key) is not None)
            if labelled:
                z = SP.logits(m, rec["state"])
                for i, key in labelled:
                    vec = torch.tensor([float(rec["targets"][key].get(o, 0.0)) for o in ("true", "false")])
                    vec = vec / vec.sum()
                    by_type["noul"].append((z[i - 1].float(), vec, float(rw["weight_yes"] * vec[0] + rw["weight_no"] * vec[1])))
            for key, q in rec["questions"].items():
                if key in rel:
                    continue
                target = (rec.get("targets") or {}).get(key)
                row = J.from_systemone(rec["state"], q, qid=key)
                if target is None or (row["type"] == "choice" and len(row["options"]) > J.MAX_OPTIONS):
                    continue
                vec = torch.tensor([float(target.get(o["id"], 0.0)) for o in row["options"]])
                rows.append(row)
                targets.append(vec / vec.sum())
            if rows:
                logits, _ = m._logits(rows)
                for row, z, t in zip(rows, logits, targets):
                    by_type[row["type"]].append((z.float(), t, 1.0))
    pooled = [x for v in by_type.values() for x in v]
    best = lambda pairs: min(GRID, key=lambda T: nll(pairs, T))
    t_pool = best(pooled)
    temps, report = {}, {}
    for typ, pairs in by_type.items():
        temps[typ] = best(pairs) if len(pairs) >= 200 else t_pool
        if pairs:
            report[typ] = {"n": len(pairs), "temperature": round(temps[typ], 4), "ece_before": ece(pairs, 1.0),
                           "ece_after": ece(pairs, temps[typ]), "nll_before": round(nll(pairs, 1.0), 4),
                           "nll_after": round(nll(pairs, temps[typ]), 4)}
    print(json.dumps({"pooled_temperature": round(t_pool, 4), "relevance_weights": rw, "by_type": report}, indent=1))
    if not a.dry_run:
        path = os.path.join(a.model, "decision_config.json")
        cfg = json.load(open(path))
        cfg["temperature_by_type"] = {k: round(v, 4) for k, v in temps.items()}
        json.dump(cfg, open(path, "w"), indent=2)
        print("updated", path)


if __name__ == "__main__":
    main()
