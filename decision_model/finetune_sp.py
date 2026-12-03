"""[DeFT-RAG v3 copy of the StartLux-Decision release's finetune/finetune_lora_ddp.py
for the single-pass relevance decisions (CC BY-NC 4.0, as the original; set SP_PKG to the StartLux-Decision code).  Differences: the relevance questions of a request (today's wording, recognised by single_pass.py)
become ONE prompt with the passage list p1: .. p10: on the reply side, and the loss is taken at the ":" of every
passage that has a target; every other question is rendered and trained as before.  A prompt can therefore carry
several decisions; loss and accuracy are averaged over decisions.  Everything else is the original script.
--rel-yes-weight balanced : in the TRAINING loss the yes and the no labels of the
single-pass relevance decisions carry the same total weight (weight of a label = N / (2 x labels of its class), counted
over all relevance labels of the training file, so the weights average 1 and the other decisions count as before).
Without it a model trained on every passage label (15% yes) keeps too few passages at 0.5.  The dev loss and accuracy
stay unweighted; the dev report also counts the relevance decisions at 0.5 (kept, supporting, supporting kept).]

[Earlier change: finetune_lora.py + optional multi-GPU data parallelism (torchrun --nproc_per_node=N).
Each GPU holds a full model; micro-batches are dealt round-robin to the GPUs; gradients are averaged (DDP).
--accum is micro-batches per GPU per optimizer step, so one step sees accum x N micro-batches (use --accum 2 on 2
GPUs to match the single-GPU default of 4). Rank 0 logs, evaluates on its dev shard sums all-reduced, and saves.
With one process it behaves as the original script.]

LoRA fine-tuning of a StartLux-Decision model on your own typed decisions, written out as a new StartLux-Decision directory.

    python finetune/finetune_lora.py --model /path/to/StartLux-Decision-4B --train train.jsonl --dev dev.jsonl --out runs/mine
    python finetune/calibrate.py --model runs/mine/merged --dev dev.jsonl
    python -m startlux_decision.server --model runs/mine/merged --port 8090

Data, one JSON object per line (see docs/finetuning.md):

    {"state": <string or object>, "questions": {key: <TypeSafe question>}, "targets": {key: {option: probability}}}

Target keys follow the question type: choice -> its criteria keys, noul -> "true" / "false", score -> "0".."n-1"
(lowest level first).  A hard label is a one-hot distribution; a spread of annotator votes can be given as is.

Each question is rendered exactly as StartLux-Decision renders it when serving, and the loss is the cross-entropy between the
target and the softmax over the option letters at the answer position, which is the readout StartLux-Decision uses, so the
result is served with the same code.  Only LoRA weights are trained; they are merged into the saved model.
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.expanduser(os.environ.get("SP_PKG", "StartLux-Decision")))      # the StartLux package
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dm_serving"))   # single_pass.py
import single_pass as SP  # noqa: E402
from startlux_decision import jevfmt as J  # noqa: E402
from startlux_decision.model import load_model, padded_length  # noqa: E402


def load_items(path, tok, max_length):
    """-> [(input_ids, number of options, read positions, target vectors in option order (one per position), type)]"""
    items, skipped = [], 0
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            rel = SP.relevance_keys(rec["questions"])
            labelled = sorted((i, key) for key, i in rel.items() if (rec.get("targets") or {}).get(key) is not None)
            if labelled:                              # all relevance decisions of the request: one prompt, one read position each
                vecs = []
                for i, key in labelled:
                    vec = [float(rec["targets"][key].get(o, 0.0)) for o in ("true", "false")]
                    total = math.fsum(vec)
                    if total <= 0:
                        raise ValueError(f"{path}:{n} question {key!r}: target has no mass on the listed options")
                    vecs.append([v / total for v in vec])
                try:
                    ids, at = SP.render(J, rec["state"], tok, max_length)
                    items.append((ids, 2, [at[i] for i, _ in labelled], vecs, "relevance"))      # a noul question, single-pass prompt
                except ValueError:
                    skipped += 1
            for key, q in rec["questions"].items():
                target = (rec.get("targets") or {}).get(key)
                if target is None or key in rel:
                    continue
                row = J.from_systemone(rec["state"], q, qid=key)
                order = [o["id"] for o in row["options"]]
                if row["type"] == "choice" and len(order) > J.MAX_OPTIONS:
                    skipped += 1                      # split very wide lists into groups of up to 26 before training
                    continue
                vec = [float(target.get(o, 0.0)) for o in order]
                total = math.fsum(vec)
                if total <= 0:
                    raise ValueError(f"{path}:{n} question {key!r}: target has no mass on the listed options")
                try:
                    ids, _ = J.render_ids(row, tok, order, max_length=max_length)
                except ValueError:
                    skipped += 1
                    continue
                items.append((ids, len(order), [len(ids) - 1], [[v / total for v in vec]], row["type"]))
    return items, skipped


def batches(items, max_tokens, shuffle, seed):
    """Length-sorted buckets of up to max_tokens padded tokens, shuffled bucket order."""
    order = sorted(range(len(items)), key=lambda i: -len(items[i][0]))
    out, cur, longest = [], [], 0
    for i in order:
        n = padded_length(len(items[i][0]))
        if cur and max(longest, n) * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, n)
    if cur:
        out.append(cur)
    if shuffle:
        random.Random(seed).shuffle(out)
    return out


def step_loss(body, letter_rows, items, idx, pad, device, rel_w=None):
    """-> (loss, correct decisions, decisions, [relevance decisions, with a yes label, answered yes, yes label and answered yes]).
    rel_w = (weight of a yes label, weight of a no label) for the single-pass relevance decisions; None: every decision 1."""
    longest = padded_length(max(len(items[i][0]) for i in idx))     # a few fixed lengths: kernels compile once each
    k = max(items[i][1] for i in idx)
    ids = torch.full((len(idx), longest), pad, dtype=torch.long)
    attn = torch.zeros_like(ids)
    n = sum(len(items[i][2]) for i in idx)                          # decisions in this micro-batch
    target = torch.zeros((n, k))
    mask = torch.zeros((n, k), dtype=torch.bool)
    row, col, d = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long), 0
    weight, rel = torch.ones(n), torch.zeros(n, dtype=torch.bool)
    for j, i in enumerate(idx):
        t, c, at, vecs, typ = items[i]
        ids[j, :len(t)] = torch.tensor(t)
        attn[j, :len(t)] = 1
        for p, vec in zip(at, vecs):
            row[d], col[d] = j, p
            target[d, :c] = torch.tensor(vec)
            mask[d, :c] = True
            if typ == "relevance":
                rel[d] = True
                if rel_w is not None:
                    weight[d] = rel_w[0] * vec[0] + rel_w[1] * vec[1]
            d += 1
    ids, attn, target, mask, row, col = ids.to(device), attn.to(device), target.to(device), mask.to(device), row.to(device), col.to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        hidden = body(input_ids=ids, attention_mask=attn, use_cache=False, return_dict=True).last_hidden_state
    h = hidden[row, col].float()
    logits = (h @ letter_rows[:k].T).masked_fill(~mask, -torch.inf)
    logp = F.log_softmax(logits, -1).masked_fill(~mask, 0.0)
    loss = -(weight.to(device) * (target * logp).sum(-1)).mean()
    correct = (logits.argmax(-1) == target.argmax(-1)).float().sum().item()
    rel = rel.to(device); gold = rel & (target.argmax(-1) == 0); kept = rel & (logits.argmax(-1) == 0)      # option 0 is yes
    return loss, correct, n, [float(rel.sum()), float(gold.sum()), float(kept.sum()), float((gold & kept).sum())]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="StartLux-Decision directory to start from")
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-tokens", type=int, default=16384, help="padded tokens per micro-batch")
    ap.add_argument("--accum", type=int, default=4, help="micro-batches per optimizer step")
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-merge", action="store_true", help="only save the LoRA adapter")
    ap.add_argument("--eval-every", type=int, default=0, help="also evaluate a fixed dev sample every N optimizer steps (learning curve)")
    ap.add_argument("--eval-n", type=int, default=1000, help="rows in that fixed dev sample (the first N dev rows)")
    ap.add_argument("--rel-yes-weight", default="1", help="training-loss weight of the yes labels of the single-pass relevance decisions "
                    "relative to the no labels: a number, or 'balanced' = no labels / yes labels of the training file (see the top of this file)")
    a = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    import torch.distributed as dist
    world = int(os.environ.get("WORLD_SIZE", "1")); rank = int(os.environ.get("RANK", "0")); local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl"); torch.cuda.set_device(local)
    main_proc = rank == 0
    log = (lambda *x, **k: print(*x, **k)) if main_proc else (lambda *x, **k: None)
    torch.manual_seed(a.seed)
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    cfg = json.load(open(os.path.join(a.model, "decision_config.json")))
    tok = AutoTokenizer.from_pretrained(a.model)
    if J.check_tokenizer(tok) != cfg["letter_token_ids"]:
        raise ValueError("tokenizer letter ids differ from decision_config.json")
    train, skipped = load_items(a.train, tok, a.max_length)
    dev, _ = load_items(a.dev, tok, a.max_length) if a.dev else ([], 0)
    count = lambda items: f"{len(items)} prompts with {sum(len(x[2]) for x in items)} decisions ({sum(len(x[2]) > 1 for x in items)} single-pass relevance prompts)"
    log(f"training: {count(train)} ({skipped} skipped: too long or over 26 options); dev: {count(dev)}", flush=True)
    n_yes = math.fsum(v[0] for x in train if x[4] == "relevance" for v in x[3])
    n_rel = sum(len(x[3]) for x in train if x[4] == "relevance")
    ratio = (n_rel - n_yes) / n_yes if a.rel_yes_weight == "balanced" else float(a.rel_yes_weight)
    rel_w = None
    if ratio != 1.0:                                  # yes : no = ratio, scaled so that the relevance labels average 1
        scale = n_rel / (ratio * n_yes + (n_rel - n_yes))
        rel_w = (ratio * scale, scale)
    rel_info = {"relevance_labels": n_rel, "yes_labels": round(n_yes, 2), "yes_to_no_weight": round(ratio, 4),
                "weight_yes": round(rel_w[0], 4) if rel_w else 1.0, "weight_no": round(rel_w[1], 4) if rel_w else 1.0}
    log(json.dumps({"relevance_loss_weights": rel_info}), flush=True)

    model, body = load_model(a.model, device)
    head = model.get_output_embeddings().weight
    letter_rows = head.index_select(0, torch.tensor(cfg["letter_token_ids"], device=head.device)).detach().float()
    body.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})   # DDP-safe; same numerics
    body.enable_input_require_grads()
    body = get_peft_model(body, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules="all-linear"))
    if main_proc: body.print_trainable_parameters()
    peft_body = body
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        body = DDP(body, device_ids=[local], output_device=local)

    plan = batches(train, a.max_tokens, True, a.seed)
    total_steps = max(1, math.ceil(len(plan) * a.epochs / (a.accum * world)))
    params = [p for p in body.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    warm = max(1, int(a.warmup * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def evaluate(rows=None):
        rows = dev if rows is None else rows
        if not rows:
            return None
        body.eval()
        loss_sum, correct, n, r = 0.0, 0.0, 0, [0.0] * 4
        with torch.no_grad():
            for bi, idx in enumerate(batches(rows, a.max_tokens, False, 0)):
                if bi % world != rank: continue                          # each GPU scores its share of the dev set
                loss, c, d, rc = step_loss(peft_body, letter_rows, rows, idx, pad, device)      # unweighted, as in the earlier runs
                loss_sum += loss.item() * d
                correct += c
                n += d
                r = [x + y for x, y in zip(r, rc)]
        if world > 1:
            t = torch.tensor([loss_sum, correct, float(n)] + r, device=device); dist.all_reduce(t); loss_sum, correct, n, *r = t.tolist()
        body.train()
        out = {"dev_loss": round(loss_sum / n, 4), "dev_accuracy": round(correct / n, 4)}
        if r[0]:                                      # the relevance decisions at 0.5: how many passages are kept, and how many supporting ones
            out["relevance_at_0.5"] = {"labels": int(r[0]), "supporting": int(r[1]), "kept": int(r[2]), "supporting_kept": int(r[3]),
                                       "recall": round(r[3] / max(1.0, r[1]), 4), "precision": round(r[3] / max(1.0, r[2]), 4)}
        return out

    log(json.dumps({"optimizer_steps": total_steps, "micro_batches_per_epoch": len(plan), "before": evaluate()}), flush=True)
    body.train()
    step, micro, t0 = 0, 0, time.time()
    epoch = 0
    while step < total_steps:
        ep = batches(train, a.max_tokens, True, a.seed + epoch)
        ep = ep[: len(ep) - len(ep) % world]                     # every GPU gets the same number of micro-batches
        for bi, idx in enumerate(ep):
            if bi % world != rank: continue                      # micro-batches dealt round-robin to the GPUs
            sync = (micro + 1) % a.accum == 0
            ctx = body.no_sync() if (world > 1 and not sync) else __import__("contextlib").nullcontext()
            with ctx:
                loss, _, _, _ = step_loss(body, letter_rows, train, idx, pad, device, rel_w)
                (loss / a.accum).backward()
            micro += 1
            if micro % a.accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if a.eval_every and step % a.eval_every == 0 and step < total_steps:
                ev = evaluate(dev[: a.eval_n]); log(json.dumps({"step": step, "dev_sample": a.eval_n, **(ev or {})}), flush=True)
            if step % 10 == 0 or step == total_steps:
                log(json.dumps({"step": step, "loss": round(loss.item(), 4), "lr": sched.get_last_lr()[0],
                                  "elapsed_s": round(time.time() - t0)}), flush=True)
            if step >= total_steps:
                break
        epoch += 1
        if step < total_steps:
            ev = evaluate(); log(json.dumps({"epoch": epoch, **(ev or {})}), flush=True)
    ev = evaluate()
    log(json.dumps({"done": {"optimizer_steps": step, "elapsed_s": round(time.time() - t0), **(ev or {})}}), flush=True)
    if world > 1:
        dist.barrier()
    if not main_proc:
        dist.destroy_process_group(); return
    body = peft_body
    os.makedirs(a.out, exist_ok=True)
    json.dump(rel_info, open(os.path.join(a.out, "rel_weights.json"), "w"), indent=1)      # calibrate_sp.py --rel-weights reads it
    body.save_pretrained(os.path.join(a.out, "adapter"))
    if a.no_merge:
        return
    body.merge_and_unload()                                 # merges the LoRA weights into the decoder in place
    merged = os.path.join(a.out, "merged")
    model.save_pretrained(merged, safe_serialization=True)
    tok.save_pretrained(merged)
    for f in os.listdir(a.model):                           # processor configs and the StartLux-Decision config travel along
        if f.endswith(".json") and not os.path.exists(os.path.join(merged, f)):
            shutil.copy(os.path.join(a.model, f), merged)
    if world > 1:
        dist.destroy_process_group()
    print("merged model written to", merged, "- fit its temperatures with finetune/calibrate.py", flush=True)


if __name__ == "__main__":
    main()
