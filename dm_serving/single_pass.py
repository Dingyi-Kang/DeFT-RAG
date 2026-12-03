"""Single-pass relevance (test of 2026-11-14): every relevance decision of a request from ONE prompt, in ONE pass.

Today a request with 10 passages is 10 prompts (Evidence / "Question: Is `p3` needed ..." / Options), one per passage:
the evidence is read once and kept, then a second pass reads the 10 endings.  Here the relevance instruction and its
two options come once, without naming a passage, and the reply side of the prompt lists the passage names:

    system   Apply the criterion to the evidence. Choose exactly one listed option. Answer with its letter only.
    user     Evidence:
             {"question": ..., "p1": ..., ..., "p10": ...}

             Question: For each of the passages `p1` through `p10`: is it needed to answer `question`: does it state
             part of the answer, or a linking fact the reasoning must pass through (e.g., identifying an entity the
             question refers to only by description)?
             Options:
             A) yes: The passage states part of the answer, or a linking fact needed to reach it.
             B) no: The passage is not needed to answer `question`: it is unrelated or only loosely related.
    reply    <think>\n\n</think>\n\np1:\np2:\np3:\np4:\np5:\np6:\np7:\np8:\np9:\np10:

The decision about passage i is read at the ":" after "p{i}" (yes = letter A, no = letter B, the same rows of the output
head as today).  No letter is ever written into the list, so a position sees the names before it and none of the other
decisions, as today's 10 separate prompts do; one pass over the prompt gives all 10.  The wording is today's, word for
word; only "`p3`" becomes "the passage" and the opening "For each of the passages `p1` through `p10`:" is new.

The base model has never seen this format, so it needs a fine-tuning (decision_model/finetune_sp.py).  Relevance questions are recognised
by their exact text (as dm_serving/layout_header.py does); every other decision keeps today's prompt."""
import json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layout_header import REL_INS, REL_YES, REL_NO      # today's relevance wording

INS = ("For each of the passages `p1` through `p{n}`: is it needed to answer `question`: does it state part of the answer, or a linking fact "
       "the reasoning must pass through (e.g., identifying an entity the question refers to only by description)?")
YES = "The passage states part of the answer, or a linking fact needed to reach it."
NO = "The passage is not needed to answer `question`: it is unrelated or only loosely related."
_REL = re.compile(r"Is `p(\d+)` needed to answer `question`: ")


def passages(state):
    """Number of passages p1..pn in a request's state (an object with the keys question, p1, ..., pn)."""
    state = json.loads(state) if isinstance(state, str) else state
    n = sum(1 for k in state if re.fullmatch(r"p\d+", k))
    if n == 0 or any(f"p{i}" not in state for i in range(1, n + 1)):
        raise ValueError("state does not hold the passages p1..pn")
    return n


def relevance_keys(questions):
    """{key: passage number} for the questions of a request that are today's relevance question, word for word."""
    out = {}
    for key, q in questions.items():
        ins, crit = (q.get("instructions") or "").strip(), q.get("criteria") or {}
        m = _REL.match(ins)
        if m and q.get("type") in ("noul", "bool") and (ins, crit.get("true"), crit.get("false")) == tuple(t.format(i=m.group(1)) for t in (REL_INS, REL_YES, REL_NO)):
            out[key] = int(m.group(1))
    return out


def render(J, state, tok, max_length=12288):
    """-> (prompt tokens, {passage number: position of its ":"}).  J: the package's jevfmt module."""
    n = passages(state)
    row = J.from_systemone(state, {"type": "noul", "instructions": INS.format(n=n), "criteria": {"true": YES, "false": NO}}, qid="rel")
    ids, order = J.render_ids(row, tok, ["true", "false"], max_length=max_length)        # today's prompt up to the reply
    if order != ["true", "false"]:
        raise ValueError("option order")
    tail = tok.encode("\n".join(f"p{i}:" for i in range(1, n + 1)), add_special_tokens=False)
    colon = tok.encode(":", add_special_tokens=False)
    if len(colon) != 1 or tail.count(colon[0]) != n:
        raise ValueError("the passage list does not split into one ':' token per passage")
    at, k = {}, 0
    for j, t in enumerate(tail):
        if t == colon[0]:
            k += 1
            at[k] = len(ids) + j
    ids = ids + tail
    if len(ids) > max_length:
        raise ValueError(f"length {len(ids)} > {max_length}")
    return ids, at


def logits(m, state, count=None):
    """Engine m (StartLuxDecision) -> letter logits [n passages, 2] (yes, no) from one pass over the single-pass prompt.
    count: a list that receives the prompt's length in tokens."""
    import torch
    from startlux_decision import jevfmt as J
    ids, at = render(J, state, m.tok, m.max_length)
    if count is not None:
        count.append(len(ids))
    with torch.inference_mode(), torch.autocast(m.device.type, dtype=torch.bfloat16), m._causal():
        hidden = m.body(input_ids=torch.tensor([ids], device=m.device), use_cache=False, return_dict=True).last_hidden_state
    return (hidden[0, [at[i] for i in sorted(at)]].float() @ m.letter_rows[:2].T).cpu()


def relevance(m, state):
    """-> P(yes) per passage, with the model's yes/no temperature as the engine applies it."""
    import torch
    return torch.softmax(logits(m, state) / m.temperature.get("noul", 1.0), -1)[:, 0].tolist()


def shared_hidden(m, rows, c, step=16):
    """As the engine's _shared_logits (the first c tokens of the prompts once, then every prompt's remaining tokens on
    top of them, in one right-padded pass), but returns the hidden states of the endings [rows, ending length], so
    that several positions of one prompt can be read.  Position p of a prompt is ending position p - c."""
    import torch
    import startlux_decision.model as M
    from transformers import DynamicCache
    from transformers.cache_utils import LinearAttentionLayer
    SharedKV = M._shared_kv_layer()
    try:
        with torch.no_grad(), torch.autocast(m.device.type, dtype=torch.bfloat16), m._causal():
            shared = DynamicCache(config=m.body.config)
            for i, layer in enumerate(shared.layers):
                if not isinstance(layer, LinearAttentionLayer):
                    shared.layers[i] = SharedKV(c)
            ids = torch.tensor([rows[0][:c]])
            for start in range(0, c, m.prefill_chunk):
                m._forward(ids[:, start:start + m.prefill_chunk], [rows[0]], start, past_key_values=shared, use_cache=True)
            M._SHARED.kv = {}
            for i, layer in enumerate(shared.layers):
                if isinstance(layer, SharedKV):
                    layer.frozen = True
                    M._SHARED.kv[i] = (layer.keys[:, :, :layer.end], layer.values[:, :, :layer.end])
            n = -(-max(len(t) - c for t in rows) // step) * step
            ids = torch.full((len(rows), n), m.pad, dtype=torch.long)
            for j, t in enumerate(rows):
                ids[j, :len(t) - c] = torch.tensor(t[c:])
            return m._forward(ids, rows, c, past_key_values=m._rows_cache(shared, len(rows)), use_cache=True).last_hidden_state
    finally:
        M._SHARED.kv = None


def gate_logits(m, state, sufficient, count=None):
    """A gate request (10 relevance decisions + sufficiency) as two prompts that share the evidence: the single-pass
    relevance prompt and today's sufficiency prompt, unchanged.  -> (relevance logits [n, 2], sufficiency logits [2])."""
    import startlux_decision.model as M
    from startlux_decision import jevfmt as J
    ids, at = render(J, state, m.tok, m.max_length)
    suf = J.render_ids(J.from_systemone(state, sufficient, qid="sufficient"), m.tok, ["true", "false"], max_length=m.max_length)[0]
    if count is not None:
        count.extend([len(ids), len(suf)])
    c = min(M._common_length(ids, suf), len(ids) - 1, len(suf) - 1)
    h = shared_hidden(m, [ids, suf], c)
    rows = m.letter_rows[:2].T
    return (h[0, [at[i] - c for i in sorted(at)]].float() @ rows).cpu(), (h[1, len(suf) - c - 1].float() @ rows).cpu()
