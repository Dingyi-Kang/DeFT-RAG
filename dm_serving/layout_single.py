"""Single-pass relevance on the server (--layout single; needs a model fine-tuned on that format, decision_model/finetune_sp.py).

The loop is unchanged: it still sends rel1..relK (and, at the gate, `sufficient`) and reads the same answers.  Here,
when a request's relevance questions are today's relevance question, word for word, for every passage p1..pK of the
state, they are answered from ONE prompt (single_pass.py, the format the model was fine-tuned and
tested on):

    sub-question request (rel1..relK only)      one pass over the single-pass prompt
    gate request (rel1..relK + sufficient)      two prompts that share the evidence: the single-pass relevance prompt
                                                and today's sufficiency prompt, unchanged
    anything else (depth, a partial relevance   today's path, untouched
    list, another wording, images)

Answers have today's shape ({"type": "noul", "noul": P(yes)}) and use the model's yes/no temperature, as the engine does.
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import single_pass as SP


def install(engine):
    """Wrap engine.decide (StartLuxDecision) as described above."""
    import torch
    plain = engine.decide

    def p_yes(z):                                 # letter logits (yes, no) -> P(yes)
        return torch.softmax(z.detach().float() / engine.temperature.get("noul", 1.0), -1)[..., 0]

    def decide(state, questions, images=None):
        rel = {} if images else SP.relevance_keys(questions)
        rest = {k: q for k, q in questions.items() if k not in rel}
        gate = len(rest) == 1 and next(iter(rest.values())).get("type") == "noul"
        try:
            whole = bool(rel) and sorted(rel.values()) == list(range(1, SP.passages(state) + 1))
        except (ValueError, TypeError):
            whole = False
        if not whole or (rest and not gate):
            return plain(state, questions, images=images)
        count, answers = [], {}                   # count: the lengths of the prompts read
        if gate:
            (key, q), = rest.items()
            z, z_other = SP.gate_logits(engine, state, q, count=count)
            answers[key] = {"type": "noul", "noul": float(p_yes(z_other))}
        else:
            z = SP.logits(engine, state, count=count)
        p = p_yes(z).tolist()
        for key, i in rel.items():
            answers[key] = {"type": "noul", "noul": p[i - 1]}
        return answers, {"input_tokens": sum(count), "output_tokens": 0}

    engine.decide = decide


def warm(engine):
    """One sub-question request and one gate request at start-up (on the thread that runs the model), so the first
    question of a run does not wait for kernels to compile."""
    from layout_header import REL_INS, REL_YES, REL_NO
    state = {"question": "Which passage names the river?", **{f"p{i}": " ".join(["river"] * 150) for i in range(1, 11)}}
    rel = {f"rel{i}": {"type": "noul", "instructions": REL_INS.format(i=i),
                       "criteria": {"true": REL_YES.format(i=i), "false": REL_NO.format(i=i)}} for i in range(1, 11)}
    engine.decide(state, rel)
    engine.decide(state, {**rel, "sufficient": {"type": "noul", "instructions": "Do the passages name the river?"}})
