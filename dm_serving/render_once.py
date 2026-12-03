"""Tokenise the evidence once per request instead of once per question.

Every question of a request renders the same chat prompt up to "\n\nQuestion: ", so that beginning is tokenised once
and kept (the last few beginnings), and each question tokenises only its own ending.  The cut sits right after a
blank line, where the tokenizer splits anyway; verify_on() checks that the result equals tokenising the whole prompt.
install(J) replaces jevfmt.render_ids in this process; the StartLux package itself is not edited.
CUTS: the strings a per-question ending can start with; the header layout (layout_header.py) adds its own."""
from collections import OrderedDict

CUTS = ["\n\nQuestion: "]
_cache, _KEEP = OrderedDict(), 8


def install(J):
    def render_ids(row, tokenizer, order=None, max_length=12288):
        msgs, order = J.messages(row, order)
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        at = max(text.rfind(c) for c in CUTS)
        if at < 0:
            ids = tokenizer.encode(text, add_special_tokens=False)
        else:
            head = text[:at + 2]                                  # up to and including the blank line
            key = (id(tokenizer), head)
            if key in _cache:
                _cache.move_to_end(key)
            else:
                _cache[key] = tokenizer.encode(head, add_special_tokens=False)
                while len(_cache) > _KEEP:
                    _cache.popitem(last=False)
            ids = _cache[key] + tokenizer.encode(text[at + 2:], add_special_tokens=False)
        if len(ids) > max_length:
            raise ValueError(f"length {len(ids)} > {max_length}")
        return ids, order
    J.render_ids = render_ids
