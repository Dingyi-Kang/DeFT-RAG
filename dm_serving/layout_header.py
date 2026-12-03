"""Header layout for the decision model's relevance and sufficiency rows (draft of 2026-11-14; needs a model fine-tuned on it).

Today each decision of a request is rendered as  Evidence / "Question: <instruction naming `p3`>" / Options, so the
instruction and the two option lines (about 107 tokens) are read again for each of the 10 passages.  Under the header
layout the instructions and options of both kinds of decision come first, the same text in every request, then the
evidence, and each decision adds only one line that names it:

    <HEADER>

    Evidence:
    {"question": ..., "p1": ..., ..., "p10": ...}

    Decision: relevance of `p3`          (or:  Decision: sufficiency)

The wording is today's, word for word; only "`p3`" in the instruction and options becomes "the passage named at the
end" / "The passage".  Rows are recognised by their exact text (the loop's _rel_yn(i) and SUFFICIENT, which are also the
wording of the fine-tuning data), so the loop, the fine-tuning data and the test sets stay as they are; every other
row (depth, gap check, anything else) keeps today's layout.

install(J) replaces jevfmt.messages in this process; the StartLux package itself is not edited.  Everything that renders
a prompt goes through jevfmt.messages (training, calibration, decision tests, the server), so one install per process
is enough: dm_serving/with_layout.py does it for scripts, server_fast.py does it itself (DM_LAYOUT=header)."""
import re

REL_INS = ("Is `p{i}` needed to answer `question`: does it state part of the answer, or a linking fact the reasoning must pass through "
           "(e.g., identifying an entity the question refers to only by description)?")
REL_YES = "`p{i}` states part of the answer, or a linking fact needed to reach it."
REL_NO = "`p{i}` is not needed to answer `question`: it is unrelated or only loosely related."
SUF_INS = ("Do the passages `p1` through `p10` together contain all the facts needed to answer `question` -- whether stated outright or "
           "derivable by combining facts across them?")
SUF_YES = "Every fact needed is present across the passages; the answer is stated or derivable by connecting them."
SUF_NO = "At least one fact needed to answer is missing and would have to be found elsewhere."

REL_HEAD = ("Relevance of one passage: is the passage named at the end needed to answer `question`: does it state part of the answer, or a linking fact "
            "the reasoning must pass through (e.g., identifying an entity the question refers to only by description)?\n"
            "A) yes: The passage states part of the answer, or a linking fact needed to reach it.\n"
            "B) no: The passage is not needed to answer `question`: it is unrelated or only loosely related.")
SUF_HEAD = ("Sufficiency of all passages: do the passages `p1` through `p10` together contain all the facts needed to answer `question` -- whether "
            "stated outright or derivable by combining facts across them?\n"
            "A) yes: Every fact needed is present across the passages; the answer is stated or derivable by connecting them.\n"
            "B) no: At least one fact needed to answer is missing and would have to be found elsewhere.")
HEADER = "Two kinds of decision are made about the evidence below. The line after the evidence names the one to make.\n\n" + REL_HEAD + "\n\n" + SUF_HEAD
CUT = "\n\nDecision: "
_REL = re.compile(r"Is `p(\d+)` needed to answer `question`: ")


def decision(row, order=None):
    """The line that names the decision, or None if the row is not one of the two kinds (it then keeps today's layout)."""
    if row.get("type") != "noul" or [o["id"] for o in row["options"]] != ["true", "false"] or order not in (None, ["true", "false"]):
        return None
    ins, (yes, no) = row["instructions"].strip(), (o.get("criterion") for o in row["options"])
    if (ins, yes, no) == (SUF_INS, SUF_YES, SUF_NO):
        return "sufficiency"
    m = _REL.match(ins)
    if m and (ins, yes, no) == tuple(t.format(i=m.group(1)) for t in (REL_INS, REL_YES, REL_NO)):
        return f"relevance of `p{m.group(1)}`"
    return None


def install(J):
    if getattr(J, "LAYOUT", None) == "header":
        return
    today = J.messages

    def messages(row, order=None):
        d = decision(row, order)
        if d is None:
            return today(row, order)
        J.validate(row)
        state = row["state"] if row["state"].strip() else "(none)"
        content = HEADER + "\n\nEvidence:\n" + state + CUT + d
        return [{"role": "system", "content": J.SYSTEM}, {"role": "user", "content": content}], ["true", "false"]
    J.messages = messages
    J.LAYOUT = "header"
