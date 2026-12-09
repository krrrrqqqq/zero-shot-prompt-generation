"""Task specifications: label space, answer parser, item family, the task
description shown to the generator, and the hand-written baseline instruction.

The generator only ever sees `description` (no demonstrations, no inputs,
no labels). The manual instruction is fixed here before any result is seen.
"""
import re

NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}

_STRIP = re.compile(r"^[\s\"'`*]*(?:final answer|answer)?\s*[:\-]?\s*", re.I)


def _clean(text):
    t = _STRIP.sub("", text.strip())
    return t.strip().strip(".!\"'`* ").strip()


def _parse_binary(text, labels):
    """Return (strict, lenient). strict: the whole cleaned reply is a label.
    lenient: the first label that occurs as a whole word anywhere."""
    lower = {l.lower(): l for l in labels}
    c = _clean(text).lower()
    strict = lower.get(c)
    m = re.search(r"\b(" + "|".join(lower) + r")\b", text, re.I)
    lenient = lower[m.group(1).lower()] if m else None
    return strict, lenient


def _parse_number(text):
    c = _clean(text).lower()
    strict = None
    if re.fullmatch(r"\d+", c):
        strict = str(int(c))
    elif c in NUM_WORDS:
        strict = str(NUM_WORDS[c])
    pat = r"\b(\d+|" + "|".join(NUM_WORDS) + r")\b"
    m = re.search(pat, text.lower())
    lenient = None
    if m:
        g = m.group(1)
        lenient = str(int(g)) if g.isdigit() else str(NUM_WORDS[g])
    return strict, lenient


TASKS = {
    "boolean_expressions": {
        "labels": ["True", "False"],
        "parse": lambda t: _parse_binary(t, ["True", "False"]),
        "normalize_target": lambda y: y.strip(),
        "family": lambda x: "ops<=3" if len(re.findall(r"\b(and|or|not)\b", x)) <= 3 else "ops>3",
        "description": (
            "Each input is a Boolean expression built from the constants True and False, "
            "the operators not, and, or, and parentheses, followed by the word 'is'. "
            "The correct output is the truth value of the expression: True or False."
        ),
        "manual": (
            "Evaluate the Boolean expression. Apply 'not' first, then 'and', then 'or', "
            "and respect parentheses. Reply with only True or False."
        ),
    },
    "navigate": {
        "labels": ["Yes", "No"],
        "parse": lambda t: _parse_binary(t, ["Yes", "No"]),
        "normalize_target": lambda y: y.strip(),
        "family": lambda x: "always_forward" if "always face forward" in x.lower() else "with_turns",
        "description": (
            "Each input is a list of movement instructions (steps forward, backward, left or right, "
            "and turns), and asks whether following them returns you to the starting point. "
            "The correct output is Yes or No."
        ),
        "manual": (
            "Track your position on a grid while following the instructions in order, "
            "keeping track of which way you are facing. If you end where you started, "
            "answer Yes; otherwise answer No. Reply with only Yes or No."
        ),
    },
    "object_counting": {
        "labels": None,
        "parse": _parse_number,
        "normalize_target": lambda y: str(int(y.strip())) if y.strip().isdigit() else str(NUM_WORDS[y.strip().lower()]),
        "family": lambda x: (re.search(r"how many ([a-z ]+?)\s+do i have", x.lower()) or [None, "other"])[1],
        "description": (
            "Each input lists items that a person has (sometimes with quantities, e.g. 'two apples') "
            "and asks how many items of a given category (e.g. fruits, animals, vegetables, "
            "musical instruments, objects) they have. The correct output is a single integer."
        ),
        "manual": (
            "Read the list, keep only the items that belong to the category asked about, "
            "and add up their quantities (an item without a number counts as one). "
            "Reply with only the final number in digits."
        ),
    },
}


def build_user_message(instruction, x):
    """Fixed wrapper shared by every condition: only the instruction varies."""
    return f"{instruction.strip()}\n\nQuestion: {x.strip()}\nAnswer:"
