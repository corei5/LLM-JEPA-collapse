"""edits.py - counterfactual edits of an answer for the equivariance term (equivariance experiments).

Each edit changes what the answer means in one known way, so the embedding must move by that edit's action:
  direction    : a regex "starting with X", (X)(.*), becomes "ending with X", (.*)(X), and back
  negation     : ~(...) is added around the whole regex, or removed when it is there
  number       : a repetition count {n,} or {n} becomes {n+1,} / {n-1,} (delta = the change, used by the shift action)
  substitution : one key term is swapped for another of its kind: dog <-> truck, ring <-> lake, [A-Z] <-> [a-z],
                 [0-9] <-> [AEIOUaeiou]
GSM8K answers only get number edits (the final "#### N" changes). Every edit returns (kind, edited_text, delta); an
answer gets only the edits that apply to it, and an edit never returns the unchanged text.
"""
import random
import re

KINDS = ("direction", "negation", "number", "substitution")
KIND_ID = {k: i for i, k in enumerate(KINDS)}
SWAPS = [("dog", "truck"), ("ring", "lake"), ("[A-Z]", "[a-z]"), ("[0-9]", "[AEIOUaeiou]")]
QUANT = re.compile(r"\{(\d+)(,?)\}")


def _balanced(s):
    depth = 0
    for i, c in enumerate(s):
        depth += c == "("
        depth -= c == ")"
        if depth < 0:
            return False
    return depth == 0


def _strip_outer(s):
    """'(X)' -> 'X' when the outer parentheses enclose the whole string, else None."""
    if s.startswith("(") and s.endswith(")") and _balanced(s[1:-1]):
        return s[1:-1]
    return None


def regex_edits(ans):
    out = []
    # direction: the whole regex is (X)(.*) or (.*)(X)
    if ans.endswith("(.*)") and _strip_outer(ans[:-4]) is not None:
        out.append(("direction", "(.*)" + ans[:-4], 0.0))
    elif ans.startswith("(.*)") and _strip_outer(ans[4:]) is not None:
        out.append(("direction", ans[4:] + "(.*)", 0.0))
    # negation of the whole regex
    inner = _strip_outer(ans[1:]) if ans.startswith("~") else None
    out.append(("negation", inner, 0.0) if inner is not None else ("negation", "~(" + ans + ")", 0.0))
    # number: the first repetition count
    m = QUANT.search(ans)
    if m:
        n = int(m.group(1))
        new = n + 1 if n < 7 else n - 1
        out.append(("number", ans[:m.start()] + "{" + str(new) + m.group(2) + "}" + ans[m.end():], float(new - n)))
    # substitution: the first key term found
    for a, b in SWAPS:
        for x, y in ((a, b), (b, a)):
            if x in ans:
                out.append(("substitution", ans.replace(x, y, 1), 0.0))
                break
        else:
            continue
        break
    return [e for e in out if e[1] != ans]


def gsm8k_edits(ans):
    m = re.search(r"####\s*(-?[\d,]+)\s*$", ans)
    if not m:
        return []
    n = int(m.group(1).replace(",", ""))
    return [("number", ans[:m.start()] + f"#### {n + 1}", 1.0)]


def edits_for(task, ans):
    if task == "regex":
        return regex_edits(ans)
    if task == "gsm8k":
        return gsm8k_edits(ans)
    return []


def task_of(path):
    """The edit grammar for a dataset file: Synth and Turk (NL-RX) are regexes, GSM8K has final numbers."""
    name = path.lower()
    if "synth" in name or "turk" in name:
        return "regex"
    if "gsm8k" in name:
        return "gsm8k"
    return "none"


def choose(edits, kinds, rng):
    """One edit among those whose kind is allowed (kinds = None: all), or None."""
    pool = [e for e in edits if kinds is None or e[0] in kinds]
    return rng.choice(pool) if pool else None


if __name__ == "__main__":
    import json
    import sys
    rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
    task = task_of(sys.argv[1])
    counts = {k: 0 for k in KINDS}
    for r in rows:
        for k, _, _ in edits_for(task, r["messages"][2]["content"]):
            counts[k] += 1
    print(task, len(rows), "answers; answers with an edit of each kind:", counts)
    rng = random.Random(0)
    for r in rng.sample(rows, 5):
        a = r["messages"][2]["content"]
        for k, e, d in edits_for(task, a):
            print(f"{k:12s} {a}  ->  {e}" + (f"  (delta {d:+g})" if d else ""))
