"""Step 10 (RQ3): extra text checks the LoRA was NEVER trained to pass. No GPU.

The LoRA training filter only checked: landmarks named, camera words, left/right, guessing
words, valid JSON. These checks look at other things, so a better score here is not
"learning the filter":

  numbers    every distance (m) or head-count in the directions matches the planner's facts
             (distance within 30% or 2 m of a step or the total; people within 30% or 3 of
             the route or direct-line count)
  order      landmarks are mentioned in the same order the route passes them
  warnings   when the planner raised a warning, the directions mention it
  variety    how much the same sentence is reused across answers (the pilot LoRA copied a
             stock phrase in 99% of answers)

Run:  python nav/s9_text_checks.py              (compares C, H, H_lora)
Out:  printed table + results/nav/text_checks.csv
C is code-generated text and is shown only as a reference: it gets numbers and order right
by construction.
"""
import csv, json, os, re
from collections import Counter
import numpy as np
import nav_config as C
import prompts as Pr

SYSTEMS = ["C", "H", "H_lora"]
DIST = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*(?:m\b|metres?\b|meters?\b)")
PEOPLE = re.compile(r"(\d+)\s+(?:people|persons|pedestrians)")
WARN_WORDS = {  # warning type -> words that show the directions passed it on
    "crowded": ["crowd", "busy", "slow", "packed", "careful", "dense"],
    "stairs": ["stair", "step", "escalator"],
    "narrow": ["narrow", "tight", "squeeze", "gap"],
    "guess": ["best guess", "no clear", "uncertain", "may not"],
}


def warn_type(w):
    w = w.lower()
    if "crowded" in w: return "crowded"
    if "no route without" in w: return "stairs"
    if "narrower" in w: return "narrow"
    return "guess"


def near(x, targets, rel, ab):
    return any(abs(x - t) <= max(ab, rel * t) for t in targets)


def check(ans, facts):
    t = Pr.answer_text(ans).lower()
    out = {"answered": bool(t)}
    if not t:
        return out
    # numbers
    lens = [s["length_m"] for s in facts["steps"]] + [facts["length_m"]]
    ppl = [facts["people_near_route"], facts["people_near_direct"]]
    nums = [(float(m), near(float(m), lens, 0.3, 2.0)) for m in DIST.findall(t)]
    nums += [(float(m), near(float(m), ppl, 0.3, 3.0)) for m in PEOPLE.findall(t)]
    out["n_numbers"] = len(nums)
    out["n_wrong_numbers"] = sum(not ok for _, ok in nums)
    # order: first mention position of each planner landmark vs its first step
    first_step = {}
    for i, s in enumerate(facts["steps"]):
        if s["landmark"] and s["landmark"] not in first_step:
            first_step[s["landmark"]] = i
    pos = {lm: t.find(lm) for lm in first_step if lm in t}
    if len(pos) >= 2:
        by_text = sorted(pos, key=pos.get)
        by_route = sorted(pos, key=first_step.get)
        out["order_ok"] = by_text == by_route
    # warnings
    types = {warn_type(w) for w in facts["warnings"]}
    if types:
        out["warnings_total"] = len(types)
        out["warnings_passed_on"] = sum(any(k in t for k in WARN_WORDS[ty]) for ty in types)
    return out


def sentences(ans, facts):
    """Sentences with numbers and landmark names masked, to spot reused phrasing."""
    t = Pr.answer_text(ans).lower()
    for lm in sorted({s["landmark"] for s in facts["steps"] if s["landmark"]}, key=len, reverse=True):
        t = t.replace(lm, "<lm>")
    t = re.sub(r"\d+(\.\d+)?", "<n>", t)
    return [s.strip() for s in re.split(r"[.!?;]", t) if len(s.split()) >= 4]


rows, table = [], []
for sys_ in SYSTEMS:
    p = f"{C.RUNS_DIR}/{sys_}_shb.jsonl"
    if not os.path.exists(p):
        print(f"(skipping {sys_}: no {p})"); continue
    recs = [json.loads(l) for l in open(p)]
    res = []
    for r in recs:
        if r.get("facts") is None:
            continue
        c = check(r.get("answer"), r["facts"])
        c.update(id=r["id"], system=sys_)
        res.append(c); rows.append(c)
    ans = [c for c in res if c["answered"]]
    with_num = [c for c in ans if c.get("n_numbers")]
    n_nums = sum(c.get("n_numbers", 0) for c in ans)
    ordered = [c["order_ok"] for c in ans if "order_ok" in c]
    wt = sum(c.get("warnings_total", 0) for c in ans)
    wp = sum(c.get("warnings_passed_on", 0) for c in ans)
    sents = Counter(s for r in recs if r.get("facts") for s in set(sentences(r.get("answer"), r["facts"])))
    top, top_n = (sents.most_common(1)[0] if sents else ("-", 0))
    table.append(dict(
        system=sys_, answered=f"{len(ans) / max(len(res), 1):.1%}",
        uses_numbers=f"{len(with_num) / max(len(ans), 1):.1%}",
        numbers_correct=f"{1 - sum(c['n_wrong_numbers'] for c in ans) / n_nums:.1%}" if n_nums else "-",
        answers_with_wrong_number=f"{np.mean([c.get('n_wrong_numbers', 0) > 0 for c in ans]):.1%}" if ans else "-",
        landmark_order_ok=f"{np.mean(ordered):.1%} (n={len(ordered)})" if ordered else "-",
        warnings_passed_on=f"{wp / wt:.1%} (n={wt})" if wt else "-",
        top_sentence_share=f"{top_n / max(len(ans), 1):.1%}",
        top_sentence=top[:70]))

cols = ["system", "answered", "uses_numbers", "numbers_correct", "answers_with_wrong_number",
        "landmark_order_ok", "warnings_passed_on", "top_sentence_share"]
w = [8, 10, 13, 16, 26, 22, 22, 19]
print("".join(f"{c:<{n}}" for c, n in zip(cols, w)))
print("-" * sum(w))
for t in table:
    print("".join(f"{t[c]:<{n}}" for c, n in zip(cols, w)))
print("\nMost reused sentence per system (numbers -> <n>, landmarks -> <lm>):")
for t in table:
    print(f"  {t['system']:<7} {t['top_sentence_share']:>6}  \"{t['top_sentence']}\"")

keys = sorted({k for r in rows for k in r})
with open(f"{C.OUT}/text_checks.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
print(f"\nPer-answer results: {C.OUT}/text_checks.csv")
