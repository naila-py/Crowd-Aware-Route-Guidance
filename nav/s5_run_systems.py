"""Step 5 (and 8): run every system on the test tasks.

  C        no AI: keyword parser + planner + fixed-sentence directions
  A        Qwen-3B alone: sees the photo with S/G marked, must draw the path itself
  B        Qwen-3B + crowd counts (6x8 grid from DM-Count), must still draw the path itself
  H        hybrid: Qwen parses the request -> planner -> Qwen writes landmark directions
  H_lora   H with the LoRA from s7_lora_train_v2.py
  parse    request-parser accuracy on the hand-written PARSE_EVAL set (Qwen vs keyword rules)

Output: results/nav/runs/<SYSTEM>_shb.jsonl (one line per task; resumes if stopped)
Run:    python nav/s5_run_systems.py --system C                 (CPU, ~3 min)
        python nav/s5_run_systems.py --system H --gpu 0 --limit 5   (try 5 first)
        python nav/s5_run_systems.py --system H --gpu 0             (~1 h, use tmux)
⚠️ If you change a prompt, delete that system's .jsonl first.
"""
import argparse, json, os, sys, time
import nav_config as C

ap = argparse.ArgumentParser()
ap.add_argument("--system", required=True, choices=["C", "A", "B", "H", "H_lora", "parse"])
ap.add_argument("--gpu", default="0")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--lora", default=C.LORA_OUT)
args = ap.parse_args()
if args.system != "C":
    C.set_gpu(args.gpu)

import numpy as np
from PIL import Image
import nav, prompts as Pr

qwen = None
if args.system != "C":
    from qwen_utils import Qwen
    qwen = Qwen(C.QWEN_3B, lora=args.lora if args.system == "H_lora" else None)

# ------------------------------------------------------------------ request-parser accuracy
if args.system == "parse":
    rows, t0 = [], time.time()
    for text, true in C.PARSE_EVAL:
        raw = qwen.ask_text(Pr.prompt_parse(text))
        prof, goal, src = Pr.validate_parse(Pr.parse_json(raw), text)
        rows.append(dict(request=text, true=true, qwen=prof, qwen_source=src, rules=Pr.parse_request_rules(text), raw=raw))
    os.makedirs(C.RUNS_DIR, exist_ok=True)
    with open(f"{C.RUNS_DIR}/parse_eval.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    acc_q = np.mean([r["qwen"] == r["true"] for r in rows]); acc_r = np.mean([r["rules"] == r["true"] for r in rows])
    print(f"Profile accuracy on {len(rows)} requests: Qwen {acc_q:.1%} | keyword rules {acc_r:.1%}")
    for r in rows:
        if r["qwen"] != r["true"] or r["rules"] != r["true"]:
            print(f"  true={r['true']:<17} qwen={r['qwen']:<17} rules={r['rules']:<17} {r['request']}")
    sys.exit()

# ------------------------------------------------------------------ navigation tasks
tasks = json.load(open(C.PAIRS_JSON.format(split="test")))
os.makedirs(C.RUNS_DIR, exist_ok=True)
out_path = f"{C.RUNS_DIR}/{args.system}_shb.jsonl"
done = set()
if os.path.exists(out_path):
    done = {json.loads(l)["id"] for l in open(out_path)}
todo = [t for t in tasks if t["id"] not in done][: args.limit]
print(f"{args.system}: {len(done)} done, running {len(todo)}", flush=True)

ov_dir = f"{C.OVERLAY_DIR}/test"
os.makedirs(ov_dir, exist_ok=True)
scenes = {}


def get_scene(name):
    if name not in scenes:
        scenes.clear()                      # tasks are grouped by image; keep one in memory
        scenes[name] = nav.load_scene("test", name)
    return scenes[name]


t0 = time.time()
with open(out_path, "a") as f:
    for i, t in enumerate(todo, 1):
        sc = get_scene(t["image"])
        img = Image.open(sc.image).convert("RGB")
        rec = dict(id=t["id"], image=t["image"], system=args.system, profile_true=t["profile"], request=t["request"])
        s, g = t["start"], t["goal"]

        if args.system in ("C", "H", "H_lora"):
            if args.system == "C":
                prof, src, praw = Pr.parse_request_rules(t["request"]), "rules", None
            else:
                praw = qwen.ask_text(Pr.prompt_parse(t["request"]))
                prof, _, src = Pr.validate_parse(Pr.parse_json(praw), t["request"])
            planned = nav.plan(sc, prof, s, g)
            facts = nav.describe(sc, prof, planned, s, g)
            rec.update(profile_used=prof, parse_source=src, parse_raw=praw, path=planned["path"],
                       relaxed=planned["relaxed"], facts=facts)
            if args.system == "C":
                rec.update(raw=None, answer=nav.template_answer(facts))
            else:
                ov = f"{ov_dir}/{t['id']}.png"
                if not os.path.exists(ov):
                    nav.draw_route(img, planned["path"], s, g).save(ov)
                raw = qwen.ask(ov, Pr.prompt_hybrid(t["request"], facts))
                rec.update(raw=raw, answer=Pr.parse_json(raw))

        else:  # A, B: the model must draw the path
            marked = nav.draw_markers(img, s, g)
            vw = qwen.view_size(marked)
            sxy = (vw[0] / sc.W, vw[1] / sc.H)
            grid = Pr.coarse_grid(sc.D_head) if args.system == "B" else None
            prompt = Pr.prompt_path(t["request"], vw, Pr._scale(s, sxy), Pr._scale(g, sxy), grid)
            raw = qwen.ask(marked, prompt, max_new_tokens=500)
            ans = Pr.parse_json(raw)
            rec.update(profile_used=None, path=Pr.parse_path(ans, vw, (sc.W, sc.H)), view_size=vw,
                       raw=raw, answer=ans)

        f.write(json.dumps(rec) + "\n"); f.flush()
        if i % 25 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} ({(time.time() - t0) / i:.1f}s/task)", flush=True)
print("ALL DONE ->", out_path)
