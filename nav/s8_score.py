"""Step 9: score every system against the TRUE crowd (no GPU).

For each test task, the reference is the planner run on the TRUE density (from the head
annotations) with the TRUE profile. Every system's path is measured on that same true cost map.

Path metrics
  valid            produced a usable path (>= 2 points)
  reached          starts and ends within 3 m of S and G
  blocked %        share of the path on non-walkable ground or on things this person must avoid
  avoid_violation  crosses stairs/escalator when the profile forbids it
  cost_ratio       path cost / best possible path cost on the true crowd (1.0 = as good as perfect counting)
  people_near      true heads within reach of the path (width/2 + 0.5 m)
  min_clear_m      distance to the closest true head
Text metrics (systems that write directions)
  json_ok, landmark_recall (names the planner's landmarks), side_errors (left/right contradicts planner),
  camera_words (mentions image/camera/corners: bad), speculation (bad), n_words
  profile_ok (C/H only): parsed the request into the right profile

Also: S = straight line from S to G (no planning), for reference.

Output: results/nav/scores.csv (one row per task x system) + printed tables
        --human 50  also exports a blinded human-rating sheet to results/nav/human_rating/
Run:    python nav/s8_score.py [--human 50]
"""
import argparse, csv, json, math, os, random
import numpy as np
from PIL import Image
import nav_config as C
import nav, prompts as Pr

ap = argparse.ArgumentParser()
ap.add_argument("--systems", default="S,C,A,B,H,H_lora")
ap.add_argument("--human", type=int, default=0)
args = ap.parse_args()
systems = args.systems.split(",")

tasks = json.load(open(C.PAIRS_JSON.format(split="test")))
runs = {}
for s in systems:
    p = f"{C.RUNS_DIR}/{s}_shb.jsonl"
    if s != "S" and os.path.exists(p):
        runs[s] = {json.loads(l)["id"]: json.loads(l) for l in open(p)}
systems = [s for s in systems if s == "S" or s in runs]
print("Scoring:", systems)

rows, scene = [], None
for t in tasks:
    if scene is None or scene.name != t["image"]:
        scene = nav.load_scene("test", t["image"], with_heads=True)
        gt_D = nav.heads_to_density(scene.heads, scene.W, scene.H, scene.Hd, scene.Wd)
    prof = t["profile"]
    gt_cm = nav.costmap(scene, prof, density=gt_D)
    opt = nav.plan(scene, prof, t["start"], t["goal"], density=gt_D)
    opt_cost = nav.polyline_cost(scene, gt_cm, opt["path"])["cost"]
    for s in systems:
        if s == "S":
            rec = dict(path=[t["start"], t["goal"]], answer=None)
        elif t["id"] in runs[s]:
            rec = runs[s][t["id"]]
        else:
            continue
        m = nav.path_metrics(scene, prof, rec.get("path"), t["start"], t["goal"], gt_cm, opt_cost)
        row = dict(id=t["id"], system=s, profile=prof, **m)
        if s != "S":
            row.update(Pr.text_checks(rec.get("answer"), rec.get("facts")))
        if rec.get("profile_used"):
            row["profile_ok"] = rec["profile_used"] == prof
        rows.append(row)

os.makedirs(C.OUT, exist_ok=True)
keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("id", "system", "profile"), k))
with open(f"{C.OUT}/scores.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
print(f"Saved {len(rows)} rows to {C.OUT}/scores.csv\n")


def agg(rs, key, how="mean", only_ok=False):
    v = [r.get(key) for r in rs if (not only_ok or (r.get("valid") and r.get("reached")))]
    v = [float(x) for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return "-"
    x = np.median(v) if how == "median" else np.mean(v)
    return f"{x:.1%}" if how == "pct" or (how == "mean" and key in PCT) else f"{x:.2f}"


PCT = {"valid", "reached", "blocked_frac", "avoid_violation", "json_ok", "camera_words", "speculation",
       "profile_ok", "landmark_recall"}
COLS = [("valid", "valid", "mean", False), ("reached", "reached", "mean", False),
        ("blocked %", "blocked_frac", "mean", False), ("avoid viol.", "avoid_violation", "mean", False),
        ("cost ratio (med)", "cost_ratio", "median", True), ("cost ratio (mean)", "cost_ratio", "mean", True),
        ("people near", "people_within_reach", "mean", True), ("min clear m", "min_clearance_m", "median", True)]
TCOLS = [("json ok", "json_ok"), ("profile ok", "profile_ok"), ("landmark recall", "landmark_recall"),
         ("side errors", "side_errors"), ("camera words", "camera_words"), ("speculation", "speculation"),
         ("words", "n_words")]


def table(title, cols, systems, fn):
    print(title)
    head = f"{'system':<8}" + "".join(f"{c[0]:>18}" for c in cols)
    print(head); print("-" * len(head))
    for s in systems:
        rs = [r for r in rows if r["system"] == s]
        if rs:
            print(f"{s:<8}" + "".join(f"{fn(rs, c):>18}" for c in cols))
    print()


table("PATH QUALITY (cost/people/clearance over valid paths that reach the goal)", COLS, systems,
      lambda rs, c: agg(rs, c[1], c[2], c[3]))
table("TEXT", TCOLS, [s for s in systems if s != "S"], lambda rs, c: agg(rs, c[1]))
for prof in C.PROFILE_ORDER:
    table(f"PROFILE = {prof}", [COLS[1], COLS[3], COLS[4], COLS[6]], systems,
          lambda rs, c: agg([r for r in rs if r["profile"] == prof], c[1], c[2], c[3]))

# ------------------------------------------------------------------ blinded human-rating sheet
if args.human:
    rated = [s for s in systems if s != "S"]
    ids = [t["id"] for t in tasks if all(t["id"] in runs[s] for s in rated)]
    random.seed(0)
    pick = random.sample(ids, min(args.human, len(ids)))
    tmap = {t["id"]: t for t in tasks}
    hdir = f"{C.OUT}/human_rating"; os.makedirs(f"{hdir}/img", exist_ok=True)
    items = []
    for tid in pick:
        t = tmap[tid]
        img = Image.open(C.image_path("test", t["image"]))
        for s in rated:
            rec = runs[s][tid]
            blind = f"{len(items):04d}"
            path = rec.get("path") or []
            nav.draw_route(img, path, t["start"], t["goal"]).save(f"{hdir}/img/{blind}.png")
            items.append(dict(item=blind, task=tid, system=s, request=t["request"],
                              text=Pr.answer_text(rec.get("answer")) or "(no answer)"))
    random.shuffle(items)
    with open(f"{hdir}/sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "image_file", "request", "directions", "route_good_1to5", "directions_clear_1to5",
                    "would_trust_1to5", "comment"])
        for it in items:
            w.writerow([it["item"], f"img/{it['item']}.png", it["request"], it["text"], "", "", "", ""])
    with open(f"{hdir}/key_DO_NOT_SHARE.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["item", "task", "system"])
        for it in items:
            w.writerow([it["item"], it["task"], it["system"]])
    print(f"Human-rating sheet: {len(items)} items ({len(pick)} tasks x {len(rated)} systems) in {hdir}/")
