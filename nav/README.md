# crowdmllm v2: crowd-aware route guidance

A person types a request ("I'm pushing a pram, how do I get to the red marker?"). The system looks at a camera frame and returns a **route drawn on the frame** that avoids crowds, obstacles and anything unsuitable for that person, plus **short directions that use landmarks** ("go straight until you reach the tree; bear left, the planter on your left").

Code does all counting, measuring and planning. Qwen only reads the request and writes the directions.

Everything for this version is in `~/crowdmllm/nav/` on gpu25. It writes to `results/nav/` and `checkpoints/lora_nav_v1/`. The v1 files (3×3 grid version) are untouched.

---

## 1. Pipeline

```
request ──► Qwen-3B: read request ──► profile (wheelchair / limited mobility / pram / default)
                                                   │
photo ──► DM-Count ──► crowd density (people/m²)   │
     └──► SegFormer ─► walkable, blocked, stairs,  │
                       escalators, landmarks       ▼
                         code: cost map for this profile → A* → route + steps + warnings
                                                   ▼
             photo with the route drawn + request + route facts ──► Qwen-3B (+ LoRA) ──► directions + why
```

---

## 2. Folder map

```
crowdmllm/
├── data/original/ShanghaiTech/part_B/   ← photos + head positions (input, unchanged)
├── DM-Count/                            ← crowd counter + Part B weights (unchanged)
├── env/                                 ← Python environment (unchanged)
├── .cache/huggingface/                  ← Qwen 3B, Qwen 7B, and now SegFormer-B5
│
├── nav/
│   ├── README.md                        ← this file
│   ├── nav_config.py                    ← ALL settings: paths, profiles, classes, landmarks, requests
│   ├── nav.py                           ← planner, route description, drawing, path scoring
│   ├── prompts.py                       ← every Qwen prompt, answer parsers, text checks
│   ├── qwen_utils.py                    ← loads Qwen (optionally + LoRA), asks one question
│   ├── s1_save_density_maps.py          ← step 1
│   ├── s2_save_segmentation.py          ← step 2
│   ├── s3_fit_perspective.py            ← step 3
│   ├── s4_make_pairs.py                 ← step 4
│   ├── s5_run_systems.py                ← steps 5 and 8
│   ├── s6_make_lora_targets_v2.py       ← step 6
│   ├── s7_lora_train_v2.py              ← step 7
│   ├── s8_score.py                      ← step 9
│   ├── s9_text_checks.py                ← step 10
│   └── visualise.py                     ← figures for single tasks
│
├── results/nav/                         ← everything the scripts above produce (section 9)
└── checkpoints/lora_nav_v1/             ← the new LoRA adapter
```

---

## 3. Setup (every session)

```bash
source ~/crowdmllm/env/bin/activate
cd /usr1/home/s126mdg25_01/crowdmllm
nvidia-smi                      # pick a GPU with little memory in use
```

- Scripts that use a GPU take `--gpu N` (default 0, or 1 for steps 6–7). `nav_config.set_gpu()` sets it before torch is imported.
- Long jobs go in tmux: `tmux new -s <name>`, run, then **Ctrl+b, d** to leave it running; `tmux attach -t <name>` to come back. Inside tmux, **Ctrl+b, [** scrolls (q to stop).
- Every long script saves each result as it goes and **carries on where it stopped** if rerun.
- No new packages were installed. SegFormer comes with `transformers` and downloads once (about 340 MB) to the HuggingFace cache.

---

## 4. Shared modules (no GPU)

### `nav_config.py`: every setting in one place

| Setting | Value used | What it controls |
|---|---|---|
| `PROFILES` | 4 profiles (below) | What the planner does for each kind of user |
| `PERSPECTIVE_FALLBACK` | (60, 260) | Pixels per metre at the top and bottom row of the view |
| `PERSPECTIVE_MANUAL` | None | Set (top, bottom) by hand to override the scale |
| `FOOT_OFFSET_M` | 1.3 | How far below the head each person is spread (metres at that row's scale) |
| `EDGE_CELLS`, `EDGE_PENALTY` | 3, 3.0 | Extra cost per metre for travelling next to the frame edge |
| `PERSONAL_SPACE_M` | 0.5 | Buffer around the person when measuring nearby crowd |
| `OVER_DENSITY_PENALTY` | 50 | Extra cost per metre where density is above the profile's limit |
| `BLOCKED_PENALTY` | 20 | Scoring only: cost per metre for going through blocked ground |
| `REACH_M` | 3.0 | Scoring: a path must start and end within this many metres of start and destination |
| `WALK_CLASSES`, `PERSON_CLASSES`, `CARRIED_CLASSES` | floor, road, sidewalk, path… / person / bag, apparel… | Scene classes counted as walkable |
| `ROAD_CLASSES`, `ROUGH_CLASSES` | road / grass, earth, sand… | Ground with extra cost |
| `AVOID_GROUPS` | stairs (stairs, stairway, step), escalator | Classes a profile can forbid |
| `LANDMARKS` | ~35 classes with names and priority | What directions may name (pillar, tree, planter, stone bollard…) |
| `LANDMARK_MIN_CELLS`, `LANDMARK_MAX_FRAC`, `LANDMARK_RADIUS_M` | 4, 0.06, 6.0 | Landmark size limits and distance from the route |
| `REQUEST_TEMPLATES` | 3 per profile | Requests used in the benchmark tasks |
| `PARSE_EVAL` | 68 labelled requests | The request-parser test set (32 original + 36 natural phrasings) |

**Profiles**

| Profile | Space needed | Must avoid | Crowd weight | "Too crowded" above | Extra cost road / rough / stairs |
|---|---|---|---|---|---|
| wheelchair | 1.0 m | stairs, escalators | 6 | 1.0 people/m² | 4 / 3 / – |
| limited_mobility | 0.8 m | escalators | 4 | 1.5 people/m² | 3 / 1.5 / 2 |
| pram (also luggage) | 0.8 m | stairs, escalators | 3 | 1.5 people/m² | 3 / 1.5 / – |
| default | 0.5 m | – | 2 | 3.0 people/m² | 2 / 0.3 / 0.3 |

### `nav.py`: planner and scoring

- **`Scene`**: one photo's density map, scene labels and geometry. On loading it:
  - converts rows to metres with the scale above,
  - spreads each person's count from head down to feet (`to_feet`),
  - builds the walkable mask (walkable + people + carried objects + stairs; tiny mislabelled holes filled),
  - finds landmarks (connected regions of landmark classes).
- **`costmap(scene, profile)`**: cost of walking 1 m through each cell = 1 + crowd weight × density + road/rough/stairs extra + 50 if above the profile's limit + 3 near the frame edge. Blocked cells: not walkable, an avoided class, or narrower than the profile's width.
- **`plan(...)`**: A* on the 96 × 128 grid (8 neighbours, no corner cutting). If no route exists, rules are relaxed in order: clearance → avoided classes → walkable ground. The route is simplified to a few waypoints.
- **`describe(...)`**: turns a route into facts: length, people near the route vs the straight line, the busiest point on the straight line, steps (length, turn, landmark and its side), warnings. Left/right and turns are relative to the **direction of travel**, never the camera.
- **`template_answer(...)`**: the fixed-sentence directions used by system C.
- **`draw_route`, `draw_markers`**: draw the route and the S/G markers on a photo.
- **`path_metrics(...)`**: scores any path against the true heads (section 7).

### `prompts.py`

Request-parsing prompt; prompts for A/B (Qwen draws the route) and H (Qwen explains a planned route); JSON and path parsers; keyword rules for requests; text checks (camera words, guessing words, landmark recall, side errors).

### `qwen_utils.py`

`Qwen(model_id, lora=None)` loads Qwen2.5-VL (bf16, greedy decoding), merging a LoRA if given. `ask(image, text)`, `ask_text(text)`, `view_size(image)`.

---

## 5. Steps, in order

All commands run from `~/crowdmllm`.

| Step | Command | GPU | Time | Output |
|---|---|---|---|---|
| 1 | `python nav/s1_save_density_maps.py --gpu 0` | yes | ~1 min | `results/nav/density/{train,test}/IMG_n.npy` |
| 2 | `python nav/s2_save_segmentation.py --gpu 0` | yes | ~2 min | `results/nav/seg/{train,test}/IMG_n.npy`, `ade_labels.json`, `seg_preview/` |
| 3 | `python nav/s3_fit_perspective.py` | no | seconds | `perspective.json`, `perspective_fit.png` |
| 4 | `python nav/s4_make_pairs.py` | no | ~1 min | `pairs_test.json` (948 tasks), `pairs_train.json` (800 tasks) |
| 5 | `python nav/s5_run_systems.py --system C` (then `A`, `B`, `H`, `parse` with `--gpu N`) | not for C | C ~5 min; A, B, H ~1 h each | `results/nav/runs/<system>_shb.jsonl` |
| 6 | `python nav/s6_make_lora_targets_v2.py --gpu 1` | yes (~17 GB) | ~1–1.5 h | `results/nav/lora_data/teacher_7b_nav_train.jsonl`, `overlays/train/` |
| 7 | `python nav/s7_lora_train_v2.py --gpu 1` | yes | ~1 h | `checkpoints/lora_nav_v1/` |
| 8 | `python nav/s5_run_systems.py --system H_lora --gpu 1` | yes | ~1 h | `runs/H_lora_shb.jsonl` |
| 9 | `python nav/s8_score.py` | no | ~5–10 min | printed tables, `results/nav/scores.csv` |
| 10 | `python nav/s9_text_checks.py` | no | seconds | printed table, `results/nav/text_checks.csv` |
| – | `python nav/visualise.py <task id> --systems A,B,H_lora` | no | seconds | `results/nav/figures/<task id>.png` |

Use `--limit 5` on step 5 or 8 to try a few tasks first. ⚠️ If you change a prompt, delete that system's `.jsonl` before rerunning.

### Step 1: crowd density
Runs DM-Count (official Part B weights, same preprocessing as v1) on all 400 training and 316 test photos and saves the **full** density map (96 × 128, sums to the count) instead of 9 cell counts. **Check:** test count MAE ≈ 7.32, RMSE ≈ 11.87 (same as v1).

### Step 2: scene labels
SegFormer-B5 trained on ADE20K (`nvidia/segformer-b5-finetuned-ade-640-640`) labels every density cell with one of 150 classes. Saves the class names to `ade_labels.json` and colour previews of 8 test photos. **Check:** in `seg_preview/`, ground, buildings and people are different colours.

### Step 3: metre scale
Tries to fit pixels per metre from the spacing of side-by-side heads in training photos. On Part B the fit gives a negative value at the top of the view, so it is marked not sensible and **`PERSPECTIVE_FALLBACK` (60 → 260 px/m) is used**. That value was checked by eye against shoulder widths (about 0.45 m). Run it anyway: it records the fit and the decision.

### Step 4: benchmark tasks
For every photo, on the largest connected walkable region: start in the bottom 15% (at least 4 rows above the frame edge), destination in the top 15%, as three crossing pairs (bottom-left → far-right, bottom-centre → far-centre, bottom-right → far-left); pairs that are too short are dropped. Test: 3 per photo = **948 tasks** (237 per profile). Training: 2 per photo = **800 tasks**. Each task gets a profile in rotation and a request from that profile's templates, with the destination shown as a red marker.

### Step 5: run the systems

| System | Reads the request | Plans the route | Writes directions |
|---|---|---|---|
| **C** | keyword rules | planner | fixed sentences (code) |
| **A** | Qwen | Qwen, from the photo with S/G marked | Qwen |
| **B** | Qwen | Qwen, from the photo + DM-Count people per region (6 × 8 grid) | Qwen |
| **H** | Qwen (checked by code, rules as fallback) | planner | Qwen, from the photo with the route drawn + route facts |
| **H_lora** | Qwen + LoRA | planner | Qwen + LoRA |
| **parse** | runs the 68 `PARSE_EVAL` requests through Qwen and the keyword rules and prints accuracy | | |

C, H and H_lora also save the drawn route as `overlays/test/<task>.png`. Each line in a `.jsonl` has the task id, true and used profile, the raw parse, the path in pixels, the route facts (C/H/H_lora) and the answer.

### Step 6: teacher answers
For every training task: plan on DM-Count's density (the same input as test time), draw the route, and ask **Qwen-7B** with exactly the H prompt and the task's true profile.

### Step 7: LoRA training
**Filter**: keep a teacher answer only if it is valid JSON with at least 2 steps and a reason, names one of the planner's landmarks (when there are any), has no left/right that contradicts the planner, and has no camera/image words and no guessing words. 60 kept answers are held out for validation. **Settings** (same as v1): LoRA on language layers only, rank 16, alpha 32, dropout 0.05, lr 1e-4 with 10-step warm-up and linear decay, 2 epochs, gradient accumulation 8, clipping 1.0, seed 42, loss on the answer only.

### Step 9: scoring
Scores every system against the true heads (section 7) and prints the path table, the text table and one table per profile.

### Step 10: extra text checks
Four checks the LoRA filter never used, for C, H and H_lora: numbers match the planner's facts, landmarks in route order, warnings passed on, and how often the same sentence is reused.

---

## 6. Design choices to know

- **Heads vs feet:** DM-Count marks heads; each person's count is spread evenly from the head down 1.3 m, so the map covers where people stand.
- **Frame edge:** people just outside the photo are unseen, so travelling next to the border costs extra.
- **Carried objects** (bags, suitcases, prams) count as walkable.
- **Landmarks:** fixed objects between 4 cells and 6% of the view, within 6 m of the route; moving things (people, vehicles) are never landmarks. Rock is called "stone bollard".
- **Left/right:** worked out from the direction of travel along the route, so "on your left" is correct for the user.

---

## 7. Metrics

**Paths** (on the true crowd from the head annotations, with the task's true profile; reference route = the planner run on the true crowd):

| Metric | Meaning |
|---|---|
| valid | path has at least 2 points |
| reached | starts and ends within 3 m of start and destination (invalid = not reached) |
| blocked % | share of path length on non-walkable or avoided ground |
| avoid viol. | touches stairs/escalators when the profile forbids them |
| cost ratio | path cost ÷ reference route cost (1.0 = as good as perfect counting) |
| people near | true people whose head-to-feet line is within half the width + 0.5 m of the path |

Cost ratio and people near are averaged over paths that are valid and reached. Compare crowd exposure **per 10 m** (people near ÷ length), because the raw count favours short paths. Ignore "min clear m": it is close to 0 for every system.

**Text**: json ok, profile ok, landmark recall, side errors (only "on/to your left/right" counts), camera words, speculation, words; plus the four checks from step 10.

---

## 8. Results

| Question | Result |
|---|---|
| Can Qwen plan the route itself? | No. Reaches the destination in 12.7% of tasks (A), 22.7% with counts (B), against 100% for C/H/H_lora. On B's 215 completed tasks its routes pass 67.5 people per 10 m vs 41.4 for the planner and 46.4 for a straight line. |
| What do counting errors cost? | Median cost ratio 1.01 (mean 1.12) for routes planned on DM-Count, vs 1.34 (1.93) for a straight line; same for every profile. Clearance relaxed on 33 of 948 routes; the stairs rule never relaxed; 7 routes touch stairs (4 because the task's start or destination is on stairs). |
| Does LoRA help? | Usable answers 92.0% → 100%; landmarks named 52.3% → 94.8%; landmarks in route order 100%; numbers correct 99%; warnings passed on unchanged (~73%); most reused sentence 13.1% → 23.6%. 748/800 teacher answers kept; held-out loss 0.709 → 0.196. |
| LoRA side effect | H_lora's merged model reads requests worse: profile ok 100% → 91.7%. All 79 errors are "Dragging a big suitcase…" read as limited mobility (allows stairs). In deployment, read the request with the base model. |
| Can Qwen read requests? (base model, 68 requests) | Qwen 85.3% vs keyword rules 64.7%; on the 36 new phrasings 75% vs 33%. Unsafe errors (wheelchair or pram/luggage user given a profile that allows stairs): 8 vs 13 of 32. |

---

## 9. Everything the scripts produce

| File | Made by | Contents |
|---|---|---|
| `results/nav/density/{train,test}/IMG_n.npy` | step 1 | DM-Count density maps |
| `results/nav/seg/{train,test}/IMG_n.npy` | step 2 | ADE20K class per density cell |
| `results/nav/ade_labels.json` | step 2 | class id → name |
| `results/nav/seg_preview/*.png` | step 2 | label previews for checking |
| `results/nav/perspective.json`, `perspective_fit.png` | step 3 | scale fit and whether it was used |
| `results/nav/pairs_test.json`, `pairs_train.json` | step 4 | benchmark and training tasks |
| `results/nav/runs/{C,A,B,H,H_lora}_shb.jsonl` | steps 5, 8 | one answer per task |
| `results/nav/runs/parse_eval.jsonl` | step 5 (`parse`) | parser test answers |
| `results/nav/overlays/{test,train}/*.png` | steps 5, 6, 8 | photos with planned routes drawn |
| `results/nav/lora_data/teacher_7b_nav_train.jsonl` | step 6 | 7B teacher answers |
| `checkpoints/lora_nav_v1/` | step 7 | LoRA adapter |
| `results/nav/scores.csv` | step 9 | path and text scores per task and system |
| `results/nav/text_checks.csv` | step 10 | extra text checks per answer |
| `results/nav/figures/<task>.png` | visualise.py | single-task figures (IMG_271_p0, IMG_221_p2 used in the report) |

---

## 10. One-off checks used in the report

Run from `~/crowdmllm`. None need a GPU except the last.

**A/B start and end errors, and B vs the planner on B's completed tasks**
```bash
python - <<'EOF'
import pandas as pd
d = pd.read_csv("results/nav/scores.csv")
print(d[d.system.isin(["A","B"])].groupby("system")[["start_err_m","goal_err_m"]].median().round(1))
ok = d[(d.system=="B") & (d.reached==True)].id
sub = d[d.id.isin(ok) & d.system.isin(["B","C","S"])].copy()
sub["people_per_10m"] = 10 * sub.people_within_reach / sub.length_m
print(sub.groupby("system")[["length_m","goal_err_m","people_per_10m","cost_ratio"]].median().round(2))
EOF
```

**Which planner rules were relaxed**
```bash
python -c "import json,collections; c=[json.loads(l) for l in open('results/nav/runs/C_shb.jsonl')]; print(collections.Counter(','.join(r['relaxed']) or 'none' for r in c))"
```

**Stair crossings caused by where the task was placed** (run from `nav/`)
```bash
cd nav && python - <<'EOF'
import json, pandas as pd, nav_config as C, nav
tasks = {t["id"]: t for t in json.load(open(C.PAIRS_JSON.format(split="test")))}
d = pd.read_csv(C.OUT + "/scores.csv")
bad = d[(d.system=="C") & (d.avoid_violation==True)].id
n = 0
for tid in bad:
    t = tasks[tid]; sc = nav.load_scene("test", t["image"])
    av = sum((sc.group[g] for g in C.PROFILES[t["profile"]]["avoid"]), 0) > 0
    n += any(av[sc.px_to_cell(p)] for p in (t["start"], t["goal"]))
print(f"{n} of {len(bad)} stair crossings have the start or goal on stairs")
EOF
cd ..
```

**Which requests H_lora misread**
```bash
python - <<'EOF'
import json, collections
r = [json.loads(l) for l in open("results/nav/runs/H_lora_shb.jsonl")]
bad = [x for x in r if x["profile_true"] != x["profile_used"]]
print(collections.Counter((x["profile_true"], x["profile_used"]) for x in bad).most_common())
for x in bad[:3]: print(x["request"], "->", x["parse_raw"][:120])
EOF
```

**LoRA validation loss before and after training** (GPU, ~3 min; reproduces the training split with seed 42)
```bash
python - <<'EOF'
import sys; sys.path.insert(0, "nav")
import nav_config as C; C.set_gpu("1")
import json, random, torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from peft import PeftModel
import prompts as Pr
def keep(d):
    a = d["answer"]
    if not a or not isinstance(a.get("directions"), list) or len(a["directions"]) < 2 or not a.get("why"): return False
    c = Pr.text_checks(a, d["facts"])
    if c["camera_words"] or c["speculation"] or c["side_errors"]: return False
    if d["facts"]["landmarks_used"] and not c["landmark_recall"] > 0: return False
    return True
random.seed(42); torch.manual_seed(42)
kept = [d for d in (json.loads(l) for l in open(C.LORA_DATA)) if keep(d)]
random.shuffle(kept); val = kept[:60]
proc = AutoProcessor.from_pretrained(C.QWEN_3B)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(C.QWEN_3B, dtype=torch.bfloat16, device_map="cuda").eval()
def loss(m):
    tot = 0.0
    for d in val:
        msg = [{"role": "user", "content": [{"type": "image", "image": f"file://{d['overlay']}"}, {"type": "text", "text": d["prompt"]}]}]
        p = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        tgt = json.dumps({"directions": d["answer"]["directions"], "why": d["answer"]["why"]})
        im, _ = process_vision_info(msg)
        full = proc(text=[p + tgt + "<|im_end|>"], images=im, return_tensors="pt")
        n = proc(text=[p], images=im, return_tensors="pt")["input_ids"].shape[1]
        lab = full["input_ids"].clone(); lab[:, :n] = -100; full["labels"] = lab
        with torch.no_grad(): tot += m(**{k: v.to(m.device) for k, v in full.items()}).loss.item()
    return tot / len(val)
print(f"Kept {len(kept)}/800 | val loss before {loss(model):.3f}")
model = PeftModel.from_pretrained(model, C.LORA_OUT).eval()
print(f"val loss after {loss(model):.3f}")
EOF
```

---

## 11. If you change something, rerun

| Change | Rerun |
|---|---|
| A profile, scale, head-to-feet, edge penalty, walkable classes or landmarks (`nav_config.py`) or the planner (`nav.py`) | steps 4\* → 5 (C, H) → 6 → 7 → 8 → 9 → 10 |
| A prompt in `prompts.py` | that system (delete its `.jsonl` first); for the H prompt also steps 6 → 7 → 8 |
| The LoRA filter or settings | steps 7 → 8 → 9 → 10 |
| Only the scoring | steps 9 → 10 |

\*Step 4 only if walkable classes changed, since tasks are placed on walkable ground.

---

## 12. Known issues

- **One scale for every photo:** densities in people/m² are roughly twice too high, so "too crowded" warnings fire more often than they should. Route comparisons are unaffected, since every system is scored on the same scale.
- **Task placement:** a few starts or destinations land on stairs, which forces those routes to touch stairs.
- **3 m reach tolerance:** lets a path skip part of the trip; compare crowd exposure per metre.
- **H_lora reads requests worse than the base model** (one suitcase phrasing, all 79 times).
- **Qwen's request errors lean toward limited mobility**, which allows stairs, so a real app should confirm the profile with the user.
- **About 1 in 4 planner warnings is not passed on** in the directions, by H or H_lora.
- **Directions sometimes copy the prompt's wording** ("bear left at the start of the next step").
- **The "why" sentence is not always backed by the route facts**, for example on IMG_271_p0.
