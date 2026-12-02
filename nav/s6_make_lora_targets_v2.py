"""Step 6: Qwen-7B (teacher) writes example directions for the TRAINING tasks.

For every training task: plan on DM-Count's density (same as test time, so no train/test
mismatch), describe the route, draw it, and ask the 7B with exactly the H prompt.

Output: results/nav/lora_data/teacher_7b_nav_train.jsonl, overlays in results/nav/overlays/train/
Run:    python nav/s6_make_lora_targets_v2.py --gpu 1        (~800 tasks, ~1-1.5 h, use tmux; resumes)
"""
import nav_config as C
C.set_gpu("1")

import json, os, time
from PIL import Image
import nav, prompts as Pr
from qwen_utils import Qwen

tasks = json.load(open(C.PAIRS_JSON.format(split="train")))
os.makedirs(os.path.dirname(C.LORA_DATA), exist_ok=True)
ov_dir = f"{C.OVERLAY_DIR}/train"
os.makedirs(ov_dir, exist_ok=True)

done = set()
if os.path.exists(C.LORA_DATA):
    done = {json.loads(l)["id"] for l in open(C.LORA_DATA)}
todo = [t for t in tasks if t["id"] not in done]
print(f"{len(done)} done, running {len(todo)}", flush=True)

qwen = Qwen(C.QWEN_7B)
t0, scene = time.time(), None
with open(C.LORA_DATA, "a") as f:
    for i, t in enumerate(todo, 1):
        if scene is None or scene.name != t["image"]:
            scene = nav.load_scene("train", t["image"])
        planned = nav.plan(scene, t["profile"], t["start"], t["goal"])
        facts = nav.describe(scene, t["profile"], planned, t["start"], t["goal"])
        ov = f"{ov_dir}/{t['id']}.png"
        nav.draw_route(Image.open(scene.image), planned["path"], t["start"], t["goal"]).save(ov)
        prompt = Pr.prompt_hybrid(t["request"], facts)
        raw = qwen.ask(ov, prompt)
        f.write(json.dumps(dict(id=t["id"], image=t["image"], overlay=ov, profile=t["profile"], facts=facts,
                                prompt=prompt, raw=raw, answer=Pr.parse_json(raw))) + "\n"); f.flush()
        if i % 20 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} ({(time.time() - t0) / i:.1f}s/task)", flush=True)
print("ALL DONE")
