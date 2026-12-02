import os
os.environ["HF_HOME"] = "/usr1/home/s126mdg25_01/crowdmllm/.cache/huggingface"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"      # GPU 1, so H0 can use GPU 0

import glob, json, time
import numpy as np, torch
from PIL import Image
from scipy.io import loadmat
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

ROOT = "/usr1/home/s126mdg25_01/crowdmllm"
SHB_TRAIN = f"{ROOT}/data/original/ShanghaiTech/part_B/train_data"
OUT_DIR = f"{ROOT}/results/lora_data"; os.makedirs(OUT_DIR, exist_ok=True)
OUT = f"{OUT_DIR}/teacher_7b_train.jsonl"

CELLS = ["top-left", "top-centre", "top-right", "middle-left", "centre",
         "middle-right", "bottom-left", "bottom-centre", "bottom-right"]
REGIONS = ", ".join(CELLS)
HIGH_FACTOR, HIGH_MIN = 1.5, 5                      # same rules as baselines

def grid_from_points(pts, w, h, n=3):
    cols = np.clip((pts[:, 0] / w * n).astype(int), 0, n - 1)
    rows = np.clip((pts[:, 1] / h * n).astype(int), 0, n - 1)
    g = np.zeros((n, n)); np.add.at(g, (rows, cols), 1); return g

def summary(counts):
    """Same computation as baseline_c + sides in the notebook."""
    counts = np.array(counts, dtype=float)
    order = np.argsort(-counts)
    ranking = [CELLS[i] for i in order]
    mean = counts.mean()
    high = [CELLS[i] for i in order if counts[i] >= HIGH_FACTOR * mean and counts[i] >= HIGH_MIN]
    sides = dict(zip(["left", "centre", "right"], counts.reshape(3, 3).sum(axis=0)))
    return {"count": int(round(counts.sum())), "most_crowded": ranking[0], "ranking": ranking,
            "high_concentration": high, "sides": {k: int(round(v)) for k, v in sides.items()},
            "easiest_side": min(sides, key=sides.get)}

def prompt_from_summary(s):
    return f"""You are helping a wheelchair user decide how to move through the area shown in this image.
The image is divided into a 3x3 grid with regions: {REGIONS}.

A crowd-counting system has measured the crowd. These numbers are accurate. Do not recalculate or contradict them.
- Total people: {s['count']}
- Most crowded region: {s['most_crowded']}
- Highly crowded regions: {', '.join(s['high_concentration']) or 'none'}
- Regions from most to least crowded: {', '.join(s['ranking'])}
- People per side: left {s['sides']['left']}, centre {s['sides']['centre']}, right {s['sides']['right']} (least crowded side: {s['easiest_side']})

Using these measurements and what you can see in the image:
1. Briefly explain why the busiest areas are busy, based only on what is visible.
2. Give short, practical advice for a wheelchair user: which areas to avoid and which side is easiest to move through.
Do not mention anything you cannot see in the image.

Answer ONLY with JSON: {{"explanation": "...", "advice": "..."}}"""

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-7B-Instruct", dtype=torch.bfloat16, device_map="cuda")
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

def ask(image_path, question, max_new_tokens=300):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": f"file://{image_path}"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = processor(text=[text], images=images, videos=videos,
                       padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

def parse_json(raw):
    try: return json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError): return None

paths = sorted(glob.glob(f"{SHB_TRAIN}/images/*.jpg"), key=lambda p: int(os.path.basename(p)[4:-4]))
done = set()
if os.path.exists(OUT):
    with open(OUT) as f: done = {json.loads(l)["image"] for l in f}
todo = [p for p in paths if os.path.basename(p)[:-4] not in done]
print(f"{len(done)} done, running {len(todo)}", flush=True)

t0 = time.time()
with open(OUT, "a") as f:
    for i, p in enumerate(todo, 1):
        name = os.path.basename(p)[:-4]
        img = Image.open(p)
        pts = loadmat(f"{SHB_TRAIN}/ground-truth/GT_{name}.mat")["image_info"][0, 0][0, 0][0]
        counts = grid_from_points(pts, *img.size).flatten().tolist()
        prompt = prompt_from_summary(summary(counts))
        raw = ask(p, prompt)
        f.write(json.dumps({"image": name, "counts": counts, "prompt": prompt,
                            "raw": raw, "answer": parse_json(raw)}) + "\n"); f.flush()
        if i % 20 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} ({(time.time() - t0) / i:.1f}s/img)", flush=True)
print("ALL DONE")