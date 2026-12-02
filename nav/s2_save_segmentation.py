"""Step 2: label every density cell with a scene class (floor, road, stairs, tree, ...) using SegFormer (ADE20K).

The planner uses this for: where people can walk, what to avoid (stairs/escalators), and landmarks.
Output: results/nav/seg/{train,test}/IMG_n.npy  (uint8 ADE20K class id per density cell)
        results/nav/ade_labels.json             (id -> class name)
        results/nav/seg_preview/*.png           (a few colour previews to eyeball)
Run:    python nav/s2_save_segmentation.py --gpu 0          (~5-10 min; downloads ~330 MB once)
"""
import nav_config as C
C.set_gpu()

import os, json, time
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

proc = SegformerImageProcessor.from_pretrained(C.SEG_MODEL)
model = SegformerForSemanticSegmentation.from_pretrained(C.SEG_MODEL).to("cuda").eval()

labels = {int(k): v.split(",")[0].split(";")[0].strip().lower() for k, v in model.config.id2label.items()}
os.makedirs(C.OUT, exist_ok=True)
with open(C.ADE_LABELS_JSON, "w") as f:
    json.dump(labels, f, indent=1)
wanted = set(C.WALK_CLASSES + C.PERSON_CLASSES + sum(C.AVOID_GROUPS.values(), []) + [l[0] for l in C.LANDMARKS])
missing = wanted - set(labels.values())
print("Class names not in this model (ignored):", sorted(missing) or "none")

palette = np.random.RandomState(0).randint(0, 255, (256, 3)).astype(np.uint8)
os.makedirs(f"{C.OUT}/seg_preview", exist_ok=True)

for split in ["train", "test"]:
    out_dir = f"{C.SEG_DIR}/{split}"
    os.makedirs(out_dir, exist_ok=True)
    names = C.list_images(split)
    t0 = time.time()
    for i, name in enumerate(names):
        img = Image.open(C.image_path(split, name)).convert("RGB")
        Hd, Wd = np.load(f"{C.DENSITY_DIR}/{split}/{name}.npy").shape
        inputs = proc(images=img, size={"height": 576, "width": 768}, return_tensors="pt").to("cuda")
        with torch.no_grad():
            logits = model(**inputs).logits
        lab = F.interpolate(logits, size=(Hd, Wd), mode="bilinear", align_corners=False).argmax(1)[0]
        lab = lab.cpu().numpy().astype(np.uint8)
        np.save(f"{out_dir}/{name}.npy", lab)
        if split == "test" and i < 8:
            big = Image.fromarray(palette[lab]).resize(img.size, Image.NEAREST)
            Image.blend(img, big, 0.5).save(f"{C.OUT}/seg_preview/{name}.png")
    print(f"{split}: {len(names)} label maps saved to {out_dir} ({time.time() - t0:.0f}s)")
