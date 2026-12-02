"""Step 1: run DM-Count on every train and test photo and save the FULL density map.

Output: results/nav/density/{train,test}/IMG_n.npy   (float32, H/8 x W/8, sums to the count)
Run:    python nav/s1_save_density_maps.py --gpu 0          (~2 min)
"""
import nav_config as C
C.set_gpu()

import os, sys, time
import numpy as np, torch
import torchvision.transforms as T
from PIL import Image

sys.path.append(C.DMCOUNT_DIR)
import models  # DM-Count's network definition

model = models.VGG(models.make_layers(models.cfg["E"]))
model.load_state_dict(torch.load(C.DMCOUNT_WEIGHTS, map_location="cuda"))
model.to("cuda").eval()
tf = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

for split in ["train", "test"]:
    out_dir = f"{C.DENSITY_DIR}/{split}"
    os.makedirs(out_dir, exist_ok=True)
    names = C.list_images(split)
    err, t0 = [], time.time()
    for name in names:
        img = Image.open(C.image_path(split, name)).convert("RGB")
        with torch.no_grad():
            d, _ = model(tf(img).unsqueeze(0).to("cuda"))
        d = d[0, 0].cpu().numpy().astype(np.float32)
        np.save(f"{out_dir}/{name}.npy", d)
        err.append(d.sum() - len(C.load_heads(split, name)))
    err = np.array(err)
    print(f"{split}: {len(names)} maps saved to {out_dir} | shape {d.shape} | "
          f"count MAE {np.abs(err).mean():.2f} RMSE {np.sqrt((err ** 2).mean()):.2f} | {time.time() - t0:.0f}s")
