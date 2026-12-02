"""Look at one task: the photo with every system's route, DM-Count density, and the walkable mask.

Run:  python nav/visualise.py IMG_10_p1            -> results/nav/figures/IMG_10_p1.png
      python nav/visualise.py IMG_10_p1 --systems C,A,B,H
"""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import nav_config as C
import nav

ap = argparse.ArgumentParser()
ap.add_argument("task")
ap.add_argument("--systems", default="A,B,H,H_lora")
args = ap.parse_args()

task = {t["id"]: t for t in json.load(open(C.PAIRS_JSON.format(split="test")))}[args.task]
sc = nav.load_scene("test", task["image"], with_heads=True)
img = Image.open(sc.image).convert("RGB")
s, g, prof = task["start"], task["goal"], task["profile"]

routes = {}
for sys_ in args.systems.split(","):
    p = f"{C.RUNS_DIR}/{sys_}_shb.jsonl"
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l)
            if r["id"] == args.task and r.get("path"):
                routes[sys_] = r["path"]
gt_D = nav.heads_to_density(sc.heads, sc.W, sc.H, sc.Hd, sc.Wd)
routes["best (true crowd)"] = nav.plan(sc, prof, s, g, density=gt_D)["path"]
routes.setdefault("planner (DM-Count)", nav.plan(sc, prof, s, g)["path"])

fig, ax = plt.subplots(1, 3, figsize=(20, 5.5))
ax[0].imshow(img)
ax[0].scatter(sc.heads[:, 0], sc.heads[:, 1], s=3, c="yellow", label="heads")
ft = sc.heads_feet[sc.heads_feet[:, 1] < sc.H]
ax[0].scatter(ft[:, 0], ft[:, 1], s=3, c="cyan", alpha=0.6, label="feet (estimated)")
cols = plt.cm.tab10.colors
for k, (name, path) in enumerate(routes.items()):
    p = np.asarray(path)
    ax[0].plot(p[:, 0], p[:, 1], "-", lw=3, color=cols[k % 10], label=name)
ax[0].plot(*s, "o", ms=12, color="lime", mec="k"); ax[0].plot(*g, "o", ms=12, color="red", mec="k")
ax[0].set_xlim(0, sc.W); ax[0].set_ylim(sc.H, 0)
ax[0].legend(fontsize=8, loc="upper right"); ax[0].set_title(f"{args.task} | {prof} | {task['request']}", fontsize=9)
cm = nav.costmap(sc, prof)
im = ax[1].imshow(cm["rho_s"], cmap="jet", extent=[0, sc.W, sc.H, 0]); ax[1].set_title("crowd density, head-to-feet (people/m², DM-Count)")
plt.colorbar(im, ax=ax[1], fraction=0.035)
p = nav.perspective()
ax[1].text(5, sc.H - 10, f"scale: {p['top']:.0f} px/m (top) -> {p['bottom']:.0f} px/m (bottom)", color="white", fontsize=8)
ax[2].imshow(img); ax[2].imshow(np.where(cm["blocked"], 1.0, np.nan), cmap="Reds", alpha=0.45, extent=[0, sc.W, sc.H, 0], vmin=0, vmax=1)
for lm in sc.landmarks():
    ax[2].text(lm["x"], lm["y"], lm["name"], fontsize=6, color="white", bbox=dict(fc="k", alpha=0.5, pad=1))
ax[2].set_title(f"red = blocked for {prof}; labels = landmarks")
for a in ax: a.axis("off")
plt.tight_layout()
os.makedirs(f"{C.OUT}/figures", exist_ok=True)
out = f"{C.OUT}/figures/{args.task}.png"
plt.savefig(out, dpi=110); print("Saved", out)
