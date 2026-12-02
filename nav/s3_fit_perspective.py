"""Step 3: estimate how many pixels make one metre at each image row (no GPU).

Part B has no camera calibration. People further away look smaller, so the gap between two people
standing SIDE BY SIDE shrinks toward the top of the view. (Gaps between people one behind the other
are squashed by the camera tilt, so those are ignored.) From the training head positions:
  - for each head, the nearest neighbour roughly level with it (|dy| <= 0.25 |dx|)
  - per row band, the 25th percentile of that horizontal gap = people about SPACING_M apart
  - straight-line fit: pixels-per-metre = top + (bottom - top) * (row / height)
If the fit is not sensible, nav.py falls back to nav_config.PERSPECTIVE_FALLBACK, and you can always
set nav_config.PERSPECTIVE_MANUAL by hand. This is approximate and the same for every photo.

Output: results/nav/perspective.json, results/nav/perspective_fit.png
Run:    python nav/s3_fit_perspective.py
"""
import json, os
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
import nav_config as C

SPACING_M = 0.6      # side-by-side spacing of people standing close together
BINS = 12

ys, gaps = [], []
for name in C.list_images("train"):
    pts = C.load_heads("train", name)
    if len(pts) < 10:
        continue
    H = float(Image.open(C.image_path("train", name)).size[1])
    k = min(12, len(pts))
    _, idx = cKDTree(pts).query(pts, k=k)
    for i in range(len(pts)):
        d = pts[idx[i, 1:]] - pts[i]
        level = (np.abs(d[:, 1]) <= 0.25 * np.abs(d[:, 0])) & (np.abs(d[:, 0]) > 1)
        if level.any():
            ys.append(pts[i, 1] / H)
            gaps.append(np.abs(d[level, 0]).min())
ys, gaps = np.array(ys), np.array(gaps)

edges = np.linspace(0, 1, BINS + 1)
centres, ppm = [], []
print(f"{'rows':>12} {'heads':>7} {'gap q25 px':>11} {'px/m':>7}")
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (ys >= lo) & (ys < hi)
    if m.sum() >= 50:
        q = np.percentile(gaps[m], 25)
        centres.append((lo + hi) / 2); ppm.append(q / SPACING_M)
        print(f"{lo:5.2f}-{hi:4.2f} {m.sum():>7} {q:>11.1f} {q / SPACING_M:>7.1f}")
centres, ppm = np.array(centres), np.array(ppm)
a, b = np.polyfit(centres, ppm, 1)
top, bottom = float(b), float(a + b)
ok = top > 10 and bottom > 1.2 * top and bottom < 1000
res = {"top": top, "bottom": bottom, "ok": bool(ok), "spacing_m": SPACING_M,
       "bins": centres.tolist(), "ppm_bins": ppm.tolist(), "n_heads": int(len(ys))}
os.makedirs(C.OUT, exist_ok=True)
with open(C.PERSPECTIVE_JSON, "w") as f:
    json.dump(res, f, indent=1)
print(f"\nFit: {top:.1f} px/m at the top row -> {bottom:.1f} px/m at the bottom row  ({len(ys)} heads)")
print("Looks sensible, will be used." if ok else
      f"NOT sensible -> nav.py will use PERSPECTIVE_FALLBACK {C.PERSPECTIVE_FALLBACK} unless you set PERSPECTIVE_MANUAL.")
if C.PERSPECTIVE_MANUAL:
    print(f"Note: PERSPECTIVE_MANUAL = {C.PERSPECTIVE_MANUAL} is set in nav_config.py and overrides this fit.")

try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 3.5))
    plt.scatter(centres, ppm, label="side-by-side gap / 0.6 m")
    plt.plot([0, 1], [top, bottom], "r-", label="linear fit")
    plt.xlabel("row / image height (0 = top)"); plt.ylabel("pixels per metre"); plt.legend(); plt.tight_layout()
    plt.savefig(f"{C.OUT}/perspective_fit.png", dpi=120)
except Exception as e:
    print("plot skipped:", e)
