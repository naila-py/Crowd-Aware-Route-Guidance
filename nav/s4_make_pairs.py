"""Step 4: choose start/goal pairs, a user profile and a request for every photo (no GPU).

Starts are on walkable ground near the camera (bottom of the view), goals on walkable ground far
away (top of the view), crossing the scene: bottom-left -> far-right, bottom-centre -> far-centre,
bottom-right -> far-left. Pairs are fixed once, so every system is scored on the same tasks.

Output: results/nav/pairs_test.json (3 per photo), results/nav/pairs_train.json (2 per photo)
Run:    python nav/s4_make_pairs.py
"""
import json, os
import numpy as np
from scipy import ndimage
import nav_config as C
import nav

TARGETS = [(0.2, 0.8), (0.5, 0.5), (0.8, 0.2)]     # (start x, goal x) as fractions of width
PAIRS_PER_IMAGE = {"test": 3, "train": 2}


def make_pairs(scene, n):
    walk = scene.walkable
    lab, k = ndimage.label(walk)
    if k == 0:
        return []
    biggest = 1 + int(np.argmax(ndimage.sum(walk, lab, range(1, k + 1))))
    comp = lab == biggest
    rr, cc = np.nonzero(comp)
    if len(rr) < 50:
        return []
    near = (rr >= np.percentile(rr, 85)) & (rr <= scene.Hd - 5)   # bottom 15%, but not on the very edge
    if not near.any():
        near = rr >= np.percentile(rr, 85)
    far = rr <= np.percentile(rr, 15)      # top 15%
    pairs = []
    for sx, gx in TARGETS[:n]:
        i = np.argmin(np.abs(cc[near] - sx * scene.Wd) + 0.5 * (scene.Hd - 1 - rr[near]))
        j = np.argmin(np.abs(cc[far] - gx * scene.Wd) + 0.5 * rr[far])
        s = scene.cell_to_px((rr[near][i], cc[near][i]))
        g = scene.cell_to_px((rr[far][j], cc[far][j]))
        if abs(s[1] - g[1]) < 0.25 * scene.H and np.hypot(s[0] - g[0], s[1] - g[1]) < 0.35 * scene.W:
            continue                         # too short to be interesting
        pairs.append(([round(s[0]), round(s[1])], [round(g[0]), round(g[1])]))
    return pairs


rng = np.random.RandomState(42)
for split in ["test", "train"]:
    rows = []
    for idx, name in enumerate(C.list_images(split)):
        scene = nav.load_scene(split, name)
        n = PAIRS_PER_IMAGE[split]
        pairs = make_pairs(scene, 3)
        if split == "train" and len(pairs) > n:
            pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), n, replace=False))]
        for k, (s, g) in enumerate(pairs):
            prof = C.PROFILE_ORDER[(idx + k) % len(C.PROFILE_ORDER)]
            rows.append(dict(id=f"{name}_p{k}", image=name, pair=k, start=s, goal=g,
                             profile=prof, request=C.request_for(prof, idx + 2 * k)))
    path = C.PAIRS_JSON.format(split=split)
    with open(path, "w") as f:
        json.dump(rows, f, indent=0)
    profs = {p: sum(r["profile"] == p for r in rows) for p in C.PROFILE_ORDER}
    print(f"{split}: {len(rows)} tasks from {len(C.list_images(split))} photos -> {path}  {profs}")
