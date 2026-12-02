"""Path planning through a crowd: cost map, A*, landmark directions, drawing, scoring.

Pure numpy/scipy/PIL - no GPU, no torch. Every system and script uses these functions,
so planning and scoring rules live in exactly one place.

Coordinates
  px   = (x, y) in original image pixels (1024 x 768 for Part B)
  cell = (row, col) in the density grid (H/8 x W/8 = 96 x 128 for Part B)
"""
import json, heapq, math, os
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw, ImageFont

import nav_config as C


# ======================================================================= labels
_ADE = None


def ade_names():
    """{id: name} for the 150 ADE20K classes (written by save_segmentation.py)."""
    global _ADE
    if _ADE is None:
        with open(C.ADE_LABELS_JSON) as f:
            _ADE = {int(k): v for k, v in json.load(f).items()}
    return _ADE


def ids_for(names):
    n2i = {v: k for k, v in ade_names().items()}
    return [n2i[n] for n in names if n in n2i]


# ======================================================================= perspective
_PERSP = None


def perspective():
    """pixels-per-metre as a linear function of normalised image row (0 = top, 1 = bottom)."""
    global _PERSP
    if _PERSP is None:
        top_bottom = C.PERSPECTIVE_MANUAL
        if top_bottom is None and os.path.exists(C.PERSPECTIVE_JSON):
            with open(C.PERSPECTIVE_JSON) as f:
                fit = json.load(f)
            top_bottom = (fit["top"], fit["bottom"]) if fit.get("ok") else None
        if top_bottom is None:
            top_bottom = C.PERSPECTIVE_FALLBACK
        top, bottom = map(float, top_bottom)
        _PERSP = {"a": bottom - top, "b": top, "lo": 0.5 * min(top, bottom), "hi": 1.5 * max(top, bottom),
                  "top": top, "bottom": bottom}
    return _PERSP


def ppm_at(y_norm):
    p = perspective()
    return np.clip(p["a"] * np.asarray(y_norm, float) + p["b"], p["lo"], p["hi"])


# ======================================================================= scene
class Scene:
    """One frame: predicted density, scene labels, geometry. heads = true heads (scoring only)."""

    def __init__(self, density, labels, W, H, heads=None, image=None, name=None):
        self.D_head = np.asarray(density, float)                      # density where the HEADS are
        self.Hd, self.Wd = self.D_head.shape
        self.W, self.H = W, H
        self.cy, self.cx = H / self.Hd, W / self.Wd                 # pixels per cell (8, 8)
        self.L = None if labels is None else np.asarray(labels)
        self.heads, self.image, self.name = heads, image, name
        rows_y = (np.arange(self.Hd) + 0.5) * self.cy
        self.ppm = ppm_at(rows_y / H)                                # px per metre, per row
        self.mpc = self.cy / self.ppm                                # metres per cell, per row
        self.D = self.to_feet(self.D_head)                           # density where people STAND
        self.heads_feet = None if heads is None else self.heads_to_feet(heads)
        self._lm = None
        self._masks()

    # ---- masks from segmentation
    def _isin(self, names):
        if self.L is None:
            return np.zeros((self.Hd, self.Wd), bool)
        return np.isin(self.L, ids_for(names))

    def _masks(self):
        if self.L is None:                                           # no segmentation: all walkable
            self.walkable = np.ones((self.Hd, self.Wd), bool)
        else:
            stairs_all = sum(C.AVOID_GROUPS.values(), [])
            walk = self._isin(C.WALK_CLASSES + C.PERSON_CLASSES + C.CARRIED_CLASSES + stairs_all)
            holes, n = ndimage.label(~walk)                          # fill tiny mislabelled holes
            if n:
                sizes = ndimage.sum(np.ones_like(holes), holes, range(1, n + 1))
                border = set(np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]])))
                small = [i + 1 for i, s in enumerate(sizes) if s < 6 and (i + 1) not in border]
                walk |= np.isin(holes, small)
            self.walkable = walk
        self.road = self._isin(C.ROAD_CLASSES)
        self.rough = self._isin(C.ROUGH_CLASSES)
        self.group = {g: self._isin(names) for g, names in C.AVOID_GROUPS.items()}

    # ---- heads -> body: a person covers the photo from their head down to their feet (further near
    #      the camera). Spread each head's count evenly down that span, so the map covers where the
    #      person actually is, and the top of the view is not left empty.
    def _foot_shift_px(self, y):
        return C.FOOT_OFFSET_M * ppm_at(np.clip(y, 0, self.H) / self.H)

    def to_feet(self, D_head):
        D_head = np.asarray(D_head, float)
        out = np.zeros_like(D_head)
        rows_y = (np.arange(self.Hd) + 0.5) * self.cy
        span = np.maximum(1, np.round(self._foot_shift_px(rows_y) / self.cy).astype(int) + 1)
        for r in range(self.Hd):
            hi = min(self.Hd, r + span[r])
            out[r:hi] += D_head[r] / span[r]                     # the part below the frame is dropped
        return out

    def heads_to_feet(self, heads):
        h = np.asarray(heads, float).copy()
        if len(h):
            h[:, 1] = h[:, 1] + self._foot_shift_px(h[:, 1])
        return h

    def body_points(self, heads, n=4):
        """n points from each head down to its feet (for distance-to-person checks)."""
        h = np.asarray(heads, float)
        if not len(h):
            return np.zeros((0, 2)), np.zeros(0, int)
        sh = self._foot_shift_px(h[:, 1])
        t = np.linspace(0, 1, n)
        pts = np.stack([np.repeat(h[:, 0], n), (h[:, 1][:, None] + sh[:, None] * t).ravel()], 1)
        return pts, np.repeat(np.arange(len(h)), n)

    # ---- conversions
    def px_to_cell(self, p):
        x, y = p
        return (int(np.clip(y / self.cy, 0, self.Hd - 1)), int(np.clip(x / self.cx, 0, self.Wd - 1)))

    def cell_to_px(self, rc):
        r, c = rc
        return ((c + 0.5) * self.cx, (r + 0.5) * self.cy)

    def ppm_px(self, y):
        return float(ppm_at(np.clip(y, 0, self.H) / self.H))

    # ---- landmarks (connected regions of landmark classes)
    def landmarks(self):
        if self._lm is not None:
            return self._lm
        self._lm = []
        if self.L is None:
            return self._lm
        n2i = {v: k for k, v in ade_names().items()}
        for cls, friendly, prio in C.LANDMARKS:
            if cls not in n2i:
                continue
            lab, n = ndimage.label(self.L == n2i[cls])
            for i in range(1, n + 1):
                rr, cc = np.nonzero(lab == i)
                if len(rr) < C.LANDMARK_MIN_CELLS or len(rr) > C.LANDMARK_MAX_FRAC * self.Hd * self.Wd:
                    continue                                          # specks, or regions too big to point at
                # anchor = lowest point of the region (where it meets the ground), centred horizontally
                y = (rr.max() + 0.5) * self.cy
                x = (cc.mean() + 0.5) * self.cx
                self._lm.append(dict(name=friendly, x=float(x), y=float(y), area=int(len(rr)), prio=prio))
        return self._lm


def load_scene(split, name, with_heads=False, density="pred"):
    """density='pred' -> DM-Count map; 'gt' -> map built from the true heads."""
    W, H = Image.open(C.image_path(split, name)).size
    D = np.load(f"{C.DENSITY_DIR}/{split}/{name}.npy")
    seg_path = f"{C.SEG_DIR}/{split}/{name}.npy"
    L = np.load(seg_path) if os.path.exists(seg_path) else None
    heads = C.load_heads(split, name) if (with_heads or density == "gt") else None
    if density == "gt":
        D = heads_to_density(heads, W, H, *D.shape)
    return Scene(D, L, W, H, heads=heads, image=C.image_path(split, name), name=name)


def heads_to_density(heads, W, H, Hd, Wd, sigma=1.0):
    """True density on the planning grid: one unit per head, lightly blurred."""
    g = np.zeros((Hd, Wd))
    if len(heads):
        r = np.clip((heads[:, 1] / H * Hd).astype(int), 0, Hd - 1)
        c = np.clip((heads[:, 0] / W * Wd).astype(int), 0, Wd - 1)
        np.add.at(g, (r, c), 1.0)
    return ndimage.gaussian_filter(g, sigma) if sigma else g


# ======================================================================= cost map
_SIGMAS = np.array([0.5, 1, 1.5, 2, 3, 4, 6, 8, 12])


def _rowwise_blur(img, sigma_rows):
    """Gaussian blur whose width changes per row (bigger near the camera)."""
    stack = np.stack([ndimage.gaussian_filter(img, s, mode="nearest") for s in _SIGMAS])
    s = np.clip(sigma_rows, _SIGMAS[0], _SIGMAS[-1])
    hi = np.clip(np.searchsorted(_SIGMAS, s), 1, len(_SIGMAS) - 1)
    lo = hi - 1
    t = (s - _SIGMAS[lo]) / (_SIGMAS[hi] - _SIGMAS[lo])
    rows = np.arange(img.shape[0])
    return (1 - t)[:, None] * stack[lo, rows] + t[:, None] * stack[hi, rows]


def _edge_mask(scene):
    """Cells next to the frame border: people just outside the photo can't be seen, so don't hug it."""
    m = np.zeros((scene.Hd, scene.Wd), bool)
    k = C.EDGE_CELLS
    m[:k], m[-k:], m[:, :k], m[:, -k:] = True, True, True, True
    return m


def costmap(scene, profile, density=None, relax=()):
    """Per-cell cost of walking 1 m, plus the blocked mask.

    relax: subset of {"clearance", "avoid", "walkable"} - rules dropped when no route exists.
    """
    P = C.PROFILES[profile]
    D = scene.D if density is None else scene.to_feet(density)    # densities passed in are head maps
    rho = D * (scene.ppm[:, None] ** 2) / (scene.cy * scene.cx)       # people per m^2
    reach_m = P["width_m"] / 2 + C.PERSONAL_SPACE_M
    rho_s = _rowwise_blur(rho, reach_m / scene.mpc / 2)               # density around the person

    hard = np.zeros_like(scene.walkable) if "walkable" in relax else ~scene.walkable
    avoid = np.zeros_like(hard)
    for g in P["avoid"]:
        avoid |= scene.group[g]
    blocked = hard | (avoid if "avoid" not in relax else False)
    if "clearance" not in relax and blocked.any() and not blocked.all():
        dist_cells = ndimage.distance_transform_edt(~blocked)
        blocked = blocked | ((dist_cells - 0.5) * scene.mpc[:, None] < P["width_m"] / 2)

    stairs_any = scene.group["stairs"] | scene.group["escalator"]
    cpm = (1.0 + P["crowd_weight"] * rho_s + P["road_penalty"] * scene.road
           + P["rough_penalty"] * scene.rough + P["stairs_penalty"] * stairs_any
           + C.OVER_DENSITY_PENALTY * (rho_s > P["max_density"]) + C.EDGE_PENALTY * _edge_mask(scene))
    return dict(cpm=cpm, blocked=blocked, hard=hard | avoid, rho=rho, rho_s=rho_s)


# ======================================================================= A*
_NB = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
       (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]


def astar(cpm, blocked, mpc, start, goal):
    """Cheapest 8-connected route on the grid. Returns list of cells or None."""
    Hd, Wd = cpm.shape
    if blocked[start] or blocked[goal]:
        return None
    g = np.full((Hd, Wd), np.inf)
    parent = -np.ones((Hd, Wd), dtype=np.int64)
    closed = np.zeros((Hd, Wd), bool)
    hmin = float(mpc.min())
    gr, gc = goal
    g[start] = 0.0
    heap = [(0.0, 0.0, start[0], start[1])]
    while heap:
        _, gcost, r, c = heapq.heappop(heap)
        if closed[r, c]:
            continue
        closed[r, c] = True
        if (r, c) == goal:
            break
        for dr, dc, step in _NB:
            nr, nc = r + dr, c + dc
            if nr < 0 or nc < 0 or nr >= Hd or nc >= Wd or blocked[nr, nc] or closed[nr, nc]:
                continue
            if dr and dc and (blocked[r + dr, c] or blocked[r, c + dc]):
                continue                                              # no cutting corners
            ng = gcost + step * 0.5 * (mpc[r] + mpc[nr]) * 0.5 * (cpm[r, c] + cpm[nr, nc])
            if ng < g[nr, nc]:
                g[nr, nc] = ng
                parent[nr, nc] = r * Wd + c
                h = math.hypot(nr - gr, nc - gc) * hmin
                heapq.heappush(heap, (ng + h, ng, nr, nc))
    if not closed[goal]:
        return None
    path, cur = [], goal[0] * Wd + goal[1]
    while cur != -1:
        path.append(divmod(int(cur), Wd))
        cur = parent[path[-1]]
    return path[::-1]


def _snap(cell, blocked):
    if not blocked[cell]:
        return cell
    _, (ri, ci) = ndimage.distance_transform_edt(blocked, return_indices=True)
    return (int(ri[cell]), int(ci[cell]))


def rdp(points, eps):
    """Ramer-Douglas-Peucker line simplification."""
    pts = np.asarray(points, float)
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    n = np.hypot(*ab)
    d = (np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / n if n
         else np.hypot(*(pts - a).T))
    i = int(np.argmax(d))
    if d[i] > eps:
        return np.vstack([rdp(pts[:i + 1], eps)[:-1], rdp(pts[i:], eps)])
    return np.array([a, b])


RELAX_ORDER = [(), ("clearance",), ("clearance", "avoid"), ("clearance", "avoid", "walkable")]


def plan(scene, profile, start_px, goal_px, density=None):
    """Plan a route. Returns dict with the drawn path (px), grid cells, and which rules had to be relaxed."""
    s, g = scene.px_to_cell(start_px), scene.px_to_cell(goal_px)
    for relax in RELAX_ORDER:
        cm = costmap(scene, profile, density, relax)
        s2, g2 = _snap(s, cm["blocked"]), _snap(g, cm["blocked"])
        cells = astar(cm["cpm"], cm["blocked"], scene.mpc, s2, g2)
        if cells:
            break
    if not cells:
        cells = [s, g]
    pts = [scene.cell_to_px(rc) for rc in cells]
    path = rdp([tuple(start_px)] + pts + [tuple(goal_px)], eps=0.75 * scene.cx)
    return dict(cells=[list(map(int, rc)) for rc in cells], path=[[float(x), float(y)] for x, y in path],
                relaxed=list(relax), costmap=cm)


# ======================================================================= geometry helpers
def sample_polyline(path, step_px=2.0):
    """Points every step_px along a polyline, with the length (px) each sample stands for."""
    path = np.asarray(path, float)
    out, w = [], []
    for a, b in zip(path[:-1], path[1:]):
        L = float(np.hypot(*(b - a)))
        n = max(1, int(math.ceil(L / step_px)))
        t = (np.arange(n) + 0.5) / n
        out.append(a + t[:, None] * (b - a))
        w.append(np.full(n, L / n))
    if not out:
        return np.zeros((0, 2)), np.zeros(0)
    return np.vstack(out), np.concatenate(w)


def dist_to_polyline(points, path):
    """Distance (px) from each point to a polyline."""
    P = np.asarray(points, float).reshape(-1, 2)
    path = np.asarray(path, float)
    if len(path) == 1:
        return np.hypot(*(P - path[0]).T)
    best = np.full(len(P), np.inf)
    for a, b in zip(path[:-1], path[1:]):
        ab = b - a
        L2 = float(ab @ ab)
        t = np.zeros(len(P)) if L2 == 0 else np.clip(((P - a) @ ab) / L2, 0, 1)
        best = np.minimum(best, np.hypot(*(P - (a + t[:, None] * ab)).T))
    return best


def people_near(scene, path, density, reach_m):
    """Sum of a density map within reach_m (metres) of the path."""
    rr, cc = np.mgrid[0:scene.Hd, 0:scene.Wd]
    centres = np.stack([(cc.ravel() + 0.5) * scene.cx, (rr.ravel() + 0.5) * scene.cy], 1)
    d_m = dist_to_polyline(centres, path) / np.repeat(scene.ppm, scene.Wd)
    return float(np.asarray(density).ravel()[d_m <= reach_m].sum())


def polyline_cost(scene, cm, path):
    """Cost of any polyline on a cost map (used to compare every system on equal terms)."""
    S, w = sample_polyline(path)
    if not len(S):
        return dict(cost=float("nan"), length_m=0.0, blocked_frac=float("nan"))
    inside = (S[:, 0] >= 0) & (S[:, 0] < scene.W) & (S[:, 1] >= 0) & (S[:, 1] < scene.H)
    r = np.clip((S[:, 1] / scene.cy).astype(int), 0, scene.Hd - 1)
    c = np.clip((S[:, 0] / scene.cx).astype(int), 0, scene.Wd - 1)
    m = w / scene.ppm[r]
    bad = cm["hard"][r, c] | ~inside
    cost = float((m * (cm["cpm"][r, c] + C.BLOCKED_PENALTY * bad)).sum())
    return dict(cost=cost, length_m=float(m.sum()), blocked_frac=float((w * bad).sum() / w.sum()))


# ======================================================================= directions
def _cross(u, v):
    return u[0] * v[1] - u[1] * v[0]       # image coords (y down): > 0 means v is to the RIGHT of u


def _side(direction, to_point):
    d = np.asarray(direction, float); p = np.asarray(to_point, float)
    nd, np_ = np.hypot(*d), np.hypot(*p)
    if nd == 0 or np_ == 0:
        return "ahead"
    ang = math.degrees(math.asin(np.clip(_cross(d, p) / (nd * np_), -1, 1)))
    if d @ p > 0 and abs(ang) < 20:
        return "ahead"
    return "right" if ang > 0 else "left"


def _where_on_route(frac):
    return "near the start" if frac < 0.3 else ("about halfway" if frac < 0.7 else "near the destination")


def describe(scene, profile, planned, start_px, goal_px, density=None):
    """Turn a planned route into facts + landmark steps. All numbers come from code."""
    P = C.PROFILES[profile]
    D = scene.D if density is None else scene.to_feet(density)
    cm = planned["costmap"]
    reach_m = P["width_m"] / 2 + C.PERSONAL_SPACE_M
    path = np.asarray(planned["path"], float)

    # --- waypoints and segments (merge very short ones)
    wp = rdp(path, eps=2.5 * scene.cx)
    segs = []
    for a, b in zip(wp[:-1], wp[1:]):
        L = float(np.hypot(*(b - a))) / scene.ppm_px((a[1] + b[1]) / 2)
        if segs and L < 2.0:
            segs[-1] = (segs[-1][0], b, segs[-1][2] + L)
        else:
            segs.append((a, b, L))

    lms = scene.landmarks()
    steps, used = [], set()
    prev_dir = None
    for i, (a, b, L) in enumerate(segs):
        d = b - a
        best, best_score = None, 0.0
        for k, lm in enumerate(lms):
            p = np.array([lm["x"], lm["y"]])
            dist_m = float(dist_to_polyline(p, [a, b])[0]) / scene.ppm_px(lm["y"])
            if dist_m > C.LANDMARK_RADIUS_M:
                continue
            t = float(np.clip(((p - a) @ d) / max(d @ d, 1e-9), 0, 1))     # prefer landmarks late in the segment
            score = lm["prio"] * math.sqrt(min(lm["area"], 80)) * (0.5 + t) / (1.0 + dist_m) * (0.3 if k in used else 1.0)
            if score > best_score:
                best, best_score = k, score
        turn = None
        if prev_dir is not None:
            n1, n2 = np.hypot(*prev_dir), np.hypot(*d)
            if n1 and n2:
                ang = math.degrees(math.atan2(_cross(prev_dir, d), prev_dir @ d))
                if abs(ang) > 25:
                    turn = "right" if ang > 0 else "left"
        step = dict(length_m=round(L, 1), turn=turn, landmark=None, side=None,
                    end=[round(float(b[0])), round(float(b[1]))])
        if best is not None:
            lm = lms[best]
            used.add(best)
            step["landmark"] = lm["name"]
            step["side"] = _side(d, [lm["x"] - a[0], lm["y"] - a[1]])
        steps.append(step)
        prev_dir = d

    # --- crowd facts: this route vs. the straight line
    direct = np.array([start_px, goal_px], float)
    on_route = people_near(scene, path, D, reach_m)
    on_direct = people_near(scene, direct, D, reach_m)
    S, _ = sample_polyline(direct, step_px=4)
    r = np.clip((S[:, 1] / scene.cy).astype(int), 0, scene.Hd - 1)
    c = np.clip((S[:, 0] / scene.cx).astype(int), 0, scene.Wd - 1)
    k = int(np.argmax(cm["rho_s"][r, c])) if len(S) else 0
    hotspot = dict(where=_where_on_route(k / max(len(S) - 1, 1)),
                   density=round(float(cm["rho_s"][r[k], c[k]]), 2) if len(S) else 0.0)
    near_lm = [lm["name"] for lm in lms
               if len(S) and math.hypot(lm["x"] - S[k, 0], lm["y"] - S[k, 1]) / scene.ppm_px(lm["y"]) < 4]
    hotspot["landmark"] = near_lm[0] if near_lm else None

    # --- stretches of the chosen route that are still too crowded
    Sp, _ = sample_polyline(path, step_px=4)
    rp = np.clip((Sp[:, 1] / scene.cy).astype(int), 0, scene.Hd - 1)
    cp = np.clip((Sp[:, 0] / scene.cx).astype(int), 0, scene.Wd - 1)
    too_dense = cm["rho_s"][rp, cp] > P["max_density"] if len(Sp) else np.zeros(0, bool)

    warnings = []
    if "avoid" in planned["relaxed"]:
        warnings.append(f"No route without {' or '.join(P['avoid'])} was found; this route uses them.")
    if "walkable" in planned["relaxed"]:
        warnings.append("No clear walkable route was found in this view; this is a best guess.")
    if too_dense.any():
        frac = float(np.argmax(too_dense)) / max(len(Sp) - 1, 1)
        warnings.append(f"Part of the route is still crowded ({_where_on_route(frac)}); go slowly there.")
    if "clearance" in planned["relaxed"] and "avoid" not in planned["relaxed"]:
        warnings.append(f"Some gaps on this route may be narrower than {P['width_m']} m.")

    return dict(profile=profile, profile_label=P["label"],
                length_m=round(sum(s[2] for s in segs), 1),
                people_near_route=round(on_route, 1), people_near_direct=round(on_direct, 1),
                hotspot=hotspot, steps=steps, warnings=warnings,
                landmarks_used=sorted({s["landmark"] for s in steps if s["landmark"]}))


def step_text(step, i, n):
    L, lm, side, turn = step["length_m"], step["landmark"], step["side"], step["turn"]
    lead = "Start by heading" if i == 0 else (f"Bear {turn} and go" if turn else "Continue")
    if lm and side == "ahead":
        body = f"{lead} toward the {lm} for about {L:.0f} m"
    elif lm:
        body = f"{lead} about {L:.0f} m, keeping the {lm} on your {side}"
    else:
        body = f"{lead} about {L:.0f} m" if i else f"{lead} forward about {L:.0f} m"
    if i == n - 1:
        body += ", to reach your destination"
    return body + "."


def why_text(f):
    saved = f["people_near_direct"] - f["people_near_route"]
    hs = f["hotspot"]
    where = f"near the {hs['landmark']}" if hs["landmark"] else hs["where"]
    if saved >= 3:
        s = (f"The direct way passes a busy area {where} (about {f['people_near_direct']:.0f} people close by); "
             f"this route has about {f['people_near_route']:.0f}.")
    else:
        s = f"The direct way is fairly clear, so this route stays close to it (about {f['people_near_route']:.0f} people close by)."
    return s


def template_answer(facts):
    """Baseline C: the route in fixed sentences, no language model."""
    n = len(facts["steps"])
    return dict(directions=[step_text(s, i, n) for i, s in enumerate(facts["steps"])],
                why=why_text(facts) + (" " + " ".join(facts["warnings"]) if facts["warnings"] else ""))


# ======================================================================= drawing
def _font(size):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_markers(img, start_px=None, goal_px=None, r=14):
    img = img.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    f = _font(int(r * 1.3))
    for p, col, t in [(start_px, (0, 200, 0), "S"), (goal_px, (230, 0, 0), "G")]:
        if p is None:
            continue
        x, y = p
        d.ellipse([x - r, y - r, x + r, y + r], fill=col, outline="white", width=3)
        d.text((x, y), t, fill="white", font=f, anchor="mm")
    return img


def draw_route(img, path, start_px, goal_px, color=(0, 170, 255), width=7):
    img = img.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    pts = [tuple(map(float, p)) for p in path]
    if len(pts) >= 2:
        d.line(pts, fill=(255, 255, 255), width=width + 4, joint="curve")
        d.line(pts, fill=color, width=width, joint="curve")
    return draw_markers(img, start_px, goal_px)


# ======================================================================= scoring
def path_metrics(scene, profile, path, start_px, goal_px, gt_cm, opt_cost):
    """Score one path against the TRUE crowd (scene.heads) and the true-density cost map."""
    P = C.PROFILES[profile]
    out = dict(valid=False, reached=False)          # invalid paths count as not reaching the goal
    if path is None or len(path) < 2:
        return out
    path = np.asarray(path, float)
    out["valid"] = True
    out["start_err_m"] = float(np.hypot(*(path[0] - start_px))) / scene.ppm_px(start_px[1])
    out["goal_err_m"] = float(np.hypot(*(path[-1] - goal_px))) / scene.ppm_px(goal_px[1])
    out["reached"] = out["start_err_m"] <= C.REACH_M and out["goal_err_m"] <= C.REACH_M
    pc = polyline_cost(scene, gt_cm, path)
    out.update(length_m=pc["length_m"], blocked_frac=pc["blocked_frac"], cost=pc["cost"])
    out["cost_ratio"] = pc["cost"] / opt_cost if opt_cost and opt_cost > 0 else float("nan")
    # avoided classes crossed (e.g. stairs for a wheelchair)
    S, w = sample_polyline(path)
    r = np.clip((S[:, 1] / scene.cy).astype(int), 0, scene.Hd - 1)
    c = np.clip((S[:, 0] / scene.cx).astype(int), 0, scene.Wd - 1)
    av = np.zeros(len(S), bool)
    for g in P["avoid"]:
        av |= scene.group[g][r, c]
    out["avoid_violation"] = bool(av.any())
    # true people close to the path
    heads = scene.heads if scene.heads is not None else np.zeros((0, 2))
    if len(heads):
        pts, who = scene.body_points(heads)                       # head ... feet of every true person
        inside = pts[:, 1] < scene.H
        d_px = dist_to_polyline(pts, path)
        d_m = np.where(inside, d_px / ppm_at(np.clip(pts[:, 1], 0, scene.H) / scene.H), np.inf)
        per_person = np.full(len(heads), np.inf)
        np.minimum.at(per_person, who, d_m)
        out["people_within_reach"] = int((per_person <= P["width_m"] / 2 + C.PERSONAL_SPACE_M).sum())
        out["min_clearance_m"] = float(per_person.min())
    else:
        out["people_within_reach"], out["min_clearance_m"] = 0, float("nan")
    return out
