"""Prompts and answer parsers shared by every system, the teacher and the demo. No torch here."""
import json, re
import numpy as np
import nav_config as C

PROFILE_DESC = """- wheelchair: uses a wheelchair or mobility scooter (or is pushing someone in one)
- limited_mobility: elderly, slow walking, cane, crutches, walker, injury, visually impaired
- pram: pushing a pram, stroller, pushchair, trolley or wheeled luggage
- default: anyone else"""


# ----------------------------------------------------------------- JSON helpers
def parse_json(raw):
    try:
        return json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        return None


# ----------------------------------------------------------------- request parsing
def prompt_parse(request):
    return f"""Read this request from someone who wants walking directions through a crowded place.
Request: "{request}"

Which profile fits the person who will be moving? Choose exactly one:
{PROFILE_DESC}
Also copy the destination they mention, in their words, or null if they don't name one.

Answer ONLY with JSON: {{"profile": "...", "goal": "..." or null}}"""


_RULES = [
    ("wheelchair", r"wheel ?chair|mobility scooter|chair with wheels"),
    ("pram", r"\bpram|stroller|push ?chair|buggy|trolley|suitcase|luggage|baby carriage"),
    ("limited_mobility", r"elderly|old age|\b[6-9]\d years old|slow(ly)? on|walk(s|ing)? slow|cane|crutch|walker|"
                         r"bad (hip|knee|leg|back)|injur|sprain|limp|visually impaired|blind"),
]


def parse_request_rules(request):
    """Keyword fallback (and baseline C's parser)."""
    t = request.lower()
    for prof, pat in _RULES:
        if re.search(pat, t):
            return prof
    return "default"


def validate_parse(ans, request):
    """Use the model's profile if it is one of ours; otherwise fall back to keyword rules."""
    if ans and str(ans.get("profile", "")).strip().lower() in C.PROFILES:
        return str(ans["profile"]).strip().lower(), ans.get("goal"), "model"
    return parse_request_rules(request), (ans or {}).get("goal"), "rules"


# ----------------------------------------------------------------- baseline A / B
def _scale(p, s):
    return [round(p[0] * s[0]), round(p[1] * s[1])]


def prompt_path(request, view_wh, start_v, goal_v, density_grid=None):
    """A (photo only) and B (photo + crowd counts): Qwen must produce the path itself."""
    W, H = view_wh
    counts = ""
    if density_grid is not None:
        g = np.asarray(density_grid)
        rows, cols = g.shape
        lines = "\n".join(f"  row {i + 1}: " + " ".join(f"{v:.1f}" for v in g[i]) for i in range(rows))
        counts = f"""
A crowd counter measured how many people are in each part of the image. The image is split into
{rows} rows x {cols} columns (each part is {W / cols:.0f} x {H / rows:.0f} pixels; row 1 is the top,
column 1 is the left). People per part:
{lines}
"""
    return f"""A person asked: "{request}"
The image is {W} x {H} pixels. The green circle S at ({start_v[0]}, {start_v[1]}) is where they are now.
The red circle G at ({goal_v[0]}, {goal_v[1]}) is where they want to go.
{counts}
Plan a walking route from S to G that suits this person: stay on ground people can walk on,
avoid walls, obstacles and anything unsuitable for them, and pass as few people as possible.

Answer ONLY with JSON:
{{"path": [[x, y], [x, y], ...], "directions": "short directions for the person"}}
The path must use pixel coordinates of this image, start at S, end at G, and have 3 to 12 points."""


def coarse_grid(density, rows=6, cols=8):
    D = np.asarray(density)
    hs = np.linspace(0, D.shape[0], rows + 1).astype(int)
    ws = np.linspace(0, D.shape[1], cols + 1).astype(int)
    return np.array([[D[hs[i]:hs[i + 1], ws[j]:ws[j + 1]].sum() for j in range(cols)] for i in range(rows)])


def parse_path(ans, view_wh, orig_wh):
    """Path from a Qwen answer, rescaled from Qwen's view size to original pixels."""
    if not ans:
        return None
    pts = ans.get("path") or ans.get("points") or ans.get("route")
    if not isinstance(pts, list):
        return None
    sx, sy = orig_wh[0] / view_wh[0], orig_wh[1] / view_wh[1]
    out = []
    for p in pts:
        if isinstance(p, dict):
            p = p.get("point_2d") or [p.get("x"), p.get("y")]
        try:
            out.append([float(p[0]) * sx, float(p[1]) * sy])
        except (TypeError, ValueError, IndexError):
            continue
    return out if len(out) >= 2 else None


# ----------------------------------------------------------------- hybrid H
def facts_block(f):
    lines = []
    for i, s in enumerate(f["steps"], 1):
        parts = [f"{s['length_m']:.0f} m"]
        if s["turn"]:
            parts.append(f"bear {s['turn']} at the start of this step")
        if s["landmark"]:
            parts.append(f"landmark: {s['landmark']} ({'straight ahead' if s['side'] == 'ahead' else 'on your ' + s['side']})")
        lines.append(f"  {i}. " + "; ".join(parts))
    hs = f["hotspot"]
    hs_where = f"near the {hs['landmark']}" if hs["landmark"] else hs["where"]
    warn = "\n".join(f"- Warning: {w}" for w in f["warnings"])
    return f"""- Route length: about {f['length_m']:.0f} m
- People close to this route: about {f['people_near_route']:.0f}
- People close to the direct straight line: about {f['people_near_direct']:.0f} (busiest point: {hs_where})
- Steps:
{chr(10).join(lines)}
{warn}""".rstrip()


def prompt_hybrid(request, facts):
    return f"""A person asked: "{request}"
They are a {facts['profile_label']}.

The image shows the place. The blue line is the route our planner chose for them: the green circle S
is where they start and the red circle G is the destination. The planner already avoided crowds,
obstacles and anything unsuitable for this person.

Route facts measured by the planner. They are accurate: do not change the numbers, the order of the
steps, or any left/right word.
{facts_block(facts)}

Write directions this person can follow on the ground.
- Use the landmarks listed, and describe them by what they look like on the blue line if that helps.
- Only use "left" or "right" exactly where the steps above use them.
- Do not mention the camera, the image, pixels, or the top/bottom/corners of the picture.
- Do not guess about events or anything you cannot see.
- Add one sentence on why this route suits them, using the numbers above.

Answer ONLY with JSON: {{"directions": ["step 1", "step 2", ...], "why": "..."}}"""


def prompt_point(goal_text, view_wh):
    W, H = view_wh
    return f"""The image is {W} x {H} pixels. Find "{goal_text}" in the image and give the point on the
ground where a person would walk to reach it.
Answer ONLY with JSON: {{"point_2d": [x, y]}}"""


# ----------------------------------------------------------------- text checks (scoring + LoRA filter)
CAMERA_WORDS = ["image", "picture", "photo", "camera", "pixel", "top of", "bottom of", "top-left", "top-right",
                "bottom-left", "bottom-right", "corner of the"]
SPECULATION = ["possibly", "probably", "event", "attraction", "festival", "might be", "seems to be"]


def answer_text(ans):
    if not ans:
        return ""
    d = ans.get("directions", "")
    d = " ".join(map(str, d)) if isinstance(d, list) else str(d)
    return (d + " " + str(ans.get("why", ""))).strip()


def text_checks(ans, facts=None):
    t = answer_text(ans).lower()
    out = dict(json_ok=bool(ans) and bool(t),
               camera_words=any(w in t for w in CAMERA_WORDS),
               speculation=any(w in t for w in SPECULATION),
               n_words=len(t.split()))
    if facts is not None:
        lms = facts.get("landmarks_used", [])
        out["landmark_recall"] = (sum(l in t for l in lms) / len(lms)) if lms else float("nan")
        # left/right faithfulness: a sentence naming a step's landmark must not use the opposite side
        # (turn words like "bear left" are ignored; only "on/to your left/right" counts as a side)
        wrong = 0
        sents = re.split(r"[.;!?]", t)
        for s in facts["steps"]:
            if not s["landmark"] or s["side"] not in ("left", "right"):
                continue
            for sen in sents:
                sides = set(re.findall(r"(?:on|to) (?:your|the) (left|right)", sen))
                if s["landmark"] in sen and sides and s["side"] not in sides:
                    wrong += 1
                    break
        out["side_errors"] = wrong
    return out
