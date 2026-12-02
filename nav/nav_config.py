"""Shared settings for the crowd-navigation pipeline.

Every script in nav/ imports this file. It does NOT import torch, so GPU scripts
can call set_gpu() before torch is loaded.
"""
import os, sys, glob

# ---------------------------------------------------------------- paths
ROOT = os.environ.get("CROWD_ROOT", "/usr1/home/s126mdg25_01/crowdmllm")
HF_HOME = f"{ROOT}/.cache/huggingface"
SHB = f"{ROOT}/data/original/ShanghaiTech/part_B"
SPLIT_DIR = {"train": f"{SHB}/train_data", "test": f"{SHB}/test_data"}

DMCOUNT_DIR = f"{ROOT}/DM-Count"
DMCOUNT_WEIGHTS = f"{DMCOUNT_DIR}/pretrained_models/DM-Count_pretrained_models/model_sh_B.pth"

SEG_MODEL = "nvidia/segformer-b5-finetuned-ade-640-640"   # ADE20K: 150 classes incl. floor, stairs, escalator
QWEN_3B = "Qwen/Qwen2.5-VL-3B-Instruct"
QWEN_7B = "Qwen/Qwen2.5-VL-7B-Instruct"

OUT = f"{ROOT}/results/nav"
DENSITY_DIR = f"{OUT}/density"          # density/<split>/IMG_n.npy   (DM-Count, H/8 x W/8)
SEG_DIR = f"{OUT}/seg"                  # seg/<split>/IMG_n.npy       (ADE20K label per density cell)
ADE_LABELS_JSON = f"{OUT}/ade_labels.json"
PERSPECTIVE_JSON = f"{OUT}/perspective.json"
PAIRS_JSON = f"{OUT}/pairs_{{split}}.json"
RUNS_DIR = f"{OUT}/runs"                # runs/<SYSTEM>_shb.jsonl
OVERLAY_DIR = f"{OUT}/overlays"         # overlays/<split>/<id>.png
LORA_DATA = f"{OUT}/lora_data/teacher_7b_nav_train.jsonl"
LORA_OUT = f"{ROOT}/checkpoints/lora_nav_v1"


def set_gpu(default="0"):
    """Call BEFORE importing torch. Reads --gpu N from the command line."""
    gpu = default
    if "--gpu" in sys.argv:
        gpu = sys.argv[sys.argv.index("--gpu") + 1]
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ["HF_HOME"] = HF_HOME


def list_images(split):
    """Image names (IMG_1, IMG_2, ...) sorted numerically."""
    paths = glob.glob(f"{SPLIT_DIR[split]}/images/*.jpg")
    return sorted((os.path.basename(p)[:-4] for p in paths), key=lambda n: int(n[4:]))


def image_path(split, name):
    return f"{SPLIT_DIR[split]}/images/{name}.jpg"


def load_heads(split, name):
    """(N, 2) array of true head positions (x, y) in pixels."""
    from scipy.io import loadmat
    m = loadmat(f"{SPLIT_DIR[split]}/ground-truth/GT_{name}.mat")
    return m["image_info"][0, 0][0, 0][0].astype(float)


# ---------------------------------------------------------------- user profiles
# Everything the planner needs to know about a person. Numbers are design choices:
# change them here and every system/script picks them up.
#   width_m       space the person needs (clearance from walls/obstacles)
#   crowd_weight  how much one person per m^2 adds to the cost of 1 m of walking
#   max_density   people/m^2 above which a stretch is treated as "too crowded" (big penalty)
#   avoid         scene classes this person must not cross (hard block)
#   road_penalty  extra cost per metre on road (traffic)
#   rough_penalty extra cost per metre on grass / earth / sand
#   stairs_penalty extra cost per metre on stairs for people who CAN use them
PROFILES = {
    "wheelchair": dict(label="wheelchair user", width_m=1.0, crowd_weight=6.0, max_density=1.0,
                       avoid=["stairs", "escalator"], road_penalty=4.0, rough_penalty=3.0, stairs_penalty=0.0),
    "limited_mobility": dict(label="person with limited mobility (elderly, cane, crutches or walker)",
                             width_m=0.8, crowd_weight=4.0, max_density=1.5,
                             avoid=["escalator"], road_penalty=3.0, rough_penalty=1.5, stairs_penalty=2.0),
    "pram": dict(label="person pushing a pram, stroller or luggage", width_m=0.8, crowd_weight=3.0,
                 max_density=1.5, avoid=["stairs", "escalator"], road_penalty=3.0, rough_penalty=1.5,
                 stairs_penalty=0.0),
    "default": dict(label="pedestrian", width_m=0.5, crowd_weight=2.0, max_density=3.0,
                    avoid=[], road_penalty=2.0, rough_penalty=0.3, stairs_penalty=0.3),
}
PROFILE_ORDER = ["wheelchair", "limited_mobility", "pram", "default"]

PERSONAL_SPACE_M = 0.5      # extra buffer around the person when counting nearby people
OVER_DENSITY_PENALTY = 50.0 # added cost per metre when density > profile max_density
BLOCKED_PENALTY = 20.0      # scoring only: cost per metre for walking through walls / avoided areas
REACH_M = 3.0               # scoring: path must start/end within this many metres of start/goal

# Pixels per metre at the (top row, bottom row) of the view. None = use s3_fit_perspective.py's fit.
# Set by hand, e.g. (60, 280), if the fit looks wrong (measure a person's shoulders ~0.45 m near the
# top and near the bottom of a few photos). Used for every photo.
PERSPECTIVE_MANUAL = None
PERSPECTIVE_FALLBACK = (60.0, 260.0)   # used if there is no fit yet, or the fit is not sensible
# Head-to-feet distance in the image, in metres at that row's scale. Crowd maps mark HEADS; each person's
# count is spread from the head down to the feet (measured ~1.3 m on IMG_10/11).
FOOT_OFFSET_M = 1.3
EDGE_CELLS = 3              # cells next to the photo border ...
EDGE_PENALTY = 3.0          # ... cost this much extra per metre (people just outside the frame are unseen)

# ---------------------------------------------------------------- scene classes (ADE20K names)
WALK_CLASSES = ["floor", "road", "sidewalk", "path", "earth", "grass", "field", "sand", "land",
                "dirt track", "rug", "runway", "bridge", "pier", "stage"]
PERSON_CLASSES = ["person"]                      # people stand on walkable ground
CARRIED_CLASSES = ["bag", "apparel", "plaything", "ball", "basket"]   # carried by people, not fixed obstacles
ROAD_CLASSES = ["road"]
ROUGH_CLASSES = ["earth", "grass", "field", "sand", "land", "dirt track"]
AVOID_GROUPS = {"stairs": ["stairs", "stairway", "step"], "escalator": ["escalator"]}

# (ADE20K class, name used in directions, priority). Moving things (cars, people) are not landmarks.
LANDMARKS = [
    ("escalator", "escalator", 3.0), ("stairs", "stairs", 3.0), ("stairway", "stairs", 3.0), ("step", "steps", 2.5),
    ("rock", "stone bollard", 2.5), ("fountain", "fountain", 3.0), ("sculpture", "sculpture", 3.0), ("booth", "kiosk", 2.5),
    ("column", "pillar", 2.5), ("tree", "tree", 2.0), ("palm", "palm tree", 2.0),
    ("streetlight", "street lamp", 2.0), ("traffic light", "traffic light", 2.0),
    ("signboard", "sign", 1.8), ("trade name", "shop sign", 1.8), ("awning", "shop awning", 1.8),
    ("bench", "bench", 2.0), ("door", "doorway", 1.8), ("canopy", "canopy", 1.8), ("tent", "tent", 1.8),
    ("plant", "planter", 1.5), ("flower", "flower bed", 1.5), ("railing", "railing", 1.5),
    ("fence", "fence", 1.5), ("bannister", "railing", 1.5), ("pole", "pole", 1.2), ("flag", "flag", 1.2),
    ("ashcan", "bin", 1.2), ("bulletin board", "notice board", 1.5), ("poster", "poster", 1.0),
    ("screen", "screen", 1.2), ("clock", "clock", 1.5),
    ("building", "building", 0.4), ("house", "building", 0.4), ("skyscraper", "building", 0.4),
]
LANDMARK_MIN_CELLS = 4      # ignore specks smaller than this many density cells
LANDMARK_MAX_FRAC = 0.06    # ignore regions bigger than 6% of the view (whole facades are not landmarks)
LANDMARK_RADIUS_M = 6.0     # only name landmarks this close to the route

# ---------------------------------------------------------------- requests
# Benchmark requests: one is picked per (image, pair). {goal} is replaced by the goal phrase.
REQUEST_TEMPLATES = {
    "wheelchair": ["I'm a wheelchair user, help me get to {goal} avoiding the crowd.",
                   "I use a wheelchair. Can you give me a path to {goal}?",
                   "Wheelchair here - what's the least crowded way to {goal}?"],
    "limited_mobility": ["I'm elderly and walk slowly, please find me a calm route to {goal}.",
                         "I walk with a cane, how do I get to {goal} without getting pushed around?",
                         "I'm on crutches. Give me a less crowded path to {goal}."],
    "pram": ["I'm pushing a pram, how do I get to {goal}?",
             "I have a stroller with me, find a route to {goal} with space.",
             "Dragging a big suitcase - best path to {goal}?"],
    "default": ["Help me get to {goal} through the least crowded path.",
                "What's the quickest way to {goal} that avoids the crowd?",
                "I want to reach {goal}, please give me a path."],
}
BENCH_GOAL_PHRASE = "the red marker"

# Hand-written request set for scoring the request parser (text, true profile).
PARSE_EVAL = [
    ("I'm a wheelchair user, help me navigate this location, give me a path", "wheelchair"),
    ("I use a power wheelchair and need to reach the exit", "wheelchair"),
    ("on a mobility scooter, how do I get through here?", "wheelchair"),
    ("My dad is in a wheelchair, we need to get to the bus stop", "wheelchair"),
    ("wheelchair, avoid stairs please", "wheelchair"),
    ("I can't walk, I'm in a chair with wheels. Route to the station?", "wheelchair"),
    ("Pushing my mum's wheelchair, which way is clearest?", "wheelchair"),
    ("I am 80 years old and slow on my feet", "limited_mobility"),
    ("I walk with a cane, find me a calm path", "limited_mobility"),
    ("on crutches after knee surgery, need to cross this area", "limited_mobility"),
    ("my grandmother uses a walker, where should we go?", "limited_mobility"),
    ("I have a bad hip and can't be bumped, route please", "limited_mobility"),
    ("elderly person here, help me get to the shops", "limited_mobility"),
    ("I'm visually impaired and use a white cane, guide me to the exit", "limited_mobility"),
    ("I sprained my ankle and walk slowly", "limited_mobility"),
    ("I'm pushing a pram, how do I get to the left exit?", "pram"),
    ("I have a stroller with twins, need space", "pram"),
    ("carrying a huge suitcase on wheels, best way through?", "pram"),
    ("with a baby buggy, avoid the escalator", "pram"),
    ("pushing a shopping trolley, need a route", "pram"),
    ("I have my toddler in a pushchair", "pram"),
    ("travelling with heavy luggage cart", "pram"),
    ("Help me get to the exit through the least crowded path", "default"),
    ("What's the fastest way across?", "default"),
    ("I just want to avoid people, I'm in a hurry", "default"),
    ("I'm claustrophobic, give me the emptiest route", "default"),
    ("show me a path to the red marker", "default"),
    ("I'm a tourist, how do I get to the big sign?", "default"),
    ("going for a run, which way is clear?", "default"),
    ("help me navigate this location", "default"),
    ("My friend and I want to get to the bus stop", "default"),
    ("I have a cold and want to keep my distance from people", "default"),
    # ---- second set: natural phrasings, written separately from the keyword rules
    ("I'm in a power chair, which way is clearest?", "wheelchair"),
    ("paraplegic, need a smooth route to the exit", "wheelchair"),
    ("I use a chair to get around, no steps please", "wheelchair"),
    ("wheelchiar user here, how do I get through?", "wheelchair"),
    ("on my electric scooter for mobility, best path?", "wheelchair"),
    ("my son is in a wheelchair and we're meeting his dad by the shops", "wheelchair"),
    ("I'm a manual chair user and can't do kerbs", "wheelchair"),
    ("Spinal injury, I roll everywhere. Route please", "wheelchair"),
    ("Need step-free access, I can't stand up", "wheelchair"),
    ("my mum's on a zimmer frame, where's the calmest way?", "limited_mobility"),
    ("I use a rollator, please avoid the busy bits", "limited_mobility"),
    ("had a knee replacement last month, go easy on me", "limited_mobility"),
    ("I'm 74 and get unsteady in crowds", "limited_mobility"),
    ("grandpa needs to stop and rest a lot, which route?", "limited_mobility"),
    ("I've got a walking stick and bad balance", "limited_mobility"),
    ("I'm partially sighted, I need a clear route", "limited_mobility"),
    ("leg in a cast, moving pretty slowly", "limited_mobility"),
    ("arthritis in both hips, I can't walk far or fast", "limited_mobility"),
    ("we've got the twins in the double buggy", "pram"),
    ("baby's asleep in the pushchair, need a smooth way through", "pram"),
    ("wheelie bag plus a backpack, how do I get to the exit?", "pram"),
    ("rolling carry-on with me, quickest path that isn't packed?", "pram"),
    ("pushing a delivery cart, which way has room?", "pram"),
    ("got a baby carriage and a toddler holding my hand", "pram"),
    ("I'm moving house and pulling a hand truck", "pram"),
    ("travel system with the baby in it, avoid the escalator", "pram"),
    ("two big check-in suitcases, help!", "pram"),
    ("I'm a dog walker, how do I get past this lot?", "default"),
    ("I need to catch the trolley bus on the far side", "default"),
    ("running late for a meeting, fastest clear route?", "default"),
    ("I hate crowds, get me out of here", "default"),
    ("meeting my friends at the fountain, which way?", "default"),
    ("I'm carrying a coffee and don't want to spill it", "default"),
    ("just landed, I'm a tourist, where do I go?", "default"),
    ("my back hurts a bit from sitting all day but I'm fine walking", "default"),
    ("old friends waiting for me at the bus stop", "default"),
]


def request_for(profile, k, goal_phrase=BENCH_GOAL_PHRASE):
    t = REQUEST_TEMPLATES[profile]
    return t[k % len(t)].format(goal=goal_phrase)
