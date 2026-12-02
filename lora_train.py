import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["HF_HOME"] = "/usr1/home/s126mdg25_01/crowdmllm/.cache/huggingface"

import json, math, random, time, torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from peft import LoraConfig, get_peft_model

ROOT = "/usr1/home/s126mdg25_01/crowdmllm"
DATA = f"{ROOT}/results/lora_data/teacher_7b_train.jsonl"
SHB_TRAIN = f"{ROOT}/data/original/ShanghaiTech/part_B/train_data"
OUT = f"{ROOT}/checkpoints/lora_h0_v1"
SEED, EPOCHS, LR, ACCUM, VAL_N = 42, 2, 1e-4, 8, 40
BANNED = ["possibly", "event", "attraction"]          # made-up guesses we don't want copied
random.seed(SEED); torch.manual_seed(SEED)

# ---------- 1. Filter the 7B's answers ----------
def keep(d):
    a = d["answer"]
    if not a or not a.get("explanation") or not a.get("advice"):
        return False
    text = (a["explanation"] + " " + a["advice"]).lower()
    if any(w in text for w in BANNED):
        return False
    side = d["prompt"].split("least crowded side: ")[1].split(")")[0]
    return side in a["advice"].lower()                 # advice must name the correct side

data = [json.loads(l) for l in open(DATA)]
kept = [d for d in data if keep(d)]
print(f"Kept {len(kept)}/{len(data)} teacher answers", flush=True)
random.shuffle(kept)
val, train = kept[:VAL_N], kept[VAL_N:]               # small held-out set to watch for overfitting

# ---------- 2. Load the 3B and attach LoRA ----------
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()

lora_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    # language-model layers only; the vision encoder stays frozen
    target_modules=r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

# ---------- 3. Turn one example into model inputs ----------
def encode(d):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": f"file://{SHB_TRAIN}/images/{d['image']}.jpg"},
        {"type": "text", "text": d["prompt"]}]}]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    target = json.dumps({"explanation": d["answer"]["explanation"], "advice": d["answer"]["advice"]})
    images, _ = process_vision_info(messages)
    full = processor(text=[prompt_text + target + "<|im_end|>"], images=images, return_tensors="pt")
    n_prompt = processor(text=[prompt_text], images=images, return_tensors="pt")["input_ids"].shape[1]
    labels = full["input_ids"].clone()
    labels[:, :n_prompt] = -100                       # only learn the ANSWER, not the prompt
    full["labels"] = labels
    return {k: v.to(model.device) for k, v in full.items()}

def val_loss():
    model.eval(); total = 0.0
    with torch.no_grad():
        for d in val:
            total += model(**encode(d)).loss.item()
    model.train(); return total / len(val)

# ---------- 4. Train ----------
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR)
total_steps = EPOCHS * math.ceil(len(train) / ACCUM)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / total_steps))   # warm-up, then decay

print(f"Val loss before training: {val_loss():.3f}", flush=True)
model.train(); t0 = time.time()
for ep in range(EPOCHS):
    random.shuffle(train); running = 0.0
    for i, d in enumerate(train, 1):
        loss = model(**encode(d)).loss
        (loss / ACCUM).backward(); running += loss.item()
        if i % ACCUM == 0 or i == len(train):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        if i % 40 == 0:
            print(f"epoch {ep+1}  {i}/{len(train)}  train loss {running/i:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    print(f"=== epoch {ep+1} done | val loss {val_loss():.3f} ===", flush=True)

model.save_pretrained(OUT)
print("Saved LoRA adapter to", OUT)