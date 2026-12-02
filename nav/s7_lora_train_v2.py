"""Step 7: teach Qwen-3B to write directions like the 7B (LoRA, same settings as lora_h0_v1).

Filter keeps a teacher answer only if: valid JSON with >= 2 direction steps and a "why";
no camera/picture words; no guessing words; names at least one landmark the planner gave
(when there was one); and no left/right that contradicts the planner.

Output: checkpoints/lora_nav_v1/
Run:    python nav/s7_lora_train_v2.py --gpu 1               (~1 h on one 3090, use tmux)
Then:   python nav/s5_run_systems.py --system H_lora --gpu 0
"""
import nav_config as C
C.set_gpu("1")

import json, math, random, time, torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from peft import LoraConfig, get_peft_model
import prompts as Pr

SEED, EPOCHS, LR, ACCUM, VAL_N = 42, 2, 1e-4, 8, 60
random.seed(SEED); torch.manual_seed(SEED)


# ---------- 1. Filter the 7B's answers ----------
def keep(d):
    a = d["answer"]
    if not a or not isinstance(a.get("directions"), list) or len(a["directions"]) < 2 or not a.get("why"):
        return False
    chk = Pr.text_checks(a, d["facts"])
    if chk["camera_words"] or chk["speculation"] or chk["side_errors"]:
        return False
    if d["facts"]["landmarks_used"] and not chk["landmark_recall"] > 0:
        return False
    return True


data = [json.loads(l) for l in open(C.LORA_DATA)]
kept = [d for d in data if keep(d)]
print(f"Kept {len(kept)}/{len(data)} teacher answers", flush=True)
random.shuffle(kept)
val, train = kept[:VAL_N], kept[VAL_N:]

# ---------- 2. Load the 3B and attach LoRA ----------
processor = AutoProcessor.from_pretrained(C.QWEN_3B)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(C.QWEN_3B, dtype=torch.bfloat16, device_map="cuda")
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
lora_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()


# ---------- 3. One example -> model inputs (learn the answer only) ----------
def encode(d):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": f"file://{d['overlay']}"}, {"type": "text", "text": d["prompt"]}]}]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    target = json.dumps({"directions": d["answer"]["directions"], "why": d["answer"]["why"]})
    images, _ = process_vision_info(messages)
    full = processor(text=[prompt_text + target + "<|im_end|>"], images=images, return_tensors="pt")
    n_prompt = processor(text=[prompt_text], images=images, return_tensors="pt")["input_ids"].shape[1]
    labels = full["input_ids"].clone()
    labels[:, :n_prompt] = -100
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
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / total_steps))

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
            print(f"epoch {ep + 1}  {i}/{len(train)}  train loss {running / i:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"=== epoch {ep + 1} done | val loss {val_loss():.3f} ===", flush=True)

model.save_pretrained(C.LORA_OUT)
print("Saved LoRA adapter to", C.LORA_OUT)
