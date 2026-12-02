# Crowd-Aware Route Guidance from Camera Images

IE4422 Multimodal Large Language Models, Group 9: Adithi Sathish, Awasthi Naila, Loh Si Hui, Mallemula Rithika, Ryan Lim Jun Le, Thio Keng Loong

Given one camera frame and a free-text request ("I'm pushing a pram, how do I get to the red marker?"), the system draws a less-crowded, accessible route on the image and writes 3-5 landmark-based directions. Tools do the counting and planning; Qwen2.5-VL only reads the request and explains the route.

![Architecture](assets/architecture_v4.png)

## Pipeline
1. **Read the request**: Qwen2.5-VL-3B turns free text into one of four mobility profiles.
2. **Read the scene**: DM-Count estimates crowd density; SegFormer (ADE20K) labels walkable ground, stairs, obstacles and landmarks.
3. **Plan the route**: a profile-specific cost map and A* search find the cheapest accessible route.
4. **Explain the route**: Qwen2.5-VL-3B with a LoRA adapter (distilled from Qwen2.5-VL-7B) writes landmark directions.

![Example route](assets/route_IMG271.png)

## Key results (948 test tasks, ShanghaiTech Part B)
| Result | Value |
|---|---|
| Routes reaching the destination: planner vs Qwen alone vs Qwen + counts | 100% vs 12.7% vs 22.7% |
| Median extra cost from planning on DM-Count's estimate vs the true crowd | +1% (straight line: +34%) |
| Directions naming the planner's landmarks: base Qwen vs LoRA | 52.3% vs 94.8% |
| Profile read correctly on natural phrasings: Qwen vs keyword rules | 75% vs 33% |

## Repository layout
- `nav/`: the route-guidance pipeline. **See `nav/README.md` for full setup and run steps.**
- `results/nav/`: scores, per-task outputs and figures.
- `DMCountDensityMap.ipynb`, `baselines.ipynb`, `scoring.ipynb`, `make_lora_targets.py`, `lora_train.py`: the earlier 3x3-grid pilot study.

## Setup
Run on Python 3.11 with one 24 GB GPU.
1. `pip install -r requirements.txt`
2. Dataset: ShanghaiTech Part B, from https://www.kaggle.com/datasets/hosammhmdali/shanghai-tech-dataset-part-a-and-part-b, placed in `data/original/ShanghaiTech/part_B/`
3. DM-Count: clone https://github.com/cvlab-stonybrook/DM-Count into `DM-Count/` and download the Part B weights (`model_sh_B.pth`) linked in its README
4. `export CROWD_ROOT=/path/to/this/repo`
5. Follow the step order in `nav/README.md`

Qwen2.5-VL and SegFormer weights download automatically from Hugging Face on first run.
