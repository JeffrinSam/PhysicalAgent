# PhysicalAgent — Video-to-Manipulation v1

[![arXiv](https://img.shields.io/badge/arXiv-2509.13903-b31b1b.svg)](https://arxiv.org/abs/2509.13903)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

> **"PhysicalAgent: Towards General Cognitive Robotics with Foundation World Models"**  
> Jeffrin Sam · Skoltech · arXiv:2509.13903

---

## Updated Work → GENESIS

> This repository is **PhysicalAgent v1** — the proof-of-concept from the paper.  
> The full, current framework is **[GENESIS](https://github.com/JeffrinSam/GENESIS)**, which extends this work with:
>
> - **Part 1**: ClaudeOpusBrain — LLM-in-the-loop self-tuning video generation (WAN 2.2 + Cosmos 2.5)
> - **Part 2a**: FlowDiT V2 — optical-flow-constrained DiT for video-to-navigation
> - **Part 2b**: DC-GR00T — SigLIP + Temporal Transformer for video-to-manipulation
>
> **If you are starting fresh, use [GENESIS](https://github.com/JeffrinSam/GENESIS).**

---

## What This Is

PhysicalAgent converts a **scene image + natural-language task** into **robot joint positions** via a two-stage pipeline:

```
Image + Task description
  └──▶ Stage 0 (agent/): Reasoning model → detailed motion plan
            └──▶ Image-to-video diffusion → 5-second manipulation clip
  └──▶ Stage 1 (inference/): Frame extraction
            └──▶ YOLO pose model → robot skeleton keypoints per frame
            └──▶ ML regressor → joint positions
```

Two robots are supported:

| Robot | Keypoints | Feature dim | Joint state dim |
|-------|-----------|-------------|-----------------|
| `ur3` | 7 / arm   | 40 (or 526 enhanced) | 14 |
| `g1`  | 5 / arm   | 24 | 16 |

---

## Layout

```
PhysicalAgent/
├── agent/                  # Stage 0 — generate a manipulation video from image + task
│   ├── generate.py         # CLI entry point
│   ├── reasoning_agent.py  # image + task → detailed motion prompt (OpenAI-compatible)
│   ├── video_agent.py      # prompt + image → video (image-to-video diffusion API)
│   ├── prompts.py          # per-robot prompt sets (ur3, g1)
│   └── capture_webcam.py   # optional webcam capture utility
├── ml/                     # Robot-agnostic ML layer
│   ├── robot_profiles.py   # per-robot layout (keypoints, state dim, joint names)
│   ├── features.py         # skeleton → feature vector
│   ├── model.py            # pipeline factory + ModelManager
│   └── prediction.py       # predict_state() routed by robot_type
├── training/
│   ├── data_loader.py      # episode_data.json → (X, y), optional NaN augmentation
│   └── train.py            # train + evaluate + save unified artifact
├── inference/
│   ├── pipeline.py         # ManipulationPipeline.process_video()
│   ├── video_utils.py      # extract_frames()
│   └── yolo_detector.py    # YOLO pose → skeleton_pixels
├── configs/                # default.yaml, ur3.yaml, g1.yaml
├── models/                 # trained weights — git-ignored (see models/README.md)
└── data/                   # datasets — git-ignored (see data/README.md)
```

Large files (models, datasets, videos) are git-ignored; see
[`models/README.md`](models/README.md) and [`data/README.md`](data/README.md)
for how to obtain or regenerate them.

---

## Install

```bash
git clone https://github.com/JeffrinSam/PhysicalAgent.git
cd PhysicalAgent
pip install -r requirements.txt
```

**Requirements**: Python 3.10+, CUDA GPU recommended for YOLO inference.

---

## Quick Start

### 1 — Set API keys

```bash
cp agent/.env.example agent/.env
# Fill in SEGMIND_API_KEY and OPENROUTER_API_KEY
export $(cat agent/.env | xargs)
```

### 2 — Generate a manipulation video (Stage 0)

```bash
python -m agent.generate \
  --image scene.jpg \
  --task "pick up the red block and place it in the bowl" \
  --robot ur3 \
  --out output/clip.mp4
```

You can also skip Stage 0 and feed any real recorded manipulation video to Stage 1.

### 3 — Train the ML regressor (Stage 1a)

```bash
# UR3 (14-dim), with NaN augmentation
python -m training.train \
  --data_dir data/ur3_episodes \
  --robot_type ur3 --augment \
  --out models/ur3.joblib

# Unitree G1 (16-dim)
python -m training.train \
  --data_dir data/g1_episodes \
  --robot_type g1 \
  --out models/g1.joblib
```

Prints per-joint MAE / MSE / R². `--model` selects the estimator (`hgbr` default, `rf`, `etr`).

### 4 — Inference: video → joint positions (Stage 1b)

```python
from inference.pipeline import ManipulationPipeline

pipe = ManipulationPipeline(
    model_path="models/ur3.joblib",
    yolo_weights="models/yolo_pose_ur3.pt",
    robot_type="ur3",
    fps=3,
)

result = pipe.process_video("output/clip.mp4")
print(result["joint_positions"].shape)   # (T, 14)
print(result["joint_names"])
```

Single-frame or pre-extracted frames:

```python
pipe.predict_frame("frame_000000.jpg")            # → (state_dim,)
pipe.process_frames(["f0.jpg", "f1.jpg", ...])    # → dict with joint_positions
```

---

## Environment Variables (agent stage)

| Variable | Default | Description |
|----------|---------|-------------|
| `SEGMIND_API_KEY` | — | Image-to-video diffusion API key (required) |
| `OPENROUTER_API_KEY` | — | Reasoning model API key (required) |
| `VIDEO_API_URL` | Segmind WAN-2.2 i2v-fast | Override i2v endpoint |
| `REASONING_BASE_URL` | `https://openrouter.ai/api/v1` | Override reasoning endpoint |
| `REASONING_MODEL` | `google/gemini-2.5-flash-lite` | Override reasoning model |

---

## Notes

- **YOLO training is out of scope** — the pipeline uses pretrained pose weights (`.pt`). See [`models/README.md`](models/README.md).
- `ml.model.ModelManager` transparently loads a bare sklearn `Pipeline` or this repo's unified dict artifact.
- The enhanced 526-feature path is UR3-only (`ml.features.make_enhanced_features_from_skeleton`).

---

## Citation

```bibtex
@article{sam2025physicalagent,
  title     = {PhysicalAgent: Towards General Cognitive Robotics with Foundation World Models},
  author    = {Sam, Jeffrin},
  journal   = {arXiv preprint arXiv:2509.13903},
  year      = {2025},
  url       = {https://arxiv.org/abs/2509.13903}
}
```

For the updated GENESIS framework:

```bibtex
@article{sam2026genesis,
  title     = {Action Agent: Agentic Video Generation Meets Flow-Constrained Diffusion},
  author    = {Sam, Jeffrin},
  journal   = {arXiv preprint arXiv:2605.01477},
  year      = {2026},
  url       = {https://arxiv.org/abs/2605.01477}
}
```

---

## License

MIT — see [LICENSE](LICENSE).

---

**Jeffrin Sam** · Skoltech · [ORCID 0009-0000-8635-5379](https://orcid.org/0009-0000-8635-5379) · [HuggingFace: JeffrinSam](https://huggingface.co/JeffrinSam)
