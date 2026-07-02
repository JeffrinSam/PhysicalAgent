# agent/ — video generation front-end

This is stage 0 of the project. It **creates** a short robot-manipulation video
from a single scene image and a short task description. The rest of the repo
then **converts that video back into joint actions**:

```
image + task ─▶ agent (this folder) ─▶ generated video ─▶ inference/pipeline.py ─▶ joint positions
```

Two stages inside the agent:
1. **Reasoning** (`reasoning_agent.py`) — an OpenAI-compatible vision model reads
   the image and writes a detailed motion "mission".
2. **Video generation** (`video_agent.py`) — an image-to-video diffusion API
   renders the mission into an `.mp4`.

## Files

| File | Purpose |
|------|---------|
| `generate.py` | CLI entry point (`--image --task --robot --out`) |
| `reasoning_agent.py` | Image + task → detailed motion prompt |
| `video_agent.py` | Prompt + image → video (i2v API) |
| `prompts.py` | Per-robot prompt sets + video params (`ur3`, `g1`) |
| `capture_webcam.py` | Grab a scene photo from a webcam into `media/input/` |
| `.env.example` | Template for the required API keys |

## Setup

Keys are read from **environment variables** — none are stored in the code.

```bash
cp agent/.env.example agent/.env      # then edit agent/.env
export $(grep -v '^#' agent/.env | xargs)   # or use your own dotenv loader
pip install requests openai opencv-python
```

Required: `SEGMIND_API_KEY`, `OPENROUTER_API_KEY`.

## Usage

```bash
# 1) (optional) capture a scene photo
python -m agent.capture_webcam

# 2) generate a manipulation video
python -m agent.generate \
    --image media/input/scene.jpg \
    --task "put the sugar cube in the cup, don't move the left arm" \
    --robot ur3 \
    --out media/output/clip.mp4

# 3) convert the video to joint positions
python - <<'PY'
from inference.pipeline import ManipulationPipeline
pipe = ManipulationPipeline("models/ur3.joblib", "models/yolo_pose_ur3.pt", robot_type="ur3")
print(pipe.process_video("media/output/clip.mp4")["joint_positions"].shape)
PY
```

## Notes

- `media/`, `.env`, and `*.mp4` are git-ignored — no images, videos, or keys are
  committed.
- `--robot` selects the prompt style/camera setup (`ur3` bimanual arms or `g1`
  humanoid); it matches the `robot_type` used elsewhere in the repo.
