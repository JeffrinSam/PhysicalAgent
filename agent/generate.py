#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video generation front-end.

Given a scene image and a short task, this:
  1. asks a reasoning agent to write a detailed motion "mission" from the image, then
  2. calls an image-to-video diffusion API to render a short clip of the robot
     performing the task.

The resulting video is the input to the video-to-manipulation pipeline
(`inference/pipeline.py`), which converts it back into joint positions.

Credentials are read from environment variables (never hard-coded):
    SEGMIND_API_KEY      - image-to-video API key
    OPENROUTER_API_KEY   - reasoning (OpenAI-compatible) API key

Optional overrides:
    VIDEO_API_URL        - i2v endpoint (default: Segmind WAN-2.2 i2v-fast)
    REASONING_BASE_URL   - reasoning base URL (default: OpenRouter)
    REASONING_MODEL      - reasoning model id (default: google/gemini-2.5-flash-lite)

See `.env.example`. Example:
    python -m agent.generate --image scene.jpg --task "put the cube in the cup" \
        --robot ur3 --out media/output/clip.mp4
"""

from __future__ import annotations

import argparse
import os
import sys

from agent.prompts import get_prompt_set
from agent.reasoning_agent import generate_mission_description
from agent.video_agent import generate_video

DEFAULT_VIDEO_API_URL = "https://api.segmind.com/v1/wan-2.2-i2v-fast"
DEFAULT_REASONING_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_REASONING_MODEL = "google/gemini-2.5-flash-lite"


def run(image: str, task: str, out: str, robot: str = "ur3") -> bool:
    """Generate a robot-manipulation video from an image + task description."""
    video_api_key = os.environ.get("SEGMIND_API_KEY")
    reasoning_api_key = os.environ.get("OPENROUTER_API_KEY")
    if not video_api_key or not reasoning_api_key:
        print(
            "❌ Missing API keys. Set SEGMIND_API_KEY and OPENROUTER_API_KEY "
            "in your environment (see agent/.env.example).",
            file=sys.stderr,
        )
        return False

    video_api_url = os.environ.get("VIDEO_API_URL", DEFAULT_VIDEO_API_URL)
    reasoning_base_url = os.environ.get("REASONING_BASE_URL", DEFAULT_REASONING_BASE_URL)
    reasoning_model = os.environ.get("REASONING_MODEL", DEFAULT_REASONING_MODEL)

    prompts = get_prompt_set(robot)

    print(f"🤖 Generating {robot.upper()} manipulation video")
    print(f"📝 Image: {image}")
    print(f"🎯 Task:  {task}")

    # Stage 1 — reason about the scene to build a detailed motion prompt.
    print("\n🧠 Planning mission...")
    mission = generate_mission_description(
        image_path=image,
        task_description=task,
        api_key=reasoning_api_key,
        model=reasoning_model,
        system_prompt=prompts.reasoning_system_prompt(),
        user_prompt=prompts.reasoning_user_prompt(task),
        base_url=reasoning_base_url,
        app_title=f"{robot.upper()} Manipulation Planner",
    )

    # Stage 2 — render the video.
    print("🎬 Generating video...")
    full_prompt = prompts.build_prompt(mission)
    return generate_video(
        api_key=video_api_key,
        api_url=video_api_url,
        prompt=full_prompt,
        input_image=image,
        output_video=out,
        **prompts.video_config,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a robot-manipulation video from an image + task")
    parser.add_argument("--image", required=True, help="Path to the input scene image")
    parser.add_argument("--task", required=True, help="Short task description")
    parser.add_argument("--out", default="media/output/generated.mp4", help="Output .mp4 path")
    parser.add_argument("--robot", default="ur3", choices=["ur3", "g1"], help="Robot prompt set")
    args = parser.parse_args()

    ok = run(image=args.image, task=args.task, out=args.out, robot=args.robot)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
