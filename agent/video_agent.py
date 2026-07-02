"""
Image-to-video generation via a hosted diffusion API (e.g. Segmind WAN-2.2 i2v).

The API key and URL are passed in by the caller (see ``generate.py``), so no
credentials live in this module.
"""

import base64
import os
import time

import requests


def generate_video(
    api_key: str,
    api_url: str,
    prompt: str,
    input_image: str,
    output_video: str,
    num_frames: int = 81,
    resolution: str = "480p",
    aspect_ratio: str = "16:9",
    fps: int = 12,
    go_fast: bool = True,
    sample_shift: int = 10,
    seed: int = None,
    timeout: int = 300,
) -> bool:
    """
    Generate a video from a single input image using an image-to-video API.

    Args:
        api_key: API key for the video generation service.
        api_url: Endpoint URL of the image-to-video model.
        prompt: Text prompt describing the motion to generate.
        input_image: Path to the input image.
        output_video: Path to write the resulting .mp4.
        num_frames..seed: Generation parameters (see the API docs).
        timeout: Request timeout in seconds.

    Returns:
        True on success, False otherwise.
    """
    try:
        with open(input_image, "rb") as f:
            image_base64 = base64.b64encode(f.read()).decode("utf-8")

        payload = {
            "prompt": prompt.strip(),
            "image": image_base64,
            "num_frames": num_frames,
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "frames_per_second": fps,
            "go_fast": go_fast,
            "sample_shift": sample_shift,
        }
        if seed is not None:
            payload["seed"] = seed

        headers = {"x-api-key": api_key, "Content-Type": "application/json"}

        start_time = time.time()
        response = requests.post(api_url, headers=headers, json=payload, timeout=timeout)

        if response.status_code == 200:
            out_dir = os.path.dirname(output_video)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(output_video, "wb") as f:
                f.write(response.content)

            generation_time = time.time() - start_time
            file_size = os.path.getsize(output_video) / (1024 * 1024)
            print(f"✅ Video saved to {output_video} "
                  f"({generation_time:.1f}s, {file_size:.1f} MB)")
            return True

        print(f"❌ API Error: {response.status_code}\n   {response.text}")
        return False

    except Exception as e:  # noqa: BLE001
        print(f"❌ Error: {e}")
        return False
