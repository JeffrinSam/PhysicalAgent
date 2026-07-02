"""
Reasoning agent: turn an image + a short task into a detailed motion prompt.

Uses an OpenAI-compatible chat API (e.g. OpenRouter). The API key is passed in
by the caller, so no credentials live in this module.
"""

import base64

from openai import OpenAI


def generate_mission_description(
    image_path: str,
    task_description: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    base_url: str = "https://openrouter.ai/api/v1",
    app_title: str = "Mission Planner",
    max_tokens: int = 800,
    temperature: float = 0.7,
) -> str:
    """
    Generate a detailed "mission" description from an image and a short task.

    Args:
        image_path: Path to the scene image.
        task_description: Short natural-language task.
        api_key: API key for the OpenAI-compatible endpoint.
        model: Model id (e.g. "google/gemini-2.5-flash-lite").
        system_prompt: System prompt.
        user_prompt: User prompt (already formatted with the task).
        base_url: OpenAI-compatible base URL.
        app_title: Title header (used by OpenRouter for attribution).
        max_tokens: Max tokens to generate.
        temperature: Sampling temperature.

    Returns:
        The generated mission description (stripped).
    """
    with open(image_path, "rb") as image_file:
        base64_image = base64.b64encode(image_file.read()).decode("utf-8")

    client = OpenAI(base_url=base_url, api_key=api_key)

    completion = client.chat.completions.create(
        extra_headers={"X-Title": app_title},
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                ],
            },
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )

    mission_description = completion.choices[0].message.content.strip()
    print("🧠 Generated mission description:\n")
    print(mission_description, "\n")
    return mission_description
