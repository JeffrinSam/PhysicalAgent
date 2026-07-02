"""Video generation agent: image + task -> robot manipulation video."""

from agent.prompts import get_prompt_set, PromptSet

__all__ = [
    "get_prompt_set",
    "PromptSet",
    "generate_mission_description",  # lazy (needs `openai`)
    "generate_video",               # lazy (needs `requests`)
    "generate",                     # lazy (needs `openai` + `requests`)
]


def __getattr__(name):
    # Lazy imports so `import agent` (and agent.prompts) work without the
    # optional `openai` / `requests` deps installed.
    if name == "generate_mission_description":
        from agent.reasoning_agent import generate_mission_description
        return generate_mission_description
    if name == "generate_video":
        from agent.video_agent import generate_video
        return generate_video
    if name == "generate":
        from agent.generate import run
        return run
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
