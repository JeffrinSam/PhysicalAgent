"""
Prompt sets and video-generation parameters for each robot.

No credentials here — keys are read from environment variables in generate.py.
Select a set with ``get_prompt_set("ur3")`` or ``get_prompt_set("g1")``.
"""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class PromptSet:
    system_prompt: str          # reasoning-agent system prompt (with {example_mission})
    user_prompt: str            # reasoning-agent user prompt (with {task_description})
    example: str                # one-shot example mission
    camera_setup: str           # static scene/camera description prepended to the mission
    video_config: Dict          # image-to-video generation parameters

    def reasoning_system_prompt(self) -> str:
        return self.system_prompt.format(example_mission=self.example)

    def reasoning_user_prompt(self, task_description: str) -> str:
        return self.user_prompt.format(task_description=task_description)

    def build_prompt(self, mission_description: str) -> str:
        """Full i2v prompt = static camera setup + dynamic mission."""
        return self.camera_setup.strip() + "\n\n" + mission_description.strip()


# ---------------------------------------------------------------------------
# UR3 bimanual arms
# ---------------------------------------------------------------------------
_UR3 = PromptSet(
    system_prompt="""You are an expert robotic manipulation movement designer for dynamic video generation.

Create a ROBOT_MISSION describing precise robotic arm movements and visual changes. Focus on:
- Static camera view of two UR3 six-axis robotic manipulators
- Joint-based movements only (no base translation)
- Coordinated bimanual manipulation tasks
- Visual progression of robotic operations

Example format:

{example_mission}

Generate similar robotic movement descriptions for diffusion models.""",
    user_prompt="""Image shows: [analyze scene with two UR3 robots]
Task: "{task_description}"

Generate ROBOT_MISSION describing robotic movements. Include:
- Scene objects and their positions relative to robots
- Robot movement sequence (joint rotations, gripper operations)
- Visual changes as robots manipulate objects
- Coordinated bimanual operations

Focus on precise joint movements and gripper operations.""",
    example="""Two UR3 six-axis industrial robotic manipulators with static white and blue bases working in perfect synchronization on a black perforated optical breadboard.
The left UR3 robotic arm with its six articulated joints and precision gripper carefully grasps and holds a blue rectangular container box suspended in the air above the work surface,
while the right UR3 manipulator with identical six-axis configuration precisely holds a green cube.
Both six-axis robots execute smooth movements only through joint rotations - each joint rotating smoothly around its axis without any base movement.
The robotic arms move exclusively through angular rotations of their shoulder, elbow, and wrist joints while maintaining their static base positions.""",
    camera_setup="""Static overhead camera view of two UR3 six-axis industrial robotic manipulators in a modern automated laboratory environment.
Both robots are mounted on static white and blue bases positioned on a black perforated optical breadboard work surface.

ROBOT MOVEMENT CONSTRAINTS:
Each UR3 robot features six articulated joints (shoulder, elbow, wrist) that rotate smoothly around their axes without any base movement.
The wrist joint before the gripper does NOT bend or flex - it only rotates the gripper around its own axis.
All robot arm segments have fixed lengths - they do not extend, retract, or change size during operation.

GRIPPER OPERATIONS:
Both robots are equipped with two-finger parallel grippers that open and close in parallel motion for precise object manipulation.
Gripper fingers move only in parallel opening/closing motion - no individual finger articulation.

Professional laboratory lighting illuminates the workspace with a white grid pattern on the black perforated surface.
The camera maintains a stable overhead perspective throughout the entire robotic operation sequence.""",
    video_config={
        "num_frames": 100,
        "resolution": "720p",
        "aspect_ratio": "16:9",
        "fps": 12,
        "go_fast": True,
        "sample_shift": 1,
        "seed": None,
    },
)


# ---------------------------------------------------------------------------
# G1 humanoid upper body
# ---------------------------------------------------------------------------
_G1 = PromptSet(
    system_prompt="""You are an expert humanoid robot movement designer for diffusion video generation.

Create visual G1_MISSION descriptions for diffusion models. Focus on:
- Two robotic arms with mechanical two-finger grippers
- Joint rotations only (no extending/retracting)
- Grippers: two parallel fingers, open/close only
- Step-by-step visual progression

Example format:

{example_mission}

Generate concise, visual robotic movement descriptions.""",
    user_prompt="""Image shows: [analyze scene with robotic arms]
Task: "{task_description}"

Generate G1_MISSION with visual steps:
- Object positions and arm movements (joint rotations only)
- Gripper actions: approach, position between two fingers, close parallel
- Visual progression for diffusion model

Focus: mechanical two-finger grippers, step-by-step visuals.""",
    example="""Two robotic arms with mechanical two-finger grippers above work surface.

VISUAL SEQUENCE:
Left arm rotates joints, approaches cup. Two-finger gripper opens parallel, positions cup between fingers, closes parallel grip, lifts cup.
Right arm extends toward napkin. Gripper opens, napkin positioned between two parallel fingers, gripper closes parallel motion, arm retracts.

Both grippers: exactly two parallel black fingers, synchronized open/close only, mechanical appearance, never human-like hands.
Arms move via joint rotations only, fixed shoulders, no extending segments.""",
    camera_setup="""Head-mounted camera view of two robotic arms in a laboratory.

ARMS: White/gray metallic segments, fixed shoulders, joint rotations only, no extending parts, mechanical appearance.

GRIPPERS: Each arm has a TWO-FINGER PARALLEL GRIPPER - exactly two black parallel fingers.
- Open/close parallel motion ONLY
- Never human hand appearance
- Objects positioned between fingers, then close parallel

MANIPULATION: Approach via joint rotation -> gripper opens parallel -> position object between two fingers -> close parallel -> move via joints.

Professional laboratory lighting, stable head camera perspective.""",
    video_config={
        "num_frames": 81,
        "resolution": "720p",
        "aspect_ratio": "16:9",
        "fps": 6,
        "go_fast": True,
        "sample_shift": 1,
        "seed": None,
    },
)


_PROMPT_SETS = {"ur3": _UR3, "g1": _G1}


def get_prompt_set(robot_type: str) -> PromptSet:
    """Return the PromptSet for ``robot_type`` ("ur3" or "g1")."""
    key = (robot_type or "").strip().lower()
    if key not in _PROMPT_SETS:
        raise ValueError(f"Unknown robot_type {robot_type!r}. Supported: {sorted(_PROMPT_SETS)}")
    return _PROMPT_SETS[key]
