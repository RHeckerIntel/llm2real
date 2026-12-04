"""Tool definitions shared by the HTTP server, the MCP server and the Claude API agent."""

from __future__ import annotations

from typing import Any, Protocol

from llm2real.constants import JOINTS
from llm2real.harness import Harness, Result

_JOINT_MAP = {
    "type": "object",
    "properties": {j: {"type": "number"} for j in JOINTS},
    "additionalProperties": False,
}
_ARM = {"type": "string", "enum": ["left", "right"]}
_ARMS = {"type": "string", "enum": ["both", "left", "right"], "default": "both"}
_SPEED = {"type": "number", "minimum": 0.1, "maximum": 1.0, "default": 1.0,
          "description": "Fraction of the maximum allowed speed. Use < 1 near objects."}

_ALLOW_CLOSE = {"type": "boolean", "default": False,
                "description": "Allow the gripper to come closer than the clearance limit to a surface "
                               "(the wrist depth camera guard). Only for the final approach of a grasp or "
                               "a place, after lining up with the cameras."}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "observe",
        "description": "Read both arms' joint state (degrees) and capture camera images. Cameras: 'overhead' "
                       "(top-down view of the table), 'left' and 'right' (wrist cameras between the gripper "
                       "jaws). Call this before and after each step to check what happened.",
        "input_schema": {
            "type": "object",
            "properties": {
                "cameras": {"type": "array", "items": {"type": "string"},
                            "description": "Camera names; omit for all cameras."},
                "include_images": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "move_arm",
        "description": "Move joints of one arm to absolute angles (degrees). Joints you leave out keep their "
                       "position. Rejected if outside the allowed range or more than max_move_deg from now.",
        "input_schema": {
            "type": "object",
            "properties": {"arm": _ARM, "joints": _JOINT_MAP, "speed": _SPEED, "allow_close": _ALLOW_CLOSE},
            "required": ["arm", "joints"],
            "additionalProperties": False,
        },
    },
    {
        "name": "nudge_arm",
        "description": "Move joints of one arm by relative amounts (degrees, signed). Best for small "
                       "corrections after looking at the cameras.",
        "input_schema": {
            "type": "object",
            "properties": {"arm": _ARM, "deltas": _JOINT_MAP, "speed": _SPEED, "allow_close": _ALLOW_CLOSE},
            "required": ["arm", "deltas"],
            "additionalProperties": False,
        },
    },
    {
        "name": "move_gripper",
        "description": "Move one arm's jaw tips in a straight line while keeping the gripper's orientation "
                       "(inverse kinematics). Directions, from the robot: forward = away from the robot towards "
                       "the far side of the table, left = the robot's left, up = up; along_jaws = in the direction "
                       "the jaws point (positive = towards what is between/ahead of them). Centimetres, at most "
                       "5 cm per call. observe() reports where the jaw tips are in the same frame.",
        "input_schema": {
            "type": "object",
            "properties": {
                "arm": _ARM,
                "forward_cm": {"type": "number", "default": 0},
                "left_cm": {"type": "number", "default": 0},
                "up_cm": {"type": "number", "default": 0},
                "along_jaws_cm": {"type": "number", "default": 0},
                "speed": _SPEED,
                "allow_close": _ALLOW_CLOSE,
            },
            "required": ["arm"],
            "additionalProperties": False,
        },
    },
    {
        "name": "gripper",
        "description": "Operate a gripper. 'open': fully open. 'grasp': close with the squeeze used in the "
                       "demos; the result tells whether it stalled on an object (holding) or closed on "
                       "nothing. 'close': close fully (e.g. to push with closed jaws). 'set': exact value.",
        "input_schema": {
            "type": "object",
            "properties": {
                "arm": _ARM,
                "action": {"type": "string", "enum": ["open", "grasp", "close", "set"]},
                "value": {"type": "number", "description": "Only for action 'set'."},
            },
            "required": ["arm", "action"],
            "additionalProperties": False,
        },
    },
    {
        "name": "go_to_pose",
        "description": "Move one or both arms to a named pose (grippers are not changed). Dataset poses are "
                       "medians over demonstrations whose scene varied, so treat them as approach poses and "
                       "refine with nudge_arm while looking at the cameras.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "arms": _ARMS, "speed": _SPEED,
                           "allow_close": _ALLOW_CLOSE},
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_poses",
        "description": "List named poses (from the dataset and saved ones) with their joint values.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "save_pose",
        "description": "Save the current joint state under a name, e.g. after refining an approach pose.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "description": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_motions",
        "description": "List recorded motion segments from the teleop demonstrations.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "play_motion",
        "description": "Replay a recorded motion segment (joint trajectory incl. gripper commands). "
                       "Absolute replay assumes the scene is where it was in the demo; relative=true shifts "
                       "the trajectory to start from the current arm pose. Observe afterwards.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"}, "arms": _ARMS, "speed": _SPEED,
                "relative": {"type": "boolean", "default": False}, "allow_close": _ALLOW_CLOSE,
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "show_reference",
        "description": "Show camera images and the joint state from a demonstration at a keyframe, i.e. what "
                       "success looked like at that step. Compare with observe().",
        "input_schema": {
            "type": "object",
            "properties": {"keyframe": {"type": "string"}},
            "required": ["keyframe"],
            "additionalProperties": False,
        },
    },
    {
        "name": "wait",
        "description": "Wait up to 10 seconds (e.g. for the imaging device).",
        "input_schema": {
            "type": "object",
            "properties": {"seconds": {"type": "number", "minimum": 0, "maximum": 10}},
            "required": ["seconds"],
            "additionalProperties": False,
        },
    },
    {
        "name": "safety_info",
        "description": "Show the allowed joint ranges, step and speed limits.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]

TOOL_NAMES = {t["name"] for t in TOOLS}
#: Tools that move the robot (used by agent-side step confirmation).
MOTION_TOOLS = {"move_arm", "nudge_arm", "move_gripper", "gripper", "go_to_pose", "play_motion"}


class Executor(Protocol):
    def call(self, name: str, args: dict[str, Any]) -> Result: ...


class LocalExecutor:
    """Runs tools directly on a Harness in this process."""

    def __init__(self, harness: Harness):
        self.h = harness

    def call(self, name: str, args: dict[str, Any]) -> Result:
        h, a = self.h, dict(args or {})
        try:
            match name:
                case "observe":
                    return h.observe(a.get("cameras"), a.get("include_images", True))
                case "move_arm":
                    return h.move_arm(a["arm"], a["joints"], a.get("speed", 1.0), a.get("allow_close", False))
                case "nudge_arm":
                    return h.nudge_arm(a["arm"], a["deltas"], a.get("speed", 1.0), a.get("allow_close", False))
                case "move_gripper":
                    return h.move_gripper(a["arm"], a.get("forward_cm", 0.0), a.get("left_cm", 0.0),
                                          a.get("up_cm", 0.0), a.get("along_jaws_cm", 0.0), a.get("speed", 1.0),
                                          a.get("allow_close", False))
                case "gripper":
                    return h.gripper(a["arm"], a["action"], a.get("value"))
                case "go_to_pose":
                    return h.go_to_pose(a["name"], a.get("arms", "both"), a.get("speed", 1.0),
                                        a.get("allow_close", False))
                case "list_poses":
                    return h.list_poses()
                case "save_pose":
                    return h.save_pose(a["name"], a.get("description", ""))
                case "list_motions":
                    return h.list_motions()
                case "play_motion":
                    return h.play_motion(a["name"], a.get("arms", "both"), a.get("speed", 1.0),
                                         a.get("relative", False), a.get("allow_close", False))
                case "show_reference":
                    return h.show_reference(a["keyframe"])
                case "wait":
                    return h.wait(a["seconds"])
                case "safety_info":
                    return h.safety_info()
                case "stop":
                    return h.stop()
        except KeyError as missing:
            return Result(f"Missing argument {missing} for {name}", is_error=True)
        except (TypeError, ValueError) as error:
            return Result(f"Bad arguments for {name}: {error}", is_error=True)
        return Result(f"Unknown tool {name!r}", is_error=True)
