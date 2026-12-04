"""OpenArm joint layout and hard limits.

Joint order and limits match ``physicalai_openarm_plugin.constants`` (branch
``rhecker/openarm`` of github.com/rheckerintel/physicalai). They are duplicated here so
that analysis, the simulator and the LLM side do not need the hardware plugin installed.
"""

from __future__ import annotations

JOINTS: tuple[str, ...] = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_yaw",
    "wrist_pitch",
    "wrist_roll",
    "gripper",
)
ARMS: tuple[str, ...] = ("left", "right")
N_ARM = len(JOINTS)
N_ALL = 2 * N_ARM

#: Full 16-joint names in the order the bimanual follower uses (left then right).
ALL_JOINTS: tuple[str, ...] = tuple(f"{arm}_{j}" for arm in ARMS for j in JOINTS)

_COMMON = {
    "shoulder_pitch": (-175.0, 175.0),
    "shoulder_roll": (-90.0, 90.0),
    "shoulder_yaw": (-85.0, 85.0),
    "elbow": (0.0, 135.0),
    "wrist_yaw": (-85.0, 85.0),
    "wrist_pitch": (-40.0, 40.0),
    "wrist_roll": (-80.0, 80.0),
}
HARD_LIMITS: dict[str, dict[str, tuple[float, float]]] = {
    "left": {**_COMMON, "gripper": (0.0, 45.0)},  # Studio build: was 65, lowered so a squeeze does not overheat
    "right": {**_COMMON, "gripper": (-45.0, 0.0)},
}


def arm_slice(arm: str) -> slice:
    """Index range of one arm inside the 16-element vector."""
    if arm == "left":
        return slice(0, N_ARM)
    if arm == "right":
        return slice(N_ARM, N_ALL)
    raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")


def joint_index(arm: str, joint: str) -> int:
    """Index of ``arm``/``joint`` inside the 16-element vector."""
    if joint not in JOINTS:
        raise ValueError(f"unknown joint {joint!r}; valid: {', '.join(JOINTS)}")
    return arm_slice(arm).start + JOINTS.index(joint)
