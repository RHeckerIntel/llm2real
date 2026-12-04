"""Safety checks applied to every target before it reaches the robot.

Layers (outermost first):
1. Workspace: joint ranges observed in the teleop dataset, widened by a margin. Targets
   outside are rejected (``enforce_workspace``) so the LLM gets a clear error to react to.
2. Hard limits: the OpenArm plugin's joint limits. Always clipped (the plugin clips too).
3. Step size: ``max_move_deg`` per tool call, so one bad number cannot swing an arm far.
4. Speed: moves are time-scaled to ``max_speed_deg_s`` and streamed as small setpoints;
   the plugin's ``max_relative_target`` caps each setpoint as a last line of defence.
5. Tracking: the harness stops and holds if a joint lags its setpoint (collision, jam).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from llm2real.constants import ALL_JOINTS, ARMS, HARD_LIMITS, JOINTS, N_ARM, N_ALL


class SafetyError(ValueError):
    """A requested target violates a safety rule. The message is meant for the LLM."""


@dataclass
class Limits:
    lower: np.ndarray
    upper: np.ndarray


class Safety:
    def __init__(self, cfg: dict, profile: dict | None):
        self.cfg = cfg
        hard_lo = np.array([HARD_LIMITS[a][j][0] for a in ARMS for j in JOINTS])
        hard_hi = np.array([HARD_LIMITS[a][j][1] for a in ARMS for j in JOINTS])
        self.hard = Limits(hard_lo, hard_hi)
        if profile and "workspace" in profile:
            m = float(cfg["workspace_margin_deg"])
            ws_lo = np.array([profile["workspace"][a][j][0] for a in ARMS for j in JOINTS]) - m
            ws_hi = np.array([profile["workspace"][a][j][1] for a in ARMS for j in JOINTS]) + m
            ws_lo, ws_hi = np.maximum(ws_lo, hard_lo), np.minimum(ws_hi, hard_hi)
            # Grippers: commands legitimately go past the measured range (a gripper squeezing
            # an object stalls short of its command), so only the hard limits apply.
            for i in (N_ARM - 1, N_ALL - 1):
                ws_lo[i], ws_hi[i] = hard_lo[i], hard_hi[i]
            self.workspace = Limits(ws_lo, ws_hi)
        else:
            self.workspace = self.hard

    @property
    def max_speed(self) -> float:
        return float(self.cfg["max_speed_deg_s"])

    def check_target(self, target: np.ndarray, current: np.ndarray, *, check_step: bool = True) -> np.ndarray:
        """Validate a 16-joint target; returns the (hard-limit clipped) target or raises SafetyError."""
        if target.shape != (N_ALL,) or not np.isfinite(target).all():
            raise SafetyError("target must be 16 finite joint values")
        problems = []
        if self.cfg["enforce_workspace"]:
            for i in np.flatnonzero((target < self.workspace.lower) | (target > self.workspace.upper)):
                problems.append(
                    f"{ALL_JOINTS[i]}={target[i]:.1f} outside allowed range "
                    f"[{self.workspace.lower[i]:.1f}, {self.workspace.upper[i]:.1f}]"
                )
        if check_step:
            step = np.abs(target - current)
            step[[N_ARM - 1, N_ALL - 1]] = 0.0  # grippers may travel their full range
            limit = float(self.cfg["max_move_deg"])
            for i in np.flatnonzero(step > limit):
                problems.append(
                    f"{ALL_JOINTS[i]} would move {step[i]:.1f} deg (> max_move_deg {limit:.0f}); split the move"
                )
        if problems:
            raise SafetyError("Rejected: " + "; ".join(problems))
        return np.clip(target, self.hard.lower, self.hard.upper)

    def clip(self, target: np.ndarray) -> np.ndarray:
        """Clip to workspace and hard limits (used for recorded motions)."""
        limits = self.workspace if self.cfg["enforce_workspace"] else self.hard
        return np.clip(target, limits.lower, limits.upper)

    def duration_for(self, start: np.ndarray, goal: np.ndarray, speed_scale: float = 1.0) -> float:
        """Move duration that keeps every joint under its speed limit."""
        delta = np.abs(goal - start)
        grip = [N_ARM - 1, N_ALL - 1]
        arm_delta = np.delete(delta, grip)
        speed = self.max_speed * min(max(speed_scale, 0.05), 1.0)
        gspeed = float(self.cfg["max_gripper_speed_deg_s"]) * min(max(speed_scale, 0.05), 1.0)
        return max(0.3, float(arm_delta.max()) / speed, float(delta[grip].max()) / gspeed)

    def retime(self, traj: np.ndarray, fps: float, speed_scale: float, hz: float) -> np.ndarray:
        """Resample a recorded trajectory at ``hz`` so no joint exceeds the speed limits.

        Each recorded frame interval is stretched just enough for its fastest joint, so slow
        parts keep their timing (scaled by ``speed_scale``) and fast parts are slowed down.
        """
        grip = [N_ARM - 1, N_ALL - 1]
        scale = min(max(speed_scale, 0.05), 1.0)
        delta = np.abs(np.diff(traj, axis=0))
        arm_dt = np.delete(delta, grip, axis=1).max(axis=1) / (self.max_speed * scale)
        grip_dt = delta[:, grip].max(axis=1) / (float(self.cfg["max_gripper_speed_deg_s"]) * scale)
        dt = np.maximum.reduce([np.full(len(delta), 1.0 / (fps * scale)), arm_dt, grip_dt])
        t = np.concatenate([[0.0], np.cumsum(dt)])
        t_new = np.arange(0.0, t[-1], 1.0 / hz)
        t_new = np.append(t_new, t[-1]) if t_new[-1] < t[-1] else t_new
        return np.stack([np.interp(t_new, t, traj[:, j]) for j in range(traj.shape[1])], axis=1)

    def describe(self) -> str:
        lines = ["Allowed joint ranges (deg):"]
        for arm in ARMS:
            sl = slice(0, N_ARM) if arm == "left" else slice(N_ARM, N_ALL)
            parts = [
                f"{j} [{lo:.0f}, {hi:.0f}]"
                for j, lo, hi in zip(JOINTS, self.workspace.lower[sl], self.workspace.upper[sl])
            ]
            lines.append(f"  {arm}: " + ", ".join(parts))
        lines.append(
            f"Max {self.cfg['max_move_deg']:.0f} deg per joint per move; speed <= {self.max_speed:.0f} deg/s."
        )
        return "\n".join(lines)
