"""Forward and inverse kinematics of the OpenArm v2 from Enactic's MuJoCo model.

The physicalai OpenArm plugin's arm joints map 1:1, same sign, onto the model's joints 1-7 (degrees
to radians); see ``physicalai_mujoco_plugin.profiles.openarm`` (replays of a recorded dataset in
simulation succeed with that map).

Frame (the model's world frame), in metres from the point between the shoulders:
  x forward (away from the robot, towards the far side of the table)
  y to the robot's left
  z up
The tool point is between the finger tips; the fingers point along the gripper frame's -z and close
along its y axis.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from llm2real.constants import JOINTS

#: Between the finger tips, in the gripper base frame (physicalai_mujoco_plugin's OpenArm profile).
FINGER_TIP = np.array([-0.01, 0.0, -0.168])

DEFAULT_MODEL = (Path.home() / ".cache/mujoco_menagerie/models/openarm_mujoco-2.3.0-2e32cfac261d3f4d"
                 / "v2/openarm_bimanual.xml")

ARM_JOINTS = JOINTS[:-1]  # the seven arm joints, without the gripper


def find_model(path: str | Path | None = None) -> Path | None:
    candidates = [path, os.environ.get("OPENARM_MJCF"), DEFAULT_MODEL]
    root = os.environ.get("OPENARM_MUJOCO_ROOT")
    if root:
        candidates.insert(1, Path(root) / "v2/openarm_bimanual.xml")
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return Path(candidate)
    return None


class Kinematics:
    def __init__(self, model_path: str | Path):
        import mujoco

        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self._qadr = {}
        self._dadr = {}
        for arm in ("left", "right"):
            joints = [self.model.joint(f"openarm_{arm}_joint{i}") for i in range(1, 8)]
            self._qadr[arm] = [int(j.qposadr[0]) for j in joints]
            self._dadr[arm] = [int(j.dofadr[0]) for j in joints]
        self._body = {arm: self.model.body(f"openarm_{arm}_ee_base_link").id for arm in ("left", "right")}

    def _set(self, arm: str, q_deg) -> None:
        for adr, value in zip(self._qadr[arm], q_deg):
            self.data.qpos[adr] = math.radians(float(value))
        self._mj.mj_kinematics(self.model, self.data)
        self._mj.mj_comPos(self.model, self.data)  # needed by mj_jac

    def fk(self, arm: str, q_deg) -> tuple[np.ndarray, np.ndarray]:
        """(tool point in metres, gripper rotation matrix) for the 7 arm joints in degrees."""
        self._set(arm, q_deg)
        b = self._body[arm]
        rot = self.data.xmat[b].reshape(3, 3).copy()
        return self.data.xpos[b] + rot @ FINGER_TIP, rot

    def describe(self, arm: str, q_deg) -> str:
        p, rot = self.fk(arm, q_deg)
        jaws = rot @ np.array([0.0, 0.0, -1.0])
        return (f"{arm} jaw tips at {p[0] * 100:.1f} cm forward, {p[1] * 100:.1f} cm left, {p[2] * 100:.1f} cm up "
                f"(from between the shoulders); jaws point forward {jaws[0]:+.2f}, left {jaws[1]:+.2f}, "
                f"up {jaws[2]:+.2f}")

    def _jacobian(self, arm: str, point: np.ndarray) -> np.ndarray:
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        self._mj.mj_jac(self.model, self.data, jacp, jacr, point, self._body[arm])
        cols = self._dadr[arm]
        return np.vstack([jacp[:, cols], jacr[:, cols]])

    def solve(self, arm: str, q_deg, target_pos: np.ndarray, target_rot: np.ndarray,
              lower_deg: np.ndarray, upper_deg: np.ndarray, iters: int = 200,
              rot_weight: float = 0.1) -> tuple[np.ndarray, float, float]:
        """Damped least squares IK from ``q_deg`` towards a tool pose.

        Returns (joints in degrees, position error in m, orientation error in degrees). Joint limits
        (degrees) are respected by clipping after every step. ``rot_weight`` is metres per radian of
        orientation error, trading orientation against position.
        """
        q = np.radians(np.asarray(q_deg, dtype=np.float64))
        lo, hi = np.radians(lower_deg), np.radians(upper_deg)
        lam = 0.02
        pos_err = rot_err = 0.0
        for _ in range(iters):
            p, rot = self.fk(arm, np.degrees(q))
            dp = target_pos - p
            r_err = target_rot @ rot.T
            angle_axis = np.zeros(3)
            self._mj.mju_mat2Quat(quat := np.zeros(4), r_err.flatten())
            self._mj.mju_quat2Vel(angle_axis, quat, 1.0)
            pos_err, rot_err = float(np.linalg.norm(dp)), float(np.degrees(np.linalg.norm(angle_axis)))
            if pos_err < 2e-4 and rot_err < 0.2:
                break
            err = np.concatenate([dp, rot_weight * angle_axis])
            jac = self._jacobian(arm, p)
            jac[3:] *= rot_weight
            dq = jac.T @ np.linalg.solve(jac @ jac.T + lam**2 * np.eye(6), err)
            step = np.max(np.abs(dq))
            if step > math.radians(2.0):
                dq *= math.radians(2.0) / step
            q = np.clip(q + dq, lo, hi)
        return np.degrees(q), pos_err, rot_err
