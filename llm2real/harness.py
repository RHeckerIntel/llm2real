"""The harness: safe, inspectable robot skills that an LLM calls as tools.

Every skill returns a :class:`Result` with text for the LLM (what happened, the resulting
joint state, warnings) and optionally camera images. Motions block until finished, so the
LLM always observes the outcome of its previous action.
"""

from __future__ import annotations

import io
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from llm2real.backends import Backend
from llm2real.constants import ALL_JOINTS, ARMS, JOINTS, N_ALL, N_ARM, arm_slice, joint_index
from llm2real.safety import Safety, SafetyError


@dataclass
class Result:
    text: str
    images: list[tuple[str, bytes]] = field(default_factory=list)  # (camera name, JPEG bytes)
    is_error: bool = False

    def to_json(self) -> dict:
        import base64

        return {
            "text": self.text,
            "is_error": self.is_error,
            "images": [{"name": n, "media_type": "image/jpeg", "data": base64.b64encode(b).decode()} for n, b in self.images],
        }

    @classmethod
    def from_json(cls, d: dict) -> "Result":
        import base64

        return cls(d["text"], [(i["name"], base64.b64decode(i["data"])) for i in d.get("images", [])], d.get("is_error", False))


class Stopped(RuntimeError):
    pass


def _min_jerk(s: np.ndarray) -> np.ndarray:
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class Harness:
    def __init__(self, backend: Backend, profile: dict | None, cfg: dict,
                 confirm: Callable[[str], bool] | None = None):
        self.backend = backend
        self.profile = profile or {}
        self.cfg = cfg
        self.safety = Safety(cfg["safety"], profile)
        self.assets = Path(cfg["assets"])
        self.user_poses_path = self.assets / "user_poses.json"
        self.confirm = confirm
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self.grip = self.profile.get("gripper", {})
        #: Last commanded gripper targets. A gripper squeezing an object stalls short of its
        #: command, so later moves must keep re-sending the command, not the measured value.
        self._grip_cmd: dict[int, float] = {}

    GRIPPERS = (N_ARM - 1, N_ALL - 1)

    def _base(self) -> np.ndarray:
        """Starting point for a new goal: measured arm joints, commanded gripper values."""
        state = self.backend.read_state()
        for idx, value in self._grip_cmd.items():
            state[idx] = value
        return state

    def _hold(self) -> None:
        self.backend.send(self._base(), 0.2)

    # ------------------------------------------------------------------ helpers
    def connect(self) -> None:
        self.backend.connect()

    def disconnect(self) -> None:
        self.backend.disconnect()

    def stop(self) -> Result:
        """Abort the current motion and hold position (safe to call from another thread)."""
        self._stop.set()
        return Result("Stop requested; robot holds its current position.")

    def poses(self) -> dict[str, dict]:
        out = {k: dict(v, source="dataset") for k, v in self.profile.get("poses", {}).items()}
        if self.user_poses_path.exists():
            for k, v in json.loads(self.user_poses_path.read_text()).items():
                out[k] = dict(v, source="saved")
        return out

    def _gripper_word(self, arm: str, value: float) -> str:
        g = self.grip.get(arm)
        if not g:
            return ""
        open_v, hold = g["open"], g["holding_position"]
        closing_dir = -1.0 if g["closing_direction"] == "decreasing" else 1.0
        closed_amount = (value - open_v) * closing_dir
        if closed_amount < 1.5:
            return "open"
        if abs(value - hold) <= 3.0:
            return "partly closed (plate-holding width)"
        return "closed" if closed_amount > (hold - open_v) * closing_dir + 3.0 else "partly closed"

    def _format_state(self, state: np.ndarray, arms=ARMS) -> str:
        lines = []
        for arm in arms:
            sl = arm_slice(arm)
            joints = ", ".join(f"{j}={v:.1f}" for j, v in zip(JOINTS, state[sl]))
            lines.append(f"{arm}: {joints}  [gripper {self._gripper_word(arm, state[sl][-1])}]")
        return "\n".join(lines)

    def _jpeg(self, rgb: np.ndarray) -> bytes:
        from PIL import Image

        img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        max_w = int(self.cfg["images"]["max_width"])
        if img.width > max_w:
            img = img.resize((max_w, round(img.height * max_w / img.width)))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(self.cfg["images"]["jpeg_quality"]))
        return buf.getvalue()

    def _images(self, cameras: list[str] | None) -> list[tuple[str, bytes]]:
        names = self.backend.camera_names if not cameras else [c for c in cameras if c in self.backend.camera_names]
        return [(n, self._jpeg(img)) for n, img in self.backend.read_images(names).items()]

    def _ask(self, what: str) -> None:
        if self.confirm is not None and not self.confirm(what):
            raise SafetyError(f"Operator declined: {what}")

    # ------------------------------------------------------------------ motion core
    def _stream(self, path: np.ndarray, dt: float) -> tuple[np.ndarray, list[str]]:
        """Send setpoints along ``path`` (T x 16) every ``dt`` s, watching tracking error."""
        notes: list[str] = []
        abort = float(self.cfg["safety"]["abort_tracking_error_deg"])
        check_every = max(1, int(0.1 / dt))
        t0 = time.monotonic()
        arm_idx = [i for i in range(N_ALL) if i not in (N_ARM - 1, N_ALL - 1)]
        for k, target in enumerate(path):
            if self._stop.is_set():
                self._hold()
                raise Stopped("Motion stopped on request; holding position.")
            self.backend.send(target, dt * 1.5)
            if k % check_every == 0 and k > 0:
                state = self.backend.read_state()
                err = np.abs(state[arm_idx] - path[max(0, k - check_every)][arm_idx])
                if err.max() > abort:
                    self._hold()
                    j = arm_idx[int(err.argmax())]
                    raise Stopped(
                        f"Aborted: {ALL_JOINTS[j]} lagged its setpoint by {err.max():.0f} deg "
                        "(blocked or collision?). Holding current position."
                    )
            sleep = t0 + (k + 1) * dt - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
        for idx in self.GRIPPERS:
            self._grip_cmd[idx] = float(path[-1][idx])
        time.sleep(0.25)  # settle
        return self.backend.read_state(), notes

    def _ramp(self, goal: np.ndarray, speed_scale: float = 1.0) -> np.ndarray:
        start = self._base()
        duration = self.safety.duration_for(start, goal, speed_scale)
        hz = float(self.cfg["safety"]["control_hz"])
        n = max(2, int(duration * hz))
        s = _min_jerk(np.linspace(0, 1, n))[:, None]
        path = start[None, :] + s * (goal - start)[None, :]
        state, _ = self._stream(path, 1.0 / hz)
        return state

    def _move(self, goal: np.ndarray, what: str, arms, speed_scale: float = 1.0, check_step: bool = True) -> Result:
        with self._lock:
            self._stop.clear()
            current = self.backend.read_state()
            goal = self.safety.check_target(goal, current, check_step=check_step)
            self._ask(what)
            try:
                state = self._ramp(goal, speed_scale)
            except Stopped as stop:
                state = self.backend.read_state()
                return Result(f"{stop}\nState:\n{self._format_state(state)}", is_error=True)
            err = np.abs(state - goal)
            notes = []
            for arm in arms:
                sl = arm_slice(arm)
                e = err[sl][:-1]
                if e.max() > 3.0:
                    notes.append(f"{arm} arm did not fully reach the target (max error {e.max():.1f} deg on "
                                 f"{JOINTS[int(e.argmax())]}) - possibly blocked.")
            text = f"Done: {what}.\nState:\n{self._format_state(state, arms)}"
            if notes:
                text += "\nNote: " + " ".join(notes)
            return Result(text)

    # ------------------------------------------------------------------ tools
    def observe(self, cameras: list[str] | None = None, include_images: bool = True) -> Result:
        state = self.backend.read_state()
        text = "Current joint state (deg):\n" + self._format_state(state)
        images = self._images(cameras) if include_images else []
        if images:
            text += "\nImages: " + ", ".join(n for n, _ in images)
        return Result(text, images)

    def move_arm(self, arm: str, joints: dict[str, float], speed: float = 1.0) -> Result:
        if not joints:
            return Result("No joints given.", is_error=True)
        goal = self._base()
        try:
            for name, value in joints.items():
                goal[joint_index(arm, name)] = float(value)
        except ValueError as error:
            return Result(str(error), is_error=True)
        desc = ", ".join(f"{k}={float(v):.1f}" for k, v in joints.items())
        return self._guard(lambda: self._move(goal, f"move {arm} arm to {desc}", [arm], speed))

    def nudge_arm(self, arm: str, deltas: dict[str, float], speed: float = 1.0) -> Result:
        if not deltas:
            return Result("No deltas given.", is_error=True)
        goal = self._base()
        try:
            for name, value in deltas.items():
                goal[joint_index(arm, name)] += float(value)
        except ValueError as error:
            return Result(str(error), is_error=True)
        desc = ", ".join(f"{k}{float(v):+.1f}" for k, v in deltas.items())
        return self._guard(lambda: self._move(goal, f"nudge {arm} arm {desc}", [arm], speed))

    def gripper(self, arm: str, action: str, value: float | None = None) -> Result:
        if arm not in ARMS:
            return Result(f"arm must be one of {ARMS}", is_error=True)
        g = self.grip.get(arm)
        idx = joint_index(arm, "gripper")
        if action == "set":
            if value is None:
                return Result("action 'set' needs a value", is_error=True)
            target = float(value)
        elif g is None:
            return Result("No gripper profile; use action 'set' with a value.", is_error=True)
        elif action == "open":
            target = g["open"]
        elif action == "grasp":
            target = g["grasp_command"]
        elif action == "close":
            target = float(self.safety.workspace.lower[idx] if g["closing_direction"] == "decreasing"
                           else self.safety.workspace.upper[idx])
        else:
            return Result("action must be open | grasp | close | set", is_error=True)
        goal = self._base()
        goal[idx] = target

        def run() -> Result:
            res = self._move(goal, f"{action} {arm} gripper (target {target:.1f})", [arm])
            if res.is_error:
                return res
            pos = float(self.backend.read_state()[idx])
            if action in ("grasp", "close") and g:
                closing = -1.0 if g["closing_direction"] == "decreasing" else 1.0
                gap = (target - pos) * closing
                if gap > 6.0:
                    msg = (f"Gripper stopped at {pos:.1f}, {gap:.0f} deg short of the command: "
                           "it is holding something.")
                else:
                    msg = f"Gripper reached {pos:.1f}: it closed fully, so it is NOT holding anything."
            else:
                msg = f"Gripper at {pos:.1f}."
            return Result(f"{res.text}\n{msg}")

        return self._guard(run)

    def go_to_pose(self, name: str, arms: str = "both", speed: float = 1.0) -> Result:
        poses = self.poses()
        if name not in poses:
            return Result(f"Unknown pose {name!r}. Known: {', '.join(sorted(poses))}", is_error=True)
        which = list(ARMS) if arms == "both" else [arms]
        if not set(which) <= set(ARMS):
            return Result("arms must be both | left | right", is_error=True)
        goal = self._base()
        pose = np.array(poses[name]["joints"], dtype=np.float64)
        for arm in which:
            sl = arm_slice(arm)
            goal[sl.start : sl.stop - 1] = pose[sl.start : sl.stop - 1]  # grippers unchanged
        return self._guard(lambda: self._move(goal, f"go to pose '{name}' ({arms}, grippers unchanged)", which,
                                              speed, check_step=False))

    def list_poses(self) -> Result:
        lines = []
        spread = self.profile.get("pose_spread_deg", {})
        for name, p in self.poses().items():
            extra = ""
            if name in spread:
                sp = np.array(spread[name])
                extra = f" (varied ~{sp[:7].mean():.0f}/{sp[8:15].mean():.0f} deg L/R between demos)"
            joints = np.array(p["joints"])
            lines.append(f"- {name} [{p['source']}]: {p.get('description', '')}{extra}\n"
                         f"    left {np.round(joints[:N_ARM], 1).tolist()}\n    right {np.round(joints[N_ARM:], 1).tolist()}")
        return Result("Named poses (joint order: " + ", ".join(JOINTS) + "):\n" + "\n".join(lines))

    def save_pose(self, name: str, description: str = "") -> Result:
        state = self.backend.read_state()
        saved = json.loads(self.user_poses_path.read_text()) if self.user_poses_path.exists() else {}
        saved[name] = {"description": description, "joints": np.round(state, 2).tolist()}
        self.user_poses_path.parent.mkdir(parents=True, exist_ok=True)
        self.user_poses_path.write_text(json.dumps(saved, indent=2))
        return Result(f"Saved current state as pose {name!r}.")

    def list_motions(self) -> Result:
        motions = self.profile.get("motions", {})
        if not motions:
            return Result("No recorded motions; run `llm2real analyze`.")
        lines = [f"- {n}: {m['duration_s']} s (episode {m['episode']})" for n, m in motions.items()]
        return Result("Recorded motions (replayed from the teleop dataset; scene may differ!):\n" + "\n".join(lines))

    def play_motion(self, name: str, arms: str = "both", speed: float = 1.0, relative: bool = False) -> Result:
        path = self.assets / "motions" / f"{name}.npz"
        if not path.exists():
            return Result(f"Unknown motion {name!r}; call list_motions.", is_error=True)
        data = np.load(path)
        traj = data["action"].astype(np.float64)
        fps = float(data["fps"])
        speed = min(max(speed, 0.1), 1.0)
        which = list(ARMS) if arms == "both" else [arms]
        mask = np.zeros(N_ALL, dtype=bool)
        for arm in which:
            mask[arm_slice(arm)] = True

        def run() -> Result:
            with self._lock:
                self._stop.clear()
                current = self._base()
                if relative:
                    traj_adj = traj + (current - traj[0])[None, :] * np.r_[np.ones(N_ARM - 1), 0, np.ones(N_ARM - 1), 0]
                else:
                    traj_adj = traj
                traj_adj = np.where(mask[None, :], traj_adj, current[None, :])
                traj_adj = np.array([self.safety.clip(t) for t in traj_adj])
                self._ask(f"play motion '{name}' ({arms}, speed {speed}, relative={relative})")
                hz = float(self.cfg["safety"]["control_hz"])
                path = self.safety.retime(traj_adj, fps, speed, hz)
                try:
                    lead_in = np.abs(traj_adj[0] - current).max()
                    if lead_in > 1.0:
                        self._ramp(traj_adj[0])
                    state, _ = self._stream(path, 1.0 / hz)
                except Stopped as stop:
                    state = self.backend.read_state()
                    return Result(f"{stop}\nState:\n{self._format_state(state)}", is_error=True)
                return Result(f"Played motion '{name}' in {len(path) / hz:.1f} s (recorded {len(traj) / fps:.1f} s)."
                              f"\nState:\n{self._format_state(state, which)}")

        return self._guard(run)

    def show_reference(self, keyframe: str) -> Result:
        refs = self.profile.get("reference_frames", {})
        if keyframe not in refs:
            return Result(f"Unknown keyframe {keyframe!r}. Known: {', '.join(refs)}", is_error=True)
        images = [(f.rsplit("_", 1)[-1][:-4], (self.assets / "reference" / f).read_bytes())
                  for f in refs[keyframe] if (self.assets / "reference" / f).exists()]
        pose = self.profile.get("poses", {}).get(keyframe, {})
        text = (f"Reference '{keyframe}' from the teleop demo: {pose.get('description', '')}\n"
                f"Joint state then:\n{self._format_state(np.array(pose['joints']))}" if pose else keyframe)
        return Result(text, images)

    def wait(self, seconds: float) -> Result:
        time.sleep(min(max(float(seconds), 0.0), 10.0))
        return Result(f"Waited {min(max(float(seconds), 0.0), 10.0):.1f} s.")

    def safety_info(self) -> Result:
        return Result(self.safety.describe())

    def _guard(self, fn: Callable[[], Result]) -> Result:
        try:
            return fn()
        except SafetyError as error:
            return Result(str(error), is_error=True)
