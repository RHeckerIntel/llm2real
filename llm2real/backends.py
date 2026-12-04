"""Robot backends: the real bimanual OpenArm (via physicalai) and a simulator for dry runs."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from llm2real.constants import N_ALL, N_ARM


class Backend(Protocol):
    camera_names: list[str]

    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    def read_state(self) -> np.ndarray: ...
    def send(self, target: np.ndarray, goal_time: float) -> None: ...
    def read_images(self, names: list[str]) -> dict[str, np.ndarray]: ...
    def read_depth(self, names: list[str]) -> dict[str, np.ndarray]:
        """Depth in metres aligned to the colour image (0 = no reading); {} if unsupported."""
        ...


class OpenArmBackend:
    """Bimanual OpenArm through ``physicalai_openarm_plugin`` (branch rhecker/openarm)."""

    def __init__(self, cfg: dict):
        try:
            from physicalai_openarm_plugin import BimanualOpenArmFollower, OpenArmFollower
        except ImportError as error:  # pragma: no cover - hardware path
            raise SystemExit(
                "physicalai_openarm_plugin is not installed. See README 'Robot PC setup'."
            ) from error
        rc = cfg["robot"]
        extra = dict(rc.get("follower_kwargs") or {})
        self.robot = BimanualOpenArmFollower(
            left=OpenArmFollower(rc["left"]["port"], side="left",
                                 max_relative_target=rc["left"].get("max_relative_target"), **extra),
            right=OpenArmFollower(rc["right"]["port"], side="right",
                                  max_relative_target=rc["right"].get("max_relative_target"), **extra),
        )
        self.cameras = {}
        if cfg.get("cameras"):
            from physicalai.capture import create_camera

            for name, cam_cfg in cfg["cameras"].items():
                kwargs = dict(cam_cfg)
                self.cameras[name] = create_camera(kwargs.pop("type"), **kwargs)
        self.camera_names = list(self.cameras)
        self._depth_scale: dict[str, float] = {}

    def connect(self) -> None:  # pragma: no cover - hardware path
        self.robot.connect()
        for name, cam in self.cameras.items():
            cam.connect()
            pipeline = getattr(cam, "_pipeline", None)
            if pipeline is not None:  # RealSense: remember metres per depth unit
                try:
                    sensor = pipeline.get_active_profile().get_device().first_depth_sensor()
                    self._depth_scale[name] = float(sensor.get_depth_scale())
                except Exception:  # noqa: BLE001 - no depth stream
                    pass

    def disconnect(self) -> None:  # pragma: no cover - hardware path
        for cam in self.cameras.values():
            try:
                cam.disconnect()
            except Exception:  # noqa: BLE001
                pass
        self.robot.disconnect()

    def read_state(self) -> np.ndarray:  # pragma: no cover - hardware path
        return np.asarray(self.robot.get_observation().joint_positions, dtype=np.float64)

    def send(self, target: np.ndarray, goal_time: float) -> None:  # pragma: no cover - hardware path
        self.robot.send_action(np.asarray(target, dtype=np.float64), goal_time=goal_time)

    def read_images(self, names: list[str]) -> dict[str, np.ndarray]:  # pragma: no cover - hardware path
        return {n: self.cameras[n].read_latest().data for n in names if n in self.cameras}

    def read_depth(self, names: list[str]) -> dict[str, np.ndarray]:  # pragma: no cover - hardware path
        """Latest RealSense depth (metres, aligned to colour), without blocking."""
        out = {}
        for n in names:
            cam, scale = self.cameras.get(n), self._depth_scale.get(n)
            if cam is None or scale is None:
                continue
            try:
                cam.read_latest()  # polls and keeps the newest aligned frameset
                frame = cam._last_frameset.get_depth_frame()  # noqa: SLF001 - same frameset as the colour image
            except Exception:  # noqa: BLE001
                continue
            if frame:
                out[n] = np.asanyarray(frame.get_data()).astype(np.float32) * scale
        return out


class SimBackend:
    """Kinematic stand-in: joints track setpoints with a short lag, grippers can 'hold' an object.

    Camera images are the dataset reference frames of the keyframe whose pose is closest to
    the current state, stamped "SIM". Good enough to exercise the LLM loop end to end.
    """

    def __init__(self, cfg: dict, profile: dict | None):
        self.assets = Path(cfg["assets"])
        self.profile = profile or {}
        poses = self.profile.get("poses", {})
        home = poses.get("home", {}).get("joints")
        self._state = np.array(home if home else np.zeros(N_ALL), dtype=np.float64)
        self._target = self._state.copy()
        self._lock = threading.Lock()
        self._last = time.monotonic()
        refs = self.profile.get("reference_frames", {})
        self.camera_names = sorted({f.rsplit("_", 1)[-1][:-4] for files in refs.values() for f in files}) or [
            "overhead"
        ]
        #: Simulated objects between the jaws: gripper stalls at this position when closing past it.
        grip = self.profile.get("gripper", {})
        self.stall = {
            "left": grip.get("left", {}).get("holding_position"),
            "right": grip.get("right", {}).get("holding_position"),
        }
        self.object_in_gripper = {"left": False, "right": False}
        #: Tests can set a function (camera name, state) -> depth image in metres.
        self.depth_fn = None

    def read_depth(self, names: list[str]) -> dict[str, np.ndarray]:
        if self.depth_fn is None:
            return {}
        state = self.read_state()
        return {n: self.depth_fn(n, state) for n in names if n in self.camera_names}

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def _advance(self) -> None:
        now = time.monotonic()
        dt, self._last = now - self._last, now
        alpha = 1.0 - np.exp(-dt / 0.03)
        self._state += alpha * (self._target - self._state)
        for arm, idx, open_sign in (("left", N_ARM - 1, 1.0), ("right", N_ALL - 1, -1.0)):
            stall = self.stall[arm]
            if self.object_in_gripper[arm] and stall is not None:
                # Closing moves towards 0: left decreases, right increases.
                if open_sign > 0:
                    self._state[idx] = max(self._state[idx], stall)
                else:
                    self._state[idx] = min(self._state[idx], stall)

    def read_state(self) -> np.ndarray:
        with self._lock:
            self._advance()
            return self._state.copy()

    GRASP_KEYFRAMES = {"left": ("hotel_grasp", "return_left_grasp"),
                       "right": ("transfer_right_grasp", "retrieve_right_grasp")}

    def send(self, target: np.ndarray, goal_time: float) -> None:
        with self._lock:
            self._advance()
            self._target = np.asarray(target, dtype=np.float64).copy()
            self._update_objects()

    def _update_objects(self) -> None:
        """An object appears between the jaws when closing near a recorded grasp pose."""
        poses = self.profile.get("poses", {})
        for arm, idx, sl in (("left", N_ARM - 1, slice(0, N_ARM - 1)), ("right", N_ALL - 1, slice(N_ARM, N_ALL - 1))):
            stall = self.stall[arm]
            if stall is None:
                continue
            closing = self._target[idx] < stall if arm == "left" else self._target[idx] > stall
            if not closing:
                self.object_in_gripper[arm] = False
                continue
            if self.object_in_gripper[arm]:
                continue
            for name in self.GRASP_KEYFRAMES[arm]:
                if name in poses:
                    ref = np.array(poses[name]["joints"])[sl]
                    if float(np.abs(ref - self._state[sl]).mean()) < 8.0:
                        self.object_in_gripper[arm] = True

    def read_images(self, names: list[str]) -> dict[str, np.ndarray]:
        from PIL import Image, ImageDraw

        state = self.read_state()
        poses = self.profile.get("poses", {})
        refs = self.profile.get("reference_frames", {})
        best = min(
            (n for n in poses if refs.get(n)),
            key=lambda n: float(np.abs(np.array(poses[n]["joints"]) - state).mean()),
            default=None,
        )
        out = {}
        for name in names:
            path = self.assets / "reference" / f"{best}_{name}.jpg" if best else None
            if path is not None and path.exists():
                img = Image.open(path).convert("RGB")
            else:
                img = Image.new("RGB", (640, 400), (60, 60, 60))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, 330, 22), fill=(0, 0, 0))
            draw.text((4, 4), f"SIM {name}: nearest reference '{best}'", fill=(255, 255, 0))
            out[name] = np.asarray(img)
        return out


def make_backend(cfg: dict, profile: dict | None) -> Backend:
    kind = cfg["robot"]["backend"]
    if kind == "sim":
        return SimBackend(cfg, profile)
    if kind == "openarm":
        return OpenArmBackend(cfg)
    raise ValueError(f"unknown backend {kind!r} (use 'openarm' or 'sim')")

