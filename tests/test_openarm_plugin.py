"""Harness on the real physicalai OpenArm plugin code with a fake CAN transport.

Runs only where ``physicalai_openarm_plugin`` is installed (robot PC setup in the README).
Exercises the real ``send_action`` path and the plugin's background motion loop without hardware.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

oa = pytest.importorskip("physicalai_openarm_plugin.openarm")

from llm2real import DEFAULT_ASSETS  # noqa: E402
from llm2real.config import load_config, load_profile  # noqa: E402
from llm2real.harness import Harness  # noqa: E402
from llm2real.tools import LocalExecutor  # noqa: E402

pytestmark = pytest.mark.skipif(not (DEFAULT_ASSETS / "profile.json").exists(), reason="run `llm2real analyze` first")


@dataclass
class _State:
    position: float
    velocity: float = 0.0
    torque: float = 0.0


class FakeCAN:
    def __init__(self, port, motor_config, **_):
        self.pos = {name: 0.0 for name in motor_config}
        self.is_connected = False
        self.frames = 0

    def connect(self):
        self.is_connected = True

    def disconnect(self, disable_torque=True):
        self.is_connected = False

    def read_states(self):
        return {name: _State(p) for name, p in self.pos.items()}

    def send_positions(self, commands):
        self.frames += 1
        for name, (_kp, _kd, target) in commands.items():
            self.pos[name] += 0.5 * (target - self.pos[name])


@pytest.fixture()
def ex(monkeypatch):
    monkeypatch.setattr(oa, "DamiaoSocketCAN", FakeCAN)
    from llm2real.backends import OpenArmBackend

    cfg = load_config(robot={"backend": "openarm"})
    profile = load_profile(cfg["assets"])
    backend = OpenArmBackend(cfg)
    home = profile["poses"]["home"]["joints"]
    for arm, offset in ((backend.robot.left, 0), (backend.robot.right, 8)):
        arm._transport.pos.update({n: home[offset + i] for i, n in enumerate(oa.OPENARM_JOINT_ORDER)})
    harness = Harness(backend, profile, cfg)
    harness.connect()
    yield LocalExecutor(harness)
    harness.disconnect()


def test_moves_through_plugin(ex):
    r = ex.call("nudge_arm", {"arm": "left", "deltas": {"elbow": -10}})
    assert not r.is_error, r.text
    assert "elbow=101.8" in r.text
    assert ex.h.backend.robot.left._transport.frames > 10


def test_rejects_unsafe_target(ex):
    r = ex.call("move_arm", {"arm": "right", "joints": {"wrist_pitch": 99}})
    assert r.is_error and "outside allowed range" in r.text
