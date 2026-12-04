"""Tests against the simulator backend (no hardware, no API calls)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

from llm2real import DEFAULT_ASSETS, PROJECT_ROOT
from llm2real.client import RemoteExecutor
from llm2real.config import load_config
from llm2real.constants import joint_index
from llm2real.server import build_harness, make_server
from llm2real.tools import TOOLS, LocalExecutor

pytestmark = pytest.mark.skipif(not (DEFAULT_ASSETS / "profile.json").exists(), reason="run `llm2real analyze` first")

FAST = {"robot": {"backend": "sim"}, "safety": {"max_speed_deg_s": 120.0, "max_gripper_speed_deg_s": 200.0}}


@pytest.fixture()
def ex(tmp_path):
    cfg = load_config(**FAST)
    harness = build_harness(cfg)
    harness.user_poses_path = tmp_path / "user_poses.json"
    harness.connect()
    return LocalExecutor(harness)


def state_of(ex) -> np.ndarray:
    return ex.h.backend.read_state()


def test_observe_returns_state_and_images(ex):
    r = ex.call("observe", {})
    assert not r.is_error
    assert "left:" in r.text and "right:" in r.text
    assert {n for n, _ in r.images} >= {"overhead"}
    assert all(data[:2] == b"\xff\xd8" for _, data in r.images)  # JPEG


def test_rejects_out_of_workspace(ex):
    r = ex.call("move_arm", {"arm": "left", "joints": {"wrist_pitch": 39.9 + 50}})
    assert r.is_error and "outside allowed range" in r.text


def test_rejects_large_step(ex):
    cur = state_of(ex)[joint_index("left", "elbow")]
    target = cur - 60 if cur - 60 > 30 else cur + 60
    r = ex.call("move_arm", {"arm": "left", "joints": {"elbow": float(np.clip(target, 30, 130))}})
    assert r.is_error and ("max_move_deg" in r.text or "outside" in r.text)


def test_nudge_moves_joint(ex):
    before = state_of(ex)[joint_index("right", "wrist_roll")]
    r = ex.call("nudge_arm", {"arm": "right", "deltas": {"wrist_roll": 5}})
    assert not r.is_error, r.text
    after = state_of(ex)[joint_index("right", "wrist_roll")]
    assert after == pytest.approx(before + 5, abs=1.0)


def test_unknown_joint_is_error(ex):
    r = ex.call("nudge_arm", {"arm": "left", "deltas": {"knee": 5}})
    assert r.is_error and "unknown joint" in r.text


def test_grasp_reports_empty_and_holding(ex):
    empty = ex.call("gripper", {"arm": "left", "action": "grasp"})
    assert not empty.is_error and "NOT holding" in empty.text
    ex.call("gripper", {"arm": "left", "action": "open"})
    # Go to the demonstrated grasp pose in steps (each move is limited to max_move_deg).
    for _ in range(4):
        r = ex.call("go_to_pose", {"name": "hotel_grasp", "arms": "left"})
        assert not r.is_error, r.text
    held = ex.call("gripper", {"arm": "left", "action": "grasp"})
    assert "holding something" in held.text, held.text
    # A later arm move must keep squeezing (re-send the grasp command, not the stalled value).
    ex.call("nudge_arm", {"arm": "left", "deltas": {"wrist_roll": 2}})
    assert ex.h._grip_cmd[joint_index("left", "gripper")] == pytest.approx(ex.h.grip["left"]["grasp_command"])


def test_poses_and_save(ex):
    assert "hotel_grasp" in ex.call("list_poses", {}).text
    assert not ex.call("save_pose", {"name": "my_pose", "description": "test"}).is_error
    assert "my_pose [saved]" in ex.call("list_poses", {}).text


def test_reference_and_motions(ex):
    r = ex.call("show_reference", {"keyframe": "device_release"})
    assert not r.is_error and "imaging device" in r.text
    motions = ex.call("list_motions", {}).text
    assert "transfer_left_release__to__transfer_right_grasp" in motions


def test_play_short_motion(ex):
    name = "transfer_left_release__to__transfer_right_grasp"
    r = ex.call("play_motion", {"name": name, "speed": 1.0})
    assert not r.is_error, r.text
    data = np.load(DEFAULT_ASSETS / "motions" / f"{name}.npz")
    final = state_of(ex)
    arm_joints = [i for i in range(16) if i not in (7, 15)]
    expected = ex.h.safety.clip(data["action"][-1].astype(np.float64))  # e.g. wrist_roll beyond +-80 is clipped
    assert np.abs(final[arm_joints] - expected[arm_joints]).max() < 3.0


def test_stop_aborts_motion(ex):
    t = threading.Timer(0.3, lambda: ex.call("stop", {}))
    t.start()
    r = ex.call("play_motion", {"name": "home__to__hotel_grasp", "speed": 0.5})
    assert r.is_error and "stopped" in r.text.lower()


def test_tool_schemas_are_valid():
    names = [t["name"] for t in TOOLS]
    assert len(names) == len(set(names))
    for t in TOOLS:
        assert t["input_schema"]["type"] == "object"
        assert t["description"]


def test_http_roundtrip(ex):
    server = make_server(ex.h, "127.0.0.1", 0, token="secret")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        assert RemoteExecutor(url, token="wrong").call("observe", {}).is_error
        remote = RemoteExecutor(url, token="secret")
        assert remote.health()["backend"] == "sim"
        r = remote.call("observe", {"cameras": ["overhead"]})
        assert not r.is_error and [n for n, _ in r.images] == ["overhead"]
        assert remote.call("nudge_arm", {"arm": "left", "deltas": {"wrist_roll": 1}}).is_error is False
    finally:
        server.shutdown()


def _rpc(proc, msg: dict) -> dict | None:
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    if "id" not in msg:
        return None
    while True:
        line = proc.stdout.readline()
        assert line, proc.stderr.read()
        reply = json.loads(line)
        if reply.get("id") == msg["id"]:
            return reply


def test_mcp_server_stdio():
    import mcp.types as types

    version = getattr(types, "LATEST_PROTOCOL_VERSION", "2025-06-18")
    proc = subprocess.Popen(
        [sys.executable, "-m", "llm2real.mcp_server", "--sim"], cwd=PROJECT_ROOT,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    try:
        init = _rpc(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": version, "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}})
        assert "result" in init, init
        _rpc(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        tools = _rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert {t["name"] for t in tools["result"]["tools"]} == {t["name"] for t in TOOLS}
        call = _rpc(proc, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                           "params": {"name": "observe", "arguments": {"cameras": ["overhead"]}}})
        kinds = [c["type"] for c in call["result"]["content"]]
        assert "image" in kinds and kinds[0] == "text"
    finally:
        proc.kill()


def _depth_from_elbow(start_elbow: float):
    """Fake wrist depth: the surface gets 1 cm closer per degree the left elbow opens up."""
    def fn(name, state):
        cm = 13.0 - (start_elbow - state[joint_index("left", "elbow")])  # 3 cm past the jaw tips at start
        return np.full((48, 64), max(cm, 0.0) / 100, dtype=np.float32)
    return fn


def test_observe_reports_gripper_clearance(ex):
    ex.h.backend.depth_fn = _depth_from_elbow(state_of(ex)[joint_index("left", "elbow")])
    r = ex.call("observe", {"include_images": False})
    assert "left gripper: nearest surface ahead of the jaw tips 3.0 cm" in r.text


def test_depth_guard_stops_approach_and_allows_backing_off(ex):
    elbow = joint_index("left", "elbow")
    start = state_of(ex)[elbow]
    ex.h.backend.depth_fn = _depth_from_elbow(start)
    r = ex.call("nudge_arm", {"arm": "left", "deltas": {"elbow": -10}, "speed": 0.2})
    assert r.is_error and "left wrist camera" in r.text, r.text
    stopped_at = state_of(ex)[elbow]
    assert start - stopped_at < 4.0  # stopped near 1.5 cm clearance, well before the full 10 deg
    back = ex.call("nudge_arm", {"arm": "left", "deltas": {"elbow": 3}, "speed": 0.5})
    assert not back.is_error, back.text  # moving away from the surface is allowed


def test_allow_close_disables_depth_guard(ex):
    elbow = joint_index("left", "elbow")
    start = state_of(ex)[elbow]
    ex.h.backend.depth_fn = _depth_from_elbow(start)
    r = ex.call("nudge_arm", {"arm": "left", "deltas": {"elbow": -5}, "speed": 0.5, "allow_close": True})
    assert not r.is_error, r.text


def test_moves_start_from_last_command_not_measured_sag(ex):
    """A joint that settles short of its target must not ratchet the next target down."""
    sp = joint_index("right", "wrist_pitch")
    ex.call("nudge_arm", {"arm": "right", "deltas": {"wrist_pitch": 2}})
    commanded = ex.h._cmd[sp]
    ex.h.backend._state[sp] -= 2.0  # sag: measured falls 2 deg below the command
    ex.call("nudge_arm", {"arm": "left", "deltas": {"wrist_roll": 2}})
    assert ex.h._cmd[sp] == pytest.approx(commanded)  # the idle arm keeps its command


def test_move_gripper_moves_jaw_tips_in_a_straight_line(ex):
    h = ex.h
    if h.kin is None:
        pytest.skip("mujoco / OpenArm model not available")
    from llm2real.constants import arm_slice

    sl = arm_slice("left")
    before, rot_before = h.kin.fk("left", h.backend.read_state()[sl][:7])
    r = ex.call("move_gripper", {"arm": "left", "up_cm": 2.0, "speed": 1.0})
    assert not r.is_error, r.text
    after, rot_after = h.kin.fk("left", h.backend.read_state()[sl][:7])
    assert np.allclose((after - before) * 100, [0, 0, 2.0], atol=0.4)
    assert np.allclose(rot_after, rot_before, atol=0.03)
    assert "jaw tips at" in ex.call("observe", {"include_images": False}).text


def test_move_gripper_rejects_long_moves(ex):
    if ex.h.kin is None:
        pytest.skip("mujoco / OpenArm model not available")
    r = ex.call("move_gripper", {"arm": "left", "forward_cm": 8})
    assert r.is_error and "split the move" in r.text
