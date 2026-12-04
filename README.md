# llm2real

Let an LLM drive the bimanual **OpenArm** step by step, in the spirit of sentdex's *llm2real*:
no task-specific policy training, just a capable multimodal model calling a safe robot harness
and checking the cameras after every action.

The harness was designed from the teleop dataset
[`rhecker/well-plate-handling-prototype`](https://huggingface.co/datasets/rhecker/well-plate-handling-prototype)
and drives the robot through `physicalai_openarm_plugin` (branch `rhecker/openarm` of
[rheckerintel/physicalai](https://github.com/rheckerintel/physicalai/tree/rhecker/openarm)).

```
 LLM machine                                     Robot PC
┌─────────────────────────────┐   SSH tunnel   ┌──────────────────────────────────────────┐
│ Claude Code ── llm2real mcp ─┼──── HTTP ─────┼─▶ llm2real serve                          │
│   or                         │   :8765        │     harness (skills + safety)            │
│ llm2real agent (Claude API) ─┤                │     └─ physicalai OpenArm plugin ── CAN ──┼─▶ arms
└─────────────────────────────┘                │     └─ physicalai cameras ── USB ─────────┼─▶ 3 cams
                                               └──────────────────────────────────────────┘
```

## What the dataset shows (`llm2real analyze`)

39 episodes, about 45 s each, at 30 fps. Cameras: `overhead`, plus `left` and `right` wrist cameras.
All 39 episodes segment into the same keyframes:

| t (mean) | Keyframe | What happens |
|---|---|---|
| 2.7 s | `hotel_grasp` | left gripper closes on the top plate in the hotel |
| 7.0 s | `transfer_left_release` | left sets the plate upright in the **open** right gripper, opens |
| 10.9 s | `transfer_right_grasp` | right gripper closes on the plate |
| 15.7 s | `device_release` | right puts the plate in the imaging device, opens; then closes and reopens the lid |
| 29.8 s | `retrieve_right_grasp` | right grasps the plate in the device |
| 33.2 s | `table_right_release` | right puts the plate down on the bench |
| 36.9 s | `return_left_grasp` | left grasps it from the bench |
| 44.1 s | `hotel_release` | left puts it back in the hotel |

Findings that shaped the harness:
- **The plate is never held by both grippers at once.** Both transfers are sequential: out via
  the right gripper's open jaws, back via the bench. That is easier for an LLM than a true
  handover.
- **Grippers close towards 0.** Left: open 60, grasp command 21, stalls on the plate at ~39.
  Right: open −42, grasp command −24, stalls at ~−39. A stalled gripper (command far from the
  measured value) means "holding". The `gripper` tool reports this, and later moves keep
  re-sending the squeeze command so the plate is not released by accident.
- **The scene moves between episodes.** The hotel and device positions change, so the pose at
  the same keyframe varies by about 6–16° per joint. Named poses are *approach* poses to refine
  with the cameras, not blind waypoints.
- **Human motions peak at 50–170°/s.** `play_motion` re-times recordings so no joint exceeds
  `max_speed_deg_s`.
- `right_wrist_roll` reached 83–88° in the demos, which is beyond the plugin's ±80° hard limit,
  so those values are clipped to 80°.

Outputs in `assets/` (included in this folder):
- `profile.json`: workspace ranges, gripper values, keyframe timing, named poses.
- `motions/*.npz`: per-phase recordings from the most typical episode (24).
- `reference/*.jpg`: camera frames at each keyframe.

## Tools the LLM gets

| Tool | Purpose |
|---|---|
| `observe` | joint state per arm (with a gripper open/holding hint) plus camera images |
| `move_arm` / `nudge_arm` | absolute or relative joint moves for one arm (degrees) |
| `gripper` | `open` / `grasp` (reports holding vs empty) / `close` / `set` |
| `go_to_pose`, `list_poses`, `save_pose` | named poses from the dataset, plus your own |
| `list_motions`, `play_motion` | replay a recorded phase (absolute or relative to the current pose) |
| `show_reference` | the demo's camera frames and joint state at a keyframe ("what success looks like") |
| `wait`, `safety_info` | |

Prompts: `prompts/system.md` (how to work safely) and `prompts/tasks/well_plate.md` (the task plan).

## Safety layers

1. **Workspace:** targets outside the dataset's joint ranges plus a 10° margin are *rejected* with
   a message for the LLM. Grippers use the plugin's hard limits.
2. **Step size:** at most `max_move_deg` (default 45°) per joint per call.
3. **Speed:** minimum-jerk moves at ≤ 30°/s, streamed at 50 Hz. The plugin's
   `max_relative_target` (5°) caps every setpoint as a backstop.
4. **Tracking:** if a joint lags its setpoint by > 20° (collision or jam), the harness stops
   and holds.
5. **Humans:** use `serve --confirm` (y/n per motion on the robot PC) or `agent --step`. Ctrl-C or
   `llm2real call stop` holds position. **Keep the hardware e-stop within reach.** Software
   limits are not a substitute for it.

## Setup

### LLM machine (this one)
```bash
cd ~/ronald/llm2real
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python -e ".[analysis,mcp,agent,dev]"
.venv/bin/python -m pytest -q          # simulator tests, no robot or API needed
```

### Robot PC
```bash
git clone -b rhecker/openarm https://github.com/rheckerintel/physicalai
cd physicalai && uv sync --extra plugin-openarm       # Python 3.12+
uv pip install -e /path/to/llm2real                    # copy this folder over first
source .venv/bin/activate
pytest -q /path/to/llm2real/tests/test_openarm_plugin.py   # plugin + fake CAN, no motion

# CAN up (after every reboot or replug), as in the plugin README:
openarm-can-configure-socketcan-4-arms -fd

cp /path/to/llm2real/configs/robot.example.yaml /path/to/llm2real/configs/robot.yaml
# edit ports (can0/can1) and camera devices (/dev/videoN) in robot.yaml
```

## Running

**1. Dry run in the simulator** (no robot). Images are the dataset reference frames closest to the
simulated pose:
```bash
.venv/bin/llm2real serve --sim                   # terminal 1
.venv/bin/llm2real call observe --save-images /tmp/obs   # terminal 2
.venv/bin/llm2real agent --sim --task well_plate --step  # Claude API agent on the sim
```

**2. Real robot.** Start with confirmation on and the e-stop in hand:
```bash
# robot PC
llm2real serve --config configs/robot.yaml --confirm
# LLM machine
ssh -N -L 8765:localhost:8765 user@robot-pc &
.venv/bin/llm2real call observe --save-images /tmp/obs       # check cameras and state first
```
Then pick who drives:
- **Claude Code (me):** this folder's `.mcp.json` registers `llm2real` (real robot through the
  tunnel) and `llm2real-sim`. Open Claude Code in this folder, approve the servers, and ask it to
  run the task. Each tool call is visible and needs your approval.
- **Standalone agent (Claude API):** `ant auth login` (or set `ANTHROPIC_API_KEY`), then
  ```bash
  .venv/bin/llm2real agent --task well_plate --step          # default model claude-opus-5-5, effort medium
  .venv/bin/llm2real agent --task well_plate --model claude-haiku-5-5   # cheaper and faster
  ```
  Transcripts and images go to `runs/<timestamp>/`. Opus 5.5 and Sonnet 5.5 runs have server-side
  refusal fallback enabled.

**Re-run the analysis** (for example after recording more demos):
```bash
.venv/bin/llm2real analyze --repo rhecker/well-plate-handling-prototype --videos
```

## Before the first real run
- [ ] The joint calibration (zero offsets) on the robot matches the one used for the recording.
      Compare `llm2real call observe` at rest with the `home` pose in `list_poses`.
- [ ] The gripper directions match the analysis: `call gripper '{"arm":"left","action":"open"}'`
      should open it.
- [ ] Try `nudge_arm` on single joints by 5° with `--confirm`, to learn and check each joint's direction.
- [ ] Try one `play_motion` at `speed` 0.3 with the plate removed.
- [ ] On shutdown the plugin turns torque **off**. The server asks you to support the arms first.

## Layout
```
llm2real/
  analyze.py      dataset -> assets (keyframes, poses, motions, reference frames)
  harness.py      skills: observe, moves, gripper, poses, motion replay, references
  safety.py       workspace/step/speed limits, re-timing of recordings
  backends.py     OpenArm (physicalai) and simulator backends
  tools.py        tool schemas + dispatcher (shared by server, MCP and agent)
  server.py       HTTP server for the robot PC
  client.py       HTTP client + `llm2real call`
  mcp_server.py   MCP stdio server for Claude Code
  agent.py        Claude API tool-use loop
assets/           generated by analyze (profile.json, motions/, reference/)
prompts/          system prompt and task descriptions
configs/          robot.example.yaml
tests/            simulator tests; plugin test with fake CAN
```
