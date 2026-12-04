# Session notes: real-robot run, 2026-12-04

Where things stand and what we learned, so the next session can pick up directly.

## Status

| Task step (prompts/tasks/well_plate.md) | Status |
|---|---|
| 1. Left arm takes the plate from the hotel | **Done** (grasp stalled at 40.0 = demo 39.2; plate came along) |
| 2. Left arm sets the plate down flat in the middle | **Done** (plate lies flat at about x 35, y -2 cm, rotated ~25°) |
| 3. Right arm grasps the plate from above | Next |
| 4-10. Device, lid, return to hotel | Not started |

At the end of the session both arms were at the `start` pose and the plate was lying in the middle of the table.

## Setup on this machine (robot PC)

- **Robot plugin:** `.venv` runs the exact OpenArm plugin Studio recorded with: the files from
  `~/xiangxi2/physical-ai-studio/application/backend/.venv/.../physicalai_openarm_plugin` (hand-patched
  there: gripper limit ±45, gripper kp 12). physicalai itself comes from a separate worktree of
  `rhecker/openarm` at `~/intel/physicalai-openarm` (`~/intel/physicalai` stays on `rhecker/has-torque`).
  Caution: uv hardlinks installed files to its cache. Never `cp` onto an installed file; write a new file
  and `mv` it over.
- **CAN:** left = `can1`, right = `can0` (checked: left gripper reads positive).
- **Cameras** (`configs/robot.yaml`, not in git):
  | name | camera | serial |
  |---|---|---|
  | overhead | D455 | 234322303853 |
  | left | D405 on left gripper | 353322271391 |
  | right | D405 on right gripper | 261922271907 |
- **Assets:** `assets_v2/` from the Studio dataset
  `~/.local/share/physicalai/datasets/cd187e6a-97ba-407c-9ba3-2256825e745c` (22 episodes; **not backed up, read
  only, never write into it**). Includes a `start` pose (first frame of demo episode 8) and
  `reference/target_left_grasp_{left,overhead}.jpg`: the operator holding the plate in the open left jaws,
  i.e. what a correct grasp looks like.
- **Kinematics:** `mujoco` in `.venv`, model from `~/.cache/mujoco_menagerie/models/openarm_mujoco-2.3.0-*/v2/`
  (or set `OPENARM_MJCF` / `OPENARM_MUJOCO_ROOT`). The plugin's joints map 1:1, same sign, onto the model.

Start the server (arms move slowly to the demo's first frame):
```bash
cd ~/ronald/llm2real && .venv/bin/llm2real serve --config configs/robot.yaml --start-pose start
```
The operator preferred **no** `--confirm`: small steps, operator at the e-stop. Before stopping the server
(torque goes off, arms go limp), bring the arms to `start` or support them.

## Code changes this session (uncommitted at time of writing)

- `harness.py`: moves start from the **last commanded** target, not the measured state (the idle arm used
  to sag a bit with every move). Grippers outside the plugin limit are clamped instead of rejecting moves.
- Depth guard: `observe` reports the distance from each wrist camera's jaw tips to the nearest surface,
  and a move stops if that drops below 1.5 cm while getting closer. `allow_close: true` disables it for a
  deliberate grasp/place. It does **not** see contact under the gripper, and the clear plate partly fools it.
- `kinematics.py` + `move_gripper` tool: jaw-tip pose in `observe`, and straight-line moves in cm:
  `forward_cm` (away from the robot), `left_cm` (robot's left), `up_cm`, `along_jaws_cm`, orientation kept,
  ≤5 cm per call. Frame origin: between the shoulders.
- `serve --start-pose NAME`; `analyze` also writes a `start` pose; gripper limits ±45 in `constants.py`.
- If Claude Code's MCP bridge was started before a code change it lists the old tools; restart it, or call
  the server directly: `.venv/bin/llm2real call move_gripper '{"arm":"left","up_cm":1}'`.

## What we learned (read before moving the real arms)

1. **Check reach with FK first.** Repeated desk contacts were caused by the stand being at the edge of the
   left arm's reach (jaw tips ~59 cm from the shoulder, elbow ~14°). The demos grasp ~55 cm away with the
   elbow ~40°. The operator moved the stand ~4 cm closer and ~4 cm toward the middle, then it worked.
2. **Contact sign:** a joint reading 1-3° off its command (often wrist_pitch above it, or shoulder_pitch
   short of it) means the gripper is pressing on something.
3. **The left wrist camera is mounted crooked.** Use the grasp line instead: with the jaws closed in free
   air the tips meet at **x ≈ 343 px** (640×480). Center the plate on that line. Its tilt in the image is not
   a reliable guide to the jaw angle; ask the operator.
4. **A stall is not proof of a grasp** (it once stalled at 29 on the stand). Lift 1 cm and look.
5. Joint effects found by trial (left arm), now mostly superseded by `move_gripper`:
   positive `wrist_yaw` = clockwise as the operator sees it; `shoulder_roll` shifts the gripper sideways
   efficiently; plain elbow steps mostly lower the gripper; joint-space interpolation from `start` sags
   mid-way to desk height (lift with `move_gripper` before continuing).
6. Splitting: `move_gripper` moves that need >20° on a joint are rejected; halve them.

## Recipe that worked

**Step 1, hotel grasp (left arm):**
1. IK pre-grasp ~5 cm back along the jaws at the approved orientation (solve from the demo grasp joints).
   Reached via 4 `move_arm` joint steps from `start`, with a 3 cm `move_gripper` lift halfway.
   Pre-grasp joints used: `[-15.8, -9.7, -5.2, 75.4, -1.7, -19.2, -10.7]` (jaw tips ≈ 42, 21, -28 cm).
2. `move_gripper along_jaws_cm` 2, 2, 1.5, 1.5 (last with `allow_close`) plus `left_cm` 0.3-0.5
   corrections, until the left image showed the plate ~420 px wide, centered on x ≈ 343, square.
   Grasp jaw tips: (48.0, 21.7, -31.4) cm, elbow ~38°.
3. `gripper grasp` → stall at 40.0; `move_gripper up_cm 1` and verify; then up 3 / back 3 in halves.

**Step 2, set down in the middle:**
1. Demo drop point by FK of `hotel_grasp__to__transfer_left_release.npz`'s last frame: jaw tips
   (35.7, -2.5, -32.0) cm, jaws pointing right (0.39, -0.91, -0.15).
2. IK 5 cm above that with the demo orientation; FK-checked joint path (tips stay at -27 cm); three
   `move_arm` steps (wrist_roll turns 46°).
3. Lower 1.5, 1, 0.5 cm to tips at -32.2, `gripper open`, `along_jaws_cm -3` + `up_cm 2`, up 3,
   `go_to_pose start`.

## Next: step 3 (right arm grasps the plate from above)

- Demo: right jaw tips at about (33.4, 0.7, -34.3) cm, jaws pointing straight down (0, 0, -1)
  (`transfer_right_grasp` pose). The plate now lies near (35, -2) cm, rotated ~25° in the overhead view.
- Plan: close the right jaws in free air once to find its grasp line, IK pre-grasp ~5 cm above the plate
  with the jaws down and turned to the plate's angle, lower with `move_gripper up_cm` in ≤1 cm steps,
  watch the right camera and joint-vs-command offsets, grasp, lift 1 cm, verify.
- Then continue with the device (step 4): FK of the `device_release` pose gives the target.
